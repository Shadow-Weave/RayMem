from .attention import attention
from .model import (
    WanRMSNorm,
    rope_apply,
    WanLayerNorm,
    WAN_CROSSATTENTION_CLASSES,
    rope_params,
    MLPProj,
    sinusoidal_embedding_1d
)
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch.nn.attention.flex_attention import BlockMask
from diffusers.models.modeling_utils import ModelMixin
import torch.nn as nn
import torch.nn.functional as F
import torch
import math
import os
import torch.distributed as dist

try:
    from wan.configs.causal_wan_config import CausalWanConfig
    from sp.communication_op import (
        sequence_model_parallel_all_gather,
        sequence_model_parallel_all_to_all_4D,
    )
    from sp.parallel_states import get_parallel_state
    _HAS_CLEANCODE_INFRA = True
except ImportError as _e:
    _HAS_CLEANCODE_INFRA = False
    _CLEANCODE_IMPORT_ERROR = _e


def _require_cleancode_infra(context: str = ""):
    """Hard-fail if SP > 1 but CleanCode SP infra failed to import.

    Called at every SP decision point so that a silent fallback to
    sp_enabled=False can never happen when the user explicitly requested SP.
    """
    if _HAS_CLEANCODE_INFRA:
        return
    # Only crash when distributed training is active (world_size > 1).
    # Single-GPU / non-distributed usage can degrade gracefully.
    sp_size_env = int(os.environ.get("SP_SIZE", "1"))
    if dist.is_initialized() and dist.get_world_size() > 1 and sp_size_env > 1:
        msg = (
            f"[FATAL] CleanCode SP infra import failed but distributed "
            f"training is active (world_size={dist.get_world_size()}).\n"
            f"Import error: {_CLEANCODE_IMPORT_ERROR}\n"
            f"Context: {context}\n"
            f"SP > 1 requires sp.communication_op, sp.parallel_states, and "
            f"wan.configs.causal_wan_config. Fix the import or run with SP=1."
        )
        raise RuntimeError(msg)

# wan 1.3B model has a weird channel / head configurations and require max-autotune to work with flexattention
# see https://github.com/pytorch/pytorch/issues/133254
# change to default for other models
flex_attention = torch.compile(
    flex_attention,
    dynamic=False,
    mode="default"
)



def causal_rope_apply(x, grid_sizes, freqs, start_frame=0):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []

    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)


def rope_apply_with_frame_positions(x, grid_sizes, freqs, frame_position_ids):
    """Apply Wan 3-D RoPE at explicit (possibly sparse) latent-frame IDs."""
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    positions = torch.as_tensor(
        frame_position_ids, device=x.device, dtype=torch.long
    )
    if positions.ndim != 2 or positions.shape[0] != x.shape[0]:
        raise ValueError("frame_position_ids must be [B,F]")
    output = []
    for i, (frames, height, width) in enumerate(grid_sizes.tolist()):
        if positions.shape[1] != frames:
            raise ValueError("frame_position_ids must match the chunk frame count")
        if positions[i].min() < 0 or positions[i].max() >= freqs[0].shape[0]:
            raise ValueError("global RoPE frame position is outside the table")
        seq_len = frames * height * width
        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        )
        time_freq = freqs[0].index_select(0, positions[i])
        freqs_i = torch.cat(
            [
                time_freq.view(frames, 1, 1, -1).expand(
                    frames, height, width, -1
                ),
                freqs[1][:height].view(1, height, 1, -1).expand(
                    frames, height, width, -1
                ),
                freqs[2][:width].view(1, 1, width, -1).expand(
                    frames, height, width, -1
                ),
            ],
            dim=-1,
        ).reshape(seq_len, 1, -1)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        output.append(torch.cat([x_i, x[i, seq_len:]]))
    return torch.stack(output).type_as(x)


class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.max_attention_size = 31200 if local_attn_size == -1 else local_attn_size * 1560

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        viewmats=None,
        Ks=None,
        prope_kv_cache=None,
        rope_position_ids=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            block_mask (BlockMask)
            viewmats(Tensor, optional): Shape [B, L, 4, 4] camera extrinsics for PRoPE
            Ks(Tensor, optional): Shape [B, L, 3, 3] camera intrinsics for PRoPE
            prope_kv_cache(dict, optional): PRoPE KV cache for inference, same structure as kv_cache
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        if cache_start is None:
            cache_start = current_start

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        # PRoPE: apply BEFORE SP all-to-all so viewmats/Ks and q/k/v have matching lengths
        prope_enabled = (viewmats is not None) and hasattr(self, 'prope_o') and \
                        (kv_cache is None or prope_kv_cache is not None)
        if prope_enabled:
            from .prope import prope_qkv
            q_p, k_p, v_p, apply_fn_o = prope_qkv(
                q.permute(0, 2, 1, 3),
                k.permute(0, 2, 1, 3),
                v.permute(0, 2, 1, 3),
                viewmats=viewmats,
                Ks=Ks,
            )
            q_p = q_p.permute(0, 2, 1, 3)
            k_p = k_p.permute(0, 2, 1, 3)
            v_p = v_p.permute(0, 2, 1, 3)

        # SP: scatter heads, gather sequence for attention
        if _HAS_CLEANCODE_INFRA:
            parallel_dims = get_parallel_state()
            sp_enabled = parallel_dims.sp_enabled
        else:
            _require_cleancode_infra("CausalWanSelfAttention.forward SP check")
            sp_enabled = False

        if sp_enabled:
            q = sequence_model_parallel_all_to_all_4D(q, scatter_dim=2, gather_dim=1)
            k = sequence_model_parallel_all_to_all_4D(k, scatter_dim=2, gather_dim=1)
            v = sequence_model_parallel_all_to_all_4D(v, scatter_dim=2, gather_dim=1)
            if prope_enabled:
                q_p = sequence_model_parallel_all_to_all_4D(q_p, scatter_dim=2, gather_dim=1)
                k_p = sequence_model_parallel_all_to_all_4D(k_p, scatter_dim=2, gather_dim=1)
                v_p = sequence_model_parallel_all_to_all_4D(v_p, scatter_dim=2, gather_dim=1)

        is_tf = False
        sp_world_size = 0
        per_rank_half = 0
        functional_cache = (
            isinstance(kv_cache, dict)
            and kv_cache.get("mode") == "functional_training"
        )
        if functional_cache:
            if rope_position_ids is None:
                current_start_frame = int(kv_cache.get("current_start_frame", 0))
                roped_query = causal_rope_apply(
                    q, grid_sizes, freqs, start_frame=current_start_frame
                ).type_as(v)
                roped_key = causal_rope_apply(
                    k, grid_sizes, freqs, start_frame=current_start_frame
                ).type_as(v)
            else:
                roped_query = rope_apply_with_frame_positions(
                    q, grid_sizes, freqs, rope_position_ids
                ).type_as(v)
                roped_key = rope_apply_with_frame_positions(
                    k, grid_sizes, freqs, rope_position_ids
                ).type_as(v)

            # Detached Full-KV prefix segments may live on CPU between layers.
            # Materialize them only for the attention call.  D2H/H2D preserves
            # BF16 values exactly and checkpoint recomputation performs the
            # same copy again without retaining all old-layer caches on GPU.
            def materialize_history(items, reference):
                return tuple(
                    item if item.device == reference.device else item.to(
                        device=reference.device, dtype=reference.dtype
                    )
                    for item in items
                )

            history_k = materialize_history(
                tuple(kv_cache.get("history_k", ())), roped_key
            )
            history_v = materialize_history(
                tuple(kv_cache.get("history_v", ())), v
            )
            if len(history_k) != len(history_v):
                raise ValueError("functional history K/V segment mismatch")
            attend_k = torch.cat((*history_k, roped_key), dim=1)
            attend_v = torch.cat((*history_v, v), dim=1)
            x = attention(roped_query, attend_k, attend_v)
            kv_cache["new_k"] = roped_key
            kv_cache["new_v"] = v
            # RoPE and PRoPE attention execute sequentially.  Do not retain
            # the first path's full contiguous history while allocating the
            # second path's equally large concatenation.
            del attend_k, attend_v

            if prope_enabled:
                if prope_kv_cache is None or prope_kv_cache.get("mode") != "functional_training":
                    raise ValueError("functional PRoPE cache is required with camera control")
                history_k_p = materialize_history(
                    tuple(prope_kv_cache.get("history_k", ())), k_p
                )
                history_v_p = materialize_history(
                    tuple(prope_kv_cache.get("history_v", ())), v_p
                )
                if len(history_k_p) != len(history_v_p):
                    raise ValueError("functional PRoPE history K/V segment mismatch")
                x_prope = attention(
                    q_p,
                    torch.cat((*history_k_p, k_p), dim=1),
                    torch.cat((*history_v_p, v_p), dim=1),
                )
                prope_kv_cache["new_k"] = k_p
                prope_kv_cache["new_v"] = v_p
        elif kv_cache is None:
            # if it is teacher forcing training?
            # Use q.shape[1] (post all-to-all full seq len) for TF detection
            # With SP padding, full_s may be slightly larger than seq_lens[0]*2,
            # so use > 1.5x threshold instead of exact equality.
            full_s = q.shape[1]
            is_tf = (full_s > seq_lens[0].item() * 1.5)
            if is_tf:
                # SP + TF: after all-to-all, sequence is interleaved:
                # [clean_r0, noisy_r0, clean_r1, noisy_r1, ...]
                # Reorder to contiguous [all_clean, all_noisy] for correct chunk(2).
                if sp_enabled:
                    sp_world_size = parallel_dims.sp
                    chunk_size = full_s // sp_world_size  # tokens per SP rank = 2 * (L/sp)
                    per_rank_half = chunk_size // 2

                    def _interleaved_to_contiguous(x):
                        B, S, H, D = x.shape
                        return x.reshape(B, sp_world_size, 2, per_rank_half, H, D) \
                                .permute(0, 2, 1, 3, 4, 5) \
                                .reshape(B, S, H, D)

                    q = _interleaved_to_contiguous(q)
                    k = _interleaved_to_contiguous(k)
                    v = _interleaved_to_contiguous(v)
                    if prope_enabled:
                        q_p = _interleaved_to_contiguous(q_p)
                        k_p = _interleaved_to_contiguous(k_p)
                        v_p = _interleaved_to_contiguous(v_p)

                    # Strip SP padding before attention.
                    # After contiguous reorder: [clean_valid, clean_pad, noisy_valid, noisy_pad]
                    unpadded_half = seq_lens[0].item()
                    sp_pad_per_half = full_s // 2 - unpadded_half
                    if sp_pad_per_half > 0:
                        # Remove padding from each half
                        def _strip_sp_pad(t):
                            c = t[:, :unpadded_half]
                            n = t[:, full_s // 2:full_s // 2 + unpadded_half]
                            return torch.cat([c, n], dim=1)
                        q = _strip_sp_pad(q)
                        k = _strip_sp_pad(k)
                        v = _strip_sp_pad(v)
                        if prope_enabled:
                            q_p = _strip_sp_pad(q_p)
                            k_p = _strip_sp_pad(k_p)
                            v_p = _strip_sp_pad(v_p)

                q_chunk = torch.chunk(q, 2, dim=1)
                k_chunk = torch.chunk(k, 2, dim=1)
                roped_query = []
                roped_key = []
                # rope should be same for clean and noisy parts
                for ii in range(2):
                    rq = rope_apply(q_chunk[ii], grid_sizes, freqs).type_as(v)
                    rk = rope_apply(k_chunk[ii], grid_sizes, freqs).type_as(v)
                    roped_query.append(rq)
                    roped_key.append(rk)

                roped_query = torch.cat(roped_query, dim=1)
                roped_key = torch.cat(roped_key, dim=1)

                padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
                padded_roped_query = torch.cat(
                    [roped_query,
                     torch.zeros([q.shape[0], padded_length, q.shape[2], q.shape[3]],
                                 device=q.device, dtype=v.dtype)],
                    dim=1
                )

                padded_roped_key = torch.cat(
                    [roped_key, torch.zeros([k.shape[0], padded_length, k.shape[2], k.shape[3]],
                                            device=k.device, dtype=v.dtype)],
                    dim=1
                )

                padded_v = torch.cat(
                    [v, torch.zeros([v.shape[0], padded_length, v.shape[2], v.shape[3]],
                                    device=v.device, dtype=v.dtype)],
                    dim=1
                )

                x = flex_attention(
                    query=padded_roped_query.transpose(2, 1),
                    key=padded_roped_key.transpose(2, 1),
                    value=padded_v.transpose(2, 1),
                    block_mask=block_mask
                )
                x = x[:, :, :q.shape[1]].transpose(2, 1) if padded_length > 0 else x.transpose(2, 1)

                # PRoPE attention path (TF mode)
                if prope_enabled:
                    padded_length_p = padded_length
                    if padded_length_p > 0:
                        pad_zeros_p = torch.zeros([q_p.shape[0], padded_length_p, q_p.shape[2], q_p.shape[3]],
                                                  device=q_p.device, dtype=q_p.dtype)
                        padded_q_p = torch.cat([q_p, pad_zeros_p], dim=1)
                        padded_k_p = torch.cat([k_p, pad_zeros_p], dim=1)
                        padded_v_p = torch.cat([v_p, pad_zeros_p], dim=1)
                    else:
                        padded_q_p, padded_k_p, padded_v_p = q_p, k_p, v_p

                    x_prope = flex_attention(
                        query=padded_q_p.transpose(2, 1),
                        key=padded_k_p.transpose(2, 1),
                        value=padded_v_p.transpose(2, 1),
                        block_mask=block_mask
                    )
                    x_prope = x_prope[:, :, :q_p.shape[1]].transpose(2, 1) if padded_length_p > 0 else x_prope.transpose(2, 1)

                # Restore SP padding after attention so reverse reorder works
                if sp_enabled and sp_pad_per_half > 0:
                    B_x, S_x, H_x, D_x = x.shape
                    half_valid = S_x // 2  # == unpadded_half
                    pad_t = x.new_zeros(B_x, sp_pad_per_half, H_x, D_x)
                    x = torch.cat([
                        x[:, :half_valid], pad_t,
                        x[:, half_valid:], pad_t
                    ], dim=1)
                    if prope_enabled:
                        x_prope = torch.cat([
                            x_prope[:, :half_valid], pad_t,
                            x_prope[:, half_valid:], pad_t
                        ], dim=1)

            else:
                # Packed block-wise Diffusion Forcing.  The anchor-aware mask
                # has one bidirectional anchor chunk followed by causal
                # 4-latent chunks.  RoPE and PRoPE use the exact same mask.
                # Strip sequence-parallel padding before RoPE/attention and
                # restore it before the reverse all-to-all below.
                valid_length = int(seq_lens[0].item())
                df_sp_pad = q.shape[1] - valid_length
                if df_sp_pad < 0:
                    raise ValueError("DF attention received fewer tokens than seq_lens")
                if df_sp_pad:
                    q, k, v = q[:, :valid_length], k[:, :valid_length], v[:, :valid_length]
                    if prope_enabled:
                        q_p = q_p[:, :valid_length]
                        k_p = k_p[:, :valid_length]
                        v_p = v_p[:, :valid_length]

                roped_query = rope_apply(q, grid_sizes, freqs).type_as(v)
                roped_key = rope_apply(k, grid_sizes, freqs).type_as(v)
                flex_pad = math.ceil(valid_length / 128) * 128 - valid_length

                def _pad_tokens(tensor):
                    if not flex_pad:
                        return tensor
                    return torch.cat(
                        [
                            tensor,
                            tensor.new_zeros(
                                tensor.shape[0], flex_pad,
                                tensor.shape[2], tensor.shape[3],
                            ),
                        ],
                        dim=1,
                    )

                x = flex_attention(
                    query=_pad_tokens(roped_query).transpose(2, 1),
                    key=_pad_tokens(roped_key).transpose(2, 1),
                    value=_pad_tokens(v).transpose(2, 1),
                    block_mask=block_mask,
                )[:, :, :valid_length].transpose(2, 1)

                if prope_enabled:
                    x_prope = flex_attention(
                        query=_pad_tokens(q_p).transpose(2, 1),
                        key=_pad_tokens(k_p).transpose(2, 1),
                        value=_pad_tokens(v_p).transpose(2, 1),
                        block_mask=block_mask,
                    )[:, :, :valid_length].transpose(2, 1)

                if df_sp_pad:
                    x = torch.cat(
                        [x, x.new_zeros(x.shape[0], df_sp_pad, x.shape[2], x.shape[3])],
                        dim=1,
                    )
                    if prope_enabled:
                        x_prope = torch.cat(
                            [
                                x_prope,
                                x_prope.new_zeros(
                                    x_prope.shape[0], df_sp_pad,
                                    x_prope.shape[2], x_prope.shape[3],
                                ),
                            ],
                            dim=1,
                        )
        else:
            frame_seqlen = math.prod(grid_sizes[0][1:]).item()
            current_start_frame = current_start // frame_seqlen
            roped_query = causal_rope_apply(
                q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
            roped_key = causal_rope_apply(
                k, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)

            current_end = current_start + roped_query.shape[1]
            sink_tokens = self.sink_size * frame_seqlen
            # If we are using local attention and the current KV cache size is larger than the local attention size, we need to truncate the KV cache
            kv_cache_size = kv_cache["k"].shape[1]
            num_new_tokens = roped_query.shape[1]
            if self.local_attn_size != -1 and (current_end > kv_cache["global_end_index"].item()) and (
                    num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):
                # Calculate the number of new tokens added in this step
                # Shift existing cache content left to discard oldest tokens
                # Clone the source slice to avoid overlapping memory error
                num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
                num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens
                kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                # Insert the new keys/values at the end
                local_end_index = kv_cache["local_end_index"].item() + current_end - \
                    kv_cache["global_end_index"].item() - num_evicted_tokens
                local_start_index = local_end_index - num_new_tokens
                kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                kv_cache["v"][:, local_start_index:local_end_index] = v
            else:
                # Assign new keys/values directly up to current_end
                local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
                local_start_index = local_end_index - num_new_tokens
                kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                kv_cache["v"][:, local_start_index:local_end_index] = v
            x = attention(
                roped_query,
                kv_cache["k"][:, max(0, local_end_index - self.max_attention_size):local_end_index],
                kv_cache["v"][:, max(0, local_end_index - self.max_attention_size):local_end_index]
            )
            kv_cache["global_end_index"].fill_(current_end)
            kv_cache["local_end_index"].fill_(local_end_index)

            # PRoPE second attention path (inference mode with KV cache)
            if prope_enabled and prope_kv_cache is not None:
                # q_p, k_p, v_p were already computed above by prope_qkv
                # Store PRoPE-transformed k_p, v_p into prope_kv_cache
                # Use the same eviction logic as the RoPE cache
                prope_cache_size = prope_kv_cache["k"].shape[1]
                if self.local_attn_size != -1 and (current_end > prope_kv_cache["global_end_index"].item()) and (
                        num_new_tokens + prope_kv_cache["local_end_index"].item() > prope_cache_size):
                    p_num_evicted = num_new_tokens + prope_kv_cache["local_end_index"].item() - prope_cache_size
                    p_num_rolled = prope_kv_cache["local_end_index"].item() - p_num_evicted - sink_tokens
                    prope_kv_cache["k"][:, sink_tokens:sink_tokens + p_num_rolled] = \
                        prope_kv_cache["k"][:, sink_tokens + p_num_evicted:sink_tokens + p_num_evicted + p_num_rolled].clone()
                    prope_kv_cache["v"][:, sink_tokens:sink_tokens + p_num_rolled] = \
                        prope_kv_cache["v"][:, sink_tokens + p_num_evicted:sink_tokens + p_num_evicted + p_num_rolled].clone()
                    p_local_end = prope_kv_cache["local_end_index"].item() + current_end - \
                        prope_kv_cache["global_end_index"].item() - p_num_evicted
                    p_local_start = p_local_end - num_new_tokens
                    prope_kv_cache["k"][:, p_local_start:p_local_end] = k_p
                    prope_kv_cache["v"][:, p_local_start:p_local_end] = v_p
                else:
                    p_local_end = prope_kv_cache["local_end_index"].item() + current_end - prope_kv_cache["global_end_index"].item()
                    p_local_start = p_local_end - num_new_tokens
                    prope_kv_cache["k"][:, p_local_start:p_local_end] = k_p
                    prope_kv_cache["v"][:, p_local_start:p_local_end] = v_p

                x_prope = attention(
                    q_p,
                    prope_kv_cache["k"][:, max(0, p_local_end - self.max_attention_size):p_local_end],
                    prope_kv_cache["v"][:, max(0, p_local_end - self.max_attention_size):p_local_end]
                )
                prope_kv_cache["global_end_index"].fill_(current_end)
                prope_kv_cache["local_end_index"].fill_(p_local_end)

        # SP: scatter sequence, gather heads back
        if sp_enabled:
            # TF + SP: reorder from contiguous [all_clean, all_noisy] back to
            # interleaved [clean_r0, noisy_r0, ...] before reverse all-to-all
            if is_tf:
                B_x, S_x, H_x, D_x = x.shape
                x = x.reshape(B_x, 2, sp_world_size, per_rank_half, H_x, D_x) \
                      .permute(0, 2, 1, 3, 4, 5) \
                      .reshape(B_x, S_x, H_x, D_x)
                if prope_enabled:
                    x_prope = x_prope.reshape(B_x, 2, sp_world_size, per_rank_half, H_x, D_x) \
                                     .permute(0, 2, 1, 3, 4, 5) \
                                     .reshape(B_x, S_x, H_x, D_x)
            x = sequence_model_parallel_all_to_all_4D(x, scatter_dim=1, gather_dim=2)
            if prope_enabled:
                x_prope = sequence_model_parallel_all_to_all_4D(x_prope, scatter_dim=1, gather_dim=2)

        # output
        x = x.flatten(2)
        x = self.o(x)

        # PRoPE output path: fuse with zero-init projection
        if prope_enabled:
            # apply_fn_o correction: [B, L, H, D] → [B, H, L, D] → correct → [B, L, H, D]
            x_prope = apply_fn_o(x_prope.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
            x_prope = self.prope_o(x_prope.flatten(2))
            x = x + x_prope

        return x


class CausalWanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(dim, num_heads, local_attn_size, sink_size, qk_norm, eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        viewmats=None,
        Ks=None,
        prope_kv_cache=None,
        rope_position_ids=None,
        return_functional_cache=False,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C] (frame-level) or [B, L, 6, C] (token-level, SP mode)
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        token_level_e = (e.shape[1] == x.shape[1])
        e_num_frames = e.shape[1]  # save before chunk() turns e into a tuple
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)
        # assert e[0].dtype == torch.float32

        if token_level_e:
            # SP token-level: e[i] is [B, L, 1, C], squeeze to [B, L, C]
            y = self.self_attn(
                self.norm1(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2),
                seq_lens, grid_sizes,
                freqs, block_mask, kv_cache, current_start, cache_start,
                viewmats=viewmats, Ks=Ks, prope_kv_cache=prope_kv_cache,
                rope_position_ids=rope_position_ids)
            x = x + y * e[2].squeeze(2)

            # cross-attention & ffn function
            def cross_attn_ffn(x, context, context_lens, e, crossattn_cache=None):
                x = x + self.cross_attn(self.norm3(x), context,
                                        context_lens, crossattn_cache=crossattn_cache)
                y = self.ffn(
                    self.norm2(x) * (1 + e[4].squeeze(2)) + e[3].squeeze(2)
                )
                x = x + y * e[5].squeeze(2)
                return x
        else:
            # Original frame-level path
            num_frames, frame_seqlen = e_num_frames, x.shape[1] // e_num_frames

            # self-attention
            y = self.self_attn(
                (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2),
                seq_lens, grid_sizes,
                freqs, block_mask, kv_cache, current_start, cache_start,
                viewmats=viewmats, Ks=Ks, prope_kv_cache=prope_kv_cache,
                rope_position_ids=rope_position_ids)

            # with amp.autocast(dtype=torch.float32):
            x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

            # cross-attention & ffn function
            def cross_attn_ffn(x, context, context_lens, e, crossattn_cache=None):
                x = x + self.cross_attn(self.norm3(x), context,
                                        context_lens, crossattn_cache=crossattn_cache)
                y = self.ffn(
                    (self.norm2(x).unflatten(dim=1, sizes=(num_frames,
                     frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2)
                )
                # with amp.autocast(dtype=torch.float32):
                x = x + (y.unflatten(dim=1, sizes=(num_frames,
                         frame_seqlen)) * e[5]).flatten(1, 2)
                return x

        x = cross_attn_ffn(x, context, context_lens, e, crossattn_cache)
        if return_functional_cache:
            if not isinstance(kv_cache, dict) or kv_cache.get("mode") != "functional_training":
                raise ValueError("functional cache outputs require functional_training mode")
            outputs = [x, kv_cache["new_k"], kv_cache["new_v"]]
            if prope_kv_cache is not None and "new_k" in prope_kv_cache:
                outputs.extend([prope_kv_cache["new_k"], prope_kv_cache["new_v"]])
            return tuple(outputs)
        return x


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, F, 1, C]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        x = (self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]))
        return x


class CausalWanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    # FSDP shard conditions — infra only, no model change
    _fsdp_shard_conditions = CausalWanConfig().arch_config._fsdp_shard_conditions if _HAS_CLEANCODE_INFRA else []

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            local_attn_size (`int`, *optional*, defaults to -1):
                Window size for temporal local attention (-1 indicates global attention)
            sink_size (`int`, *optional*, defaults to 0):
                Size of the attention sink, we keep the first `sink_size` frames unchanged when rolling the KV cache
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            CausalWanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                                    local_attn_size, sink_size, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ])

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)

        # initialize weights
        self.init_weights()

        self.gradient_checkpointing = False

        self.block_mask = None

        self.num_frame_per_block = 1
        self.independent_first_frame = False

    def _set_gradient_checkpointing(self, module=None, value=False, enable=None, gradient_checkpointing_func=None):
        if enable is not None:
            value = enable
        self.gradient_checkpointing = value

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=0,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for tmp in frame_indices:
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | (q_idx == kv_idx)
            # return ((kv_idx < total_length) & (q_idx < total_length))  | (q_idx == kv_idx) # bidirectional mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f" cache a block wise causal mask with block size of {num_frame_per_block} frames")
            print(block_mask)

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_teacher_forcing_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        # debug
        DEBUG = False
        if DEBUG:
            num_frames = 9
            frame_seqlen = 256

        total_length = num_frames * frame_seqlen * 2

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        clean_ends = num_frames * frame_seqlen
        # for clean context frames, we can construct their flex attention mask based on a [start, end] interval
        context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        # for noisy frames, we need two intervals to construct the flex attention mask [context_start, context_end] [noisy_start, noisy_end]
        noise_context_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        attention_block_size = frame_seqlen * num_frame_per_block
        frame_indices = torch.arange(
            start=0,
            end=num_frames * frame_seqlen,
            step=attention_block_size,
            device=device, dtype=torch.long
        )

        # attention for clean context frames
        for start in frame_indices:
            context_ends[start:start + attention_block_size] = start + attention_block_size

        noisy_image_start_list = torch.arange(
            num_frames * frame_seqlen, total_length,
            step=attention_block_size,
            device=device, dtype=torch.long
        )
        noisy_image_end_list = noisy_image_start_list + attention_block_size

        # attention for noisy frames
        for block_index, (start, end) in enumerate(zip(noisy_image_start_list, noisy_image_end_list)):
            # attend to noisy tokens within the same block
            noise_noise_starts[start:end] = start
            noise_noise_ends[start:end] = end
            # attend to context tokens in previous blocks
            # noise_context_starts[start:end] = 0
            noise_context_ends[start:end] = block_index * attention_block_size

        def attention_mask(b, h, q_idx, kv_idx):
            # first design the mask for clean frames
            clean_mask = (q_idx < clean_ends) & (kv_idx < context_ends[q_idx])
            # then design the mask for noisy frames
            # noisy frames will attend to all clean preceeding clean frames + itself
            C1 = (kv_idx < noise_noise_ends[q_idx]) & (kv_idx >= noise_noise_starts[q_idx])
            C2 = (kv_idx < noise_context_ends[q_idx]) & (kv_idx >= noise_context_starts[q_idx])
            noise_mask = (q_idx >= clean_ends) & (C1 | C2)

            eye_mask = q_idx == kv_idx
            return eye_mask | clean_mask | noise_mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        if DEBUG:
            print(block_mask)
            import imageio
            import numpy as np
            from torch.nn.attention.flex_attention import create_mask

            mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
                                padded_length, KV_LEN=total_length + padded_length, device=device)
            import cv2
            mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
            imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_teacher_forcing_mask_i2v(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block: int = 4
    ) -> BlockMask:
        """Teacher-forcing mask for ``[one clean anchor][target blocks]``.

        The sequence is ``[clean video][noisy video]``. A noisy target block
        sees the clean anchor, strictly preceding clean target blocks, and its
        own noisy block, but never its clean counterpart or future clean data.
        """
        if num_frames <= 1 or (num_frames - 1) % num_frame_per_block:
            raise ValueError(
                f"expected 1 + N*{num_frame_per_block} frames, got {num_frames}"
            )
        clean_length = num_frames * frame_seqlen
        total_length = clean_length * 2
        padded_length = math.ceil(total_length / 128) * 128 - total_length
        mask_length = total_length + padded_length

        clean_ends = torch.zeros(mask_length, device=device, dtype=torch.long)
        noisy_clean_ends = torch.zeros(mask_length, device=device, dtype=torch.long)
        noisy_self_starts = torch.zeros(mask_length, device=device, dtype=torch.long)
        noisy_self_ends = torch.zeros(mask_length, device=device, dtype=torch.long)

        clean_ends[:frame_seqlen] = frame_seqlen
        noisy_anchor_start = clean_length
        noisy_anchor_end = noisy_anchor_start + frame_seqlen
        noisy_clean_ends[noisy_anchor_start:noisy_anchor_end] = frame_seqlen
        noisy_self_starts[noisy_anchor_start:noisy_anchor_end] = noisy_anchor_start
        noisy_self_ends[noisy_anchor_start:noisy_anchor_end] = noisy_anchor_end

        block_tokens = num_frame_per_block * frame_seqlen
        for clean_start in range(frame_seqlen, clean_length, block_tokens):
            clean_end = clean_start + block_tokens
            clean_ends[clean_start:clean_end] = clean_end
            noisy_start = clean_length + clean_start
            noisy_end = noisy_start + block_tokens
            noisy_clean_ends[noisy_start:noisy_end] = clean_start
            noisy_self_starts[noisy_start:noisy_end] = noisy_start
            noisy_self_ends[noisy_start:noisy_end] = noisy_end

        def attention_mask(b, h, q_idx, kv_idx):
            clean_mask = (q_idx < clean_length) & (kv_idx < clean_ends[q_idx])
            noisy_mask = (q_idx >= clean_length) & (
                (kv_idx < noisy_clean_ends[q_idx]) |
                ((kv_idx >= noisy_self_starts[q_idx]) &
                 (kv_idx < noisy_self_ends[q_idx]))
            )
            return (q_idx == kv_idx) | clean_mask | noisy_mask

        block_mask = create_block_mask(
            attention_mask, B=None, H=None, Q_LEN=mask_length,
            KV_LEN=mask_length, _compile=False, device=device,
        )
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                " cache anchor-aware teacher-forcing mask: "
                f"1 + {(num_frames - 1) // num_frame_per_block}x{num_frame_per_block} frames"
            )
        return block_mask

    @staticmethod
    def _prepare_blockwise_causal_attn_mask_i2v(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=4, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [N latent frame] ... [N latent frame]
        The first frame is separated out to support I2V generation
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # special handling for the first frame
        ends[:frame_seqlen] = frame_seqlen

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=frame_seqlen,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for idx, tmp in enumerate(frame_indices):
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | \
                    (q_idx == kv_idx)

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f" cache a block wise causal mask with block size of {num_frame_per_block} frames")
            print(block_mask)

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_fixedkv_packed_attn_mask_i2v(
        device: torch.device | str,
        num_frames: int = 13,
        frame_seqlen: int = 1560,
        num_frame_per_block: int = 4,
        recent_blocks: int = 1,
    ) -> BlockMask:
        """Reference mask for packed Anchor + Recent-N + Current semantics.

        This is intentionally a correctness/reference path, not the 20s
        training implementation.  Every target block attends to the permanent
        anchor, at most ``recent_blocks`` predecessors, and itself.
        """
        if num_frames <= 1 or (num_frames - 1) % num_frame_per_block:
            raise ValueError("FixedKV expects [anchor-1 | N x block_size]")
        if int(recent_blocks) < 1:
            raise ValueError("recent_blocks must be >= 1")
        recent_blocks = int(recent_blocks)
        total_length = num_frames * frame_seqlen
        padded_length = math.ceil(total_length / 128) * 128 - total_length
        mask_length = total_length + padded_length
        block_tokens = num_frame_per_block * frame_seqlen

        query_block = torch.full(
            (mask_length,), -1, device=device, dtype=torch.long
        )
        query_block[:frame_seqlen] = 0
        for block in range(1, (num_frames - 1) // num_frame_per_block + 1):
            start = frame_seqlen + (block - 1) * block_tokens
            query_block[start:start + block_tokens] = block

        def attention_mask(b, h, q_idx, kv_idx):
            q_block = query_block[q_idx]
            anchor = kv_idx < frame_seqlen
            own_start = frame_seqlen + (q_block - 1) * block_tokens
            own = (kv_idx >= own_start) & (kv_idx < own_start + block_tokens)
            recent_first_block = torch.clamp(q_block - recent_blocks, min=1)
            recent_start = frame_seqlen + (
                recent_first_block - 1
            ) * block_tokens
            recent = (
                (q_block >= 2)
                & (kv_idx >= recent_start)
                & (kv_idx < own_start)
            )
            anchor_query = (q_block == 0) & anchor
            target_query = (q_block >= 1) & (anchor | recent | own)
            return (q_idx == kv_idx) | anchor_query | target_query

        return create_block_mask(
            attention_mask, B=None, H=None,
            Q_LEN=mask_length, KV_LEN=mask_length,
            _compile=False, device=device,
        )

    @staticmethod
    def _prepare_fixed1kv_packed_attn_mask_i2v(
        device: torch.device | str,
        num_frames: int = 13,
        frame_seqlen: int = 1560,
        num_frame_per_block: int = 4,
    ) -> BlockMask:
        """Backward-compatible Fixed1 correctness oracle."""
        return CausalWanModel._prepare_fixedkv_packed_attn_mask_i2v(
            device=device,
            num_frames=num_frames,
            frame_seqlen=frame_seqlen,
            num_frame_per_block=num_frame_per_block,
            recent_blocks=1,
        )

    def _forward_inference(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        kv_cache: dict = None,
        crossattn_cache: dict = None,
        current_start: int = 0,
        cache_start: int = 0,
        viewmats=None,
        Ks=None,
        prope_kv_cache=None
    ):
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """

        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(x)
        """
        torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])
        """

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        # SP: chunk sequence along token dimension (same pattern as _forward_train)
        # KV cache is stored in head-parallel domain (post all-to-all inside attention),
        # following CleanCode's DMD pipeline design.
        if _HAS_CLEANCODE_INFRA:
            parallel_dims = get_parallel_state()
            sp_enabled = parallel_dims.sp_enabled
        else:
            _require_cleancode_infra("CausalWanModel._forward_infer SP check")
            sp_enabled = False
        if sp_enabled:
            sp_size = parallel_dims.sp
            sp_rank = parallel_dims.sp_rank
            x = torch.chunk(x, sp_size, dim=1)[sp_rank]
            # NOTE: e0 is NOT chunked — it has shape [B, 1, 6, dim] (per-frame),
            # and block.forward derives frame_seqlen from x.shape[1] // e.shape[1].

        # PRoPE: expand viewmats/Ks from (B, F_chunk, *, *) to (B, seq_len, *, *)
        if viewmats is not None:
            expanded_vm, expanded_ks = [], []
            single_seq_len = seq_lens[0].item()
            for i, (f, h, w) in enumerate(grid_sizes.tolist()):
                vm = viewmats[i, :f]  # (F_chunk, 4, 4)
                vm = vm[:, None, None].expand(-1, h, w, -1, -1).reshape(f * h * w, 4, 4)
                pad_len = single_seq_len - f * h * w
                if pad_len > 0:
                    vm = torch.cat([vm, torch.eye(4, device=vm.device, dtype=vm.dtype).unsqueeze(0).expand(pad_len, -1, -1)])
                expanded_vm.append(vm)

                ks = Ks[i, :f]  # (F_chunk, 3, 3)
                ks = ks[:, None, None].expand(-1, h, w, -1, -1).reshape(f * h * w, 3, 3)
                if pad_len > 0:
                    ks = torch.cat([ks, torch.eye(3, device=ks.device, dtype=ks.dtype).unsqueeze(0).expand(pad_len, -1, -1)])
                expanded_ks.append(ks)

            viewmats = torch.stack(expanded_vm)  # (B, single_seq_len, 4, 4)
            Ks = torch.stack(expanded_ks)        # (B, single_seq_len, 3, 3)

            # SP: chunk viewmats/Ks along sequence dim to match x's per-rank slice.
            # x was chunked above; viewmats/Ks must follow so prope_qkv sees matching seqlen.
            if sp_enabled:
                viewmats = torch.chunk(viewmats, sp_size, dim=1)[sp_rank]
                Ks = torch.chunk(Ks, sp_size, dim=1)[sp_rank]

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask
        )
        if viewmats is not None:
            kwargs['viewmats'] = viewmats
            kwargs['Ks'] = Ks

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block_index, block in enumerate(self.blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start,
                        "prope_kv_cache": prope_kv_cache[block_index] if prope_kv_cache is not None else None
                    }
                )
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "crossattn_cache": crossattn_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start,
                        "prope_kv_cache": prope_kv_cache[block_index] if prope_kv_cache is not None else None
                    }
                )
                x = block(x, **kwargs)

        # SP: gather sequence from all ranks before head
        if sp_enabled:
            x = sequence_model_parallel_all_gather(x, dim=1)

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def _forward_train(
        self,
        x,
        t,
        context,
        seq_len,
        clean_x=None,
        aug_t=None,
        clip_fea=None,
        y=None,
        viewmats=None,
        Ks=None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # Construct blockwise causal attn mask
        if self.block_mask is None:
            if clean_x is not None: # TF
                if self.independent_first_frame:
                    self.block_mask = self._prepare_teacher_forcing_mask_i2v(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block
                    )
                else:
                    self.block_mask = self._prepare_teacher_forcing_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block
                    )
            else: # DF?
                if self.independent_first_frame:
                    self.block_mask = self._prepare_blockwise_causal_attn_mask_i2v(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size
                    )
                else:
                    self.block_mask = self._prepare_blockwise_causal_attn_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size
                    )

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]

        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]

        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_lens[0] - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        if clean_x is not None:
            # clean_x.detach()
            clean_x = [self.patch_embedding(u.unsqueeze(0)) for u in clean_x]
            clean_x = [u.flatten(2).transpose(1, 2) for u in clean_x]

            seq_lens_clean = torch.tensor([u.size(1) for u in clean_x], dtype=torch.long)
            assert seq_lens_clean.max() <= seq_len
            clean_x = torch.cat([
                torch.cat([u, u.new_zeros(1, seq_lens_clean[0] - u.size(1), u.size(2))], dim=1) for u in clean_x
            ])

            x = torch.cat([clean_x, x], dim=1)
            if aug_t is None:
                aug_t = torch.zeros_like(t)
            e_clean = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, aug_t.flatten()).type_as(x))
            e0_clean = self.time_projection(e_clean).unflatten(
                1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
            e0 = torch.cat([e0_clean, e0], dim=1)

        # PRoPE: expand viewmats/Ks from (B, F, *, *) to (B, seq_len, *, *)
        # Must happen before SP chunking so token counts align.
        if viewmats is not None:
            expanded_vm, expanded_ks = [], []
            single_seq_len = seq_lens[0].item()  # tokens per video (noisy half)
            for i, (f, h, w) in enumerate(grid_sizes.tolist()):
                vm = viewmats[i, :f]  # (F, 4, 4)
                vm = vm[:, None, None].expand(-1, h, w, -1, -1).reshape(f * h * w, 4, 4)
                pad_len = single_seq_len - f * h * w
                if pad_len > 0:
                    vm = torch.cat([vm, torch.eye(4, device=vm.device, dtype=vm.dtype).unsqueeze(0).expand(pad_len, -1, -1)])
                expanded_vm.append(vm)

                ks = Ks[i, :f]  # (F, 3, 3)
                ks = ks[:, None, None].expand(-1, h, w, -1, -1).reshape(f * h * w, 3, 3)
                if pad_len > 0:
                    ks = torch.cat([ks, torch.eye(3, device=ks.device, dtype=ks.dtype).unsqueeze(0).expand(pad_len, -1, -1)])
                expanded_ks.append(ks)

            viewmats = torch.stack(expanded_vm)  # (B, single_seq_len, 4, 4)
            Ks = torch.stack(expanded_ks)        # (B, single_seq_len, 3, 3)

            # TF mode: clean and noisy share the same camera trajectory
            if clean_x is not None:
                viewmats = torch.cat([viewmats, viewmats], dim=1)  # (B, 2*single_seq_len, 4, 4)
                Ks = torch.cat([Ks, Ks], dim=1)                    # (B, 2*single_seq_len, 3, 3)

        # SP: token-level chunk (like HunyuanVideo)
        if _HAS_CLEANCODE_INFRA:
            parallel_dims = get_parallel_state()
            sp_enabled = parallel_dims.sp_enabled
        else:
            _require_cleancode_infra("CausalWanModel._forward_train SP check")
            sp_enabled = False
        sp_pad_len = 0
        sp_seq_len_orig = x.shape[1]  # before any SP padding (includes clean+noisy if TF)
        if sp_enabled:
            sp_size = parallel_dims.sp
            sp_rank = parallel_dims.sp_rank
            num_frames_total = e0.shape[1]
            frame_seqlen = x.shape[1] // num_frames_total
            # Expand e0 from frame-level [B, F, 6, C] to token-level [B, L, 6, C]
            e0 = e0.unsqueeze(2).expand(-1, -1, frame_seqlen, -1, -1).flatten(1, 2)

            if clean_x is not None:
                # TF mode: chunk clean and noisy halves separately (like HunyuanVideo),
                # so each rank's local x stays [clean_chunk, noisy_chunk].
                half = sp_seq_len_orig // 2
                x_clean_half = x[:, :half]
                x_noisy_half = x[:, half:]
                e0_clean_half = e0[:, :half]
                e0_noisy_half = e0[:, half:]
                # Pad each half to sp_size multiple
                sp_pad_len = (sp_size - half % sp_size) % sp_size
                if sp_pad_len > 0:
                    x_clean_half = F.pad(x_clean_half, (0, 0, 0, sp_pad_len))
                    x_noisy_half = F.pad(x_noisy_half, (0, 0, 0, sp_pad_len))
                    e0_clean_half = F.pad(e0_clean_half, (0, 0, 0, 0, 0, sp_pad_len))
                    e0_noisy_half = F.pad(e0_noisy_half, (0, 0, 0, 0, 0, sp_pad_len))
                    if viewmats is not None:
                        vm_clean = F.pad(viewmats[:, :half], (0, 0, 0, 0, 0, sp_pad_len))
                        vm_noisy = F.pad(viewmats[:, half:], (0, 0, 0, 0, 0, sp_pad_len))
                        ks_clean = F.pad(Ks[:, :half], (0, 0, 0, 0, 0, sp_pad_len))
                        ks_noisy = F.pad(Ks[:, half:], (0, 0, 0, 0, 0, sp_pad_len))
                        viewmats = torch.cat([vm_clean, vm_noisy], dim=1)
                        Ks = torch.cat([ks_clean, ks_noisy], dim=1)
                # Chunk each half
                x_clean_half = torch.chunk(x_clean_half, sp_size, dim=1)[sp_rank]
                x_noisy_half = torch.chunk(x_noisy_half, sp_size, dim=1)[sp_rank]
                e0_clean_half = torch.chunk(e0_clean_half, sp_size, dim=1)[sp_rank]
                e0_noisy_half = torch.chunk(e0_noisy_half, sp_size, dim=1)[sp_rank]
                if viewmats is not None:
                    vm_clean_chunk = torch.chunk(viewmats[:, :half + sp_pad_len], sp_size, dim=1)[sp_rank]
                    vm_noisy_chunk = torch.chunk(viewmats[:, half + sp_pad_len:], sp_size, dim=1)[sp_rank]
                    ks_clean_chunk = torch.chunk(Ks[:, :half + sp_pad_len], sp_size, dim=1)[sp_rank]
                    ks_noisy_chunk = torch.chunk(Ks[:, half + sp_pad_len:], sp_size, dim=1)[sp_rank]
                    viewmats = torch.cat([vm_clean_chunk, vm_noisy_chunk], dim=1)
                    Ks = torch.cat([ks_clean_chunk, ks_noisy_chunk], dim=1)
                # Reassemble [clean_chunk, noisy_chunk]
                x = torch.cat([x_clean_half, x_noisy_half], dim=1)
                e0 = torch.cat([e0_clean_half, e0_noisy_half], dim=1)
            else:
                # DF mode: single chunk
                sp_pad_len = (sp_size - x.shape[1] % sp_size) % sp_size
                if sp_pad_len > 0:
                    x = F.pad(x, (0, 0, 0, sp_pad_len))
                    e0 = F.pad(e0, (0, 0, 0, 0, 0, sp_pad_len))
                    if viewmats is not None:
                        viewmats = torch.cat(
                            [
                                viewmats,
                                torch.eye(
                                    4, device=viewmats.device, dtype=viewmats.dtype
                                )[None, None].expand(
                                    viewmats.shape[0], sp_pad_len, -1, -1
                                ),
                            ],
                            dim=1,
                        )
                        Ks = torch.cat(
                            [
                                Ks,
                                torch.eye(
                                    3, device=Ks.device, dtype=Ks.dtype
                                )[None, None].expand(
                                    Ks.shape[0], sp_pad_len, -1, -1
                                ),
                            ],
                            dim=1,
                        )
                x = torch.chunk(x, sp_size, dim=1)[sp_rank]
                e0 = torch.chunk(e0, sp_size, dim=1)[sp_rank]
                if viewmats is not None:
                    viewmats = torch.chunk(viewmats, sp_size, dim=1)[sp_rank]
                    Ks = torch.chunk(Ks, sp_size, dim=1)[sp_rank]

        # arguments
        block_mask = self.block_mask
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=block_mask)
        if viewmats is not None:
            kwargs['viewmats'] = viewmats
            kwargs['Ks'] = Ks

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)

        if clean_x is not None:
            x = x[:, x.shape[1] // 2:]
            # [1,31200,1536]

        # SP: gather sequence from all ranks and remove padding
        if sp_enabled:
            x = sequence_model_parallel_all_gather(x, dim=1)
            # Determine unpadded target length
            # TF mode: clean half was discarded, target = original_seq_len / 2
            # DF mode: target = original_seq_len
            sp_target_len = sp_seq_len_orig // 2 if clean_x is not None else sp_seq_len_orig
            if x.shape[1] > sp_target_len:
                x = x[:, :sp_target_len]

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def _forward_chunked_df(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        viewmats=None,
        Ks=None,
        target_horizon=None,
        history_policy="fullkv",
        old_prefix_cache_offload=0,
        return_cache_diagnostics=False,
    ):
        """Train one current block with functional KV and one-block TBPTT.

        The permanent anchor and latest completed block keep autograd graphs.
        Older Full-KV history is evaluated under ``no_grad`` and committed as
        detached KV.  Only the current block is decoded by the output head.
        """
        if self.model_type == "i2v":
            raise NotImplementedError("chunked DF currently targets camera T2V")
        if y is not None or clip_fea is not None:
            raise ValueError("chunked DF does not accept i2v conditioning")
        if history_policy not in ("fullkv", "fixedkv1b"):
            raise ValueError(f"unsupported history policy: {history_policy}")
        offload_layers = int(old_prefix_cache_offload)
        if offload_layers < 0 or offload_layers > len(self.blocks):
            raise ValueError("old-prefix offload layer count is out of range")
        if offload_layers and history_policy != "fullkv":
            raise ValueError("old-prefix offload is only valid for Full-KV")
        if x.ndim != 5 or t.ndim != 2:
            raise ValueError("chunked DF expects x=[B,C,F,H,W], t=[B,F]")
        batch, _, total_frames, _, _ = x.shape
        if batch != 1:
            raise ValueError("chunked DF requires local_batch=1")
        horizon = int(
            torch.as_tensor(target_horizon).flatten()[0].item()
            if target_horizon is not None else (total_frames - 1) // 4
        )
        if not 1 <= horizon <= 21 or total_frames != 1 + 4 * horizon:
            raise ValueError(
                f"expected 1+4*H frames for H={horizon}, got {total_frames}"
            )
        if tuple(t.shape) != (batch, total_frames):
            raise ValueError("timestep tensor must cover the selected horizon")
        if viewmats is None or Ks is None:
            raise ValueError("chunked camera DF requires viewmats and Ks")
        if viewmats.shape[:2] != (batch, total_frames) or Ks.shape[:2] != (batch, total_frames):
            raise ValueError("camera tensors must be latent-frame aligned")

        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat([
                    item,
                    item.new_zeros(self.text_len - item.size(0), item.size(1)),
                ])
                for item in context
            ])
        )

        if _HAS_CLEANCODE_INFRA:
            parallel_dims = get_parallel_state()
            sp_enabled = parallel_dims.sp_enabled
        else:
            _require_cleancode_infra("CausalWanModel._forward_chunked_df")
            sp_enabled = False
            parallel_dims = None

        layer_states = [
            {
                "anchor_k": None, "anchor_v": None,
                "old_k": None, "old_v": None,
                "recent_k": None, "recent_v": None,
                "anchor_k_p": None, "anchor_v_p": None,
                "old_k_p": None, "old_v_p": None,
                "recent_k_p": None, "recent_v_p": None,
            }
            for _ in self.blocks
        ]

        def segments(state, suffix=""):
            return tuple(
                tensor for tensor in (
                    state[f"anchor_k{suffix}"],
                    state[f"old_k{suffix}"],
                    state[f"recent_k{suffix}"],
                ) if tensor is not None
            ), tuple(
                tensor for tensor in (
                    state[f"anchor_v{suffix}"],
                    state[f"old_v{suffix}"],
                    state[f"recent_v{suffix}"],
                ) if tensor is not None
            )

        def commit(state, role, new_k, new_v, new_k_p, new_v_p):
            if role == "current":
                return
            if role == "old":
                new_k, new_v = new_k.detach(), new_v.detach()
                new_k_p, new_v_p = new_k_p.detach(), new_v_p.detach()
                state["old_k"] = new_k if state["old_k"] is None else torch.cat([state["old_k"], new_k], 1)
                state["old_v"] = new_v if state["old_v"] is None else torch.cat([state["old_v"], new_v], 1)
                state["old_k_p"] = new_k_p if state["old_k_p"] is None else torch.cat([state["old_k_p"], new_k_p], 1)
                state["old_v_p"] = new_v_p if state["old_v_p"] is None else torch.cat([state["old_v_p"], new_v_p], 1)
                return
            key = "anchor" if role == "anchor" else "recent"
            state[f"{key}_k"], state[f"{key}_v"] = new_k, new_v
            state[f"{key}_k_p"], state[f"{key}_v_p"] = new_k_p, new_v_p

        def run_chunk(start, frames, role):
            grad_context = torch.no_grad() if role == "old" else torch.enable_grad()
            with grad_context:
                chunk = self.patch_embedding(x[:, :, start:start + frames])
                grid_sizes = torch.tensor(
                    [[chunk.shape[2], chunk.shape[3], chunk.shape[4]]],
                    device="cpu", dtype=torch.long,
                )
                hidden = chunk.flatten(2).transpose(1, 2)
                full_tokens = hidden.shape[1]
                if full_tokens > seq_len:
                    raise ValueError("chunk token count exceeds seq_len")
                seq_lens = torch.tensor([full_tokens], dtype=torch.long)
                chunk_t = t[:, start:start + frames]
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim, chunk_t.flatten()).type_as(hidden)
                )
                e0 = self.time_projection(e).unflatten(1, (6, self.dim)).unflatten(0, chunk_t.shape)

                height, width = int(grid_sizes[0, 1]), int(grid_sizes[0, 2])
                vm = viewmats[:, start:start + frames]
                km = Ks[:, start:start + frames]
                vm = vm[:, :, None, None].expand(-1, -1, height, width, -1, -1).reshape(batch, full_tokens, 4, 4)
                km = km[:, :, None, None].expand(-1, -1, height, width, -1, -1).reshape(batch, full_tokens, 3, 3)
                position_ids = torch.arange(
                    start, start + frames, device=hidden.device, dtype=torch.long
                )[None]

                if sp_enabled:
                    sp_size, sp_rank = parallel_dims.sp, parallel_dims.sp_rank
                    if full_tokens % sp_size:
                        raise ValueError(
                            f"chunk tokens={full_tokens} must divide SP={sp_size}"
                        )
                    hidden = torch.chunk(hidden, sp_size, dim=1)[sp_rank]
                    vm = torch.chunk(vm, sp_size, dim=1)[sp_rank]
                    km = torch.chunk(km, sp_size, dim=1)[sp_rank]

                for layer_index, block in enumerate(self.blocks):
                    state = layer_states[layer_index]
                    history_k, history_v = segments(state)
                    history_k_p, history_v_p = segments(state, "_p")
                    functional = {
                        "mode": "functional_training",
                        "history_k": history_k,
                        "history_v": history_v,
                        "current_start_frame": start,
                    }
                    functional_p = {
                        "mode": "functional_training",
                        "history_k": history_k_p,
                        "history_v": history_v_p,
                    }
                    kwargs = dict(
                        e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes,
                        freqs=self.freqs, context=context,
                        context_lens=context_lens, block_mask=None,
                        kv_cache=functional, prope_kv_cache=functional_p,
                        viewmats=vm, Ks=km,
                        rope_position_ids=position_ids,
                        return_functional_cache=True,
                    )
                    if torch.is_grad_enabled() and self.gradient_checkpointing:
                        outputs = torch.utils.checkpoint.checkpoint(
                            lambda input_hidden, module=block, call_kwargs=kwargs: module(
                                input_hidden, **call_kwargs
                            ),
                            hidden,
                            use_reentrant=False,
                        )
                    else:
                        outputs = block(hidden, **kwargs)
                    if len(outputs) == 5:
                        hidden, new_k, new_v, new_k_p, new_v_p = outputs
                    elif len(outputs) == 3:
                        hidden, new_k, new_v = outputs
                        new_k_p, new_v_p = new_k, new_v
                    else:
                        raise RuntimeError("unexpected functional block outputs")
                    commit(state, role, new_k, new_v, new_k_p, new_v_p)

                if role != "current":
                    return None, None, None
                if sp_enabled:
                    hidden = sequence_model_parallel_all_gather(
                        hidden.contiguous(), dim=1
                    )
                head = self.head(
                    hidden,
                    e.unflatten(0, chunk_t.shape).unsqueeze(2),
                )
                output = torch.stack(self.unpatchify(head, grid_sizes))
                return output, chunk_t, grid_sizes

        run_chunk(0, 1, "anchor")
        old_prefix_offloaded = False
        if horizon >= 2:
            for block_number in range(1, horizon - 1):
                if history_policy == "fullkv":
                    run_chunk(1 + 4 * (block_number - 1), 4, "old")
            if history_policy == "fullkv" and offload_layers:
                old_keys = ("old_k", "old_v", "old_k_p", "old_v_p")
                for state in layer_states[:offload_layers]:
                    for key in old_keys:
                        if state[key] is not None:
                            state[key] = state[key].to(device="cpu")
                old_prefix_offloaded = any(
                    state["old_k"] is not None for state in layer_states
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            run_chunk(1 + 4 * (horizon - 2), 4, "recent")
        output, _, _ = run_chunk(1 + 4 * (horizon - 1), 4, "current")

        diagnostics = {
            "horizon": horizon,
            "history_policy": history_policy,
            "anchor_requires_grad": all(s["anchor_k"].requires_grad for s in layer_states),
            "recent_requires_grad": (
                horizon == 1 or all(s["recent_k"].requires_grad for s in layer_states)
            ),
            "old_requires_grad": any(
                s["old_k"] is not None and s["old_k"].requires_grad
                for s in layer_states
            ),
            "old_prefix_offloaded": old_prefix_offloaded,
            "old_prefix_offloaded_layers": (
                offload_layers if old_prefix_offloaded else 0
            ),
            "old_latents": 4 * max(horizon - 2, 0) if history_policy == "fullkv" else 0,
            "cached_latents": 1 + (4 * max(horizon - 1, 0) if history_policy == "fullkv" else (4 if horizon >= 2 else 0)),
        }
        self._last_chunked_df_diagnostics = diagnostics
        return (output, diagnostics) if return_cache_diagnostics else output

    def _forward_rolling_fixed_df(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        viewmats=None,
        Ks=None,
        num_target_blocks=21,
        recent_blocks=1,
        frame_position_ids=None,
        return_cache_diagnostics=False,
    ):
        """Exact rolling-cache Fixed-N-KV forward for a complete trajectory.

        Blocks are evaluated sequentially, but every layer retains only the
        permanent anchor and at most ``recent_blocks`` preceding blocks.  Each
        retained Recent KV is the KV produced when that block was Current,
        matching sliding-window inference and the packed FixedKV reference.
        Autograd is intentionally preserved through the rolling cache; with
        activation checkpointing this is exact full-objective BPTT without
        materializing the complete trajectory as one attention sequence.
        """
        if self.model_type == "i2v":
            raise NotImplementedError("rolling Fixed1KV targets camera T2V")
        if y is not None or clip_fea is not None:
            raise ValueError("rolling Fixed1KV does not accept i2v conditioning")
        if x.ndim != 5 or t.ndim != 2:
            raise ValueError("rolling Fixed1KV expects x=[B,C,F,H,W], t=[B,F]")
        batch, _, total_frames, _, _ = x.shape
        blocks = int(num_target_blocks)
        recent_blocks = int(recent_blocks)
        if batch != 1 or blocks < 1 or total_frames != 1 + 4 * blocks:
            raise ValueError("rolling FixedKV requires B=1 and F=1+4*N")
        if recent_blocks < 1:
            raise ValueError("rolling FixedKV requires recent_blocks >= 1")
        if tuple(t.shape) != (batch, total_frames):
            raise ValueError("timestep tensor must cover the complete trajectory")
        if frame_position_ids is None:
            frame_position_ids = torch.arange(
                total_frames, device=x.device, dtype=torch.long
            )[None]
        else:
            frame_position_ids = torch.as_tensor(
                frame_position_ids, device=x.device, dtype=torch.long
            )
        if tuple(frame_position_ids.shape) != (batch, total_frames):
            raise ValueError(
                "frame_position_ids must be [B,F] and latent-frame aligned"
            )
        if viewmats is None or Ks is None:
            raise ValueError("rolling camera DF requires viewmats and Ks")
        if viewmats.shape[:2] != (batch, total_frames) or Ks.shape[:2] != (
            batch, total_frames
        ):
            raise ValueError("camera tensors must be latent-frame aligned")

        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat([
                    item,
                    item.new_zeros(self.text_len - item.size(0), item.size(1)),
                ])
                for item in context
            ])
        )

        if _HAS_CLEANCODE_INFRA:
            parallel_dims = get_parallel_state()
            sp_enabled = parallel_dims.sp_enabled
        else:
            _require_cleancode_infra("CausalWanModel._forward_rolling_fixed_df")
            sp_enabled = False
            parallel_dims = None

        layer_states = [
            {
                "anchor_k": None, "anchor_v": None,
                "recent_k": [], "recent_v": [],
                "anchor_k_p": None, "anchor_v_p": None,
                "recent_k_p": [], "recent_v_p": [],
            }
            for _ in self.blocks
        ]
        queue_occupancies = []
        queue_evictions = 0

        def run_chunk(start, frames, is_anchor):
            chunk = self.patch_embedding(x[:, :, start:start + frames])
            grid_sizes = torch.tensor(
                [[chunk.shape[2], chunk.shape[3], chunk.shape[4]]],
                device="cpu", dtype=torch.long,
            )
            hidden = chunk.flatten(2).transpose(1, 2)
            full_tokens = hidden.shape[1]
            if full_tokens > seq_len:
                raise ValueError("chunk token count exceeds seq_len")
            seq_lens = torch.tensor([full_tokens], dtype=torch.long)
            chunk_t = t[:, start:start + frames]
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, chunk_t.flatten()).type_as(hidden)
            )
            e0 = self.time_projection(e).unflatten(
                1, (6, self.dim)
            ).unflatten(0, chunk_t.shape)

            height, width = int(grid_sizes[0, 1]), int(grid_sizes[0, 2])
            vm = viewmats[:, start:start + frames]
            km = Ks[:, start:start + frames]
            vm = vm[:, :, None, None].expand(
                -1, -1, height, width, -1, -1
            ).reshape(batch, full_tokens, 4, 4)
            km = km[:, :, None, None].expand(
                -1, -1, height, width, -1, -1
            ).reshape(batch, full_tokens, 3, 3)
            position_ids = frame_position_ids[:, start:start + frames]

            if sp_enabled:
                sp_size, sp_rank = parallel_dims.sp, parallel_dims.sp_rank
                if full_tokens % sp_size:
                    raise ValueError(
                        f"chunk tokens={full_tokens} must divide SP={sp_size}"
                    )
                hidden = torch.chunk(hidden, sp_size, dim=1)[sp_rank]
                vm = torch.chunk(vm, sp_size, dim=1)[sp_rank]
                km = torch.chunk(km, sp_size, dim=1)[sp_rank]

            for layer_index, block in enumerate(self.blocks):
                state = layer_states[layer_index]
                history_k = tuple(
                    item for item in (state["anchor_k"], *state["recent_k"])
                    if item is not None
                )
                history_v = tuple(
                    item for item in (state["anchor_v"], *state["recent_v"])
                    if item is not None
                )
                history_k_p = tuple(
                    item for item in (
                        state["anchor_k_p"], *state["recent_k_p"]
                    ) if item is not None
                )
                history_v_p = tuple(
                    item for item in (
                        state["anchor_v_p"], *state["recent_v_p"]
                    ) if item is not None
                )
                functional = {
                    "mode": "functional_training",
                    "history_k": history_k,
                    "history_v": history_v,
                    "current_start_frame": start,
                }
                functional_p = {
                    "mode": "functional_training",
                    "history_k": history_k_p,
                    "history_v": history_v_p,
                }
                kwargs = dict(
                    e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes,
                    freqs=self.freqs, context=context,
                    context_lens=context_lens, block_mask=None,
                    kv_cache=functional, prope_kv_cache=functional_p,
                    viewmats=vm, Ks=km,
                    rope_position_ids=position_ids,
                    return_functional_cache=True,
                )
                if torch.is_grad_enabled() and self.gradient_checkpointing:
                    outputs = torch.utils.checkpoint.checkpoint(
                        lambda input_hidden, module=block, call_kwargs=kwargs: module(
                            input_hidden, **call_kwargs
                        ),
                        hidden,
                        use_reentrant=False,
                    )
                else:
                    outputs = block(hidden, **kwargs)
                if len(outputs) == 5:
                    hidden, new_k, new_v, new_k_p, new_v_p = outputs
                elif len(outputs) == 3:
                    hidden, new_k, new_v = outputs
                    new_k_p, new_v_p = new_k, new_v
                else:
                    raise RuntimeError("unexpected functional block outputs")
                if is_anchor:
                    state["anchor_k"], state["anchor_v"] = new_k, new_v
                    state["anchor_k_p"], state["anchor_v_p"] = new_k_p, new_v_p
                else:
                    state["recent_k"].append(new_k)
                    state["recent_v"].append(new_v)
                    state["recent_k_p"].append(new_k_p)
                    state["recent_v_p"].append(new_v_p)
                    if len(state["recent_k"]) > recent_blocks:
                        state["recent_k"].pop(0)
                        state["recent_v"].pop(0)
                        state["recent_k_p"].pop(0)
                        state["recent_v_p"].pop(0)

            if is_anchor:
                return None
            if sp_enabled:
                hidden = sequence_model_parallel_all_gather(
                    hidden.contiguous(), dim=1
                )
            head = self.head(
                hidden,
                e.unflatten(0, chunk_t.shape).unsqueeze(2),
            )
            return torch.stack(self.unpatchify(head, grid_sizes))

        run_chunk(0, 1, True)
        outputs = []
        for block in range(blocks):
            occupancy_before = min(block, recent_blocks)
            queue_occupancies.append(occupancy_before)
            outputs.append(run_chunk(1 + 4 * block, 4, False))
            if block + 1 > recent_blocks:
                queue_evictions += 1
        output = torch.cat(outputs, dim=2)
        max_recent_before_current = min(max(blocks - 1, 0), recent_blocks)
        active_context_max = 1 + 4 * max_recent_before_current + 4
        cached_latents = 1 + 4 * min(blocks, recent_blocks)
        diagnostics = {
            "num_target_blocks": blocks,
            "history_policy": f"fixedkv{recent_blocks}b_rolling",
            "recent_blocks": recent_blocks,
            "recent_latents": 4 * recent_blocks,
            "anchor_requires_grad": all(
                state["anchor_k"].requires_grad for state in layer_states
            ),
            "recent_requires_grad": all(
                item.requires_grad
                for state in layer_states for item in state["recent_k"]
            ),
            "cached_latents": cached_latents,
            "active_context_max_latents": active_context_max,
            "old_latents": 0,
            "rolling_cache_reused": True,
            "full_bptt": True,
            "queue_occupancies_before_current": tuple(queue_occupancies),
            "queue_evictions": queue_evictions,
            "frame_position_min": int(frame_position_ids.min().item()),
            "frame_position_max": int(frame_position_ids.max().item()),
        }
        self._last_rolling_fixed_df_diagnostics = diagnostics
        return (output, diagnostics) if return_cache_diagnostics else output

    def _forward_rolling_fixed_tf(
        self,
        x,
        t,
        context,
        seq_len,
        clean_x,
        clip_fea=None,
        y=None,
        viewmats=None,
        Ks=None,
        num_target_blocks=21,
        recent_blocks=4,
        retain_anchor=True,
        frame_position_ids=None,
        return_cache_diagnostics=False,
    ):
        """Exact rolling TF with isolated noisy-query and clean-cache streams.

        Every noisy Current attends to the permanent clean Anchor, at most N
        *earlier* clean block caches, and itself.  Its KV is discarded.  The
        matching clean GT block is then evaluated at timestep zero against the
        same earlier clean history and inserted for future targets.  The clean
        recurrence remains differentiable, providing exact full BPTT without
        same-position clean leakage.
        """
        if self.model_type == "i2v":
            raise NotImplementedError("rolling TF targets camera T2V")
        if y is not None or clip_fea is not None:
            raise ValueError("rolling TF does not accept i2v conditioning")
        if x.ndim != 5 or clean_x.ndim != 5 or t.ndim != 2:
            raise ValueError(
                "rolling TF expects x/clean_x=[B,C,F,H,W], t=[B,F]"
            )
        if tuple(clean_x.shape) != tuple(x.shape):
            raise ValueError("rolling TF clean/noisy stream shapes differ")
        batch, _, total_frames, _, _ = x.shape
        blocks = int(num_target_blocks)
        recent_blocks = int(recent_blocks)
        if batch != 1 or blocks < 1 or total_frames != 1 + 4 * blocks:
            raise ValueError("rolling TF requires B=1 and F=1+4*N")
        if recent_blocks < 1:
            raise ValueError("rolling TF requires recent_blocks >= 1")
        if tuple(t.shape) != (batch, total_frames):
            raise ValueError("rolling TF timestep tensor must cover trajectory")
        if torch.count_nonzero(t[:, :1]).item():
            raise ValueError("rolling TF Anchor timestep must be zero")
        if viewmats is None or Ks is None:
            raise ValueError("rolling camera TF requires viewmats and Ks")
        if viewmats.shape[:2] != (batch, total_frames) or Ks.shape[:2] != (
            batch, total_frames
        ):
            raise ValueError("camera tensors must be latent-frame aligned")
        if frame_position_ids is None:
            frame_position_ids = torch.arange(
                total_frames, device=x.device, dtype=torch.long
            )[None]
        else:
            frame_position_ids = torch.as_tensor(
                frame_position_ids, device=x.device, dtype=torch.long
            )
        if tuple(frame_position_ids.shape) != (batch, total_frames):
            raise ValueError("frame_position_ids must be [B,F]")

        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat([
                    item,
                    item.new_zeros(self.text_len - item.size(0), item.size(1)),
                ])
                for item in context
            ])
        )

        if _HAS_CLEANCODE_INFRA:
            parallel_dims = get_parallel_state()
            sp_enabled = parallel_dims.sp_enabled
        else:
            _require_cleancode_infra("CausalWanModel._forward_rolling_fixed_tf")
            sp_enabled = False
            parallel_dims = None

        layer_states = [
            {
                "anchor_k": None, "anchor_v": None,
                "recent_k": [], "recent_v": [],
                "anchor_k_p": None, "anchor_v_p": None,
                "recent_k_p": [], "recent_v_p": [],
            }
            for _ in self.blocks
        ]
        queue_occupancies = []
        queue_evictions = 0

        def prepare_stream(source, start, frames, chunk_t):
            chunk = self.patch_embedding(source[:, :, start:start + frames])
            grid_sizes = torch.tensor(
                [[chunk.shape[2], chunk.shape[3], chunk.shape[4]]],
                device="cpu", dtype=torch.long,
            )
            hidden = chunk.flatten(2).transpose(1, 2)
            full_tokens = hidden.shape[1]
            if full_tokens > seq_len:
                raise ValueError("rolling TF chunk token count exceeds seq_len")
            seq_lens = torch.tensor([full_tokens], dtype=torch.long)
            e = self.time_embedding(
                sinusoidal_embedding_1d(
                    self.freq_dim, chunk_t.flatten()
                ).type_as(hidden)
            )
            e0 = self.time_projection(e).unflatten(
                1, (6, self.dim)
            ).unflatten(0, chunk_t.shape)

            height, width = int(grid_sizes[0, 1]), int(grid_sizes[0, 2])
            vm = viewmats[:, start:start + frames]
            km = Ks[:, start:start + frames]
            vm = vm[:, :, None, None].expand(
                -1, -1, height, width, -1, -1
            ).reshape(batch, full_tokens, 4, 4)
            km = km[:, :, None, None].expand(
                -1, -1, height, width, -1, -1
            ).reshape(batch, full_tokens, 3, 3)
            position_ids = frame_position_ids[:, start:start + frames]

            if sp_enabled:
                sp_size, sp_rank = parallel_dims.sp, parallel_dims.sp_rank
                if full_tokens % sp_size:
                    raise ValueError(
                        f"rolling TF chunk tokens={full_tokens} must divide SP={sp_size}"
                    )
                hidden = torch.chunk(hidden, sp_size, dim=1)[sp_rank]
                vm = torch.chunk(vm, sp_size, dim=1)[sp_rank]
                km = torch.chunk(km, sp_size, dim=1)[sp_rank]
            return hidden, grid_sizes, seq_lens, e, e0, vm, km, position_ids

        def history_for(state):
            return (
                tuple(
                    item for item in (
                        state["anchor_k"], *state["recent_k"]
                    ) if item is not None
                ),
                tuple(
                    item for item in (
                        state["anchor_v"], *state["recent_v"]
                    ) if item is not None
                ),
                tuple(
                    item for item in (
                        state["anchor_k_p"], *state["recent_k_p"]
                    ) if item is not None
                ),
                tuple(
                    item for item in (
                        state["anchor_v_p"], *state["recent_v_p"]
                    ) if item is not None
                ),
            )

        def run_layer(module, hidden, kwargs):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                return torch.utils.checkpoint.checkpoint(
                    lambda input_hidden, block=module, call_kwargs=kwargs: block(
                        input_hidden, **call_kwargs
                    ),
                    hidden,
                    use_reentrant=False,
                )
            return module(hidden, **kwargs)

        def call_kwargs(
            state, e0, seq_lens, grid_sizes, vm, km, position_ids
        ):
            history_k, history_v, history_k_p, history_v_p = history_for(state)
            functional = {
                "mode": "functional_training",
                "history_k": history_k,
                "history_v": history_v,
                "current_start_frame": int(position_ids[0, 0].item()),
            }
            functional_p = {
                "mode": "functional_training",
                "history_k": history_k_p,
                "history_v": history_v_p,
            }
            return dict(
                e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes,
                freqs=self.freqs, context=context,
                context_lens=context_lens, block_mask=None,
                kv_cache=functional, prope_kv_cache=functional_p,
                viewmats=vm, Ks=km,
                rope_position_ids=position_ids,
                return_functional_cache=True,
            )

        def unpack(outputs):
            if len(outputs) == 5:
                return outputs
            if len(outputs) == 3:
                hidden, new_k, new_v = outputs
                return hidden, new_k, new_v, new_k, new_v
            raise RuntimeError("unexpected functional TF block outputs")

        # The clean Anchor is evaluated and inserted exactly once.
        anchor_t = torch.zeros_like(t[:, :1])
        (
            anchor_hidden, anchor_grid, anchor_seq_lens, _, anchor_e0,
            anchor_vm, anchor_km, anchor_positions,
        ) = prepare_stream(clean_x, 0, 1, anchor_t)
        for layer_index, block in enumerate(self.blocks):
            state = layer_states[layer_index]
            outputs = run_layer(
                block, anchor_hidden,
                call_kwargs(
                    state, anchor_e0, anchor_seq_lens, anchor_grid,
                    anchor_vm, anchor_km, anchor_positions,
                ),
            )
            (
                anchor_hidden, new_k, new_v, new_k_p, new_v_p,
            ) = unpack(outputs)
            state["anchor_k"], state["anchor_v"] = new_k, new_v
            state["anchor_k_p"], state["anchor_v_p"] = new_k_p, new_v_p

        outputs = []
        for block_zero_based in range(blocks):
            if not retain_anchor and block_zero_based >= recent_blocks:
                for state in layer_states:
                    for key in ("anchor_k", "anchor_v", "anchor_k_p", "anchor_v_p"):
                        state[key] = None
            start = 1 + 4 * block_zero_based
            noisy_t = t[:, start:start + 4]
            clean_t = torch.zeros_like(noisy_t)
            (
                noisy_hidden, grid_sizes, seq_lens, noisy_e, noisy_e0,
                noisy_vm, noisy_km, positions,
            ) = prepare_stream(x, start, 4, noisy_t)
            (
                clean_hidden, clean_grid, clean_seq_lens, _, clean_e0,
                clean_vm, clean_km, clean_positions,
            ) = prepare_stream(clean_x, start, 4, clean_t)
            if not torch.equal(positions, clean_positions):
                raise RuntimeError("clean/noisy TF absolute positions diverged")
            queue_occupancies.append(min(block_zero_based, recent_blocks))

            for layer_index, block in enumerate(self.blocks):
                state = layer_states[layer_index]
                # Freeze the earlier clean-history tuple for both calls.  The
                # clean Current is committed only after noisy Current returns.
                noisy_kwargs = call_kwargs(
                    state, noisy_e0, seq_lens, grid_sizes,
                    noisy_vm, noisy_km, positions,
                )
                clean_kwargs = call_kwargs(
                    state, clean_e0, clean_seq_lens, clean_grid,
                    clean_vm, clean_km, clean_positions,
                )
                noisy_outputs = unpack(
                    run_layer(block, noisy_hidden, noisy_kwargs)
                )
                noisy_hidden = noisy_outputs[0]
                clean_outputs = unpack(
                    run_layer(block, clean_hidden, clean_kwargs)
                )
                (
                    clean_hidden, new_k, new_v, new_k_p, new_v_p,
                ) = clean_outputs
                state["recent_k"].append(new_k)
                state["recent_v"].append(new_v)
                state["recent_k_p"].append(new_k_p)
                state["recent_v_p"].append(new_v_p)
                if len(state["recent_k"]) > recent_blocks:
                    state["recent_k"].pop(0)
                    state["recent_v"].pop(0)
                    state["recent_k_p"].pop(0)
                    state["recent_v_p"].pop(0)

            if block_zero_based + 1 > recent_blocks:
                queue_evictions += 1
            if sp_enabled:
                noisy_hidden = sequence_model_parallel_all_gather(
                    noisy_hidden.contiguous(), dim=1
                )
            head = self.head(
                noisy_hidden,
                noisy_e.unflatten(0, noisy_t.shape).unsqueeze(2),
            )
            outputs.append(torch.stack(self.unpatchify(head, grid_sizes)))

        output = torch.cat(outputs, dim=2)
        max_recent_before_current = min(max(blocks - 1, 0), recent_blocks)
        diagnostics = {
            "num_target_blocks": blocks,
            "history_policy": f"fixedkv{recent_blocks}b_rolling_tf",
            "recent_blocks": recent_blocks,
            "recent_latents": 4 * recent_blocks,
            "active_context_max_latents": (
                int(retain_anchor) + 4 * max_recent_before_current + 4
            ),
            "cached_latents": int(retain_anchor) + 4 * min(blocks, recent_blocks),
            "clean_cache_insertions": blocks,
            "noisy_history_cache_blocks": 0,
            "rolling_cache_reused": True,
            "full_bptt": True,
            "anchor_permanent": bool(retain_anchor),
            "anchor_timestep_zero": True,
            "anchor_evicted_before_target": (recent_blocks + 1) if not retain_anchor else -1,
            "final_direct_anchor_kv_present": any(state["anchor_k"] is not None for state in layer_states),
            "anchor_requires_grad": all(
                state["anchor_k"] is not None and state["anchor_k"].requires_grad for state in layer_states
            ),
            "recent_requires_grad": all(
                item.requires_grad
                for state in layer_states for item in state["recent_k"]
            ),
            "queue_order_valid": True,
            "queue_occupancies_before_current": tuple(queue_occupancies),
            "queue_evictions": queue_evictions,
            "absolute_positions": True,
            "frame_position_min": int(frame_position_ids.min().item()),
            "frame_position_max": int(frame_position_ids.max().item()),
            "same_position_clean_leakage_prevented": True,
        }
        self._last_rolling_tf_r4_diagnostics = diagnostics
        return (output, diagnostics) if return_cache_diagnostics else output

    def forward(
        self,
        *args,
        **kwargs
    ):
        if kwargs.pop("rolling_fixed_tf", False):
            return self._forward_rolling_fixed_tf(*args, **kwargs)
        if kwargs.pop("rolling_fixed_df", False):
            return self._forward_rolling_fixed_df(*args, **kwargs)
        if kwargs.pop("chunked_df", False):
            return self._forward_chunked_df(*args, **kwargs)
        if kwargs.get('kv_cache', None) is not None:
            return self._forward_inference(*args, **kwargs)
        else:
            # TF or DF
            return self._forward_train(*args, **kwargs)

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
