"""Block-wise causal generator (Wan2.1-T2V-1.3B with PRoPE camera conditioning).

One block = 4 latent frames (16 RGB frames, 1 s). Each block attends to the
key-value cache of the two preceding blocks; the first frame (anchor) is only
kept until block 2. Memory tokens, when given, are prepended to the noisy
block as extra context with their own source camera, time and pixel.
"""
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from raymem import paths  # noqa: F401
from raymem.attention import install, query_token_positions
from wan.modules import causal_model as causal
from wan_utils.wan_wrapper import WanDiffusionWrapper

RECENT_BLOCKS = 2
TOKENS_PER_BLOCK = 4 * 22 * 40


def load_generator_state(path):
    from safetensors.torch import load_file
    return load_file(str(path))


@dataclass
class KVSession:
    layer_states: list
    recent_block_ids: list
    clean_commits: int = 0

    def snapshot(self):
        return (tuple(self.recent_block_ids), self.clean_commits,
                tuple((len(s['recent_k']), tuple(x.data_ptr() for x in s['recent_k'])) for s in self.layer_states))


@dataclass
class StreamState:
    kv: KVSession
    next_block: int = 1
    context: Any = None

    def snapshot(self):
        return (self.next_block, self.kv.snapshot())


class Generator(nn.Module):
    def __init__(self, weights):
        super().__init__()
        install()
        self.generator = WanDiffusionWrapper(model_name='Wan2.1-T2V-1.3B', timestep_shift=5., is_causal=True,
                                             local_attn_size=12, sink_size=0, use_camera=True)
        self.generator.load_state_dict(load_generator_state(weights), strict=True)
        self.generator.requires_grad_(False)

    # ---- internals of the streaming forward
    def _embed_context(self, prompt_embeds):
        model = self.generator.model
        items = []
        for item in prompt_embeds:
            if item.shape[0] > model.text_len:
                raise ValueError('prompt embedding exceeds Wan text length')
            items.append(torch.cat((item, item.new_zeros(model.text_len - item.shape[0], item.shape[1]))))
        return model.text_embedding(torch.stack(items))

    @staticmethod
    def _history_for(state):
        return (tuple(x for x in (state['anchor_k'], *state['recent_k']) if x is not None),
                tuple(x for x in (state['anchor_v'], *state['recent_v']) if x is not None),
                tuple(x for x in (state['anchor_k_p'], *state['recent_k_p']) if x is not None),
                tuple(x for x in (state['anchor_v_p'], *state['recent_v_p']) if x is not None))

    def _new_session(self):
        return KVSession(layer_states=[{'anchor_k': None, 'anchor_v': None, 'recent_k': [], 'recent_v': [],
                                        'anchor_k_p': None, 'anchor_v_p': None, 'recent_k_p': [], 'recent_v_p': []}
                                       for _ in self.generator.model.blocks], recent_block_ids=[])

    def _prepare_chunk(self, source, timestep, start, viewmats, Ks):
        model = self.generator.model
        frames = source.shape[2]
        chunk = model.patch_embedding(source)
        grid_sizes = torch.tensor([[chunk.shape[2], chunk.shape[3], chunk.shape[4]]], device='cpu', dtype=torch.long)
        hidden = chunk.flatten(2).transpose(1, 2)
        seq_lens = torch.tensor([hidden.shape[1]], dtype=torch.long)
        e = model.time_embedding(causal.sinusoidal_embedding_1d(model.freq_dim, timestep.flatten()).type_as(hidden))
        e0 = model.time_projection(e).unflatten(1, (6, model.dim)).unflatten(0, timestep.shape)
        height, width = int(grid_sizes[0, 1]), int(grid_sizes[0, 2])
        vm = viewmats[:, start:start + frames, None, None].expand(-1, -1, height, width, -1, -1).reshape(source.shape[0], -1, 4, 4)
        km = Ks[:, start:start + frames, None, None].expand(-1, -1, height, width, -1, -1).reshape(source.shape[0], -1, 3, 3)
        positions = torch.arange(start, start + frames, device=source.device, dtype=torch.long)[None].expand(source.shape[0], -1)
        return hidden, grid_sizes, seq_lens, e, e0, vm, km, positions

    @staticmethod
    def _run_layer(block, hidden, kwargs):
        result = block(hidden, **kwargs)
        for key in ('kv_cache', 'prope_kv_cache'):
            kwargs[key].pop('new_k', None)
            kwargs[key].pop('new_v', None)
        return result

    def _run_chunk(self, source_ftchw, timestep, viewmats, Ks, start, session, *, commit_role=None, embedded_context=None):
        model = self.generator.model
        if model.freqs.device != source_ftchw.device:
            model.freqs = model.freqs.to(source_ftchw.device)
        context = embedded_context
        hidden, grid, seq_lens, e, e0, vm, km, positions = self._prepare_chunk(source_ftchw, timestep, start, viewmats, Ks)
        for layer_index, block in enumerate(model.blocks):
            state = session.layer_states[layer_index]
            hk, hv, hkp, hvp = self._history_for(state)
            functional = {'mode': 'functional_training', 'history_k': hk, 'history_v': hv, 'current_start_frame': start}
            functional_p = {'mode': 'functional_training', 'history_k': hkp, 'history_v': hvp}
            kwargs = dict(e=e0, seq_lens=seq_lens, grid_sizes=grid, freqs=model.freqs, context=context, context_lens=None,
                          block_mask=None, kv_cache=functional, prope_kv_cache=functional_p, viewmats=vm, Ks=km,
                          rope_position_ids=positions, return_functional_cache=True)
            outputs = self._run_layer(block, hidden, kwargs)
            if len(outputs) == 5:
                hidden, new_k, new_v, new_k_p, new_v_p = outputs
            elif len(outputs) == 3:
                hidden, new_k, new_v = outputs
                new_k_p, new_v_p = new_k, new_v
            else:
                raise RuntimeError('unexpected functional block output')
            if commit_role == 'anchor':
                state['anchor_k'], state['anchor_v'] = new_k.detach(), new_v.detach()
                state['anchor_k_p'], state['anchor_v_p'] = new_k_p.detach(), new_v_p.detach()
            elif commit_role == 'recent':
                state['recent_k'].append(new_k.detach())
                state['recent_v'].append(new_v.detach())
                state['recent_k_p'].append(new_k_p.detach())
                state['recent_v_p'].append(new_v_p.detach())
                if len(state['recent_k']) > RECENT_BLOCKS:
                    for key in ('recent_k', 'recent_v', 'recent_k_p', 'recent_v_p'):
                        state[key].pop(0)
        if commit_role is not None:
            return hidden
        head = model.head(hidden, e.unflatten(0, timestep.shape).unsqueeze(2))
        return torch.stack(model.unpatchify(head, grid)).permute(0, 2, 1, 3, 4)

    # ---- public streaming API
    @torch.no_grad()
    def begin(self, anchor, prompt, viewmats, Ks):
        """Start a stream from the first latent frame (the seed image)."""
        if tuple(anchor.shape) != (1, 1, 16, 44, 80):
            raise ValueError(anchor.shape)
        state = StreamState(self._new_session())
        state.context = self._embed_context(prompt).detach()
        self._run_chunk(anchor.permute(0, 2, 1, 3, 4), anchor.new_zeros(1, 1), viewmats, Ks, 0, state.kv,
                        commit_role='anchor', embedded_context=state.context)
        return state

    def predict(self, state, noisy, timestep, viewmats, Ks, block, memory=None):
        """Velocity prediction for one noisy block, optionally with memory tokens.

        memory: dict from raymem.memory.pack(), or None for no memory.
        """
        if state.next_block != block:
            raise ValueError('non-causal block request')
        if state.kv.recent_block_ids != list(range(max(1, block - RECENT_BLOCKS), block)):
            raise RuntimeError('recent KV window differs')
        before = state.snapshot()
        if memory is None or not memory['valid'].any().item():
            out = self._run_chunk(noisy.permute(0, 2, 1, 3, 4), timestep, viewmats, Ks, 1 + 4 * (block - 1), state.kv,
                                  embedded_context=state.context)
        else:
            out = self._predict_with_memory(state, noisy, timestep, viewmats, Ks, block, memory)
        if state.snapshot() != before:
            raise RuntimeError('denoising mutated committed state')
        return out

    def _predict_with_memory(self, state, noisy, timestep, vm, ks, b, entry):
        start = 1 + 4 * (b - 1)
        model = self.generator.model
        source = torch.cat([entry['latent'], noisy], 1).permute(0, 2, 1, 3, 4)
        ts = torch.cat([torch.zeros_like(timestep), timestep], 1)
        views = torch.cat([vm[:, start:start + 4]] * 2, 1)
        intr = torch.cat([ks[:, start:start + 4]] * 2, 1)
        hidden, grid, lens, e, e0, v, k, pos = self._prepare_chunk(source, ts, 0, views, intr)
        pos = torch.cat([entry['positions'], torch.arange(start, start + 4, device=source.device)[None]], 1)
        v = torch.cat([entry['token_vm'], v[:, TOKENS_PER_BLOCK:]], 1)
        k = torch.cat([entry['token_ks'], k[:, TOKENS_PER_BLOCK:]], 1)
        valid = entry['valid']
        for i, layer in enumerate(model.blocks):
            hk, hv, hkp, hvp = self._history_for(state.kv.layer_states[i])
            n = sum(z.shape[1] for z in hk)
            keep = torch.cat([torch.ones(n, device='cuda', dtype=torch.bool), valid.flatten().bool(),
                              torch.ones(TOKENS_PER_BLOCK, device='cuda', dtype=torch.bool)])
            fc = {'mode': 'functional_training', 'history_k': hk, 'history_v': hv, 'current_start_frame': start,
                  'memory_key_keep': keep, 'memory_token_positions': query_token_positions(entry, start, source.device)}
            pc = {'mode': 'functional_training', 'history_k': hkp, 'history_v': hvp}
            kwargs = dict(e=e0, seq_lens=lens, grid_sizes=grid, freqs=model.freqs, context=state.context, context_lens=None,
                          block_mask=None, kv_cache=fc, prope_kv_cache=pc, viewmats=v, Ks=k, rope_position_ids=pos,
                          return_functional_cache=True)
            hidden = self._run_layer(layer, hidden, kwargs)[0]
        head = model.head(hidden, e.unflatten(0, ts.shape).unsqueeze(2))
        out = torch.stack(model.unpatchify(head, grid)).permute(0, 2, 1, 3, 4)
        return out[:, 4:]

    def commit(self, state, clean, block, viewmats, Ks):
        """Append the denoised block to the KV window."""
        if block != state.next_block:
            raise ValueError('duplicate/out-of-order clean commit')
        start = 1 + 4 * (block - 1)
        with torch.no_grad():
            self._run_chunk(clean.permute(0, 2, 1, 3, 4), clean.new_zeros(1, 4), viewmats, Ks, start, state.kv,
                            commit_role='recent', embedded_context=state.context)
        state.kv.recent_block_ids = ([*state.kv.recent_block_ids, block])[-RECENT_BLOCKS:]
        state.kv.clean_commits += 1
        if block == 2:
            for cache in state.kv.layer_states:
                for key in ('anchor_k', 'anchor_v', 'anchor_k_p', 'anchor_v_p'):
                    cache[key] = None
        state.next_block += 1
