"""Memory tokens in the generator's self-attention.

Two edits to the native causal self-attention, applied as a source patch so the
rest of the upstream method stays byte-identical:
  1. memory slots are key-masked (empty slot positions are removed from K/V);
  2. every memory token is rotary-encoded at its own source time and pixel, so
     the generator sees each record exactly where and when it was observed.
PRoPE receives each token's source camera through the per-token view matrices.
"""
import inspect
import textwrap

import torch

from raymem import paths  # noqa: F401  (puts the vendored Wan code on sys.path)
from wan.modules import causal_model as causal

NATIVE_ATTN = causal.CausalWanSelfAttention.forward


def explicit_token_rope(x, frequencies, positions):
    b, l, n, d = x.shape
    c = d // 2
    assert positions.shape == (b, l, 3)
    parts = frequencies.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    phases = torch.cat([parts[j][positions[:, :, j].long()] for j in range(3)], dim=-1)
    z = torch.view_as_complex(x.to(torch.float64).reshape(b, l, n, c, 2))
    return torch.view_as_real(z * phases[:, :, None, :]).flatten(-2).type_as(x)


def query_token_positions(entry, start, device):
    t, y, x = torch.meshgrid(torch.arange(start, start + 4, device=device), torch.arange(22, device=device),
                             torch.arange(40, device=device), indexing='ij')
    cur = torch.stack([t, y, x], -1).reshape(1, 3520, 3)
    return torch.cat([entry['token_positions'].to(device), cur], 1)


def filtered_kv(k, v, cache):
    keep = cache.get('memory_key_keep')
    if keep is None:
        return k, v
    if keep.numel() != k.shape[1]:
        raise ValueError(('key mask length', keep.shape, k.shape))
    idx = keep.nonzero(as_tuple=False).flatten()
    return k.index_select(1, idx), v.index_select(1, idx)


def install():
    if getattr(causal, '_raymem_attention_installed', False):
        return
    attn = textwrap.dedent(inspect.getsource(NATIVE_ATTN))
    attn = attn.replace('x = attention(roped_query, attend_k, attend_v)',
                        'attend_k, attend_v = filtered_kv(attend_k, attend_v, kv_cache)\n'
                        '        x = attention(roped_query, attend_k, attend_v)')
    old = '''x_prope = attention(
                q_p,
                torch.cat((*history_k_p, k_p), dim=1),
                torch.cat((*history_v_p, v_p), dim=1),
            )'''
    new = '''pk, pv = filtered_kv(torch.cat((*history_k_p, k_p), dim=1), torch.cat((*history_v_p, v_p), dim=1), kv_cache)
            x_prope = attention(q_p, pk, pv)'''
    assert old in attn
    attn = attn.replace(old, new)
    rope_marker = '        if rope_position_ids is None:'
    assert attn.count(rope_marker) == 1
    attn = attn.replace(rope_marker, """        if kv_cache.get('memory_token_positions') is not None:
            roped_query = explicit_token_rope(q,freqs,kv_cache['memory_token_positions']).type_as(v)
            roped_key = explicit_token_rope(k,freqs,kv_cache['memory_token_positions']).type_as(v)
        elif rope_position_ids is None:""")
    scope = {**vars(causal), 'filtered_kv': filtered_kv, 'explicit_token_rope': explicit_token_rope}
    exec(compile(attn, '<raymem memory attention>', 'exec'), scope)
    causal.CausalWanSelfAttention.forward = scope['forward']
    causal._raymem_attention_installed = True
