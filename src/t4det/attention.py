"""Attention run one sequence at a time.

Batched eager attention is not batch invariant on a T4. Its matmuls change
kernels with the batch size and the KV length (step 5). Running each sequence
on its own real tokens removes that, and also skips fully masked pad rows,
which produce NaN in FP16.

Works with transformers models whose attention calls a module level
``eager_attention_forward`` at call time, such as Qwen2 in transformers 4.48+.
"""

from contextlib import contextmanager

import torch


def make_per_sequence(eager_fn):
    """Wrap an eager attention function so it runs one sequence at a time.

    The mask is the 4D float or bool mask transformers passes to eager
    attention. For a float mask 0 marks allowed positions. Padded query
    positions get zeros.
    """

    def per_sequence_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        B, H, Lq, D = query.shape
        Lk = key.shape[-2]
        out = query.new_zeros(B, Lq, H, D)
        for b in range(B):
            if attention_mask is None:
                real_k = torch.ones(Lk, dtype=torch.bool, device=query.device)
            else:
                row = attention_mask[b, 0, -1, :Lk]
                real_k = row if row.dtype == torch.bool else row == 0
            real_q = real_k[Lk - Lq:]
            ki = real_k.nonzero().squeeze(-1)
            qi = real_q.nonzero().squeeze(-1)
            if qi.numel() == 0:
                continue
            mask_b = None
            if attention_mask is not None:
                mask_b = attention_mask[b:b + 1, :, qi][:, :, :, ki].contiguous()
            o_b, _ = eager_fn(
                module,
                query[b:b + 1, :, qi].contiguous(),
                key[b:b + 1, :, ki].contiguous(),
                value[b:b + 1, :, ki].contiguous(),
                mask_b,
                scaling=scaling,
                dropout=dropout,
                **kwargs,
            )
            out[b, qi] = o_b[0]
        return out, None

    return per_sequence_attention


@contextmanager
def per_sequence_attention(module=None):
    """Patch ``module.eager_attention_forward`` for the duration of the block.

    ``module`` defaults to transformers' Qwen2 modeling module. The model must
    be loaded with ``attn_implementation="eager"``.
    """
    if module is None:
        import transformers.models.qwen2.modeling_qwen2 as module
    original = module.eager_attention_forward
    module.eager_attention_forward = make_per_sequence(original)
    try:
        yield
    finally:
        module.eager_attention_forward = original
