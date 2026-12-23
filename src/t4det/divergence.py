"""Find the first module where two batch layouts stop giving the same bits."""

import torch

from t4det.hashing import tensor_hash


def _module_records(model, inputs, n_tokens, with_attn_weights):
    """Hash row 0's last n_tokens positions at the output of every module, in call order."""
    records = []
    bsz, seq = inputs["input_ids"].shape

    def make_hook(name):
        def hook(mod, inp, out):
            items = [(name, out[0] if isinstance(out, (tuple, list)) else out)]
            if isinstance(out, (tuple, list)) and len(out) > 1 and torch.is_tensor(out[1]) and out[1].dim() == 4:
                items.append((name + ".attn_weights", out[1]))
            for key, t in items:
                if not torch.is_tensor(t) or t.dim() < 2 or t.shape[0] != bsz:
                    continue
                if key.endswith(".attn_weights"):
                    piece = t[0, :, -n_tokens:, -n_tokens:]
                elif t.dim() >= 3 and t.shape[1] == seq:
                    piece = t[0, -n_tokens:]
                else:
                    continue
                records.append((key, tensor_hash(piece)))
        return hook

    hooks = [mod.register_forward_hook(make_hook(name)) for name, mod in model.named_modules() if name]
    try:
        with torch.no_grad():
            model(**inputs, use_cache=False, output_attentions=with_attn_weights)
    finally:
        for h in hooks:
            h.remove()
    return records


def first_divergence(model, inputs_a, inputs_b, n_tokens, attn_weights=True):
    """Compare row 0 of two batches module by module.

    ``inputs_a`` and ``inputs_b`` are keyword inputs for ``model`` (input_ids,
    attention_mask, position_ids) whose row 0 is the same sequence, left padded,
    so its last ``n_tokens`` positions line up. Modules are matched by name, so
    outputs with an unusual batch dimension are skipped rather than misaligned.

    Returns ``{"module": name or None, "checked": count}``. ``None`` means every
    compared module gave the same bits.
    """
    try:
        rec_a = _module_records(model, inputs_a, n_tokens, attn_weights)
        rec_b = _module_records(model, inputs_b, n_tokens, attn_weights)
    except (TypeError, ValueError):
        if not attn_weights:
            raise
        rec_a = _module_records(model, inputs_a, n_tokens, False)
        rec_b = _module_records(model, inputs_b, n_tokens, False)
    b_hashes = {}
    for key, h in rec_b:
        b_hashes.setdefault(key, h)
    checked = 0
    for key, h in rec_a:
        if key not in b_hashes:
            continue
        checked += 1
        if h != b_hashes[key]:
            return {"module": key, "checked": checked}
    return {"module": None, "checked": checked}
