"""Generation where the batch size changes only the numerics.

Every sampled token uses its own fixed random number, indexed by rollout and
position. So generating 16 or 64 rollouts per call draws the same tokens unless
the logits themselves differ in their bits.
"""

import torch

try:
    from transformers import LogitsProcessor as _Base
except ImportError:  # the sampler is still usable as a plain callable
    _Base = object


class FixedUniformSampler(_Base):
    """Inverse CDF sampling with one given uniform per row and position.

    Returns logits that are 0 at the chosen token and -inf elsewhere, so it
    must be used with greedy decoding (``do_sample=False``).
    """

    def __init__(self, uniforms, prompt_len, temperature=1.0):
        self.uniforms = uniforms
        self.prompt_len = prompt_len
        self.temperature = temperature

    def __call__(self, input_ids, scores):
        t = input_ids.shape[1] - self.prompt_len
        probs = torch.softmax(scores.float() / self.temperature, dim=-1).double()
        cdf = probs.cumsum(-1)
        u = self.uniforms[:, t:t + 1] * cdf[:, -1:]
        choice = torch.searchsorted(cdf, u).clamp(max=scores.shape[-1] - 1)
        out = torch.full_like(scores, float("-inf"))
        out.scatter_(1, choice, 0.0)
        return out


def step_uniforms(seed, step, n_rollouts, max_new):
    """The uniforms for one training step, the same for every generation batch size."""
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    return torch.rand(n_rollouts, max_new, generator=g, dtype=torch.float64)


def left_pad(rows, pad_id, device=None):
    """Left pad lists of token ids into input_ids and attention_mask tensors."""
    n = max(len(r) for r in rows)
    ids = torch.full((len(rows), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), n), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, n - len(r):] = torch.tensor(r, dtype=torch.long)
        mask[i, n - len(r):] = 1
    return ids.to(device), mask.to(device)


def trim(tokens, eos_ids):
    """Cut a completion after its first end of sequence token, keeping that token."""
    out = []
    for t in tokens:
        out.append(t)
        if t in eos_ids:
            break
    return out


@torch.no_grad()
def generate(model, prompts, chunk, max_new, pad_id, eos_ids, uniforms=None, temperature=1.0):
    """One completion per prompt, ``chunk`` prompts per generate call.

    ``uniforms`` has one row per prompt and ``max_new`` columns. ``None`` means
    greedy decoding.
    """
    from transformers import GenerationConfig, LogitsProcessorList

    device = next(model.parameters()).device
    cfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id,
                           eos_token_id=list(eos_ids), repetition_penalty=1.0)
    completions = []
    for start in range(0, len(prompts), chunk):
        ids, mask = left_pad(prompts[start:start + chunk], pad_id, device)
        procs = None
        if uniforms is not None:
            sampler = FixedUniformSampler(uniforms[start:start + chunk].to(device), ids.shape[1], temperature)
            procs = LogitsProcessorList([sampler])
        out = model.generate(input_ids=ids, attention_mask=mask, generation_config=cfg, logits_processor=procs)
        completions += [trim(row[ids.shape[1]:].tolist(), eos_ids) for row in out]
    return completions
