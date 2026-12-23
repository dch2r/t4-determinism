"""A small GRPO loop with LoRA and a GSM8K style reward."""

import re

import torch

from t4det.hashing import tensor_hash

LORA_TARGETS = {"self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": ("gate_proj", "up_proj", "down_proj")}


class LoRALinear(torch.nn.Module):
    """A frozen linear layer plus a trainable low rank update. B starts at zero."""

    def __init__(self, base, r, alpha, gen):
        super().__init__()
        self.base = base
        bound = 1.0 / base.in_features ** 0.5
        a = (torch.rand(r, base.in_features, generator=gen, dtype=torch.float32) * 2 - 1) * bound
        self.A = torch.nn.Parameter(a.to(base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def apply_lora(model, r, alpha, seed):
    """Freeze the model and wrap every attention and MLP projection. Returns the trainable params."""
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    for layer in model.model.layers:
        for part, names in LORA_TARGETS.items():
            parent = getattr(layer, part)
            for n in names:
                setattr(parent, n, LoRALinear(getattr(parent, n), r, alpha, gen))
    return [p for p in model.parameters() if p.requires_grad]


def params_hash(params):
    """One hash over all given parameters, to check two runs bit for bit."""
    return tensor_hash(torch.cat([p.detach().reshape(-1) for p in params]))


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def gold_answer(answer_text):
    """The number after #### in a GSM8K answer."""
    return answer_text.split("####")[-1].strip().replace(",", "")


def extract_number(text):
    """The first number after ####, or the last number in the text if there is no ####."""
    part = text.split("####")[-1] if "####" in text else text
    nums = _NUM.findall(part)
    if not nums:
        return None
    s = (nums[0] if "####" in text else nums[-1]).replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def reward(text, gold):
    """1.0 if the extracted number equals the gold answer, else 0.0."""
    pred = extract_number(text)
    try:
        return 1.0 if pred is not None and abs(pred - float(gold)) < 1e-6 else 0.0
    except ValueError:
        return 0.0


def group_advantages(rewards, group_size):
    """Rewards minus the group mean, over the group std. Rollouts of one question are contiguous."""
    r = torch.tensor(rewards, dtype=torch.float32).view(-1, group_size)
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)


def grpo_update(model, params, opt, prompts, completions, rewards, group_size, pad_id, microbatch=4, max_grad_norm=1.0):
    """One on policy GRPO step with no KL term and a token level mean over trained samples.

    Samples with zero advantage carry no gradient and are skipped.
    """
    device = next(model.parameters()).device
    adv = group_advantages(rewards, group_size)
    keep = [i for i in range(len(prompts)) if adv[i] != 0 and len(completions[i]) > 0]
    if not keep:
        return {"trained_samples": 0, "loss": 0.0, "grad_norm": 0.0}
    total_tokens = sum(len(completions[i]) for i in keep)
    opt.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for s in range(0, len(keep), microbatch):
        idx = keep[s:s + microbatch]
        seqs = [prompts[i] + completions[i] for i in idx]
        n = max(len(x) for x in seqs)
        ids = torch.full((len(idx), n), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), n), dtype=torch.long)
        comp = torch.zeros((len(idx), n), dtype=torch.float32)
        for j, i in enumerate(idx):
            n_p, n_c = len(prompts[i]), len(completions[i])
            ids[j, :n_p + n_c] = torch.tensor(seqs[j])
            mask[j, :n_p + n_c] = 1
            comp[j, n_p:n_p + n_c] = 1
        ids, mask, comp = ids.to(device), mask.to(device), comp.to(device)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float()
        logp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        a = adv[idx].to(device)[:, None]
        loss = -(a * logp * comp[:, 1:]).sum() / total_tokens
        loss.backward()
        loss_sum += loss.item()
    gnorm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm).item()
    opt.step()
    return {"trained_samples": len(keep), "loss": loss_sum, "grad_norm": gnorm}
