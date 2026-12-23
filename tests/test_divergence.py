import pytest
import torch

transformers = pytest.importorskip("transformers")

from t4det.divergence import first_divergence  # noqa: E402


@pytest.fixture(scope="module")
def model():
    cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )
    torch.manual_seed(0)
    m = transformers.Qwen2ForCausalLM._from_config(cfg, attn_implementation="eager")
    return m.eval()


def batch(rows):
    ids = torch.tensor(rows)
    mask = torch.ones_like(ids)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return {"input_ids": ids, "attention_mask": mask, "position_ids": pos}


def test_same_inputs_never_diverge(model):
    a = batch([[5, 6, 7, 8]])
    result = first_divergence(model, a, a, n_tokens=4)
    assert result["module"] is None
    assert result["checked"] > 10


def test_finds_a_planted_fault(model):
    def fault(mod, inp, out):
        if out.shape[0] > 1:
            out = out.clone()
            out[0, -1, 0] += 1e-3
            return out

    h = model.model.embed_tokens.register_forward_hook(fault)
    try:
        result = first_divergence(model, batch([[5, 6, 7, 8]]), batch([[5, 6, 7, 8], [9, 10, 11, 12]]), n_tokens=4)
    finally:
        h.remove()
    assert result["module"] == "model.embed_tokens"
    assert result["checked"] == 1
