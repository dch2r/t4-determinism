import pytest
import torch

transformers = pytest.importorskip("transformers")
qwen2 = pytest.importorskip("transformers.models.qwen2.modeling_qwen2")

from t4det.attention import per_sequence_attention  # noqa: E402

PAD = 0


@pytest.fixture(scope="module")
def model():
    cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )
    torch.manual_seed(0)
    m = transformers.Qwen2ForCausalLM._from_config(cfg, attn_implementation="eager")
    return m.eval()


def left_pad(seqs):
    n = max(len(s) for s in seqs)
    ids = torch.tensor([[PAD] * (n - len(s)) + s for s in seqs])
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs])
    return ids, mask


def last_logits(model, seqs):
    ids, mask = left_pad(seqs)
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask).logits[:, -1]


def test_restores_original():
    before = qwen2.eager_attention_forward
    with per_sequence_attention():
        assert qwen2.eager_attention_forward is not before
    assert qwen2.eager_attention_forward is before


def test_restores_on_error():
    before = qwen2.eager_attention_forward
    with pytest.raises(RuntimeError):
        with per_sequence_attention():
            raise RuntimeError("boom")
    assert qwen2.eager_attention_forward is before


def test_matches_eager_without_padding(model):
    seqs = [[5, 6, 7, 8, 9], [10, 11, 12, 13, 14]]
    plain = last_logits(model, seqs)
    with per_sequence_attention():
        per_seq = last_logits(model, seqs)
    torch.testing.assert_close(per_seq, plain, rtol=0, atol=1e-5)


def test_padded_sequence_matches_running_alone(model):
    target = [5, 6, 7]
    with per_sequence_attention():
        alone = last_logits(model, [target])
        padded = last_logits(model, [target, [20, 21, 22, 23, 24, 25, 26]])
    torch.testing.assert_close(padded[0], alone[0], rtol=0, atol=1e-5)
    assert torch.isfinite(padded).all()
