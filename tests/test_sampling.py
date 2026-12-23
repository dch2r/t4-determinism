import pytest
import torch

from t4det.sampling import FixedUniformSampler, left_pad, step_uniforms, trim


def test_sampler_follows_the_cdf():
    # probabilities 0.1, 0.2, 0.7 give a CDF of 0.1, 0.3, 1.0
    scores = torch.log(torch.tensor([[0.1, 0.2, 0.7]] * 3))
    u = torch.tensor([[0.05], [0.2], [0.9]], dtype=torch.float64)
    out = FixedUniformSampler(u, prompt_len=4)(torch.zeros(3, 4, dtype=torch.long), scores)
    assert out.argmax(-1).tolist() == [0, 1, 2]
    assert torch.isinf(out).sum() == 6


def test_sampler_reads_the_column_for_the_current_position():
    scores = torch.log(torch.tensor([[0.5, 0.5]]))
    u = torch.tensor([[0.1, 0.9]], dtype=torch.float64)
    s = FixedUniformSampler(u, prompt_len=2)
    assert s(torch.zeros(1, 2, dtype=torch.long), scores).argmax().item() == 0
    assert s(torch.zeros(1, 3, dtype=torch.long), scores).argmax().item() == 1


def test_step_uniforms_repeat_and_differ():
    a = step_uniforms(0, 3, 8, 16)
    assert torch.equal(a, step_uniforms(0, 3, 8, 16))
    assert not torch.equal(a, step_uniforms(0, 4, 8, 16))
    assert not torch.equal(a, step_uniforms(1, 3, 8, 16))


def test_left_pad_and_trim():
    ids, mask = left_pad([[1, 2], [3]], pad_id=0)
    assert ids.tolist() == [[1, 2], [0, 3]]
    assert mask.tolist() == [[1, 1], [0, 1]]
    assert trim([4, 5, 9, 6], eos_ids=[9]) == [4, 5, 9]
    assert trim([4, 5], eos_ids=[9]) == [4, 5]


def test_generate_same_tokens_for_any_chunk():
    transformers = pytest.importorskip("transformers")
    from t4det.sampling import generate

    cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM._from_config(cfg, attn_implementation="eager").eval()
    prompts = [[5, 6, 7], [8, 9, 10, 11], [12, 13], [14, 15, 16]]
    u = step_uniforms(0, 0, len(prompts), 6)
    a = generate(model, prompts, 1, 6, pad_id=0, eos_ids=[127], uniforms=u)
    b = generate(model, prompts, 4, 6, pad_id=0, eos_ids=[127], uniforms=u)
    assert a == b
    assert all(len(c) > 0 for c in a)
