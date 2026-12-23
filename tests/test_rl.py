import pytest
import torch

from t4det.rl import extract_number, gold_answer, group_advantages, reward


def test_reward():
    assert reward("so #### 1,234.", "1234") == 1.0
    assert reward("answer is 7 then 9", "9") == 1.0
    assert reward("#### 5", "6") == 0.0
    assert reward("none", "3") == 0.0
    assert gold_answer("work\n#### 1,000") == "1000"
    assert extract_number("#### -2.5 apples") == -2.5


def test_group_advantages():
    adv = group_advantages([1, 0, 0, 0, 1, 1, 1, 1], group_size=4)
    assert adv[0] > 0 and adv[1] < 0
    assert torch.all(adv[4:] == 0)


@pytest.fixture
def tiny():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )

    def make():
        torch.manual_seed(0)
        return transformers.Qwen2ForCausalLM._from_config(cfg, attn_implementation="eager")

    return make


def one_step(model):
    from t4det.rl import apply_lora, grpo_update, params_hash

    params = apply_lora(model, r=4, alpha=8, seed=0)
    opt = torch.optim.AdamW(params, lr=1e-2)
    before = params_hash(params)
    prompts = [[5, 6, 7]] * 4
    completions = [[8, 9], [10], [11, 12, 13], [14]]
    info = grpo_update(model, params, opt, prompts, completions, [1, 0, 1, 0], group_size=4, pad_id=0, microbatch=2)
    return before, params_hash(params), info, params


def test_lora_starts_as_identity(tiny):
    from t4det.rl import apply_lora

    model = tiny()
    ids = torch.tensor([[5, 6, 7]])
    with torch.no_grad():
        ref = model(input_ids=ids).logits
        params = apply_lora(model, r=4, alpha=8, seed=0)
        out = model(input_ids=ids).logits
    assert torch.equal(ref, out)
    assert len(params) == 2 * 7 * 2


def test_grpo_step_trains_and_repeats(tiny):
    before, after, info, _ = one_step(tiny())
    assert before != after
    assert info["trained_samples"] == 4
    _, after2, _, _ = one_step(tiny())
    assert after == after2
