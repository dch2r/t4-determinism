import torch

from t4det.hashing import tensor_hash


def test_same_bits_same_hash():
    a = torch.tensor([1.0, 2.0, 3.0])
    assert tensor_hash(a) == tensor_hash(a.clone())


def test_one_bit_changes_hash():
    a = torch.tensor([1.0, 2.0, 3.0])
    b = a.clone()
    b[1] = torch.nextafter(b[1], torch.tensor(10.0))
    assert tensor_hash(a) != tensor_hash(b)


def test_negative_zero_is_different():
    assert torch.equal(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert tensor_hash(torch.tensor([0.0])) != tensor_hash(torch.tensor([-0.0]))


def test_non_contiguous_input():
    a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert tensor_hash(a.t()) == tensor_hash(a.t().contiguous())


def test_half_precision():
    a = torch.randn(8).half()
    assert tensor_hash(a) == tensor_hash(a.clone())
    assert len(tensor_hash(a)) == 16


def test_matches_step1_notebook_hash():
    import hashlib

    row = torch.randn(64, dtype=torch.float16)
    old = hashlib.sha256(row.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
    assert tensor_hash(row) == old
