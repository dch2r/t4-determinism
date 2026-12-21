import pytest
import torch

from t4det.invariance import check_batch_invariance

SIZES = [1, 2, 3, 8, 16]


def inputs():
    g = torch.Generator().manual_seed(0)
    return torch.randn(16, 32, generator=g), torch.randn(32, 8, generator=g)


def row_by_row(a, b):
    # Each row is computed alone, so the result cannot depend on batch size.
    return torch.stack([r @ b for r in a])


def depends_on_batch(a, b):
    out = a @ b
    return out + a.shape[0] * 1e-6


def test_invariant_kernel_passes():
    A, B = inputs()
    res = check_batch_invariance(row_by_row, A, B, SIZES)
    assert res["batch_invariant"]
    assert res["n_unique_row0_hashes"] == 1
    assert res["rerun_deterministic"]
    assert res["max_abs_diff_row0_vs_first"] == 0.0


def test_batch_dependent_kernel_fails():
    A, B = inputs()
    res = check_batch_invariance(depends_on_batch, A, B, SIZES)
    assert not res["batch_invariant"]
    assert res["n_unique_row0_hashes"] == len(SIZES)


def test_run_to_run_noise_is_caught():
    A, B = inputs()
    calls = {"n": 0}

    def noisy(a, b):
        calls["n"] += 1
        return row_by_row(a, b) + calls["n"] * 1e-3

    res = check_batch_invariance(noisy, A, B, SIZES)
    assert not res["rerun_deterministic"]


def test_error_against_fp64():
    A, B = inputs()
    res = check_batch_invariance(row_by_row, A, B, SIZES)
    assert res["rel_err_vs_fp64"] < 1e-5


def test_batch_sizes_larger_than_input_are_skipped():
    A, B = inputs()
    res = check_batch_invariance(row_by_row, A, B, [1, 4, 16, 64])
    assert list(res["row0_hashes"]) == ["1", "4", "16"]


def test_no_usable_batch_size():
    A, B = inputs()
    with pytest.raises(ValueError):
        check_batch_invariance(row_by_row, A, B, [100])
