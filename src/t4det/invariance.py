from typing import Callable, Iterable

import torch

from t4det.hashing import tensor_hash

DEFAULT_BATCH_SIZES = (1, 2, 3, 4, 7, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)


def _sync(t: torch.Tensor) -> None:
    if t.is_cuda:
        torch.cuda.synchronize(t.device)


def check_batch_invariance(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    A: torch.Tensor,
    B: torch.Tensor,
    batch_sizes: Iterable[int] = DEFAULT_BATCH_SIZES,
) -> dict:
    """Check that row 0 of fn(A[:M], B) has the same bits for every M.

    Each call is made twice to also catch run to run nondeterminism.
    The error of row 0 is measured against an FP64 reference.
    """
    batch_sizes = [m for m in batch_sizes if m <= A.shape[0]]
    if not batch_sizes:
        raise ValueError("A has fewer rows than the smallest batch size")

    row_hashes = {}
    rerun_identical = True
    max_abs_diff = 0.0
    ref_row = None
    for m in batch_sizes:
        a = A[:m].contiguous()
        out1 = fn(a, B)
        _sync(out1)
        out2 = fn(a, B)
        _sync(out2)
        if tensor_hash(out1) != tensor_hash(out2):
            rerun_identical = False
        row = out1[0]
        row_hashes[m] = tensor_hash(row)
        if ref_row is None:
            ref_row = row.float().clone()
        else:
            max_abs_diff = max(max_abs_diff, (row.float() - ref_row).abs().max().item())

    exact = (A[:1].double() @ B.double())[0]
    rel_err = ((ref_row.double() - exact).abs().max() / exact.abs().max()).item()
    unique = sorted(set(row_hashes.values()))
    return {
        "status": "ok",
        "batch_invariant": len(unique) == 1,
        "n_unique_row0_hashes": len(unique),
        "rerun_deterministic": rerun_identical,
        "max_abs_diff_row0_vs_first": max_abs_diff,
        "rel_err_vs_fp64": rel_err,
        "row0_hashes": {str(k): v for k, v in row_hashes.items()},
    }
