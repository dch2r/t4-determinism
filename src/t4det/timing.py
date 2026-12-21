import statistics
import time
from typing import Callable, Sequence


def rotated(names: Sequence[str], round_index: int) -> list:
    """Kernel order for one timing round, shifted by one each round.

    Rotating the order keeps GPU clock drift from always favouring the same kernel.
    """
    if not names:
        return []
    r = round_index % len(names)
    return list(names[r:]) + list(names[:r])


def time_ms(fn: Callable[[], object], iters: int = 50, warmup: int = 10, cuda: bool = True) -> float:
    """Median time of fn in milliseconds.

    Uses CUDA events on the GPU and perf_counter otherwise.
    """
    import torch

    use_cuda = cuda and torch.cuda.is_available()
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        if use_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def tflops(m: int, k: int, n: int, ms: float) -> float:
    """Throughput of an M x K by K x N matmul that took ms milliseconds."""
    return 2 * m * k * n / (ms * 1e-3) / 1e12
