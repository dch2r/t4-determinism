"""Picking FP16 tile configs for the batch invariant matmul on a T4 (SM75).

On SM75 Triton compiles the FP16 dot to FMA with an FP32 accumulator, so each
thread holds its share of the accumulator plus the A and B tiles in registers.
Step 2 found that this estimate predicts which of 84 configs spill.
"""

# Best configs from step 2. Every config tested gave the same bits on a T4.
SM75_FP16_SMALL_BATCH = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=8, num_stages=3, num_warps=8)
SM75_FP16_LARGE_BATCH = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32, GROUP_SIZE_M=8, num_stages=3, num_warps=8)


def regs_estimate(block_m, block_n, block_k, num_warps):
    """Registers per thread for the FP32 accumulator plus the A and B tiles."""
    acc = block_m * block_n / (32 * num_warps)
    tiles = (block_m + block_n) * block_k / (64 * num_warps)
    return acc + tiles


def config_regs_estimate(cfg):
    return regs_estimate(cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"], cfg["num_warps"])


def likely_to_spill(cfg, limit=48):
    """True if step 2 says this config gets too few registers on a T4 and spills heavily."""
    return config_regs_estimate(cfg) > limit
