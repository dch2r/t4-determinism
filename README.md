# t4-determinism

Recent work on deterministic LLM inference and RL training makes GPU results bitwise reproducible. All of it was built and tested on Hopper or Blackwell GPUs in BF16.

This project asks whether those techniques still work on an NVIDIA T4. The T4 is a Turing GPU (SM75) with no native BF16 support. It is also the free GPU on Colab and Kaggle, so it is what a lot of people actually use.

## Step 1: batch invariant matmul on a T4

A matmul is batch invariant if row 0 of `A[:M] @ B` comes out with the exact same bits for every batch size M. Without this, the same prompt can give a different answer depending on what else is in the batch.

I tested four kernels on one T4 in FP16, FP32 and BF16, on five weight shapes from Qwen3 0.6B and Qwen2.5 0.5B, at 14 batch sizes from 1 to 2048. Each output row is checked with a SHA256 hash of its raw bytes.

| Kernel | What it is |
|---|---|
| `torch_mm` | Plain `torch.mm` (cuBLAS), the baseline |
| `tml_matmul_persistent` | The Triton kernel from Thinking Machines [batch_invariant_ops](https://github.com/thinking-machines-lab/batch_invariant_ops) |
| `tml_mode_torch_mm` | `torch.mm` with their batch invariant mode turned on |
| `tbik_triton` | The tree based Triton kernel from [llm_reproducibility](https://github.com/nanomaoli/llm_reproducibility) (ICML 2026) |

### What happened

The Thinking Machines kernel is bitwise batch invariant on the T4 in all three precisions and all five shapes. Plain cuBLAS is not. It gave between 2 and 9 different results for row 0 depending on batch size. Every kernel gave the same bits when the same call was repeated, so on this GPU all of the variation comes from batch size.

The cost is the surprise. In FP16 the Thinking Machines kernel ran 150x to 570x slower than cuBLAS.

| Shape (K x N) | Batch | cuBLAS | Thinking Machines kernel |
|---|---|---|---|
| 4096 x 4096 | 2048 | 3.4 ms | 1165 ms (345x) |
| 1024 x 3072 | 2048 | 0.4 ms | 219 ms (548x) |
| 3072 x 1024 | 2048 | 0.4 ms | 209 ms (569x) |

In FP32 the same kernel costs between 0.8x and 10x, and it beats cuBLAS at large batch sizes. 1165 ms for that FP16 matmul is about 0.06 TFLOPS, far below what the T4 does even in plain FP32. So something specific to FP16 on SM75 is going wrong. Finding out what is the next step.

The `llm_reproducibility` kernel does not run in FP16 or BF16 on the T4 at all. It needs 128 KB of shared memory per block and the T4 has 64 KB. It also rejects the Qwen2.5 hidden size of 896 because 896 is not a multiple of its block size. In FP32 it runs, it is batch invariant, it has the lowest error of all four kernels, and it costs 1.5x to 3.5x.

Timings are medians of 50 calls, repeated over 3 rounds with the kernel order rotated each round. The GPU warmed up to 76 C during timing, so absolute numbers may be a little low. The ratios are measured under the same conditions.

All numbers come from [results/step1_Tesla_T4_20261221-034012.json](results/step1_Tesla_T4_20261221-034012.json).

## Run it yourself

Open [notebooks/01_kernel_check.ipynb](notebooks/01_kernel_check.ipynb) in Colab, pick a T4 runtime and run all cells. It takes about 10 minutes and downloads a JSON file with every result. It does not pip install anything, so the Colab PyTorch stays as it is.

## Next

1. Find out why the FP16 kernel is so slow on SM75 (register spills, block sizes, pipeline stages) and whether a T4 friendly config keeps it batch invariant.
2. Try smaller block sizes for the `llm_reproducibility` kernel so it fits in T4 shared memory.
3. Move from single matmuls to a full model and then to RL training runs.
