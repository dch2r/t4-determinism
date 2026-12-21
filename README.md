# t4-determinism

Recent work on deterministic LLM inference and RL training makes GPU results bitwise reproducible. All of it was built and tested on Hopper or Blackwell GPUs in BF16.

This project asks whether those techniques still work on an NVIDIA T4. The T4 is a Turing GPU (SM75) with no native BF16 support. It is also the free GPU on Colab and Kaggle, so it is what a lot of people actually use.

## Main result so far

**On a T4, the cheapest way to get bitwise batch invariant matmuls is to run the batch invariant kernel in FP32.** At batch 2048 it costs 5x to 10x the time of plain FP16 cuBLAS. Running the same kernel in FP16 costs 345x to 570x.

| Shape (K x N), batch 2048 | cuBLAS FP16 | Batch invariant FP32 | Batch invariant FP16 |
|---|---|---|---|
| 4096 x 4096 | 3.4 ms | 17.4 ms (5.1x) | 1165 ms (345x) |
| 1024 x 3072 | 0.40 ms | 3.4 ms (8.6x) | 219 ms (548x) |
| 3072 x 1024 | 0.37 ms | 3.8 ms (10.2x) | 209 ms (569x) |
| 896 x 4864 | 0.57 ms | 4.8 ms (8.4x) | 304 ms (529x) |
| 1024 x 1024 | 0.14 ms | 1.3 ms (9.5x) | 69 ms (490x) |

At this batch size the FP32 invariant kernel is about as fast as FP32 cuBLAS (0.8x to 1.2x its time). So on a T4 the invariance itself is almost free. What you pay for is leaving the FP16 tensor cores. FP32 also needs twice the memory for weights, which is fine for small models on a 16 GB T4.

## Step 1: batch invariant matmul on a T4

A matmul is batch invariant if row 0 of `A[:M] @ B` comes out with the exact same bits for every batch size M. Without this, the same prompt can give a different answer depending on what else is in the batch.

I tested four kernels on one T4 in FP16 and FP32, on five weight shapes from Qwen3 0.6B and Qwen2.5 0.5B, at 14 batch sizes from 1 to 2048. Each output row is checked with a SHA256 hash of its raw bytes.

| Kernel | What it is |
|---|---|
| `torch_mm` | Plain `torch.mm` (cuBLAS), the baseline |
| `tml_matmul_persistent` | The Triton kernel from Thinking Machines [batch_invariant_ops](https://github.com/thinking-machines-lab/batch_invariant_ops) |
| `tml_mode_torch_mm` | `torch.mm` with their batch invariant mode turned on, to check the override really fires |
| `tbik_triton` | The tree based Triton kernel from [llm_reproducibility](https://github.com/nanomaoli/llm_reproducibility) (ICML 2026) |

### Invariance

The Thinking Machines kernel is bitwise batch invariant in FP16 and FP32 on all five shapes. Plain cuBLAS is not. It gave between 3 and 9 different results for row 0 depending on batch size. Every kernel gave the same bits when the same call was repeated in the same process, so within one session all of the variation comes from batch size.

The `llm_reproducibility` kernel does not run in FP16 on the T4. It needs 128 KB of shared memory per block and the T4 has 64 KB. It also rejects the Qwen2.5 hidden size of 896 because 896 is not a multiple of its block size. In FP32 it runs, it is batch invariant, and it has the lowest error of all four kernels. It costs 12x to 18x FP16 cuBLAS at batch 2048.

### Why FP16 is so slow

In throughput terms the FP16 kernel runs at about 0.05 to 0.08 TFLOPS on every shape. The FP32 version of the same kernel reaches 3.2 to 4.0 TFLOPS, about half of the T4's 8.1 TFLOPS FP32 peak. The T4's FP16 tensor cores peak at 65 TFLOPS. A gap that large between two precisions of one kernel points to the FP16 path not reaching the tensor cores at all. Step 2 checks this directly.

### Small batches

The kernel works on fixed tiles of 128 rows. At batch 1, 16 and 128 it computes the same full tile, so its time is the same at all three (57.0 ms at 4096 x 4096). At batch 1 that is 128 rows of work for 1 useful row, while cuBLAS switches to a much cheaper matrix vector product. That is why the small batch slowdowns look extreme. The large batch numbers above are the fair comparison.

### BF16

The T4 has no BF16 hardware, so any BF16 result on it goes through emulation. The JSON has BF16 rows, but they are left out of the claims here because they do not measure a native BF16 path.

### Method notes

Timings are medians of 50 calls, repeated over 3 rounds with the kernel order rotated each round. The GPU warmed up to 76 C during timing, so absolute numbers may be a little low. The ratios are measured under the same conditions. All numbers come from [results/step1_Tesla_T4_20261221-034012.json](results/step1_Tesla_T4_20261221-034012.json).

## Run it yourself

Open [notebooks/01_kernel_check.ipynb](notebooks/01_kernel_check.ipynb) in Colab, pick a T4 runtime and run all cells. It takes about 10 minutes and downloads a JSON file with every result. It does not pip install anything, so the Colab PyTorch stays as it is.

To check that two runs gave the same bits, for example from two Colab sessions:

```
pip install -e .
t4det-compare results/run_a.json results/run_b.json
```

It lists every kernel, dtype and shape whose row 0 hash changed, plus any change in GPU, driver, PyTorch or Triton version.

## Layout

```
src/t4det/    hashing, batch invariance check, timing, run comparison
tests/        CPU tests for the harness (pip install -e ".[dev]" then pytest)
notebooks/    one notebook per step, made to run on a Colab T4
results/      raw JSON from every GPU run
```

Notebooks 01 and 02 are self contained so they run on a fresh Colab runtime without installing anything. Later notebooks import `t4det`.

## Next

1. Step 2: find out why FP16 is so slow on SM75 (tensor core use, register spills, block sizes) and whether a T4 friendly config keeps it batch invariant.
2. Run step 1 again on a fresh runtime and check that the hashes match across sessions.
3. Step 3: a full model. Does Qwen2.5 0.5B give bitwise identical logits across batch sizes on a T4, and what does a forward pass cost in FP32 compared to FP16?
