# t4-determinism

Recent work on deterministic LLM inference and RL training makes GPU results bitwise reproducible. All of it was built and tested on Hopper or Blackwell GPUs in BF16.

This project asks whether those techniques still work on an NVIDIA T4. The T4 is a Turing GPU (SM75) with no native BF16 support. It is also the free GPU on Colab and Kaggle, so it is what a lot of people actually use.

## Main results so far

1. **The published FP16 batch invariant kernel never touches the T4's tensor cores.** On SM75, Triton 3.8 compiles its FP16 matmul to plain FMA instructions, and the default launch config spills about 5000 values out of registers into slow local memory. That is why it runs 345x to 570x slower than cuBLAS.
2. **A different launch config makes it 44x faster with the exact same bits.** Every one of the 84 configs tested gave bit for bit the same output, and those bits also matched a separate Colab session.
3. **The cheapest route depends on batch size.** At small batches (1 to 16, typical for decoding) the retuned FP16 kernel costs 2.3x to 3.6x cuBLAS. At batch 2048 the FP32 kernel is cheaper, at 5x to 10x.

| Shape (K x N) | Batch | cuBLAS FP16 | Invariant FP16, default | Invariant FP16, retuned | Invariant FP32 |
|---|---|---|---|---|---|
| 4096 x 4096 | 16 | 0.19 ms | 57.4 ms | 0.63 ms | 1.34 ms |
| 1024 x 3072 | 16 | 0.06 ms | 10.6 ms | 0.16 ms | 0.30 ms |
| 3072 x 1024 | 16 | 0.06 ms | 18.1 ms | 0.17 ms | 0.75 ms |
| 896 x 4864 | 16 | 0.07 ms | 15.4 ms | 0.20 ms | 0.31 ms |
| 1024 x 1024 | 16 | 0.04 ms | 6.0 ms | 0.09 ms | 0.27 ms |
| 4096 x 4096 | 2048 | 2.8 ms | 1166 ms | 26.6 ms | 17.4 ms |
| 1024 x 3072 | 2048 | 0.36 ms | 219 ms | 4.6 ms | 3.4 ms |
| 3072 x 1024 | 2048 | 0.37 ms | 210 ms | 4.8 ms | 3.8 ms |
| 896 x 4864 | 2048 | 0.57 ms | 303 ms | 6.4 ms | 4.8 ms |
| 1024 x 1024 | 2048 | 0.20 ms | 69 ms | 1.6 ms | 1.3 ms |

The FP32 column comes from the step 1 session and the other columns from step 2. The retuned column uses 16 x 64 x 64 tiles at batch 16 and 64 x 64 x 32 tiles at batch 2048. Since every config gives the same bits on this GPU, switching configs by batch size does not break batch invariance.

At batch 2048 the FP32 invariant kernel is about as fast as FP32 cuBLAS (0.8x to 1.2x its time), so in FP32 the invariance itself is almost free. FP32 needs twice the memory for weights, which is fine for small models on a 16 GB T4.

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

In throughput terms the FP16 kernel runs at about 0.05 to 0.08 TFLOPS on every shape. The FP32 version of the same kernel reaches 3.2 to 4.0 TFLOPS, about half of the T4's 8.1 TFLOPS FP32 peak. The T4's FP16 tensor cores peak at 65 TFLOPS. Step 2 found the cause.

### Small batches

The kernel works on fixed tiles of 128 rows. At batch 1, 16 and 128 it computes the same full tile, so its time is the same at all three (57.0 ms at 4096 x 4096). At batch 1 that is 128 rows of work for 1 useful row, while cuBLAS switches to a much cheaper matrix vector product. That is why the small batch slowdowns look extreme. The large batch numbers above are the fair comparison.

### BF16

The T4 has no BF16 hardware, so any BF16 result on it goes through emulation. The JSON has BF16 rows, but they are left out of the claims here because they do not measure a native BF16 path.

### Method notes

Timings are medians of 50 calls, repeated over 3 rounds with the kernel order rotated each round. The GPU warmed up to 76 C during timing, so absolute numbers may be a little low. The ratios are measured under the same conditions. All numbers come from [results/step1_Tesla_T4_20261221-034012.json](results/step1_Tesla_T4_20261221-034012.json).

## Step 2: why FP16 is slow, and a fix

[notebooks/02_fp16_slowdown.ipynb](notebooks/02_fp16_slowdown.ipynb) launches the same Thinking Machines kernel with different configs and reads what the compiler produced: registers, spills, shared memory and the PTX. The kernel code is unchanged.

### No tensor cores

| Default config | Registers | Spills | `mma.sync` in PTX | FMA in PTX | TFLOPS at batch 2048 |
|---|---|---|---|---|---|
| FP16, 128 x 256 x 64, 8 warps | 64 | 5056 | 0 | 8192 | 0.06 |
| FP32, 128 x 128 x 32, 8 warps | 166 | 0 | 0 | 2048 | 4.0 |

The FP16 kernel has no `mma.sync` instructions, so it never uses the tensor cores. Triton turns its FP16 dot product into FMA on SM75. That alone caps it at FP32 CUDA core speed. On top of that it was compiled with only 64 registers per thread and spills about 5000 values to slow local memory. FP32 also runs on FMA, but it gets 166 registers and does not spill.

### Config sweep

84 FP16 configs were tested: 14 tile shapes, 1 to 3 pipeline stages, and 4 or 8 warps. None of them used `mma.sync`. All of them were batch invariant and gave the same bits on every rerun.

The configs split into two clear groups. The ones compiled with only 64 registers all spilled heavily and ran at 0.05 to 0.24 TFLOPS. The rest ran at 1.1 to 2.9 TFLOPS. The best was 64 x 64 x 32 tiles with 8 warps, at 2.9 TFLOPS with no spills, 50x faster than the default on the 4096 x 4096 test. Pipeline stages made almost no difference. I do not know yet why some configs get only 64 registers. That is an open question.

### Same bits from every config

All 84 configs gave the identical row 0 hash on the 1024 x 3072 test. That hash is also the same one the default kernel gave in step 1, which ran in a different Colab session. The two best configs also gave identical error on all five shapes. My guess is that the FMA path sums each output along K in the same order whatever the tile size. That depends on the hardware and the compiler, so it should not be assumed on other GPUs. Step 3 will check it with full hashes on every shape.

All numbers come from [results/step2_Tesla_T4_20261221-043341.json](results/step2_Tesla_T4_20261221-043341.json). cuBLAS FP16 timings at batch 2048 on 4096 x 4096 varied from 1.7 ms to 3.4 ms across runs, so ratios against cuBLAS carry about 20 percent noise.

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

The notebooks are self contained so they run on a fresh Colab runtime without installing anything. `t4det` holds the same logic as a tested package for use outside Colab.

## Next

1. Run step 1 again on a fresh runtime and compare all hashes across sessions with `t4det-compare`.
2. Step 3: a full model. Does Qwen2.5 0.5B give bitwise identical logits across batch sizes on a T4, and what does a forward pass cost with the retuned FP16 kernel compared to FP32?
