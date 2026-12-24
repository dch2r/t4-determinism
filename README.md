# t4-determinism

Recent work on deterministic LLM inference and RL training makes GPU results bitwise reproducible. All of it was built and tested on Hopper or Blackwell GPUs in BF16.

This project asks whether those techniques still work on an NVIDIA T4. The T4 is a Turing GPU (SM75) with no native BF16 support. It is also the free GPU on Colab and Kaggle, so it is what a lot of people actually use.

**In short.** On a free T4 GPU, a prompt can give the exact same output bits no matter what else is in its batch, but only when both the matmuls and attention are made batch invariant. That matters for RL training. With plain kernels, changing only how many rollouts a GRPO run generates per call changed the trained model about as much as changing the random seed. Single runs then gave confident verdicts in opposite directions. With everything held fixed, training runs reproduced bit for bit across sessions and GPUs.

![Same seed, only the batch size changes: two seeds give opposite significant verdicts, and a batch size change flips about as many test questions as a new seed](figures/batch_vs_seed.png)

## Main results

1. **Full bitwise batch invariance for Qwen2.5 0.5B on a T4 needs two fixes together:** batch invariant mode for the matmuls, and attention run one sequence at a time. With both, a prompt got identical prompt logits and identical logits at all 48 decode steps whether it ran alone, next to shorter prompts or padded next to longer ones, in FP32 and FP16. Either fix alone was not enough. With the mode alone, attention changes its result once the KV cache passes 16 tokens in FP32 or 72 in FP16, and in some padded or larger batches from the first token. In this simple Python loop the fully invariant setup costs 111 ms per generated token in FP32 and 71 ms in FP16, against about 30 ms for plain PyTorch.
2. **Same bits on a different machine.** All 50 kernel cases from step 1 on Colab gave the same bits on a Kaggle T4 with a different GPU, driver, PyTorch version (2.11 vs 2.14) and Triton version (3.6 vs 3.8).
3. **For the full model, FP32 is the cheapest invariant route.** A 64 token forward pass costs 2.8x plain FP16 at batch 1 and 6.7x at batch 16. Invariant FP16 with the library's own config costs 73x and 264x.
4. **The published FP16 batch invariant kernel never touches the T4's tensor cores.** On SM75, Triton 3.8 compiles its FP16 matmul to plain FMA instructions, and the default launch config spills about 5000 values out of registers into slow local memory. That is why a single FP16 matmul runs 345x to 570x slower than cuBLAS.
5. **A different launch config makes that kernel 44x faster with the exact same bits.** All 84 configs tested gave the same bits on every shape.
6. **The same holds for training.** In a small GRPO run with LoRA, the fully invariant setup produced identical rollouts and identical weights whether it generated 16 or 64 rollouts per call. With plain kernels the two batch sizes sampled different tokens from the very first step, before any weights had changed.
7. **With plain kernels, the generation batch size acts like a hidden random seed.** Over 5 seeds, changing only the rollouts per call from 16 to 64 flipped the score on 306 of 1319 test questions on average, against 315 for changing the seed. It had no consistent effect on accuracy (+0.8 points on average, t = 0.48). But single pairs looked decisive both ways. For seed 0 a paired test called the change a significant drop of 4.9 points, and for seed 1 a significant gain of 4.7 points. Training runs also reproduced bit for bit across sessions and GPUs.

### Full model

| Setup | Same logits at every batch size | Forward, batch 1 | Forward, batch 16 |
|---|---|---|---|
| FP16, plain PyTorch | No, 6 different | 36 ms | 73 ms |
| FP16, invariant, library config | Yes | 2609 ms (73x) | 19381 ms (264x) |
| FP16, invariant, retuned config | Yes | 179 ms (5.0x) | 1203 ms (16.4x) |
| FP32, plain PyTorch | No, 6 different | 39 ms (1.1x) | 331 ms (4.5x) |
| FP32, invariant | Yes | 101 ms (2.8x) | 495 ms (6.7x) |

Each prompt is 64 tokens, so batch 16 is 1024 tokens. Ratios are against plain FP16. Details are in step 3 below.

### Single matmuls

At the level of a single matmul the cheapest route depends on batch size. At 16 rows the retuned FP16 kernel costs 2.3x to 3.6x cuBLAS. At 2048 rows the FP32 kernel is cheaper, at 5x to 10x.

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

The configs split into two clear groups. The ones compiled with only 64 registers all spilled heavily and ran at 0.05 to 0.24 TFLOPS. The rest ran at 1.1 to 2.9 TFLOPS. The best was 64 x 64 x 32 tiles with 8 warps, at 2.9 TFLOPS with no spills, 50x faster than the default on the 4096 x 4096 test. Pipeline stages made almost no difference.

A simple estimate of the registers each thread needs predicts which group a config falls in. The FP32 accumulator needs `BLOCK_M x BLOCK_N / (32 x num_warps)` registers per thread and the A and B tiles add about `(BLOCK_M + BLOCK_N) x BLOCK_K / (64 x num_warps)`.

| Estimated registers per thread | Registers the compiler gave | Spills |
|---|---|---|
| 14 to 48 | 190 to 255 | 0 to 90 |
| 56 | 128 | about 520 |
| 64 and up | always 64 | 590 to 12376 |

This holds for all 84 configs. The default FP16 config (128 x 256 tiles, 8 warps) needs 128 registers per thread for the accumulator alone. It was given 64 and spilled the rest. The two best configs need 14 and 24. So on a T4, keep this estimate under about 48 when picking a tile size. Why the compiler gives fewer registers to kernels that need more is still an open question.

### Same bits from every config

All 84 configs gave the identical row 0 hash on the 1024 x 3072 test. That hash is also the same one the default kernel gave in step 1, which ran in a different Colab session. The two best configs also gave identical error on all five shapes. My guess is that the FMA path sums each output along K in the same order whatever the tile size. That depends on the hardware and the compiler, so it should not be assumed on other GPUs. Step 3 will check it with full hashes on every shape.

All numbers come from [results/step2_Tesla_T4_20261221-043341.json](results/step2_Tesla_T4_20261221-043341.json). cuBLAS FP16 timings at batch 2048 on 4096 x 4096 varied from 1.7 ms to 3.4 ms across runs, so ratios against cuBLAS carry about 20 percent noise.

## Step 3: a full model and a second session

[notebooks/03_full_model.ipynb](notebooks/03_full_model.ipynb) ran in a new Colab session.

### Same bits in a new session

Part A reran the step 1 kernel check with the same inputs. All 50 cases that ran in step 1 gave the same row 0 hash at every batch size, for every kernel, cuBLAS included. The driver, PyTorch and Triton versions were the same in both sessions. Step 1 did not record the GPU's ID, so I cannot say whether both runs landed on the same physical T4.

Part A2 ran the default FP16 config and the two retuned configs on all five shapes and all 14 batch sizes. Every config and every batch size gave the same hash, and it matched the step 1 hash for each shape. This settles the open point from step 2.

### Qwen2.5 0.5B

The model ran with `eager` attention on prompts of 64 random token ids, all the same length so there is no padding. Row 0 is always the same prompt and the other rows are different prompts. Batch sizes were 1, 2, 3, 4, 8 and 16.

With plain PyTorch the logits for row 0 changed with every batch size, in FP16 and in FP32. A hook on every module found the first difference in `layers.0.self_attn.q_proj`, the first matmul in the model.

With batch invariant mode on, all six batch sizes gave the same logits hash, in FP16 and FP32. The mode only replaces matmul, log softmax and mean. Attention's batched matmul and softmax still run on stock PyTorch. In this test every prompt had the same length, with no padding and no KV cache, so each sequence only attends to itself and the attention shapes for row 0 never change. The only thing that changed was how many sequences went into one batched call, and that did not change the bits. Ragged batches with padding and decoding with a KV cache are not tested yet, and those are what real serving looks like.

The library config and the retuned config gave the same logits hash for the whole model, so the step 2 retune carries over to a real model without changing a single bit. It cuts a batch 16 forward pass from 19.4 s to 1.2 s.

Against plain FP32 at batch 1, both invariant FP16 setups agreed on the top token at all 64 positions, with a largest logit difference of 0.38. Plain FP16 agreed at 63 of 64 positions. That is a single token out of 64, too small a sample to say either FP16 setup is more accurate. Invariant FP32 was within 0.0004 of plain FP32.

Greedy generation of 32 tokens gave the same tokens at batch 1 and batch 8 in every setup, plain ones included. Random token prompts make the model repeat itself, so this test was too easy to tell the setups apart. A test with real text prompts is still to do.

All numbers come from [results/step3_Tesla_T4_20261221-045544.json](results/step3_Tesla_T4_20261221-045544.json).

## Step 4: ragged batches, padding and the KV cache

[notebooks/04_ragged_batches.ipynb](notebooks/04_ragged_batches.ipynb) ran on Kaggle, on a different T4 from the Colab runs.

### Same bits on a different machine

The step 1 kernel check gave the same hash for all 50 cases that ran on Colab, cuBLAS included. This time the GPU, the driver (580.178 vs 580.82), PyTorch (2.11 vs 2.14) and Triton (3.6 vs 3.8) were all different. The Qwen2.5 output layer shape (896 x 151936) was added and behaved like the others. The invariant kernels gave one hash at every batch size and cuBLAS did not.

### Ragged batches

The target prompt, "The old lighthouse keeper climbed the stairs every evening and", is 11 tokens. It was run alone, next to 3 shorter prompts, next to 3 longer prompts, and in a batch of 8 with both. Prompts were left padded and decoding used greedy search with a KV cache for 48 tokens.

| Setup | Next to shorter prompts | Next to longer prompts (target padded) |
|---|---|---|
| FP32, plain | logits differ | logits differ |
| FP32, invariant mode | prompt logits same, decode logits differ from step 6 | logits differ from the start |
| FP16, plain | logits differ | output breaks (eager attention, see below) |
| FP16, invariant mode | same at every step, see below | output breaks (eager attention, see below) |

**Padding breaks invariance even with the mode on.** In FP32 with the mode, the first module whose output changed for the target was `layers.0.self_attn.o_proj`. That matmul is already invariant, so the change comes from its input, the attention result. When the target is padded, attention runs over a longer, partly masked row, and the result for the target's own positions is no longer bit for bit the same.

**Decoding breaks it too, without any padding.** Next to shorter prompts the target is not padded at all, and its prompt logits were identical. But during decoding its logits changed from step 6 on, when its KV cache held 17 tokens. Only attention's batched matmul and softmax run outside the mode, so the likely cause is that one of them picks a different kernel for 4 sequences than for 1. The divergence finder only covers the prompt pass, so this part is inferred here. Step 5 measures it.

**FP16 looking more stable here does not make it safer.** With the mode on and no padding, FP16 decode logits stayed identical for all 48 steps while FP32 changed from step 6. Two explanations fit. FP16 may round small differences away, which would stop working once a difference grows. Or FP16 attention may use a different kernel that does not switch at this length. Step 5 answered this. FP16 attention switches at a KV cache of 73 tokens instead of 17, and this test never got that far. FP16 is not more stable, its threshold is just later.

**None of this changed the generated text in FP32.** All 48 tokens were the same in every FP32 layout, with and without the mode. The bit level differences were too small to flip a greedy choice in this example.

**FP16 with left padding broke under eager attention.** Whenever the target was padded, FP16 output turned into a run of `!` from the first token, with and without the mode. `!` is token 0, which is what argmax returns when the logits are NaN. With left padding and a causal mask, the first padded positions can attend to nothing, so their attention row is fully masked. In FP16 under eager attention such rows can turn into NaN, and in the next layer that NaN reaches real positions through attention, because a zero weight times NaN is still NaN. That matches the first divergence showing up in layer 1 for FP16 and layer 0 for FP32. This notebook used eager attention on purpose so the module hooks would fire. SDPA handles fully masked rows, so this is a side effect of that choice and not a result about T4 determinism. Step 5 confirmed it: the target's padded positions turn to NaN at layer 1, its real tokens at layer 2, and all its logits end up NaN. With SDPA the `!` output went away.

All numbers come from [results/step4_kaggle_Tesla_T4_20261221-054829.json](results/step4_kaggle_Tesla_T4_20261221-054829.json).

## Step 5: attention is the last source

[notebooks/05_attention.ipynb](notebooks/05_attention.ipynb) ran on Kaggle with the same target prompt and layouts as step 4.

### Attention one sequence at a time

`per_sequence_attention` replaces eager attention with a Python loop. For each sequence in the batch it keeps only that sequence's real tokens, runs normal eager attention on it alone, and writes the result back. On CPU it matches normal attention to within 2.4e-7. The table shows whether the target got exactly the same prompt logits and the same logits at all 48 decode steps as when it ran alone.

| Setup | Next to shorter | Padded next to longer | Mixed batch of 8 | ms per token, alone / batch of 8 |
|---|---|---|---|---|
| FP32, plain | no | no | no | 29 / 35 |
| FP32, per sequence attention only | no | no | no | 37 / 128 |
| FP32, invariant mode only | no, from decode step 6 | no | no | 96 / 99 |
| FP32, mode and per sequence attention | **yes** | **yes** | **yes** | 111 / 198 |
| FP16, plain | no | no, NaN | no, NaN | 31 / 32 |
| FP16, per sequence attention only | no | no | no | 40 / 133 |
| FP16, invariant mode only | yes | no, NaN | no, NaN | 59 / 62 |
| FP16, mode and per sequence attention | **yes** | **yes** | **yes** | 71 / 167 |

Only the combination matches in every layout, in both precisions. The matmuls and attention both depend on the batch, and fixing one leaves the other. Running attention per sequence also removes the FP16 NaN problem, since padded positions are never computed. The loop is slow because it runs one small attention call per sequence per layer. A real kernel would not need to be.

### Where attention starts to differ

The target was cut to N tokens from one sentence, for N from 5 to 35, and decoded next to 3 shorter prompts with the mode on, so the target was never padded. For each N, the first decode step whose logits differed from running alone gives the KV cache length at that point.

The prompt pass and the decode steps behave differently, so they are two separate findings. In the prompt pass the query has N rows. In a decode step it has 1 row. Those are different matmul shapes, and they can select different kernels.

**Decode steps.** In FP32 the first difference always came when the KV cache passed 16 tokens. For N from 5 to 13 that was at a cache length of exactly 17, at batch 2 and batch 4. For N of 17 and up the prompt logits were identical even though the key length was already past 16, and the first difference came at the first decode step. In FP16 the first difference came at a cache length of 73 for every N that got that far (27, 31 and 35). Shorter prompts never reached 73 within 48 tokens and stayed identical. 17 fits a 16 element boundary but 73 fits no power of two, so one tile rule does not explain both. I am calling these kernel selection thresholds and have not found what drives them.

**Prompt pass.** There is no clean threshold here. These cases differed from the very first logits:

| N | batch | FP32 | FP16 |
|---|---|---|---|
| 11 | 8 | differs | differs |
| 13 | 4 | same | differs |
| 15 | 4 | differs | differs |

In FP16 the prompt pass was identical for N of 5, 7, 9 and 11, differed for 13 and 15, and was identical again for 17, 19 and 23. That does not grow with prompt length, and I have no explanation for it yet. In every case the generated tokens stayed the same.

### SDPA and NaN

With SDPA attention the FP16 output was fine in every layout, with no NaN. That confirms the step 4 NaN came from eager attention with fully masked padded rows. SDPA did not help invariance. With or without the mode, the target's logits differed from the first token in every layout.

All numbers come from [results/step5_kaggle_Tesla_T4_20261221-061429.json](results/step5_kaggle_Tesla_T4_20261221-061429.json).

## Step 6: an RL pilot

[notebooks/06_rl_pilot.ipynb](notebooks/06_rl_pilot.ipynb) trains Qwen2.5 0.5B Instruct in FP32 with LoRA (rank 16) on GSM8K with GRPO. Each step samples 8 answers for each of 8 questions, so 64 rollouts of up to 256 tokens, then does one update. Every sampled token uses its own fixed random number, indexed by rollout and position. So generating 16 or 64 rollouts per call changes the numerics and nothing else. The run was on a Kaggle T4.

This is a pilot with one run per setting. It answers three questions and measures no effect sizes.

**A run repeats exactly.** A rerun of the reference matched it in every sampled token and every LoRA weight for all 5 steps compared.

**Batch size changes a plain run from the first step.** With plain kernels, 16 and 64 rollouts per call gave different samples at step 0, when both runs still had identical weights. From then on they are different runs. With batch invariant mode plus per sequence attention, the two batch sizes gave identical samples and identical weights at every step (3 steps each, because this path is slow).

**Time per step**

| Setup | Rollouts per call | Seconds per step |
|---|---|---|
| plain | 16 | 105 |
| plain | 64 | 40 |
| invariant | 16 | 570 |
| invariant | 64 | 438 |

Greedy evaluation on 200 test questions took about 5 minutes. All 1319 would take about 33.

**Eval scores, for sizing only**

| Run | Accuracy on 200 test questions |
|---|---|
| base model | 31.5% |
| seed 0, 16 per call | 46.5% |
| seed 0, 64 per call | 41.5% |
| seed 1, 16 per call | 44.5% |

Training helped. [signalfloor](https://pypi.org/project/signalfloor/) calls base to seed 0 an improvement, with bounds of +7 to +24 points. The other gaps are inconclusive. Seed 0 at 16 against 64 per call gives bounds of −14 to +4 points, and seed 0 against seed 1 gives −11 to +6. Changing the batch size flipped the score on 38 of 200 questions, and changing the seed flipped 36. So in this one pair, a batch size change disturbed the result about as much as a new seed. Whether that holds is what the full experiment will test.

All numbers come from [results/step6_kaggle_Tesla_T4_20261223-203059.json](results/step6_kaggle_Tesla_T4_20261223-203059.json).

## Step 7: batch size against seed

[notebooks/07_rl_seeds.ipynb](notebooks/07_rl_seeds.ipynb) repeats the pilot setup with 5 seeds, each trained at 16 and at 64 rollouts per generate call with plain kernels, 30 steps per run. Every run and the base model were evaluated greedily on all 1319 GSM8K test questions. The code comes from the `t4det` package, pinned to a commit. The two T4s of one Kaggle session ran the 11 jobs from a shared queue in 5.7 hours.

### Same bits in a new session

Seed 0 at 16 and at 64 per call reproduced the step 6 pilot exactly. Every sampled token and every LoRA weight matched at all 30 steps, and so did the score on every eval question the two steps share. This ran in a different Kaggle session on different physical T4s.

### Accuracy

| Seed | 16 per call | 64 per call | 64 minus 16 |
|---|---|---|---|
| 0 | 45.7% | 40.8% | −4.9 |
| 1 | 44.7% | 49.4% | +4.7 |
| 2 | 43.1% | 42.4% | −0.8 |
| 3 | 45.0% | 48.3% | +3.3 |
| 4 | 43.3% | 45.0% | +1.7 |
| mean | 44.4% | 45.2% | +0.8 |

The base model scored 28.7%. Every trained run beat it by 12 to 21 points.

Across the 5 seeds the batch size had no consistent effect. The mean difference of +0.8 points has t = 0.48. The spread was larger at 64 per call (standard deviation 3.7 points against 1.1), but 5 runs per setting are too few to call that real.

### One pair at a time

[signalfloor](https://pypi.org/project/signalfloor/) compares two runs question by question. On each same seed pair:

| Seed | Change from 16 to 64 per call | Bounds | Verdict |
|---|---|---|---|
| 0 | −4.9 | −8.6 to −1.3 | regression |
| 1 | +4.7 | +1.2 to +8.2 | improvement |
| 2 | −0.8 | −4.3 to +2.7 | inconclusive |
| 3 | +3.3 | −0.3 to +6.9 | inconclusive |
| 4 | +1.7 | −2.0 to +5.6 | inconclusive |

The same change, with the same seed and the same code, gave a significant drop for one seed and a significant gain for another. Both verdicts are correct about what they measure. The two trained models really do differ on these questions. But the bounds cover the choice of test questions, not the randomness of training, and the difference here comes only from batch dependent numerics during generation. A single run per setting cannot separate the two. Several seeds can.

### A new seed or a new batch size

| Pair | Questions whose score flipped, of 1319 |
|---|---|
| same seed, 16 vs 64 per call (5 pairs) | 306 on average, 286 to 339 |
| different seeds, 16 per call (10 pairs) | 322 on average |
| different seeds, 64 per call (10 pairs) | 307 on average |

Changing only the batch size moved the result about as far as starting from a new seed. With plain kernels on a T4, the generation batch size behaves like a hidden random seed.

### Time

At 16 per call a training step took about 100 seconds, and at 64 about 40. Greedy evaluation of all 1319 questions took 19 to 31 minutes. The invariant setup made a step 5x slower at 16 per call and 11x slower at 64 in step 6, so these runs used plain kernels. The point here is to measure what plain kernels do.

All numbers come from [results/step7_kaggle_Tesla_T4_20261224-060246.json](results/step7_kaggle_Tesla_T4_20261224-060246.json).

## Run it yourself

Open [notebooks/01_kernel_check.ipynb](notebooks/01_kernel_check.ipynb) in Colab, pick a T4 runtime and run all cells. It takes about 10 minutes and downloads a JSON file with every result. It does not pip install anything, so the Colab PyTorch stays as it is.

To check that two runs gave the same bits, for example from two Colab sessions:

```
pip install -e .
t4det-compare results/run_a.json results/run_b.json
```

It lists every kernel, dtype and shape whose row 0 hash changed, plus any change in GPU, driver, PyTorch or Triton version.

To rerun the RL experiment, import [notebooks/07_rl_seeds.ipynb](notebooks/07_rl_seeds.ipynb) into Kaggle, choose GPU T4 x2 with Internet on, and use Save Version with Save & Run All. It installs `t4det` from this repo at a pinned commit and runs all 11 jobs in about 6 hours. Download the `step7_*.json` from the version's Output. To redraw the figure from it:

```
pip install matplotlib signalfloor
python scripts/plot_step7.py results/step7_kaggle_Tesla_T4_20261224-060246.json figures/batch_vs_seed.png
```

## Layout

```
src/t4det/    the tested package
tests/        CPU tests (pip install -e ".[dev]" then pytest)
notebooks/    one notebook per step, made to run on a Colab or Kaggle T4
results/      raw JSON from every GPU run
scripts/      the script that draws the figure
figures/      the figure in this README
```

| Module | What it does |
|---|---|
| `hashing` | SHA256 of a tensor's raw bytes |
| `invariance` | checks that row 0 of a matmul has the same bits at every batch size |
| `compare` | compares two result files, also the `t4det-compare` command |
| `attention` | runs Qwen2 eager attention one sequence at a time (step 5) |
| `divergence` | finds the first module where two batch layouts give different bits (steps 3 and 4) |
| `tiles` | the register estimate and the best FP16 configs for a T4 (step 2), tested against all 84 measured configs |
| `sampling` | sampling with one fixed random number per rollout and position, so batch size changes only the numerics |
| `rl` | LoRA, the GSM8K reward and one GRPO step |

Notebooks 01 to 06 are self contained, because they ran while this repo was private. They are kept as they ran. Later notebooks install `t4det` from GitHub.

## Next

The full study is done. Open directions:

* A batch invariant attention kernel in Triton, to replace the slow per sequence loop.
* Whether the hidden seed effect from batch size grows over longer runs, and how much it adds to the seed spread when both vary.
