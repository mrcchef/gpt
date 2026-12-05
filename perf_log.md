# Training throughput log

One row per optimization, measured in `play.ipynb` on an **NVIDIA A100 80GB PCIe**
(torch 2.6.0+cu124). Each figure averages steps 10–49 of a 50-step run; the
first 10 steps are skipped because they include CUDA warmup and compilation.
Regenerate the numbers with `python perf_summary.py play.ipynb` (it also reports grad-norm stats when the loop prints `norm`).

Batch: **B=4, T=1024** (4,096 tokens/step) unless a row says otherwise.
Changing B changes tok/s on its own, so a row that changes B is not a like-for-like comparison.

## Results

| # | Change | ms/step | tok/s | vs baseline | vs previous | 1st step | Loss @ 49 |
|---|---|---|---|---|---|---|---|
| 0 | Baseline: fp32, no `torch.compile` | 274.7 | 14,909 | 1.00× | — | 460 ms | 6.1146 |
| 1 | + `torch.compile` | 248.6 | 16,475 | 1.10× | 1.10× | 6,913 ms | 6.1146 |
| 2 | + TF32 matmuls | 68.0 | 60,258 | 4.04× | 3.66× | 18,512 ms | 6.1217 |
| 3 | + bf16 mixed precision (autocast) | 42.5 | 96,393 | 6.47× | 1.60× | 23,358 ms | 6.1114 |
| 4 | + Flash Attention | 33.0 | 124,240 | 8.33× | 1.29× | 16,381 ms | 6.1090 |
| 5 | + vocab_size 50257 → 50304 | 32.0 | 128,140 | 8.59× | 1.03× | 15,670 ms | 6.2325 |
| 6 | + gradient clipping (max norm 1.0) | 33.0 | 124,175 | 8.33× | 0.97× | 6,585 ms | 5.9971 |
| 7 | + LR warmup + cosine decay, AdamW betas (0.9, 0.95) | 33.0 | 123,941 | 8.31× | 1.00× | 6,375 ms | 5.9934 |
| 8 | + weight decay, fused AdamW, **B=16 + grad accum ×32 (0.5M tokens/step)** | 2,926.4 | 179,162 | 12.02× | 1.45× | 9,106 ms | 5.6794 |

## Notes per change

### 0. Baseline
Plain fp32, eager mode, AdamW lr=3e-4. Measured 2026-11-28.

### 1. `torch.compile`
`model = torch.compile(model)`. Saves 26 ms/step (−9.5%). The gain is small because
fp32 matmuls dominate step time, and compiling doesn't change their precision.
The first step takes ~6.9 s for compilation (~21.9 s when nothing was cached).

### 2. TF32 matmuls
`torch.set_float32_matmul_precision("high")`. Matmuls run on the A100's tensor cores
in TensorFloat-32 (fp32 range, 10-bit mantissa); weights and activations stay fp32
in memory. Saves 181 ms/step: the biggest win so far, confirming that fp32 matmuls
were the bottleneck. Loss at step 49 moves slightly (6.1146 → 6.1217) because
of the lower matmul precision. The first step recompiled (18.5 s).

### 3. bf16 mixed precision
`with torch.autocast(device_type=device, dtype=torch.bfloat16):` around the forward
pass and loss only (`backward()` and `optimizer.step()` stay outside). Matmuls and
activations run in bfloat16, which halves the memory traffic; precision-sensitive ops
(softmax, LayerNorm, loss) stay fp32, and the weights stay fp32. No GradScaler is
needed because bf16 has the same exponent range as fp32. Saves 25.5 ms/step.
Loss at step 49 is in line with earlier rows (6.1114).

### 4. Flash Attention
In `train_gpt2.py`, the manual attention (`q @ k^T`, causal `masked_fill`, `softmax`,
`@ v`) is replaced by `F.scaled_dot_product_attention(q, k, v, is_causal=True)`.
The fused kernel tiles the computation with an online softmax, so the (T, T) score
matrix never goes to GPU memory. It does more arithmetic but moves much less data.
Saves 9.5 ms/step. Loss is unchanged within noise (6.1090).

### 5. "Nice numbers": vocab_size = 50304
`GPT(GPTConfig(vocab_size=50304))`, which rounds the vocab up to a multiple of 128
(50304 = 128 × 393). The embedding and `lm_head` matmuls then split into fully aligned
blocks, so the GPU doesn't need slow boundary handling for the leftover rows. It's
more FLOPs but less time, saving 1 ms/step. The 47 extra tokens never appear in the data. The model must learn
to push their probability to zero, which is why loss at step 49 is a little higher
(6.2325) this early; it costs nothing over a full run.

### 6. Gradient clipping (stability, not speed)
`norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` between `backward()`
and `optimizer.step()`. If the global gradient norm is above 1.0, all gradients are
scaled down so it equals 1.0: the update keeps its direction, but its size is capped.
This guards against one bad batch blowing up the weights.

- **Cost:** about 1 ms/step (0.97×), to compute the norm over every parameter.
- **Benefit:** loss at step 49 is 5.9971 vs 6.2325 without clipping. That's one
  50-step run each, so treat it as a hint, not proof. Early steps show why it helps:
  loss still jumps (9.43 → 9.81 at step 2), and those are the steps where the
  gradients are largest.
- `norm` isn't printed yet, so this run can't show how often clipping fired.

### 7. LR schedule: linear warmup + cosine decay (stability, not speed)
`max_lr=6e-4`, `min_lr=6e-5`, `warmup_steps=10`, `max_steps=50`. Each step sets
`param_group["lr"] = get_lr(step)` before `optimizer.step()`. In the same run, AdamW
moved to GPT-3's `betas=(0.9, 0.95), eps=1e-8`, and the loop now prints `lr` and `norm`.

- **Speed:** unchanged (123,941 tok/s), since setting the lr is free.
- **lr trajectory:** 6.0e-5 → 6.0e-4 over steps 0–9, then cosine down to 6.08e-5 at step 49.
- **Grad norm** (first run with it printed): 30.4 at step 0, 9.3 at step 1, about 2 by the
  end of warmup, then 0.75–1.6. Clipping fired on 36 of 50 steps, mostly early. This
  is the stability effect of rows 6 and 7 together: the huge early gradients get capped,
  and warmup keeps the early steps small anyway.
- **Loss @ 49:** 5.9934 vs 5.9971 with a fixed lr of 3e-4, so no difference within 50 steps.
  The schedule pays off over a long run, where cosine decay lets the model settle at the end.

### 8. Weight decay + fused AdamW + gradient accumulation (combined run, not like-for-like)
Four changes landed in one run, so this row can't separate their effects:

1. **Weight decay 0.1** on 2-D params only (50 tensors, 124.35M params); biases and
   LayerNorm (98 tensors, 121K params) get 0. It's AdamW's decoupled decay
   (`w -= lr·wd·w`), not an L2 term in the loss. Regularization, not speed.
2. **Fused AdamW** (`fused=True`): one kernel updates every parameter. Speed.
3. **Micro-batch B=4 → 16.** It keeps the GPU busier, and is probably most of the speedup.
4. **Gradient accumulation:** 32 micro-steps of 16×1024 for **524,288 tokens per
   optimizer step**, GPT-3 Small's batch size. Each micro-loss is divided by 32.

`configure_optimizers` moved into the `GPT` class in `train_gpt2.py`. The `DataLoaderLite`
wrap check is now `current_position + (B*T+1) >= len(tokens)`, so a batch can't run off the end.

- **ms/step** now means one optimizer step of 0.5M tokens (32 forward/backward passes), so
  compare **tok/s** with the earlier rows, not ms/step. tok/s counts `B*T*grad_accum_steps`.
- **Grad norm:** 28.05 at step 0, 0.24 at step 49, clipped on 17/50 steps (36/50 in row 7).
  The bigger batch gives smoother gradients.
- **Loss @ 49 (5.6794)** isn't comparable with earlier rows: 50 steps is now 26M tokens,
  about 77 passes over the 338K-token `input.txt`, so this is mostly memorization.
