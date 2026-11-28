# Scaling LLM training: from 124M to 100B parameters

The way to understand scaling from first principles is to keep asking **what breaks first** as the model grows. At each size, a different resource runs out, and each technique (FSDP, ZeRO, tensor parallelism, pipeline parallelism) exists to fix one specific shortage.

All numbers below are rough estimates meant to show the scale of each problem, not exact figures.

---

## The tools: memory and compute arithmetic

### Memory per parameter

Training with mixed precision (bf16) and AdamW stores, **for every parameter**:

| What | Precision | Bytes |
|---|---|---|
| Weights (used in forward/backward) | bf16 | 2 |
| Gradients | bf16 | 2 |
| Master copy of the weights (for exact updates) | fp32 | 4 |
| Adam first moment (m) | fp32 | 4 |
| Adam second moment (v) | fp32 | 4 |
| **Total** | | **≈ 16 bytes per parameter** |

On top of that come the **activations**: the intermediate values from the forward pass that `backward()` needs. They grow with batch size × sequence length × hidden size × number of layers.

### Activation memory (with Flash Attention)

All activation numbers in this file assume **Flash Attention, bf16, and no activation checkpointing**:

```
transformer layers ≈ 34 × B × T × h × L   bytes
output logits      ≈ B × T × V × (2 to 6) bytes   (bf16 logits, plus an fp32 copy inside cross-entropy)
```

- `B` = batch size per GPU, `T` = sequence length, `h` = hidden size, `L` = number of layers, `V` = vocab size.
- The 34 bytes per token per hidden unit per layer covers the saved inputs of the QKV, attention-output and MLP matmuls, LayerNorm inputs, GELU input, Q/K/V, and dropout masks (Korthikanti et al. 2022). GPT-2 as built here has no dropout, so the true number is slightly lower.
- **Why Flash Attention matters here:** without it, each layer also stores the `(T, T)` attention scores and probabilities for every head, about `5 × B × a × T²` extra bytes per layer (`a` = number of heads). That term grows with **T²** and dominates at long sequence lengths. Flash Attention removes it completely, leaving memory **linear in T**.

### Compute

```
training FLOPs ≈ 6 × N (parameters) × D (tokens)
```

- The 6 is 2 for the forward pass and 4 for the backward pass.
- **Chinchilla's rule of thumb:** about **20 tokens per parameter** for compute-optimal training. Modern models often train on far more.
- A single H100 does about 1000 TFLOPs of dense bf16. In practice you reach about **40% of that** (MFU, model FLOPs utilization), so about **400 TFLOPs effective** per GPU.

With 16 bytes/param, activations and 6ND, you can work out what each size needs.

---

## The baseline: always on, at every size

Two kinds of optimization need to be kept apart:

- **Hardware-level optimizations** make each step faster (and some save memory) **without changing the model's math**, and they cost nothing. Turn them on from the start, at every size.
- **Scale-dependent techniques** (activation checkpointing, ZeRO, FSDP, tensor and pipeline parallelism) **cost** extra compute or communication. Only use them when the model's size requires it. That's what the levels below are about.

| Optimization | What it gives you | Notes |
|---|---|---|
| **bf16 mixed precision** (`torch.autocast`) | About 2× less memory traffic; tensor-core speed | Needs Ampere or newer (A100, H100, L4). On older GPUs such as the T4, use fp16 with `GradScaler`. |
| **TF32 matmuls** (`set_float32_matmul_precision("high")`) | Faster fp32 matmuls for anything left in fp32 | Ampere or newer; does nothing on older GPUs |
| **`torch.compile`** | Fuses operations, removes Python overhead: often around 2× faster | The first steps are slow while it compiles. It may need to be disabled for some code paths (e.g. sampling or evaluation). |
| **Flash Attention** (`F.scaled_dot_product_attention`) | Faster attention, **and** it never stores the `(T, T)` score matrix, so attention memory grows with T instead of T² | Essential for long contexts. The FlashAttention kernel needs Ampere or newer; older GPUs fall back to a memory-efficient kernel. |
| **Fused AdamW** (`fused=True`) | One kernel for the whole optimizer update | CUDA only |
| **"Nice numbers"** (e.g. vocab 50257 → 50304) | Shapes that are multiples of 64/128 suit GPU kernels better | Applies to vocab size, hidden size, head size and batch size |

**Every level below is this baseline plus the techniques that level adds.**

---

## Level 1: 124M (GPT-2 small)

| | |
|---|---|
| Model states | 124M × 16 B ≈ **2 GB** |
| Activations | **≈ 7–10 GB** at B=16, T=1024: layers 34 × 16 × 1024 × 768 × 12 ≈ 5.1 GB, plus logits 16 × 1024 × 50304 × (2–6 B) ≈ 1.6–5 GB |
| Compute | 6 × 124M × 10B tokens ≈ 7.4e18 FLOPs, **about 5 GPU-hours** on an H100 |
| Fits on one GPU? | ✓ easily |

**What breaks:** nothing important. The only problem is **speed**.

**Techniques:** the **baseline** only, plus **DDP** if you want more throughput from several GPUs. Every GPU holds a full copy of everything, which is fine at 2 GB.

---

## Level 2: 1B

| | |
|---|---|
| Model states | 1B × 16 B ≈ **16 GB** |
| Activations | For a typical 1B shape (h=2048, L=24, T=2048): layers 34 × 2048 × 2048 × 24 ≈ **3.4 GB per sequence**, plus about 0.2–0.6 GB of logits, so **≈ 30 GB at B=8** |
| Compute | 20B tokens (Chinchilla) → 6 × 1e9 × 2e10 = 1.2e20 FLOPs, **about 80 GPU-hours**; about 10 hours on 8 GPUs |
| Fits on one GPU? | ◐ on an 80 GB GPU, yes; on a 24 GB GPU, no |

**What breaks: memory, mostly from activations.** DDP still works on 80 GB GPUs, but DDP is **wasteful**: 8 GPUs each store the same 16 GB of model state. And activations push you over the limit at useful batch sizes.

**Techniques:**

1. **Activation checkpointing (recomputation):** don't keep every layer's activations. Keep only each block's input, and **recompute** the rest during `backward()`. It costs about 30% more compute and saves most of the activation memory. It's the first thing anyone turns on when memory runs short.
2. **ZeRO-1 / ZeRO-2:** under DDP, each GPU keeps a full copy of the optimizer state (12 of the 16 bytes). **Shard it instead**: each of 8 GPUs keeps 1/8 of the Adam state and updates only its own slice of the weights, then they share the results. ZeRO-2 shards the gradients as well. Memory per GPU drops from 16 GB to about 4–5 GB, with almost no extra communication.
3. **Gradient accumulation:** to reach a large effective batch.

**What changed conceptually:** you stop duplicating state that doesn't need duplicating.

---

## Level 3: 10B

| | |
|---|---|
| Model states | 10B × 16 B ≈ **160 GB** |
| Compute | 200B tokens → 1.2e22 FLOPs, **about 8,000 GPU-hours**; about 5 days on 64 H100s |
| Fits on one GPU? | ✗ The states alone are twice an 80 GB GPU |

**What breaks: the model no longer fits on one GPU at all.** Even the bf16 weights are 20 GB, and the full training state is 160 GB. Sharding the optimizer alone (ZeRO-1/2) isn't enough; the **parameters themselves** must be split.

**Techniques:**

1. **FSDP / ZeRO-3: shard everything.** Each of N GPUs permanently stores only **1/N of the parameters, gradients and optimizer state**. With 64 GPUs that's 160/64 = 2.5 GB each.
   - When the forward pass reaches layer 5, the GPUs **all-gather** layer 5's full weights from each other, compute, and then **discard** the copy.
   - In the backward pass: gather again, compute the gradients, and **reduce-scatter** them, so each GPU ends up with the gradient for only its own slice.
   - Each GPU only ever holds **one full layer at a time**, plus its own shard.
2. **Overlapping communication with computation:** while layer 5 is computing, start gathering layer 6's weights. If done well, the communication is mostly hidden.
3. **Activation checkpointing:** now essential, not optional.

**What breaks next: communication.** FSDP sends the **entire model** over the network twice per step (once in forward, once in backward), plus the gradients. Within one machine, NVLink (about 900 GB/s on an H100) handles that easily. **Between machines**, InfiniBand is roughly 10× slower. At 64 GPUs you're across 8 machines, so the network starts to set the speed limit, and the cluster's interconnect becomes as important as the GPUs.

**New concerns:**

- **Training stability:** loss spikes happen more often in bigger models. You need monitoring, gradient norm logging, and the ability to **roll back** to an earlier checkpoint and skip the bad data.
- **Checkpoints get large:** 160 GB per save. You need **sharded checkpoints**, where each GPU writes its own piece in parallel.

**What changed conceptually:** the model is spread across machines, and the network becomes part of the computer.

---

## Level 4: 100B

| | |
|---|---|
| Model states | 100B × 16 B ≈ **1.6 TB** |
| bf16 weights alone | 200 GB |
| Compute | 2T tokens → 1.2e24 FLOPs, **about 800,000 GPU-hours**; about 2–3 weeks on 2,048 H100s |
| Fits on one GPU? | ✗ Not even close |

**What breaks: FSDP on its own stops working well.** Three problems at once:

1. **Communication volume:** gathering a 200 GB model twice per step across hundreds of machines saturates the network. You spend more time communicating than computing.
2. **Single layers get huge:** at this size, hidden size ≈ 12,288, so one transformer layer has about 12 × 12288² ≈ **1.8B parameters**. Gathering even **one layer** plus its activations on one GPU becomes a problem.
3. **The batch size limit:** with pure data parallelism over 2,048 GPUs, each needs at least a few sequences per step, so the global batch gets enormous. Above a certain **critical batch size**, a bigger batch doesn't make training converge faster; you just waste compute.

So you need to split **the computation** across GPUs, not only the storage. That's **model parallelism**, and the standard recipe is **3D parallelism**.

### a) Tensor parallelism (TP): split each matrix multiply

Megatron's main idea. Take the MLP's first matrix (`768 → 3072` in GPT-2 small, `12288 → 49152` here) and **split its columns across 8 GPUs**. Each GPU computes 1/8 of the output neurons. The second matrix is split by **rows**, so each GPU computes a partial result, and one **all-reduce** adds them together. Attention is split **by heads**: with 96 heads on 8 GPUs, each GPU runs 12 heads.

- **Benefit:** each GPU holds and computes 1/8 of every layer, and the activations shrink too.
- **Cost:** about 2 all-reduces per layer, **in the forward pass and again in the backward pass**. That's very frequent communication, so TP is **only used within one machine**, over NVLink. TP=8 matches the 8 GPUs per machine.

### b) Pipeline parallelism (PP): split the layers

Put layers 1–12 on machine 1, layers 13–24 on machine 2, and so on. Each machine only sends **activations at the boundary** to the next, which is far less data than gathering weights.

- **Problem: the bubble.** Machine 2 waits while machine 1 computes; then machine 1 waits for the gradients to come back. GPUs sit idle.
- **Fix: micro-batches.** Split the batch into many micro-batches so that while machine 2 works on micro-batch 1, machine 1 is already on micro-batch 2. Schedules such as **1F1B** and **interleaved** pipelines shrink the bubble to a small fraction.
- **Cross-machine friendly:** only point-to-point sends between neighbors.

### c) Data parallelism (DP), with ZeRO-1, on top

Replicate the whole TP×PP group, and give each replica different data. ZeRO-1 shards the optimizer state across the replicas.

```
2,048 GPUs = TP 8 (within a machine) × PP 16 (across machines) × DP 16 (replicas)
```

**The rule for placing them:** the more often a type of parallelism communicates, the closer together its GPUs need to be.

| Parallelism | How often it communicates | Placement |
|---|---|---|
| TP | Several times per layer | Same machine (NVLink) |
| PP | At layer boundaries | Neighboring machines |
| DP | Once per step | Anywhere |

### d) Sequence and context parallelism

For long contexts (32K–1M tokens), even one sequence's activations don't fit.

- **Sequence parallelism:** splits the LayerNorm and dropout activations along the sequence dimension within a TP group.
- **Context parallelism (ring attention):** splits the sequence across GPUs and passes K and V blocks around a ring.

### New problems that only appear at this scale

| Problem | What happens | How it's handled |
|---|---|---|
| **Hardware failures** | With 2,000 GPUs, something (a GPU, a network link, a host) fails **every few hours**. One failure stops the whole job. | Frequent **asynchronous sharded checkpoints**, automatic restart, spare nodes, health checks before rejoining |
| **Stragglers** | One slow GPU slows everyone, because every step waits for all GPUs | Monitoring per-rank step time, removing bad nodes |
| **Loss spikes** | Instabilities that small models never show | Lower learning rate, **QK-norm**, **z-loss** on the logits, careful initialization, rollback-and-skip-data |
| **Precision** | bf16 everywhere; **FP8** on H100 for more speed | FP8 needs scaling factors per tensor, and is a stability risk |
| **NCCL hangs** | A collective operation never finishes, and the job freezes silently | Timeouts, watchdogs, debug logging |
| **Data pipeline** | Trillions of tokens, deduplicated, filtered and mixed | Its own engineering project |

This is what "on-call for a pretraining run" means: watching the loss, gradient norm and per-GPU throughput day and night, and deciding when to roll back, when to remove a node, and when to change the learning rate mid-run.

---

## Summary

Every row also uses the **baseline** (bf16, TF32, `torch.compile`, Flash Attention, fused AdamW, nice numbers).

| Size | Model states | What breaks first | Added on top of the baseline | Framework |
|---|---|---|---|---|
| **124M** | 2 GB | Nothing; only speed | DDP for throughput | PyTorch DDP |
| **1B** | 16 GB | Activation memory; duplicated optimizer state | Activation checkpointing, ZeRO-1/2 | DDP + ZeRO, DeepSpeed |
| **10B** | 160 GB | The model doesn't fit on one GPU | **FSDP / ZeRO-3**, overlapping communication | FSDP, DeepSpeed ZeRO-3 |
| **100B** | 1.6 TB | Network communication, single huge layers, batch size limit | **3D parallelism: TP × PP × DP**, sequence parallelism; fault tolerance | Megatron-LM, NeMo, torchtitan |

Each level keeps the techniques from the level before and adds new ones. A 100B run still uses the baseline, activation checkpointing, and ZeRO for the data-parallel part.

---

## Worked example: the Llama 3 family (1B → 8B → 70B → 405B)

The levels above use round numbers. This section applies the same arithmetic to a real model family that shares one architecture across a 300× range of sizes.

### The Llama 3 releases

| Release | Date | Sizes | What's notable |
|---|---|---|---|
| Llama 3 | Apr 2024 | 8B, 70B | 8K context; trained on about 15T tokens |
| Llama 3.1 | Jul 2024 | 8B, 70B, 405B | Context extended to 128K; 405B was the largest open dense model at the time |
| Llama 3.2 | Sep 2024 | 1B, 3B (text); 11B, 90B (vision) | 1B/3B are lightweight, on-device models made by pruning and distilling from 8B/70B |
| Llama 3.3 | Dec 2024 | 70B (instruct only) | Post-training improvements |

### Architecture

| Model | Parameters | Layers | Hidden `h` | Attention heads | KV heads (GQA) | MLP size | Vocab |
|---|---|---|---|---|---|---|---|
| 3.2 **1B** | 1.24B | 16 | 2048 | 32 | 8 | 8192 | 128,256 |
| 3.2 **3B** | 3.21B | 28 | 3072 | 24 | 8 | 8192 | 128,256 |
| 3.1 **8B** | 8.0B | 32 | 4096 | 32 | 8 | 14,336 | 128,256 |
| 3.1 **70B** | 70.6B | 80 | 8192 | 64 | 8 | 28,672 | 128,256 |
| 3.1 **405B** | 405B | 126 | 16,384 | 128 | 8 | 53,248 | 128,256 |

**Differences from GPT-2:** RMSNorm instead of LayerNorm; RoPE instead of learned position embeddings; SwiGLU MLP (three matrices, gated); grouped-query attention (8 shared K/V heads, which shrinks the KV cache); no biases in linear layers; a 128K vocabulary; weight tying only in 1B and 3B.

### The ladder at a glance

**Assumptions:** 16 bytes per parameter; Flash Attention; activations ≈ `34 × T × h × L` bytes per sequence (approximate, since the constant was derived for GPT-style MLPs); pretraining length **T = 8192**; H100 at about 400 TFLOPs effective (40% MFU).

| | **1B** | **8B** | **70B** | **405B** |
|---|---|---|---|---|
| Parameters | 1.24B | 8.0B | 70.6B | 405B |
| Shape (L × h) | 16 × 2048 | 32 × 4096 | 80 × 8192 | 126 × 16384 |
| Parameters per layer | ~60M | ~220M | ~860M | ~3.2B |
| **Model states** (16 B/param) | **20 GB** | **128 GB** | **1.13 TB** | **6.5 TB** |
| bf16 weights alone | 2.5 GB | 16 GB | 141 GB | 810 GB |
| **Activations per sequence**, no checkpointing | 9 GB | 37 GB | 183 GB | 575 GB |
| Activations per sequence, **with** checkpointing (only each layer's input saved) | 0.5 GB | 2.1 GB | 10.7 GB | 34 GB |
| Logits per sequence (vocab 128K) | 2–6 GB | 2–6 GB | 2–6 GB | 2–6 GB |
| Training tokens (Meta) | ~9T | ~15T | ~15T | ~15.6T |
| Tokens per parameter | ~7,000 | ~1,900 | ~210 | ~38 |
| **Compute** (6ND) | 6.7e22 | 7.2e23 | 6.4e24 | **3.8e25** |
| GPU-hours at 40% MFU (estimate) | ~47K | ~0.5M | ~4.4M | ~26M |
| GPU-hours Meta reported (H100) | — | ~1.5M | ~7.0M | ~31M |

**Two things to notice:**

- **Tokens per parameter falls as size grows.** The small models are heavily **overtrained** (1,900× for 8B, far past Chinchilla's 20) because they're built to be cheap to serve. The 405B is close to compute-optimal; Meta's own scaling-law fit pointed at about that size for its budget.
- **The estimate is close to Meta's for 405B but well under for 8B.** Small models reach **lower MFU** (less work per communication step, more overhead), and reported totals include more than one clean run. Plan with realistic utilization.

### Step 1: 1B (fits on one GPU, but only just)

- **States: 20 GB**, which fits on one 80 GB GPU.
- **Activations: about 9 GB per sequence at 8K, plus 2–6 GB of logits.** With about 50 GB left after the states, that's only **3–4 sequences per GPU**.

**New compared with GPT-2: the vocabulary.** With 128K tokens, the logits tensor (`T × 128,256`) is about **as big as all 16 layers' activations together**.

- **Fix: chunked or fused cross-entropy** (e.g. Liger Kernel's fused linear cross-entropy). Compute the output layer and the loss in chunks, so the full logits tensor never exists in memory. Standard once the vocabulary is large.

**Setup:** baseline + **DDP with ZeRO-1/2** to free memory for a larger batch; **gradient accumulation** to reach the target batch (Llama 3 used several million tokens per step); activation checkpointing optional.

### Step 2: 1B → 8B (the model no longer fits on one GPU)

- **States: 128 GB** > 80 GB, so even an empty training step doesn't fit on one GPU. DDP is ruled out.
- **Activations: 37 GB per sequence** without checkpointing.

**What changes:**

1. **FSDP (ZeRO-3):** shard the parameters, gradients and optimizer state. Across 8 GPUs in one machine, that's 16 GB each.
2. **HSDP (hybrid sharding):** shard **within** each machine (fast NVLink) and **replicate** across machines. The frequent all-gathers stay on NVLink; only the gradient all-reduce crosses the slower network. The standard setup for 8B-class models on many machines.
3. **Activation checkpointing becomes necessary:** 37 GB → **2.1 GB** per sequence, for about 30% more compute. **Selective checkpointing** (recompute only the cheap but memory-heavy parts and keep the expensive matmul outputs) gets most of the savings for less extra compute.
4. **Scale of the run:** about 0.5–1.5M GPU-hours, e.g. **1,024 GPUs for about 3–8 weeks**. Checkpointing and restarting become routine.

### Step 3: 8B → 70B (FSDP alone gets expensive)

- **States: 1.13 TB**; bf16 weights alone are 141 GB.
- **Activations: 183 GB per sequence** without checkpointing; with checkpointing, 10.7 GB per sequence **plus** recomputing one layer at a time (about 2.3 GB per layer).
- **One layer: about 860M parameters**, 1.7 GB in bf16 to gather.

**What changes:**

1. **Tensor parallelism (TP = 8) within each machine.** FSDP alone would all-gather **141 GB of weights twice per step** across hundreds of machines, more than the network can keep up with. With TP, each GPU permanently holds and computes **1/8 of every layer** (attention split by heads, MLP by columns then rows), and the frequent communication stays on NVLink.
   - **GQA constraint:** 8 KV heads with TP = 8 means **one KV head per GPU**. TP can't usefully go beyond the number of KV heads without duplicating them, which is one reason TP stops at 8.
2. **Sequence parallelism alongside TP:** split the LayerNorm and residual activations along the sequence, so each TP GPU stores 1/8 of them too.
3. **FSDP or data parallelism across machines** on top: each TP group of 8 GPUs acts as one large "virtual GPU", and those groups are sharded or replicated.
4. **Optionally, pipeline parallelism** (e.g. PP = 4) to cut per-GPU memory further.
5. **Stability work starts to matter:** loss spikes, learning-rate tuning, rollback to checkpoints, and data quality.

### Step 4: 70B → 405B (full 4D parallelism and handling failures)

- **States: 6.5 TB**; bf16 weights alone are 810 GB, more than **ten 80 GB GPUs**.
- **One layer: about 3.2B parameters**, 6.4 GB in bf16.
- **Activations, even with checkpointing: 34 GB per sequence.**
- **Compute: 3.8e25 FLOPs**, about **31M H100-hours** (Meta's figure); roughly **2–3 months on 16,384 H100s**.

**What changes: "4D parallelism"** (from the Llama 3 paper, approximately):

```
16,384 GPUs = TP 8 × CP 1 (16 for long context) × PP 16 × DP 128
```

| Dimension | What it splits | Why it's needed at 405B | Where its GPUs sit |
|---|---|---|---|
| **TP = 8** | Each matrix multiply (heads / MLP columns) | A single layer is 6.4 GB plus huge activations | Within a machine (NVLink) |
| **CP** (1 → 16) | The **sequence** itself (ring attention) | During the **128K long-context phase**, one sequence's activations are too big even for TP = 8 | Within or near a machine |
| **PP = 16** | Groups of layers (about 8 per stage) | 810 GB of weights; spreads the layers over 16 machines | Across neighboring machines |
| **DP = 128** (FSDP-style) | The data; shards the optimizer state | Throughput: 128 replicas on different batches | Anywhere in the cluster |

**Problems that only appear here:**

| Problem | At 405B | How it's handled |
|---|---|---|
| **Failures** | Meta reported **466 job interruptions in a 54-day period**, mostly hardware (GPUs, GPU memory, network) | Frequent sharded checkpoints and fast automatic restart; over 90% effective training time |
| **Pipeline bubbles** | 16 stages leave GPUs idle | Interleaved schedules, many micro-batches |
| **The long-context phase** | Training extended from 8K to 128K at the end | Context parallelism and a gradual increase in length |
| **Power and synchronization** | 16K GPUs speeding up and slowing down together cause **power swings of tens of megawatts** | Coordinated with the data center's power infrastructure |
| **MFU** | About **38–43%** | Communication overlapped with compute; tuned parallelism layout |

### What gets added at each step

| Step | Trigger | Added technique |
|---|---|---|
| **1B** | 128K vocab makes logits huge; small batch per GPU | Fused/chunked cross-entropy, ZeRO-1/2, gradient accumulation |
| **1B → 8B** | States (128 GB) exceed one GPU | **FSDP → HSDP**, activation checkpointing (selective) |
| **8B → 70B** | Gathering 141 GB per step floods the network; layers get large | **TP = 8 + sequence parallelism**, then FSDP/DP across machines; maybe PP |
| **70B → 405B** | 810 GB of weights; 3.2B-parameter layers; 16K GPUs; 128K context | **4D: TP × CP × PP × DP**, fault tolerance, long-context phase |

Each step keeps everything from the one before. The 405B run still uses the baseline (bf16, Flash Attention, fused kernels), activation checkpointing and sharded optimizer state.

**Sources:** the Meta figures (GPU-hours, the 466 interruptions, the 4D layout, 38–43% MFU) are from memory of the Llama 3 paper ("The Llama 3 Herd of Models", 2024) and the model cards; check them there. The infrastructure section of that paper is the most detailed public account of a run at this scale.

---

## Beyond 100B: towards 1T

Most trillion-parameter models are **Mixture-of-Experts (MoE)**. Each MLP is replaced by many "expert" MLPs, and a small router sends each token to only a few of them. So the parameter count is huge while the compute per token stays near that of a much smaller model.

That adds a fourth dimension, **expert parallelism (EP)**: different experts live on different GPUs, and **all-to-all** communication sends each token to the GPUs holding its experts and brings the results back. New problems come with it: **load balancing** (keeping some experts from getting all the tokens) and the cost of all-to-all traffic.

---

## Learning path from here

1. **FSDP in depth:** work through all-gather and reduce-scatter for one layer, step by step. This is the idea everything after it builds on.
2. **Tensor parallelism with real shapes:** the column split and row split of the MLP, and why it needs one all-reduce.
3. **Hands-on:** swap DDP for FSDP in `train_gpt2.py` and scale to GPT-2 medium or large; then try DeepSpeed ZeRO stages 1–3; then read torchtitan or Megatron-LM.
4. **A multi-day run** on rented GPUs with checkpointing and resumption, the closest you can get to on-call experience.
