# GPT-2 reproduction: optimization notes

Notes from Karpathy's "Let's reproduce GPT-2 (124M)". Timestamps are approximate.

- **Section 2** makes each training step **faster** on the hardware.
- **Section 3** makes training itself **stable and efficient**: the optimizer, learning rate, batch size and multi-GPU setup, then the dataset, evaluation and checkpointing for the real run.
- **Section 4** is the results of the full run, and what Karpathy learned from them.

---

## Section 2: hardware optimizations

The ms/step figures are Karpathy's, on an A100 with B=16, T=1024.

| # | Optimization | Code | What it does | ms/step | On a T4 |
|---|---|---|---|---|---|
| 0 | Baseline | fp32 | Everything in 32-bit float | ~1000 | Runs |
| 1 | TF32 matmuls | `torch.set_float32_matmul_precision("high")` | Matrix multiplies use TensorFloat-32 on the tensor cores: fp32 range, lower precision. Tensors in memory stay fp32. | ~333 | ✗ needs Ampere or newer |
| 2 | bf16 mixed precision | `with torch.autocast(device_type="cuda", dtype=torch.bfloat16):` | Matmuls and activations run in bfloat16; precision-sensitive ops (softmax, LayerNorm) stay fp32. Half the memory traffic. | ~300 | ✗ use `float16` + `GradScaler` instead |
| 3 | `torch.compile` | `model = torch.compile(model)` | Removes Python overhead and **fuses** ops, so intermediate results stay on-chip instead of round-tripping through GPU memory | ~130 | ✓ |
| 4 | Flash Attention | `F.scaled_dot_product_attention(q, k, v, is_causal=True)` | Tiled attention with an online softmax. The `(T, T)` score matrix never goes to GPU memory. More arithmetic, much less memory traffic. | ~96 | ◐ falls back to memory-efficient attention |
| 5 | "Nice numbers" | `vocab_size = 50304` | Rounds the vocab up to a multiple of 128 so GPU kernels work on fully aligned blocks | ~93 | ✓ |

The main lesson of Section 2: **most GPU time goes to moving data in memory, not to arithmetic.** Almost every speedup here reduces memory traffic.

---

## Section 3: algorithmic optimizations

### 1. AdamW hyperparameters (~2:15)

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), eps=1e-8)
```

**What:** GPT-3's settings, since the GPT-2 paper doesn't give its own.

**Why:** AdamW keeps two running averages for each parameter.

- **β₁ = 0.9 (momentum):** a running average of the gradients. This smooths the noise between batches, so each step follows the average direction.
- **β₂ = 0.95 (second moment):** a running average of the *squared* gradients. Each parameter's step is divided by roughly √(that average), so parameters with large, noisy gradients take smaller steps and those with small gradients take larger ones. PyTorch's default of 0.999 remembers about 1000 steps; 0.95 remembers about 20, so it **adapts faster** when gradient sizes shift. This helps stability in large transformers.
- **eps = 1e-8:** avoids dividing by zero when the second moment is tiny.

### 2. Gradient clipping (~2:16)

```python
norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # after backward(), before step()
```

**What:** if the total gradient norm (all gradients treated as one long vector) is above 1.0, scale every gradient down so the norm is exactly 1.0.

**Why:** an unusual batch can produce a huge gradient, and one huge update can wreck weights learned over thousands of steps. Clipping caps the **size** of the update but keeps its **direction**. Print `norm` each step: a stable or slowly falling norm is healthy, and sudden spikes signal instability.

### 3. Learning rate schedule: warmup + cosine decay (~2:21)

```python
max_lr = 6e-4
min_lr = max_lr * 0.1

def get_lr(it):
    if it < warmup_steps:                                  # 1) linear warmup
        return max_lr * (it + 1) / warmup_steps
    if it > max_steps:                                     # 3) floor
        return min_lr
    ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))        # goes from 1 to 0
    return min_lr + coeff * (max_lr - min_lr)              # 2) cosine decay

for g in optimizer.param_groups:
    g["lr"] = get_lr(step)
```

**Why warmup:** at the start the weights are random, and Adam's running averages are empty and unreliable. Large steps then can push the model somewhere it never recovers from. Ramping the learning rate up from near 0 gives those averages time to settle.

**Why cosine decay:** early on you want **large steps** to move quickly toward good regions. Later you're close to a minimum, and large steps just bounce around it, so you want **small steps** to settle. The cosine curve stays high for a while, comes down smoothly, and levels off at the end.

### 4. Batch size schedule (~2:26), skipped

GPT-3 starts with a small batch and grows it. Karpathy **doesn't implement it**. His reasoning: early in training the gradient mostly says simple things such as "stop predicting rare tokens", which any batch shows, so a large batch wastes compute. It complicates the arithmetic, and the gain is small.

### 5. Weight decay, only on 2-D parameters (~2:27)

```python
params   = [p for p in model.parameters() if p.requires_grad]
decay    = [p for p in params if p.dim() >= 2]   # matmul weights and embeddings
no_decay = [p for p in params if p.dim() < 2]    # biases and LayerNorm gains/biases
optim_groups = [
    {"params": decay, "weight_decay": 0.1},
    {"params": no_decay, "weight_decay": 0.0},
]
```

**What:** at every step, shrink each weight a little toward 0 (`w -= lr · 0.1 · w`). AdamW applies this separately from the gradient step; that separation is the "W" in AdamW.

**Why:** it's **regularization**. It discourages any single weight from becoming very large, so the model has to spread information across many weights instead of relying on a few big ones, which tends to generalize better.

**Why only 2-D:** matrices and embeddings are where the model's capacity is. Biases and LayerNorm parameters are 1-D scale and shift values; shrinking them toward 0 doesn't regularize anything useful, and it can damage normalization (a LayerNorm gain of 0 erases its output).

### 6. Fused AdamW (~2:30)

```python
import inspect
use_fused = "fused" in inspect.signature(torch.optim.AdamW).parameters and device == "cuda"
optimizer = torch.optim.AdamW(optim_groups, lr=6e-4, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
```

**What:** the standard AdamW loops over parameter tensors and launches several small GPU kernels for each one. The fused version updates **all parameters in a single kernel**.

**Why:** it's the same idea as kernel fusion in `torch.compile`: fewer kernel launches and fewer round trips to GPU memory. It's purely a speedup; the math is identical.

### 7. Gradient accumulation (~2:34)

```python
total_batch_size = 524288                         # 2**19 ≈ 0.5M tokens, GPT-3 Small's batch size
B, T = 16, 1024
grad_accum_steps = total_batch_size // (B * T)    # = 32

optimizer.zero_grad()
loss_accum = 0.0
for micro_step in range(grad_accum_steps):
    x, y = train_loader.next_batch()
    x, y = x.to(device), y.to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, loss = model(x, y)
    loss = loss / grad_accum_steps                # ← important
    loss_accum += loss.detach()
    loss.backward()                               # gradients add up across micro-batches
norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

**What:** simulates a 0.5M-token batch on a GPU that only fits 16K tokens at a time. It runs 32 small forward and backward passes, lets the gradients **add up** (`backward()` does `+=` into `.grad`), then makes **one** update.

**Why the batch size matters:** a larger batch gives a less noisy estimate of the true gradient, and GPT-3's tuned hyperparameters assume this batch size.

**Why divide by `grad_accum_steps`:** `cross_entropy` returns the **mean** loss over its micro-batch. Adding 32 of those gradients without dividing gives the gradient of a **sum** of 32 means, which is 32 times too large. Dividing each micro-loss by 32 makes the total equal the mean over all 0.5M tokens, which is what a single big batch would compute.

### 8. Distributed Data Parallel, DDP (~2:47)

```python
# launch: torchrun --standalone --nproc_per_node=8 train_gpt2.py
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

init_process_group(backend="nccl")
ddp_rank       = int(os.environ["RANK"])         # this process's id, 0..7
ddp_local_rank = int(os.environ["LOCAL_RANK"])   # which GPU on this machine
ddp_world_size = int(os.environ["WORLD_SIZE"])   # 8
master_process = ddp_rank == 0                   # only rank 0 prints, logs and saves

model = DDP(model, device_ids=[ddp_local_rank])
grad_accum_steps = total_batch_size // (B * T * ddp_world_size)   # 32 / 8 = 4

# inside the micro-step loop: only sync gradients on the last micro-step
model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)

# after the loop: average the loss across ranks, for logging only
dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
```

**What:** 8 GPUs each run their **own copy** of the model on **different data**. After `backward()`, DDP **all-reduces** the gradients: it averages them across the 8 GPUs, so every copy takes the identical step and the copies stay in sync.

**Why it's built like this:**

- **Each rank needs different data:** the data loader starts each process at a different offset (`rank · B · T`) and moves forward by `B · T · world_size`, so no two GPUs see the same tokens.
- **Sync only on the last micro-step:** averaging gradients is expensive network traffic. During accumulation you only need the final sum, so skipping the sync on the earlier micro-steps saves communication.
- **`master_process`:** without it, all 8 processes print, log and save, and you'd see everything 8 times.
- **`dist.all_reduce(loss_accum)`:** each rank only knows its own loss, so this averages the losses for the printed line. It doesn't affect training.
- **Effect:** about 8 times the throughput, with the same math as the single-GPU version.

### 9. The dataset: FineWeb-Edu, 10B tokens (~3:10)

**What:** GPT-2 trained on WebText and GPT-3 on a filtered Common Crawl mix, and neither was released. Karpathy uses **FineWeb-Edu** (Hugging Face): web pages filtered by a classifier for educational quality. He uses the **`sample-10BT`** subset, about 10B GPT-2 tokens.

**Why:** the model can only be as good as its data. Filtering for educational content gives more signal per token, which matters when you're training on far fewer tokens than the original models.

### 10. Pre-tokenized shards (~3:13)

```python
# fineweb.py (run once, ahead of time)
eot = enc._special_tokens["<|endoftext|>"]       # 50256, separates documents
tokens = [eot] + enc.encode_ordinary(doc["text"])
tokens_np = np.array(tokens, dtype=np.uint16)    # every GPT-2 token id is < 65536
# ...pack into 100M-token shards: edufineweb_val_000000.npy, edufineweb_train_000001.npy, ...
```

**What:** tokenize the whole dataset **once**, using all CPU cores (`multiprocessing.Pool`), and save it as about 100 files of 100M tokens each. The **first shard is the validation set**; the rest are training data.

**Why:**

- **Tokenizing while training would slow every step.** Doing it once ahead of time means training only reads numbers from disk.
- **`uint16` halves the disk space and memory** compared with int32. The vocab (50257) fits under 65536, so nothing is lost. The loader converts to `torch.long` when it builds a batch.
- **`<|endoftext|>` at the start of every document** tells the model where one document ends and the next begins, so it learns not to carry context across unrelated pages.
- **Shards** let the loader stream data: it holds only one 100M-token shard in memory at a time, not all 10B.

### 11. Shard-aware data loader (~3:16)

```python
class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, split):
        self.shards = sorted(f for f in os.listdir(data_root) if split in f)
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank     # each rank starts at its own offset

    def next_batch(self):
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x, y = buf[:-1].view(B, T), buf[1:].view(B, T)                 # y is x shifted by one token
        self.current_position += B * T * self.num_processes               # skip past the other ranks' slices
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)   # move to the next shard
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = B * T * self.process_rank
        return x, y
```

**What:** the same loader as before, extended to walk through the shards in order, with a `split` argument (`"train"` or `"val"`) and a `reset()` method.

**Why:** with DDP, each rank needs different tokens. The `process_rank` offset and the `num_processes` stride interleave the ranks so they never overlap. `reset()` lets the validation loader start from the same place every time it's evaluated, so validation losses are comparable over time.

### 12. Step counts for 10B tokens (~3:18)

```python
max_steps    = 19073   # 10e9 tokens / 524288 tokens per step ≈ 1 epoch
warmup_steps = 715     # GPT-3 warms up over 375M tokens: 375e6 / 524288 ≈ 715
```

**Why:** the schedule is defined in **tokens**, not steps. Converting GPT-3's token counts into steps at a 0.5M-token batch gives these numbers. Karpathy also notes that GPT-3's warmup is generous, and a shorter one would probably work fine.

### 13. Validation loss (~3:23)

```python
if step % 250 == 0 or last_step:
    model.eval()
    val_loader.reset()
    with torch.no_grad():
        val_loss_accum = 0.0
        for _ in range(20):                             # 20 batches of validation data
            x, y = val_loader.next_batch()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, loss = model(x, y)
            val_loss_accum += (loss / 20).detach()
    if ddp:
        dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
    model.train()
```

**What:** every 250 steps, measure the loss on the validation shard, which the model never trains on.

**Why:** training loss is measured on data the model is learning from, so it can keep falling even when the model is just **memorizing**. Validation loss measures how well the model handles **new** text. If training loss falls while validation loss rises, the model is overfitting. With one pass over 10B tokens, overfitting is unlikely, but this is the standard check, and it's the number to compare between runs.

- **`model.eval()` / `model.train()`:** switch off training-only behavior during evaluation. GPT-2 has no dropout here, so it changes nothing yet, but it's the correct habit.
- **`torch.no_grad()`:** don't build the computation graph, which saves memory and time, since no `backward()` follows.

### 14. Sampling during training (~3:26)

```python
sample_rng = torch.Generator(device=device)
sample_rng.manual_seed(42 + ddp_rank)                   # different samples on each rank
# ...
probs = F.softmax(logits[:, -1, :], dim=-1)
topk_probs, topk_indices = torch.topk(probs, 50, dim=-1) # keep only the 50 most likely tokens
ix = torch.multinomial(topk_probs, 1, generator=sample_rng)
```

**What:** every 250 steps, generate a few sentences from the prompt "Hello, I'm a language model," and print them.

**Why:**

- It's a quick visual check: early on the output is gibberish, then real words appear, then grammar, then sentences that make some sense.
- **Top-k (50):** only sample from the 50 most likely tokens, so rare, low-probability tokens don't derail the sentence.
- **Its own generator:** sampling uses a separate random-number generator, so generating text doesn't change the random state used for training. Seeding it with `42 + rank` makes each GPU produce different samples.
- He hit a problem where `torch.compile` broke generation, so he made compilation switchable (`use_compile`) and turned it off while evaluating and sampling.

### 15. HellaSwag evaluation (~3:28)

```python
# For each question: 1 context + 4 candidate endings → 4 sequences, shape (4, T)
logits, _ = model(tokens)                                   # (4, T, vocab)
losses = F.cross_entropy(shifted_logits, shifted_tokens, reduction="none")
avg_loss = (losses * mask).sum(dim=1) / mask.sum(dim=1)    # average loss over the ENDING tokens only
pred = avg_loss.argmin().item()                             # the ending the model finds most likely
```

**What:** HellaSwag gives a sentence beginning and 4 possible endings; one is correct and three are plausible-sounding but wrong. The model "chooses" the ending with the **lowest average loss**, meaning the one it finds most likely. Accuracy is the fraction of questions it gets right. Random guessing scores 25%.

**Why this method:** a small model can't answer "A, B, C or D" in text form. But it can say how likely each continuation is, so you compare the losses instead. This is a fair way to evaluate a small base model.

**Why the mask:** the context is the same for all 4 options, so only the tokens of the **ending** should count. The mask zeroes out the context tokens and the padding.

**Why HellaSwag:** it's a standard benchmark with published scores for GPT-2 (124M) and GPT-3 (124M), so you can compare against OpenAI's models directly. It also improves smoothly as models get better, which makes it a good progress tracker even for small models.

### 16. Checkpointing (~3:40)

```python
checkpoint = {
    "model": raw_model.state_dict(),
    "config": raw_model.config,
    "step": step,
    "val_loss": val_loss_accum.item(),
}
torch.save(checkpoint, f"log/model_{step:05d}.pt")
```

**What:** save the model's weights every few thousand steps.

**Why:** a long run can crash or be interrupted, and you'll want to evaluate or sample from the model afterwards. To **resume** training exactly where it stopped, you'd also need to save the optimizer's state (`optimizer.state_dict()`, which holds Adam's running averages) and the data loader's position. Karpathy mentions this but doesn't implement it.

`raw_model` is the model **without** the DDP wrapper (`model.module`), so the saved names don't start with `module.`.

---

## Section 4: results and lessons (~3:43)

| Result | Number |
|---|---|
| Training time | About 1.7 hours on 8×A100 for 10B tokens |
| Our model, HellaSwag | Passes GPT-2 124M's ~29.4% after 10B tokens; GPT-2 trained on ~100B |
| GPT-3 124M, HellaSwag | ~33.7%, trained on 300B tokens |
| 40B-token run (4 epochs) | Nearly reaches GPT-3 124M's score |

**Lessons he draws:**

| Observation | Explanation |
|---|---|
| **We beat GPT-2 with about 10× fewer tokens** | Better data (FineWeb-Edu is filtered for quality) and the GPT-3 hyperparameters. GPT-2's WebText may also have had a different mix, so it isn't a perfectly fair comparison. |
| **Data overlap is possible** | Some HellaSwag-like text may appear on the web, so the scores could be slightly flattering. FineWeb-Edu's educational focus suits this benchmark. |
| **A repeating pattern in the loss over 4 epochs** | The data was read in exactly the same order every epoch, so the model saw the same sequence of documents each time. **Fix:** shuffle the document order within each shard and the shard order in each epoch. |
| **A 3× higher learning rate trains faster** | GPT-3's learning rate is conservative for this small model. `max_lr = 1.8e-3` worked better in his tests. |
| **Sequence length** | GPT-3 used T=2048; he kept GPT-2's 1024. Longer context is a possible improvement. |
| **llm.c** | His C/CUDA version of the same training is faster than the PyTorch one, as a reference for how fast this can go. |

---

## Section 3 (continued): summary of the training setup

| # | Topic | Main idea |
|---|---|---|
| 9 | FineWeb-Edu 10B | Quality-filtered web data; better data means fewer tokens needed |
| 10 | Pre-tokenized shards | Tokenize once; `uint16`; `<|endoftext|>` between documents; stream 100M tokens at a time |
| 11 | Shard-aware loader | Walk through the shards; each rank gets its own interleaved slice; `reset()` for validation |
| 12 | Step counts | The schedule is in tokens: 10B / 0.5M = 19073 steps, 375M / 0.5M = 715 warmup |
| 13 | Validation loss | Loss on unseen data shows generalization, not memorization |
| 14 | Sampling | A visual progress check; top-k 50; separate RNG so training isn't affected |
| 15 | HellaSwag | Pick the ending with the lowest loss; compare directly with GPT-2 and GPT-3 |
| 16 | Checkpointing | Save weights to evaluate later; add optimizer state to resume |

---

## Summary

| # | Optimization | Main idea |
|---|---|---|
| 1 | AdamW β₂=0.95, eps 1e-8 | A shorter memory of gradient sizes, so it adapts faster and is more stable |
| 2 | Gradient clipping at 1.0 | Caps the update size, keeps its direction; protects against bad batches |
| 3 | Warmup + cosine LR | Small steps while the optimizer settles, large steps to make progress, small steps to settle at the end |
| 4 | Batch size schedule | Skipped: little gain for the added complexity |
| 5 | Weight decay 0.1 on 2-D only | Regularize the matrices; leave biases and normalization parameters alone |
| 6 | Fused AdamW | One GPU kernel for the whole update, so it's faster with identical math |
| 7 | Gradient accumulation | A 0.5M-token batch on a small GPU; divide the loss to keep it a mean |
| 8 | DDP | N GPUs on different data, gradients averaged, so N times the throughput with the same math |

**On a single T4:** 1–3, 5, 6 and 7 all apply. 8 needs multiple GPUs. With B=16 and T=1024 the T4 needs 32 micro-steps per update, so each optimizer step is slow; that's the cost of reproducing GPT-2's batch size on a small GPU.
