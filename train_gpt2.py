import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import cast

import torch
from torch.distributed import init_process_group, destroy_process_group, all_reduce, ReduceOp
import torch.nn as nn
from torch.nn import functional as F

from utils import DataLoaderLite, get_device
import os
from torch.nn.parallel import DistributedDataParallel as DDP

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class CausalSelfAttention(nn.Module):
    bias: torch.Tensor  # type hint for the buffer registered below

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

        self.n_head = config.n_head
        self.n_embd = config.n_embd

        self.register_buffer(
            "bias",
            torch.tril(
                torch.ones(config.block_size, config.block_size).view(
                    1, 1, config.block_size, config.block_size
                )
            ),
        )

    def forward(self, x):
        B, T, C = x.size()

        qkv = self.c_attn(x)  # (B,T,3C)
        q, k, v = qkv.split(self.n_embd, dim=2)  # (B,T,C), (B,T,C), (B,T,C)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B,T,nh,hs) -> (B,nh,T,hs)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B,T,nh,hs) -> (B,nh,T,hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B,T,nh,hs) -> (B,nh,T,hs)

        # att = q @ k.transpose(-2, -1) * (1.0 / math.sqrt(k.size(-1)))  # (B,nh,T,T)
        # att = att.masked_fill(
        #     self.bias[:, :, :T, :T] == 0, float("-inf")
        # )  # (B,nh,T,T), future positions -> -inf
        # att = F.softmax(att, dim=-1)  # (B,nh,T,T), each row sums to 1
        # y = att @ v  # (B,nh,T,T) * (B,nh,T,hs) -> (B,nh,T,hs)
        # Optimisation 3: Replaced the above line of code with flash attention

        y = F.scaled_dot_product_attention(q,k,v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)

        return y


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer: nn.ModuleDict = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        # final layer: 768-dim vector -> one score (logit) per vocab token
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight sharing scheme
        self.transformer["wte"].weight = self.lm_head.weight

        # init params
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, nn.Linear):
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std = std * ((2 * self.config.n_layer) ** -0.5)
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(self, idx, targets=None):
        B, T = idx.size()

        assert (
            T <= self.config.block_size
        ), "Cannot forward sequence of length {T}, block size is {B}"

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.transformer["wpe"](pos)
        tok_emb = self.transformer["wte"](idx)
        x = tok_emb + pos_emb

        for block in cast(nn.ModuleList, self.transformer["h"]):
            x = block(x)

        x = self.transformer["ln_f"](x)

        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            # I need to figure out this
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        from transformers import GPT2LMHeadModel

        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            "gpt2": dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M params
            "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),  # 774M params
            "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M params
        }[model_type]
        config_args["vocab_size"] = 50257  # always 50257 for GPT model checkpoints
        config_args["block_size"] = 1024  # always 1024 for GPT model checkpoints

        # create a from-scratch initialized model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        # discard the causal mask buffer, it is not a parameter
        sd_keys = [k for k in sd_keys if not k.endswith(".attn.bias")]

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [
            k for k in sd_keys_hf if not k.endswith(".attn.masked_bias")
        ]  # buffer
        sd_keys_hf = [
            k for k in sd_keys_hf if not k.endswith(".attn.bias")
        ]  # mask buffer
        transposed = [
            "attn.c_attn.weight",
            "attn.c_proj.weight",
            "mlp.c_fc.weight",
            "mlp.c_proj.weight",
        ]
        # the openai checkpoints use a "Conv1D" module, but we use a vanilla nn.Linear,
        # so these weights are stored as (in, out) and must be transposed to (out, in)
        assert len(sd_keys_hf) == len(
            sd_keys
        ), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        """AdamW with weight decay on 2-D params only, fused on CUDA."""
        # all parameters that require gradients
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}

        # 2-D and above (matmul weights, embeddings) get weight decay;
        # 1-D (biases, LayerNorm weights and biases) don't
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay = sum(p.numel() for p in decay_params)
        num_nodecay = sum(p.numel() for p in nodecay_params)
        print(f"decayed tensors: {len(decay_params)}, with {num_decay:,} parameters")
        print(f"non-decayed tensors: {len(nodecay_params)}, with {num_nodecay:,} parameters")

        # fused AdamW: one GPU kernel for the whole update (CUDA only)
        use_fused = device_type == "cuda"
        print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused
        )
        return optimizer


# -----------------------------------------------------------------------------
# Training configuration
# Inputs are chosen; everything below them is derived.

total_tokens = 1_000_000_000  # token budget: 1B tokens of FineWeb-Edu (one pass over 10 shards)
total_batch_size = 524_288    # global batch in tokens per optimizer step (2**19, GPT-3 for 125M)
T = 1024                      # sequence length (GPT-2 block_size)
warmup_frac = 0.0375          # warmup as a fraction of the run (715 / 19073 in the video)
max_lr = 6e-4
min_lr = max_lr * 0.1

max_steps = total_tokens // total_batch_size     # 1907
warmup_steps = round(warmup_frac * max_steps)    # 72

eval_interval = 100   # validation every 100 steps and on the last step (21 evaluations)
val_loss_steps = 20   # val batches per rank per evaluation: 20 x 64 x 1024 = 1.3M tokens on 1 GPU

ckpt_interval = 500
assert ckpt_interval%eval_interval==0, "save right after a validation, so each checkpoint has the validation loss as well"

# Learning rate schedule: linear warmup, then cosine decay to min_lr


def get_lr(it: int) -> float:
    # it is 0-based
    if it < warmup_steps:  # linear warmup: 0 -> max_lr
        return (it + 1) * max_lr / warmup_steps
    if it > max_steps:  # after the schedule: hold at min_lr
        return min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)  # 0 -> 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0
    return min_lr + coeff * (max_lr - min_lr)

def save_checkpoint(path, raw_model, optimizer,step, train_loader_state,val_loss, val_step, settings):
    checkpoint = {
        "model": raw_model.state_dict(),
        "optimiser": optimizer.state_dict(),
        "step": step,
        "config": asdict(raw_model.config),
        "settings": settings,
        "train_loader": train_loader_state,
        "val_loss": val_loss,
        "val_step": val_step,
        "rng": {
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        },
    }

    tmp=path+".tmp"
    torch.save(checkpoint,tmp)
    os.replace(tmp,path)


def find_latest_checkpoint(log_dir: str) -> str:
    """Newest model_*.pt in log_dir; zero-padded names sort by step."""
    if not os.path.isdir(log_dir):
        raise FileNotFoundError(f"log dir {log_dir} does not exist")
    ckpts = sorted(f for f in os.listdir(log_dir) if f.startswith("model_") and f.endswith(".pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints (model_*.pt) in {log_dir}")
    return os.path.join(log_dir, ckpts[-1])


def append_log(path: str, record: dict):
    """Append one JSON record as a line, then close, so it is on disk at once."""
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def syncronize_device(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# -----------------------------------------------------------------------------
# Training building blocks


@dataclass
class Dist:
    """Who this process is: set from torchrun's env vars, or single-process defaults."""
    ddp: bool
    rank: int
    local_rank: int
    world_size: int
    device: str       # where tensors go, e.g. "cuda:3"
    device_type: str  # what kind of device, e.g. "cuda" (autocast, fused, sync)
    master: bool      # rank 0: prints, logs and saves


def parse_args():
    parser = argparse.ArgumentParser(description="Train GPT-2 (124M)")
    parser.add_argument("--micro_batch", type=int, default=64,
                        help="sequences per forward/backward (B); 64 is the largest that fits an A100 80GB")
    parser.add_argument("--stop_after", type=int, default=None,
                        help="stop after this many steps (for tests); the LR schedule still uses max_steps")
    parser.add_argument("--log_dir", default="log",
                        help="folder for this run's log.txt and checkpoints")
    parser.add_argument("--resume", default=None,
                        help="checkpoint to continue from: a path, or 'latest' for the newest in --log_dir")
    return parser.parse_args()


def setup_distributed() -> Dist:
    """torchrun sets RANK / LOCAL_RANK / WORLD_SIZE; plain python doesn't."""
    if int(os.environ.get("RANK", -1)) != -1:
        init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
        return Dist(True, rank, local_rank, world_size, device, "cuda", rank == 0)
    device = get_device()
    return Dist(False, 0, 0, 1, device, device.split(":")[0], True)


def load_checkpoint(resume: str | None, log_dir: str, device: str):
    """Return (checkpoint, path), or (None, None) for a fresh run."""
    if resume is None:
        return None, None
    path = find_latest_checkpoint(log_dir) if resume == "latest" else resume
    return torch.load(path, map_location=device, weights_only=True), path


def build_model(checkpoint, dist: Dist):
    """Return (raw_model, model): weights go into the plain model before compile/DDP wrap it."""
    # optimisation 5: vocab_size rounded up to a multiple of 128
    config = GPTConfig(**checkpoint["config"]) if checkpoint else GPTConfig(vocab_size=50304)
    raw_model = GPT(config)
    raw_model.to(dist.device)
    if checkpoint:
        raw_model.load_state_dict(checkpoint["model"])  # plain model: no _orig_mod. / module. prefixes
    model = torch.compile(raw_model)  # optimisation 1
    if dist.ddp:
        model = DDP(model, device_ids=[dist.local_rank])
    return raw_model, model


def build_optimizer(raw_model, checkpoint, dist: Dist):
    optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=max_lr, device_type=dist.device_type)
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimiser"])  # same two param groups, same order
    return optimizer


def make_run_settings(B: int, world_size: int, grad_accum_steps: int) -> dict:
    """One settings dict, recorded in the log and in every checkpoint."""
    return {
        "total_tokens": total_tokens, "total_batch_size": total_batch_size,
        "B": B, "T": T, "world_size": world_size, "grad_accum_steps": grad_accum_steps,
        "max_steps": max_steps, "warmup_steps": warmup_steps, "max_lr": max_lr, "min_lr": min_lr,
        "eval_interval": eval_interval, "val_loss_steps": val_loss_steps, "ckpt_interval": ckpt_interval,
    }


# a resumed run must continue the same schedule; B and world_size may differ
MUST_MATCH = ["total_tokens", "total_batch_size", "T", "max_steps", "warmup_steps", "max_lr", "min_lr"]


def check_schedule(checkpoint, run_settings: dict, ckpt_path: str):
    saved = checkpoint["settings"]
    diffs = {k: (saved[k], run_settings[k]) for k in MUST_MATCH if saved[k] != run_settings[k]}
    assert not diffs, f"checkpoint {ckpt_path} has a different schedule (saved, now): {diffs}"


def prepare_log(log_file: str, checkpoint, start_step: int, run_settings: dict, ckpt_path):
    """Fresh run: empty the log and write the config. Resume: keep what came before start_step."""
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
    if checkpoint and os.path.exists(log_file):
        # keep records before start_step, and the ckpt record at start_step; the rest is redone
        with open(log_file) as f:
            records = [json.loads(line) for line in f]
        keep = [r for r in records
                if "step" not in r or r["step"] < start_step
                or (r["type"] == "ckpt" and r["step"] == start_step)]
        with open(log_file, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in keep)
    else:
        open(log_file, "w").close()  # fresh run
        append_log(log_file, {"type": "config", **run_settings})
    if checkpoint:
        append_log(log_file, {"type": "resume", "step": start_step, "from": ckpt_path, **run_settings})


def restore_rng(checkpoint, device_type: str):
    torch.set_rng_state(checkpoint["rng"]["cpu"].cpu())  # map_location put it on the GPU
    if device_type == "cuda" and checkpoint["rng"]["cuda"] is not None:
        torch.cuda.set_rng_state(checkpoint["rng"]["cuda"].cpu())


@torch.no_grad()
def evaluate(model, val_loader, dist: Dist) -> float:
    """Mean loss over val_loss_steps fixed val batches (reset each time), averaged across ranks."""
    model.eval()
    val_loader.reset()
    val_loss_accum = torch.zeros((), device=dist.device)
    for _ in range(val_loss_steps):
        x, y = val_loader.next_batch()
        x, y = x.to(dist.device), y.to(dist.device)
        with torch.autocast(device_type=dist.device_type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        val_loss_accum += loss.detach() / val_loss_steps  # a mean over the batches
    if dist.ddp:
        all_reduce(val_loss_accum, op=ReduceOp.AVG)  # a mean over the ranks
    model.train()
    return val_loss_accum.item()


def train_step(model, optimizer, train_loader, step: int, grad_accum_steps: int, dist: Dist) -> dict:
    """One optimizer step over total_batch_size tokens; returns its metrics."""
    t0 = time.time()
    optimizer.zero_grad()
    loss_accum = torch.zeros((), device=dist.device)
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch()
        x, y = x.to(dist.device), y.to(dist.device)
        with torch.autocast(device_type=dist.device_type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss = loss / grad_accum_steps  # keep the accumulated gradient a mean
        loss_accum += loss.detach()
        if dist.ddp:
            # only all-reduce gradients on the last micro-step
            model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
        loss.backward()
    if dist.ddp:
        all_reduce(loss_accum, op=ReduceOp.AVG)  # for logging

    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    optimizer.step()
    syncronize_device(dist.device_type)

    dt = time.time() - t0
    tokens = train_loader.B * train_loader.T * grad_accum_steps * dist.world_size
    return {"loss": loss_accum.item(), "lr": lr, "norm": norm.item(),
            "dt_ms": dt * 1000, "tok_per_sec": tokens / dt}


# -----------------------------------------------------------------------------
# Training:  python train_gpt2.py [--resume latest]


def main():
    args = parse_args()
    dist = setup_distributed()

    # Optimisation 2: TF32 for float32 matmuls (set before compiling)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(1337)
    if dist.device_type == "cuda":
        torch.cuda.manual_seed(1337)
    if dist.master:
        print(f"using device_type: {dist.device_type}")

    # ---- checkpoint (resume) first, so start_step is known everywhere below ----
    checkpoint, ckpt_path = load_checkpoint(args.resume, args.log_dir, dist.device)
    start_step = checkpoint["step"] if checkpoint else 0
    if checkpoint and dist.master:
        print(f"resuming from {ckpt_path} at step {start_step}")

    raw_model, model = build_model(checkpoint, dist)
    optimizer = build_optimizer(raw_model, checkpoint, dist)

    # ---- batch layout ----
    B = args.micro_batch
    assert total_batch_size % (B * T * dist.world_size) == 0, "total_batch_size must be divisible by B * T * world_size"
    grad_accum_steps = total_batch_size // (B * T * dist.world_size)  # 524288 / (64 * 1024 * 1) = 8
    run_settings = make_run_settings(B, dist.world_size, grad_accum_steps)
    if checkpoint:
        check_schedule(checkpoint, run_settings, ckpt_path)
    if dist.master:
        print(f"token budget: {total_tokens:,}")
        print(f"total desired batch size: {total_batch_size:,} tokens")
        print(f"=> micro batch size: {B}, sequence length: {T}, data parallel: {dist.world_size}")
        print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")
        print(f"=> max_steps: {max_steps} ({max_steps * total_batch_size:,} tokens), warmup_steps: {warmup_steps}")

    # ---- log: rank 0 only, one JSON record per line ----
    log_file = os.path.join(args.log_dir, "log.txt")
    if dist.master:
        prepare_log(log_file, checkpoint, start_step, run_settings, ckpt_path)
        print(f"logging to {log_file}")

    # ---- data ----
    train_loader = DataLoaderLite(B, T, dist.rank, dist.world_size, split="train")
    val_loader = DataLoaderLite(B, T, dist.rank, dist.world_size, split="val")
    if checkpoint:
        train_loader.load_state(checkpoint["train_loader"])
        restore_rng(checkpoint, dist.device_type)

    last_val = (checkpoint["val_loss"], checkpoint["val_step"]) if checkpoint else (None, None)

    def checkpoint_now(step: int):
        """Rank 0: save after `step` completed updates, and log it."""
        if not dist.master:
            return
        path = os.path.join(args.log_dir, f"model_{step:05d}.pt")
        save_checkpoint(path, raw_model, optimizer, step, train_loader.state(), *last_val, run_settings)
        append_log(log_file, {"type": "ckpt", "step": step, "path": path})
        print(f"saved checkpoint {path}")

    # ---- the loop: validate (and maybe save), then train ----
    steps_done = start_step  # optimizer steps completed
    for step in range(start_step, max_steps):
        if args.stop_after is not None and step >= args.stop_after:
            break

        if step % eval_interval == 0 or step == max_steps - 1:
            last_val = (evaluate(model, val_loader, dist), step)
            if dist.master:
                print(f"step {step:4d} | val loss {last_val[0]:.4f}")
                append_log(log_file, {"type": "val", "step": step, "val_loss": last_val[0]})
            # checkpoint after `step` completed updates; don't re-save the starting checkpoint
            if step > start_step and step % ckpt_interval == 0:
                checkpoint_now(step)

        m = train_step(model, optimizer, train_loader, step, grad_accum_steps, dist)
        if dist.master:
            # peak GPU memory used so far by this process
            mem = f" | peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB" if dist.device_type == "cuda" else ""
            print(f"step {step:4d} | loss {m['loss']:.6f} | lr {m['lr']:.4e} | norm {m['norm']:.4f} "
                  f"| dt {m['dt_ms']:.2f}ms | tok/sec {m['tok_per_sec']:.2f}{mem}")
            append_log(log_file, {"type": "train", "step": step, "loss": m["loss"], "lr": m["lr"],
                                  "norm": m["norm"], "dt_ms": round(m["dt_ms"], 2),
                                  "tok_per_sec": round(m["tok_per_sec"])})
        steps_done = step + 1  # counts only completed updates

    # ---- final checkpoint: all completed updates ----
    if steps_done > start_step:
        checkpoint_now(steps_done)

    if dist.ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
