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

from utils import DataLoaderLite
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
# Training:  python train_gpt2.py

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GPT-2 (124M)")
    parser.add_argument("--micro_batch", type=int, default=64,
                        help="sequences per forward/backward (B); 64 is the largest that fits an A100 80GB")
    parser.add_argument("--stop_after", type=int, default=None,
                        help="stop after this many steps (for tests); the LR schedule still uses max_steps")
    parser.add_argument("--log_dir", default="log",
                        help="folder for this run's log.txt and checkpoints")
    parser.add_argument("--resume", default=None,
                        help="checkpoint to continue from: a path, or 'latest' for the newest in --log_dir")
    args = parser.parse_args()

    ddp = int(os.environ.get("RANK",-1))!=-1

    if ddp:
        init_process_group(backend="nccl")
        ddp_rank = int(os.environ.get("RANK"))
        ddp_local_rank=int(os.environ.get("LOCAL_RANK"))
        ddp_world_size= int(os.environ.get("WORLD_SIZE"))
        device=f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0

    else:
        from utils import get_device
        
        ddp_rank=0
        ddp_local_rank=0
        ddp_world_size = 1
        master_process = True
        device=get_device()

    device_type = device.split(":")[0]

    # Optimisation 2: TF32 for float32 matmuls (set before compiling)
    torch.set_float32_matmul_precision("high")

    if master_process:
        print(f"using device_type: {device_type}")

    torch.manual_seed(1337)
    if device_type == "cuda":
        torch.cuda.manual_seed(1337)

    # ---- resume: load the checkpoint first, so start_step is known everywhere below ----
    checkpoint, ckpt_path = None, None
    if args.resume is not None:
        ckpt_path = find_latest_checkpoint(args.log_dir) if args.resume == "latest" else args.resume
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        if master_process:
            print(f"resuming from {ckpt_path} at step {checkpoint['step']}")
    start_step = checkpoint["step"] if checkpoint else 0

    # optimisation 5: vocab_size rounded up to a multiple of 128
    model_config = GPTConfig(**checkpoint["config"]) if checkpoint else GPTConfig(vocab_size=50304)
    model = GPT(model_config)
    model.to(device)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])  # plain model: no _orig_mod. / module. prefixes
    raw_model = model
    # Optimisation 1
    model = torch.compile(model)
    if ddp:
        model=DDP(model,device_ids=[ddp_local_rank])

    optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device_type=device_type)
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimiser"])  # same two param groups, same order

    B = args.micro_batch

    assert total_batch_size % (B * T* ddp_world_size) == 0, "total_batch_size must be divisible by B * T * ddp_world_size"
    grad_accum_steps = total_batch_size // (B * T * ddp_world_size)  # 524288 / (64 * 1024 * 1) = 8
    
    if master_process:
        print(f"token budget: {total_tokens:,}")
        print(f"total desired batch size: {total_batch_size:,} tokens")
        print(f"=> micro batch size: {B}, sequence length: {T}, data parallel: {ddp_world_size}")
        print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")
        print(f"=> max_steps: {max_steps} ({max_steps * total_batch_size:,} tokens), warmup_steps: {warmup_steps}")

    # one settings dict, recorded in the log and in every checkpoint
    run_settings = {
        "total_tokens": total_tokens, "total_batch_size": total_batch_size,
        "B": B, "T": T, "world_size": ddp_world_size, "grad_accum_steps": grad_accum_steps,
        "max_steps": max_steps, "warmup_steps": warmup_steps, "max_lr": max_lr, "min_lr": min_lr,
        "eval_interval": eval_interval, "val_loss_steps": val_loss_steps, "ckpt_interval": ckpt_interval,
    }

    # a resumed run must continue the same schedule; B and world_size may differ
    MUST_MATCH = ["total_tokens", "total_batch_size", "T", "max_steps", "warmup_steps", "max_lr", "min_lr"]
    if checkpoint:
        saved = checkpoint["settings"]
        diffs = {k: (saved[k], run_settings[k]) for k in MUST_MATCH if saved[k] != run_settings[k]}
        assert not diffs, f"checkpoint {ckpt_path} has a different schedule (saved, now): {diffs}"

    # ---- log file: rank 0 only, one JSON record per line ----
    log_file = os.path.join(args.log_dir, "log.txt")
    if master_process:
        os.makedirs(args.log_dir, exist_ok=True)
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
        print(f"logging to {log_file}")

    train_loader = DataLoaderLite(B, T, ddp_rank, ddp_world_size, split="train")
    val_loader = DataLoaderLite(B, T, ddp_rank, ddp_world_size, split="val")
    if checkpoint:
        train_loader.load_state(checkpoint["train_loader"])
        torch.set_rng_state(checkpoint["rng"]["cpu"].cpu())  # map_location put it on the GPU
        if device_type == "cuda" and checkpoint["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(checkpoint["rng"]["cuda"].cpu())

    last_val_loss, last_val_step = (checkpoint["val_loss"], checkpoint["val_step"]) if checkpoint else (None, None)
    steps_done = start_step  # optimizer steps completed

    for step in range(start_step, max_steps):
        if args.stop_after is not None and step >= args.stop_after:
            break

        last_step = (step == max_steps - 1)

        if step%eval_interval==0 or last_step:
            model.eval()
            val_loader.reset()
            with torch.no_grad():
                val_loss_accum = torch.zeros((),device=device)
                for _ in range(val_loss_steps):
                    x,y = val_loader.next_batch()
                    x,y = x.to(device), y.to(device)
                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                        logits, loss = model(x,y)
                    val_loss_accum += loss.detach() / val_loss_steps  # a mean over the batches
                
            if ddp:
                all_reduce(val_loss_accum, op=ReduceOp.AVG)
            last_val_loss, last_val_step = val_loss_accum.item(), step

            if master_process:
                print(f"step {step:4d} | val loss {last_val_loss:.4f}")
                append_log(log_file, {"type": "val", "step": step, "val_loss": last_val_loss})

                # checkpoint after `step` completed updates, right after validating that model
                if step > start_step and step % ckpt_interval == 0:  # don't re-save the starting checkpoint
                    ckpt_path = os.path.join(args.log_dir, f"model_{step:05d}.pt")
                    save_checkpoint(ckpt_path, raw_model, optimizer, step, train_loader.state(),
                                    last_val_loss, last_val_step, run_settings)
                    append_log(log_file, {"type": "ckpt", "step": step, "path": ckpt_path})
                    print(f"saved checkpoint {ckpt_path}")

            model.train()


        t0 = time.time()
        optimizer.zero_grad()
        loss_accum = 0.0

        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)

            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits, loss = model(x, y)

            loss = loss / grad_accum_steps
            loss_accum += loss.detach()

            if ddp: 
                model.require_backward_grad_sync = (micro_step == grad_accum_steps-1)
            
            loss.backward()

        if ddp:
            all_reduce(loss_accum, op=ReduceOp.AVG)

        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = get_lr(step)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.step()
        syncronize_device(device_type)
        t1 = time.time()
        dt = (t1 - t0) * 1000  # in ms
        tokens_per_sec = (B * T * grad_accum_steps * ddp_world_size ) / (t1 - t0)
        if master_process:
            # peak GPU memory used so far by this process
            mem = f" | peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB" if device_type == "cuda" else ""
            print(
                f"step {step:4d} | loss {loss_accum:.6f} | lr {lr:.4e} | norm {norm:.4f} "
                f"| dt {dt:.2f}ms | tok/sec {tokens_per_sec:.2f}{mem}"
            )
            append_log(log_file, {
                "type": "train", "step": step, "loss": float(loss_accum), "lr": lr,
                "norm": float(norm), "dt_ms": round(dt, 2), "tok_per_sec": round(tokens_per_sec),
            })

        steps_done = step + 1  # last line of the loop body: counts only completed updates

    # ---- final checkpoint: all completed updates ----
    if master_process and steps_done > start_step:
        ckpt_path = os.path.join(args.log_dir, f"model_{steps_done:05d}.pt")
        save_checkpoint(ckpt_path, raw_model, optimizer, steps_done, train_loader.state(),
                        last_val_loss, last_val_step, run_settings)
        append_log(log_file, {"type": "ckpt", "step": steps_done, "path": ckpt_path})
        print(f"saved checkpoint {ckpt_path}")

    if ddp:
        destroy_process_group()
