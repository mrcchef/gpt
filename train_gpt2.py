import math
import time
from dataclasses import dataclass
from typing import cast

import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F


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
# Data


class DataLoaderLite:
    """Streams (x, y) batches of B sequences of length T from input.txt."""

    def __init__(self, B: int, T: int):
        self.B = B
        self.T = T

        encoding = tiktoken.get_encoding("gpt2")
        with open("input.txt") as f:
            text = f.read()
        tokens = encoding.encode(text)
        self.tokens = torch.tensor(tokens)

        print(f"Loaded {len(tokens)} tokens")
        print(f"1 epoch = {len(tokens) // (B * T)} batches")

        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buff = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buff[: B * T].view(B, T)
        y = buff[1:].view(B, T)
        self.current_position += B * T
        # reset if the *next* batch would run past the end of the data
        if self.current_position + (B * T + 1) > len(self.tokens):
            self.current_position = 0
        return x, y


# -----------------------------------------------------------------------------
# Learning rate schedule: linear warmup, then cosine decay to min_lr

max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 10
max_steps = 50


def get_lr(it: int) -> float:
    # it is 0-based
    if it < warmup_steps:  # linear warmup: 0 -> max_lr
        return (it + 1) * max_lr / warmup_steps
    if it > max_steps:  # after the schedule: hold at min_lr
        return min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)  # 0 -> 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0
    return min_lr + coeff * (max_lr - min_lr)


# -----------------------------------------------------------------------------
# Helpers


def get_device() -> str:
    """Return the best available device: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def syncronize_device(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# -----------------------------------------------------------------------------
# Training:  python train_gpt2.py

if __name__ == "__main__":
    # Optimisation 2: TF32 for float32 matmuls (set before compiling)
    torch.set_float32_matmul_precision("high")

    device = get_device()
    print(f"using device: {device}")

    torch.manual_seed(1337)
    if device == "cuda":
        torch.cuda.manual_seed(1337)

    # optimisation 5: vocab_size rounded up to a multiple of 128
    model = GPT(GPTConfig(vocab_size=50304))
    model.to(device)
    # Optimisation 1
    model = torch.compile(model)

    optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device_type=device)

    total_batch_size = 524288  # 2**19, ~0.5M tokens per optimizer step
    B, T = 16, 1024

    assert total_batch_size % (B * T) == 0, "total_batch_size must be divisible by B * T"
    grad_accum_steps = total_batch_size // (B * T)  # 524288 / 16384 = 32
    print(f"total desired batch size: {total_batch_size}")
    print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")
    print(f"=> micro batch size: {B}")
    print(f"=> Sequence length {T}")

    train_loader = DataLoaderLite(B, T)

    for step in range(max_steps):
        t0 = time.time()
        optimizer.zero_grad()
        loss_accum = 0.0

        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)

            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits, loss = model(x, y)

            loss = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = get_lr(step)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.step()
        syncronize_device(device)
        t1 = time.time()
        dt = (t1 - t0) * 1000  # in ms
        tokens_per_sec = (B * T * grad_accum_steps) / (t1 - t0)
        print(
            f"step {step:4d} | loss {loss_accum.item():.6f} | lr {lr:.4e} | norm {norm:.4f} "
            f"| dt {dt:.2f}ms | tok/sec {tokens_per_sec:.2f}"
        )
