"""
A Llama-style decoder (the Qwen3 variant) written from scratch, with the 4 changes
modern open models made to the GPT-2 block:

    GPT-2 (steps 1-11)                    Llama / Qwen3 (this file)
    ------------------                    -------------------------
    LayerNorm (mean + variance, 2 vecs)   RMSNorm   (only root-mean-square, 1 vector)
    learned position embedding table     RoPE      (rotate q and k by an angle per position, no weights)
    GELU feed-forward, 2 matrices         SwiGLU    (gate * up, 3 matrices)
    every head has its own K and V       GQA       (groups of query heads share one K/V head)
                                          + QK-norm (Qwen3: RMSNorm on q and k per head)

Weights: Qwen3-0.6B from Hugging Face (models/qwen3_0.6B/model.safetensors), loaded tensor by tensor
into this module; no transformers library.
"""
import json
import math

import torch
import torch.nn as nn


def qwen3_config(path):
    c = json.loads(path.read_text(encoding="utf-8"))
    return {
        "vocab_size": c["vocab_size"], "emb_dim": c["hidden_size"], "n_layers": c["num_hidden_layers"],
        "n_heads": c["num_attention_heads"], "n_kv_heads": c["num_key_value_heads"], "head_dim": c["head_dim"],
        "hidden_dim": c["intermediate_size"], "rope_base": c.get("rope_theta") or c["rope_parameters"]["rope_theta"], "eps": c["rms_norm_eps"],
        "context_length": c["max_position_embeddings"], "tied": c.get("tie_word_embeddings", True),
    }


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight. No mean subtraction, no shift: cheaper than LayerNorm."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_tables(head_dim, max_pos, base):
    """cos/sin for every position and every pair of dimensions. Pair i rotates at speed base^(-2i/d):
    the first pairs spin fast (fine position), the last ones slowly (coarse position)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.arange(max_pos, dtype=torch.float32)[:, None] * inv_freq[None, :]   # (pos, d/2)
    angles = torch.cat([angles, angles], dim=-1)                                       # (pos, d)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """x: (b, heads, seq, d). Rotate each (x[i], x[i + d/2]) pair by its angle (the 'rotate half' layout)."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)        # tables are float32; match bf16 weights if used
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


class GroupedQueryAttention(nn.Module):
    """n_heads query heads, but only n_kv_heads key/value heads; each K/V head serves a group of queries."""

    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.n_kv, self.d = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
        self.group = self.n_heads // self.n_kv
        e = cfg["emb_dim"]
        self.q_proj = nn.Linear(e, self.n_heads * self.d, bias=False)
        self.k_proj = nn.Linear(e, self.n_kv * self.d, bias=False)
        self.v_proj = nn.Linear(e, self.n_kv * self.d, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.d, e, bias=False)
        self.q_norm = RMSNorm(self.d, cfg["eps"])
        self.k_norm = RMSNorm(self.d, cfg["eps"])
        self.cache_k = self.cache_v = None

    def reset_cache(self):
        self.cache_k = self.cache_v = None

    def forward(self, x, cos, sin, use_cache=False):
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.n_heads, self.d).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.n_kv, self.d).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.n_kv, self.d).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)            # Qwen3: normalise q and k per head
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if use_cache:                                    # the cache stores only n_kv heads: GQA's memory saving
            if self.cache_k is not None:
                k = torch.cat([self.cache_k, k], dim=2)
                v = torch.cat([self.cache_v, v], dim=2)
            self.cache_k, self.cache_v = k, v

        total = k.shape[2]
        k = k.repeat_interleave(self.group, dim=1)       # (b, n_heads, total, d): each K/V head copied to its group
        v = v.repeat_interleave(self.group, dim=1)

        scores = (q @ k.transpose(2, 3)) / math.sqrt(self.d)
        start = total - n
        mask = torch.ones(n, total, dtype=torch.bool, device=x.device).triu(diagonal=start + 1)
        scores = scores.masked_fill(mask, -torch.inf)
        out = torch.softmax(scores.float(), dim=-1).to(q.dtype) @ v
        return self.o_proj(out.transpose(1, 2).reshape(b, n, self.n_heads * self.d))


class SwiGLU(nn.Module):
    """down( silu(gate(x)) * up(x) ): the gate decides, per hidden unit, how much of 'up' passes."""

    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.up_proj = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.down_proj = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg["emb_dim"], cfg["eps"])
        self.self_attn = GroupedQueryAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg["emb_dim"], cfg["eps"])
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, use_cache=False):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, use_cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3Model(nn.Module):
    """Module names follow the Hugging Face checkpoint, so each tensor loads by name."""

    def __init__(self, cfg, rope_len=4096):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.layers = nn.ModuleList([Qwen3Block(cfg) for _ in range(cfg["n_layers"])])
        self.norm = RMSNorm(cfg["emb_dim"], cfg["eps"])
        self.lm_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        self.rope_len = rope_len                         # positions we pre-compute (the model supports more)
        self.pos = 0

    def init_rope(self):
        cos, sin = rope_tables(self.cfg["head_dim"], self.rope_len, self.cfg["rope_base"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def reset_cache(self):
        self.pos = 0
        for layer in self.layers:
            layer.self_attn.reset_cache()

    def cache_bytes(self):
        return sum(l.self_attn.cache_k.numel() * l.self_attn.cache_k.element_size() * 2
                   for l in self.layers if l.self_attn.cache_k is not None)

    def forward(self, ids, use_cache=False):
        n = ids.shape[1]
        start = self.pos if use_cache else 0
        if start + n > self.rope_len:
            raise ValueError(f"sequence longer than the {self.rope_len} pre-computed RoPE positions")
        cos, sin = self.cos[start:start + n], self.sin[start:start + n]
        if use_cache:
            self.pos += n
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x, cos, sin, use_cache)
        return self.lm_head(self.norm(x))


def load_qwen3(model_dir, dtype=torch.float32):
    """Build the model with no memory allocated (meta device), then put each checkpoint tensor in place,
    converted bf16 -> float32 one by one, so RAM never holds two full copies."""
    from safetensors import safe_open

    cfg = qwen3_config(model_dir / "config.json")
    with torch.device("meta"):
        model = Qwen3Model(cfg)
    state, n_tensors = {}, 0
    with safe_open(str(model_dir / "model.safetensors"), framework="pt") as f:
        for key in f.keys():
            name = key.removeprefix("model.")
            state[name] = f.get_tensor(key).to(dtype)
            n_tensors += 1
    if cfg["tied"] or "lm_head.weight" not in state:
        state["lm_head.weight"] = state["embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"missing {missing}  unexpected {unexpected}")
    if cfg["tied"]:
        model.lm_head.weight = model.embed_tokens.weight  # one tensor, two uses
    model.init_rope()
    model.eval()
    return model, cfg, n_tensors


def generate(model, ids, max_new_tokens, eos_ids=(), step_times=None):
    """Greedy decoding with the KV cache (step 11): prompt once, then one token per step."""
    import time

    model.reset_cache()
    out = []
    with torch.no_grad():
        t = time.perf_counter()
        logits = model(ids, use_cache=True)[:, -1]
        for _ in range(max_new_tokens):
            nxt = int(logits.argmax(dim=-1))
            if step_times is not None:
                step_times.append(time.perf_counter() - t)
            if nxt in eos_ids:
                break
            out.append(nxt)
            t = time.perf_counter()
            logits = model(torch.tensor([[nxt]]), use_cache=True)[:, -1]
    cache = model.cache_bytes()
    model.reset_cache()
    return out, cache
