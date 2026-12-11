"""
KV cache: stop recomputing keys and values for tokens the model has already seen.

Without a cache, generating token t runs the whole sequence (t tokens) through the model again,
even though the keys and values of tokens 1..t-1 are exactly the same as last step.
With a cache, each attention layer keeps K and V of everything seen so far, and each new step
only pushes the ONE new token through the model:

    step 0 (prefill):  whole prompt  -> K, V stored for every prompt token
    step 1, 2, ...:    1 new token   -> its q, k, v; k and v appended to the cache;
                                        q attends over the full cached K, V

The weights and their names are identical to llm.model.GPTModel, so any saved GPTModel
state_dict loads straight into GPTModelKV (even sharing the same tensors with assign=True).

    model = GPTModelKV(cfg); model.load_state_dict(sd)
    ids = generate_kv(model, prompt_ids, max_new_tokens=50, eos_id=50256)
"""
import torch
import torch.nn as nn

from llm.attention import MultiHeadAttention
from llm.model import FeedForward, LayerNorm


class MultiHeadAttentionKV(MultiHeadAttention):
    """MultiHeadAttention that can remember K and V of earlier tokens."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_k = None                              # (b, num_heads, tokens_so_far, head_dim)
        self.cache_v = None

    def reset_cache(self):
        self.cache_k, self.cache_v = None, None

    def _split(self, t, b, n):
        # (b, n, d_out) -> (b, num_heads, n, head_dim)
        return t.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, use_cache=False):
        b, num_new, _ = x.shape
        queries = self._split(self.W_query(x), b, num_new)
        keys_new = self._split(self.W_key(x), b, num_new)
        values_new = self._split(self.W_value(x), b, num_new)

        if use_cache:
            if self.cache_k is None:
                keys, values = keys_new, values_new
            else:
                keys = torch.cat([self.cache_k, keys_new], dim=2)
                values = torch.cat([self.cache_v, values_new], dim=2)
            self.cache_k, self.cache_v = keys, values
        else:
            keys, values = keys_new, values_new

        num_total = keys.shape[2]
        start = num_total - num_new                      # global position of the first new token

        attn_scores = queries @ keys.transpose(2, 3)     # (b, heads, num_new, num_total)
        # rows = new tokens at positions start..num_total-1, columns = all tokens 0..num_total-1
        mask_bool = self.mask.bool()[start:num_total, :num_total]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2).contiguous().view(b, num_new, self.d_out)
        return self.out_proj(context_vec)


class TransformerBlockKV(nn.Module):
    """Same block as llm.model.TransformerBlock, passing use_cache through to attention."""

    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttentionKV(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, use_cache=False):
        x = x + self.drop_shortcut(self.att(self.norm1(x), use_cache=use_cache))
        x = x + self.drop_shortcut(self.ff(self.norm2(x)))
        return x


class GPTModelKV(nn.Module):
    """GPTModel with a KV cache. Same parameter names, so the same checkpoints load."""

    def __init__(self, cfg):
        super().__init__()
        self.context_length = cfg["context_length"]
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.ModuleList([TransformerBlockKV(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        self.current_pos = 0                             # how many tokens are in the cache

    def reset_cache(self):
        self.current_pos = 0
        for blk in self.trf_blocks:
            blk.att.reset_cache()

    def cache_bytes(self):
        return sum(blk.att.cache_k.numel() * blk.att.cache_k.element_size() +
                   blk.att.cache_v.numel() * blk.att.cache_v.element_size()
                   for blk in self.trf_blocks if blk.att.cache_k is not None)

    def forward(self, in_idx, use_cache=False):
        _, seq_len = in_idx.shape
        if use_cache:
            # new tokens sit AFTER the cached ones, so their positions continue from current_pos
            if self.current_pos + seq_len > self.context_length:
                raise ValueError(f"KV cache is full: {self.current_pos} + {seq_len} > {self.context_length}")
            pos = torch.arange(self.current_pos, self.current_pos + seq_len, device=in_idx.device)
            self.current_pos += seq_len
        else:
            pos = torch.arange(seq_len, device=in_idx.device)

        x = self.drop_emb(self.tok_emb(in_idx) + self.pos_emb(pos))
        for blk in self.trf_blocks:
            x = blk(x, use_cache=use_cache)
        return self.out_head(self.final_norm(x))


def _pick_next(logits, temperature, top_k):
    """Same sampling rules as llm.generation.generate."""
    if top_k is not None:
        top_logits, _ = torch.topk(logits, top_k)
        min_val = top_logits[:, -1]
        logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)
    if temperature > 0.0:
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1)
    return torch.argmax(logits, dim=-1, keepdim=True)


def generate_kv(model, idx, max_new_tokens, temperature=0.0, top_k=None, eos_id=None, step_times=None):
    """Like llm.generation.generate, but the prompt goes through once and then one token per step.
    step_times: optional list; the seconds each step took are appended to it."""
    import time

    model.reset_cache()
    with torch.no_grad():
        t = time.perf_counter()
        logits = model(idx, use_cache=True)[:, -1, :]          # prefill: the whole prompt once
        for _ in range(max_new_tokens):
            idx_next = _pick_next(logits, temperature, top_k)
            if step_times is not None:
                step_times.append(time.perf_counter() - t)
            if eos_id is not None and (idx_next == eos_id).all():
                break
            idx = torch.cat((idx, idx_next), dim=1)
            if model.current_pos >= model.context_length:
                break                                          # cache full: stop instead of cropping
            t = time.perf_counter()
            logits = model(idx_next, use_cache=True)[:, -1, :]  # only the ONE new token
    model.reset_cache()                                        # free the cache memory
    return idx
