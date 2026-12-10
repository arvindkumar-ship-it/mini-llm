# Step 7 — Saving weights and loading OpenAI's GPT-2

## What a checkpoint really holds

- `torch.save` writes a Python dict. `model.state_dict()` maps every layer name to its tensor;
  `optimizer.state_dict()` holds the optimizer's own memory.
- AdamW keeps **two extra tensors per parameter**: `exp_avg` (running mean of the gradient, *m*) and
  `exp_avg_sq` (running mean of the squared gradient, *v*). So model + optimizer ≈ **3× the model size**.
  My step 5 checkpoint: 1,861.9 MB = 622.6 MB weights + 619.6 MB m + 619.6 MB v.
- The state_dict also stores **buffers** (here 12 causal masks, one per block). They are saved
  but never trained, which is why AdamW tracks 161 tensors while the state_dict has 173.
- **Inference needs only the weights.** Resuming training needs weights + optimizer state
  (otherwise Adam restarts with empty m and v and the first steps behave differently).
- Reloading is exact: same tensors, bit-identical logits, and the greedy output matches the
  epoch-10 line in `logs/run1_10epochs.txt`.

## Loading OpenAI's GPT-2 (124M) into my GPTModel

| My GPTModel | OpenAI checkpoint | Note |
|---|---|---|
| `tok_emb` | `wte` (50257×768) | also used as the output head (weight tying) |
| `pos_emb` | `wpe` (1024×768) | GPT-2 uses **context 1024** (I trained with 256) |
| `W_query`, `W_key`, `W_value` | `c_attn.w` (768×2304) | Q, K, V packed together → split into 3 |
| `qkv_bias=True` | `c_attn.b` | GPT-2 has biases in Q/K/V; my from-scratch model didn't |
| `norm1/norm2.scale/shift` | `ln_1/ln_2.g/b` | LayerNorm gain and bias |
| linear layers | `c_proj`, `c_fc` | TF stores weights as (in, out) → transpose for `nn.Linear` |

- `load_weights_into_gpt` copies arrays one by one and **checks every shape**, so a mismatch fails loudly.
- 163,037,184 parameters in my class, but the output head equals the token embedding, so the
  unique count is **124,439,808**, exactly GPT-2 small.
- Same code, two sets of weights: random → `youarcity warrQu motivateYS…`; OpenAI → `forward. The first step is…`.
  With `top_k=50, temperature=1.5`, seed 123, the output matches the one printed in the book word for word.

## What I compared (`compare_with_gpt2.py`)

| Loss (perplexity) | my mini GPT | OpenAI GPT-2 |
|---|---|---|
| The Verdict, training part | **0.298** (1.3) | 3.755 (43) |
| The Verdict, held-out part | 6.526 (683) | **3.560** (35) |
| My own blog intro (Dec 2026, neither model saw it) | 8.308 (4,058) | **3.444** (31) |

My model beats GPT-2 only on text it memorised. GPT-2 reads my blog as easily as the book.
GPT-2's 3.755 / 3.560 match the book's published numbers, a second check that the weights loaded correctly.

## Interview points

- Why is a training checkpoint ~3× the model? AdamW's two moment tensors per parameter.
- Save `state_dict`, not the whole model object (pickling the class ties the file to your code layout).
- `torch.load(..., weights_only=True)` avoids running arbitrary pickled code from a downloaded file.
- Weight tying: GPT-2 reuses the token embedding matrix as the output projection (saves ~38.6M parameters).
- Pretrained weights only fit if the architecture matches exactly: context length, Q/K/V bias, layer sizes.
- Low training loss + high validation loss = memorisation; perplexity on unseen text is the honest test.
