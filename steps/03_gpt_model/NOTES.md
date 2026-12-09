# Step 3 — The GPT-2 model (162M parameters)

Video: https://www.youtube.com/watch?v=G3-JgHckzjw
Code: `gpt_model.py` · final: `llm/model.py` (`GPTModel`)

## What the lecture covered
Bird's eye view of GPT-2 → Token, positional & input embeddings → Dropout → The 8 steps of the transformer block → Final LayerNorm → Output layer → Coding the whole GPT-2 → Testing → Parameter & memory calculations → Summary

## Key concepts
- **Full flow:** token IDs `(b, T)` → `tok_emb + pos_emb` `(b, T, 768)` → dropout → **12 transformer blocks** → final LayerNorm → `out_head` Linear(768 → 50257) → **logits `(b, T, 50257)`**.
- **Parameter count:** our model = **163,009,536**. GPT-2 says **124M** because of **weight tying** — the output head **reuses the token embedding matrix** (50257 × 768 ≈ 38.6M params). 163.0M − 38.6M = **124.4M**.
  - We keep separate weights (often trains better); OpenAI's GPT-2 ties them.
- **Memory:** 163M × 4 bytes (float32) ≈ **622 MB** just for weights (training needs much more: gradients + Adam states).
- Breakdown: embeddings ~39M + pos 0.8M, 12 blocks × ~7.08M ≈ 85M, output head ~38.6M.

## Interview questions
1. **How many parameters does GPT-2 small have and how do you compute them?** ~124M with weight tying; embeddings + 12 × (attention 4·768² + FFN 8·768² + biases/LN) + head.
2. **What is weight tying?** Sharing the input embedding matrix with the output projection; saves ~38M params.
3. **How much memory do the weights need?** params × bytes per param (fp32: 4 B → ~0.6 GB; fp16: half).
4. **What does each logit row represent?** Unnormalised scores for the next token at that position.
