# Step 4 — Loss: how wrong is the untrained model?

Video: https://www.youtube.com/watch?v=7TKCrt--bWI
Code: `loss.py` · final: `llm/training.py` (`calc_loss_batch`)

## What the lecture covered
Objectives → Inputs and targets → Model outputs → Coding outputs → Cross-entropy loss in LLMs → Coding cross-entropy → Perplexity → Recap

## Key concepts
- Context length reduced to **256** (from 1024) to make training affordable on a laptop.
- For each position, take the probability the model assigned to the **correct target token**: `probas[batch, position, target_id]`. Untrained ≈ 1/50257 ≈ 2e-5.
- **Cross-entropy loss** in 3 steps: **log** of target probabilities → **average** → **negative**.
  `loss = −mean(log p(correct token))`. Untrained model ≈ **10.79** (≈ ln 50257).
- PyTorch: `F.cross_entropy(logits.flatten(0,1), targets.flatten())` — takes raw **logits** (applies log-softmax internally).
- **Why log?** Turns products of probabilities into sums; numerically stable; strongly punishes confident wrong answers.
- **Perplexity = exp(loss).** Interpretation: the model is as unsure as if choosing uniformly among *perplexity* tokens. Untrained ≈ 48,725 ≈ vocab size. Lower is better.

## Interview questions
1. **What loss is used to train LLMs?** Cross-entropy (negative log-likelihood) of the next token.
2. **Why flatten logits and targets?** `cross_entropy` expects `(N, C)` logits and `(N,)` targets; we merge batch and time dims.
3. **What is perplexity and what's a good value?** exp(cross-entropy); lower is better; ≈ vocab size means random guessing.
4. **What should the initial loss be for a random model?** ≈ ln(vocab_size) ≈ 10.8 for GPT-2.
