# Step 6 — Generation: top-k and temperature

Video: https://www.youtube.com/watch?v=EhU32O7DkA4
Code: `generate.py`

## What the lecture covered
Temperature recap → What is top-k sampling → Coding top-k → Merging temperature + top-k → Coding the combined version → Testing on a demo → Role of decoding strategies in reducing overfitting

## Key concepts
- Problem with high temperature: **nonsense tokens** (like "pizza") still get a chance.
- **Top-k sampling:** keep only the **k most likely** tokens; set all other logits to **−∞** → their probability becomes 0 after softmax → sample only among sensible candidates.
- **Combined `generate()` (order matters):** logits → **top-k filter** → **÷ temperature** → softmax → **multinomial sample** (or argmax if T = 0) → optional stop at `eos_id`.
- Example: `top_k=25, temperature=1.4` gives varied but still sensible text.
- **Decoding strategies reduce visible overfitting:** the model no longer reproduces the training book word-for-word.
- Related (not coded here): **top-p / nucleus sampling** keeps the smallest set of tokens whose cumulative probability ≥ p.

## Interview questions
1. **What is top-k sampling?** Restrict sampling to the k highest-probability tokens.
2. **Top-k vs top-p?** Fixed number of candidates vs. dynamic set covering probability mass p.
3. **In what order are top-k and temperature applied?** Usually top-k mask on logits, then temperature, then softmax + sample.
4. **What settings would you use for a coding assistant vs a story writer?** Low T / small k (deterministic) vs higher T / larger k (creative).
