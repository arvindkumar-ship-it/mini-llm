# Step 8 — Fine-tuning GPT-2 as a spam classifier

## The recipe

1. **Data:** UCI SMS Spam Collection, 5,572 messages (4,825 ham, 747 spam). Ham is undersampled to
   747, so a model that always says "not spam" scores 50%, not 87%. Split 70/10/20: 1,045 / 149 / 300.
2. **Same length:** every message is padded to the longest training message (120 tokens) with
   `<|endoftext|>` (id 50256), so a batch is one tensor.
3. **New head:** the 768 → 50,257 output layer becomes 768 → 2 (spam / not spam).
4. **What trains:** only the head, the last transformer block + final LayerNorm (the book's recipe),
   or everything. The rest is frozen with `requires_grad = False`.
5. **Read the last position:** with causal attention, only the last token has attended to the whole
   message, so `model(x)[:, -1, :]` is what gets classified.
6. AdamW, lr 5e-5, weight decay 0.1, batch 8, 5 epochs, seed 123.

## My runs (test accuracy on the 300 held-out messages)

| Start from | What trains | Trainable params | Test | Test loss | Training time (CPU) |
|---|---|---|---|---|---|
| OpenAI GPT-2 | last block + head | 7,090,946 | **95.67%** | **0.120** | 9.92 min |
| random weights | last block + head | 7,090,946 | 94.00% | 0.234 | 10.08 min |
| my Verdict model | last block + head | 7,088,642 | 92.00% | 0.281 | 9.26 min |
| OpenAI GPT-2, left padding | head only | 1,538 | 89.33% | 0.342 | 8.14 min |
| random weights | head only | 1,538 | 83.67% | 0.497 | 8.01 min |
| OpenAI GPT-2 | head only | 1,538 | 80.67% | 0.634 | 7.85 min |

All runs started at ~50% before fine-tuning. The GPT-2 + last-block run matches the book exactly
(train 97.21%, validation 97.32%, test 95.67%).

What these say:
- **Spam is an easy task.** With one trainable block, even random weights reach 94%. Pretraining's
  advantage shows more in the loss (0.120 vs 0.234) and the train/validation gap than in accuracy.
- **My one-story model is no better than random here** (92.00% vs 94.00%, 6 messages apart on one seed).
- **Padding position matters for frozen features.** With right padding the classifier reads a
  `<|endoftext|>` token, and GPT-2 (head only) scored below random weights. Moving the padding in
  front of the message, so the last position is the message's own last token, took it from 80.67% to 89.33%.
  One seed per run, so small gaps (about 2 points = 6 messages) are not meaningful.

## Interview points

- Why balance the classes? Otherwise accuracy rewards always predicting the majority class.
- Why the last token? Causal masking: earlier positions can't see later words.
- Why freeze most of the model? Fewer trainable parameters → faster, less memory, less overfitting on 1,045 examples.
- Head-only vs last block: 1,538 vs 7.09M trainable weights, ~2 min more training, +15 points accuracy here.
- Padding side matters when the model's own features are frozen: the read-out position must contain the information.
- Report accuracy on a held-out test set, and the loss too: two models with similar accuracy can differ a lot in confidence.
