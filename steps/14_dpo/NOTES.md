# Step 14 — DPO: teaching preferences (and watching it overdo them)

## The idea

Instruction tuning (step 9) shows the model one right answer. Preference tuning shows two answers to the same
prompt, one **chosen** and one **rejected**, and teaches the model to lean towards the chosen kind.

RLHF does this with a separate reward model and a reinforcement-learning loop (PPO). **DPO** (Rafailov et al., 2023)
gets the same objective with one plain loss (`llm/dpo.py`):

    reward(answer) = beta * ( log p_policy(answer) - log p_reference(answer) )
    loss           = -log sigmoid( reward(chosen) - reward(rejected) )

The **reference** is the model before DPO, frozen. Rewards are measured relative to it, so the policy is
rewarded for moving towards chosen answers, while `beta` controls how far it may drift.

## Setup

- Data: the book's 1,100 instruction examples with a chosen and a rejected answer (935 train / 110 test / 55 validation).
  In this dataset the chosen answer is the more polite one, e.g. "The meal is **kindly prepared** by the chef every day."
  vs "The meal is cooked by the chef every day."
- Policy: step 9's GPT-2 355M instruction model + LoRA r=16 on every Linear (7,898,384 trainable, 1.94%).
- Reference without a second model: LoRA's B starts at zero, so at step 0 the policy IS the reference.
  Its log-probs for all 990 train + validation pairs were computed once up front (7.5 min). No second 1.6 GB model in RAM.
- Gradient checkpointing: each block's inside is recomputed during backward instead of stored. In my first test the
  plain version reached 6.3 GB and was killed for lack of memory; with checkpointing this run peaked at 2.54 GB.
- beta 0.1, lr 1e-5, batch 4, 1 epoch (234 steps), only the answer tokens count in the log-probs, answers cut at 256 tokens.

## What happened (`logs/dpo_train.txt`, `logs/dpo_train.png`)

| Step | Val DPO loss | Reward accuracy | Reward margin | Chosen more likely than rejected |
|---|---|---|---|---|
| 0 | 0.693 | 0% (all ties) | +0.000 | 51% |
| 20 | 0.546 | 69% | +0.485 | 51% |
| 100 | 0.329 | 89% | +1.962 | 60% |
| 160 | 0.281 | 89% | +2.616 | 62% |
| 234 | **0.265** | **87%** | **+3.379** | **73%** |

Training took 26.6 min; total run 35.4 min. By its own numbers DPO worked: on 55 validation pairs it never trained on,
the model now ranks the polite answer higher 87% of the time (relative to the reference) and outright prefers it in 73%.

**But look at what it writes** (same 3 validation prompts, greedy):

| Prompt | Before DPO | After DPO |
|---|---|---|
| Active → passive: 'The chef cooks the meal every day.' | The meal is prepared every day by the chef. | "I would be very happy if you could kindly kindly kindly explain the pleasure I felt in enjoying the delicious meal..." (repeats) |
| Noun or verb: Dance | Dance. | "music would be classified as a pleasure or a hymn..." |
| Metaphor: The book is very interesting. | The book is a book. | "I would be happy to receive your feedback on this topic." (x4) |

The model learned the *style* of the chosen answers (kindly, happy, would be) and pushed it so far that it
stopped doing the task. This is **over-optimization / reward hacking**: the DPO metrics measure "polite answer
scored above impolite answer", not "the answer is still right", and both can rise while the answers get worse.

Likely causes, in order:
1. **Too strong an update.** My LoRA follows the book and scales by alpha (=16), not alpha/r, so the effective step is
   16x what the same lr would give with the paper's scaling. lr 1e-5 here is closer to 1.6e-4.
2. **beta 0.1 is a loose leash.** A larger beta keeps the policy nearer the reference.
3. **Sequence log-probs reward repetition.** Nothing in DPO penalises saying "kindly" three times.

What I'd try next: lr 1e-6 to 2e-6 (or alpha 1), beta 0.3–0.5, and stop on generated-answer quality, not on reward accuracy.
I kept this run as it is because it shows the failure clearly.

## Interview points

- DPO vs RLHF-PPO: no reward model, no sampling during training, one supervised-style loss; same KL-regularised objective in closed form.
- Why a reference model? Without it, the easiest way to raise chosen-vs-rejected is to drift anywhere that separates them; the reference anchors that.
- Reward accuracy is not answer quality. Always read generations; preference metrics can improve while outputs degrade.
- How to cut memory: precompute reference log-probs (when policy = reference at init), LoRA, gradient checkpointing.
