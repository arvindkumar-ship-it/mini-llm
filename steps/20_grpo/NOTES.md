# Step 20 — GRPO: reinforcement learning from a reward a program can check

The idea behind DeepSeek-R1's reasoning training, at laptop scale. No human labels and no reward model: Python
generates arithmetic word problems, knows the answers, and gives reward 1 when the number after the model's last
`Answer:` is right, 0 otherwise.

## GRPO (`llm/grpo.py`)

For each problem the model samples G = 4 answers. Each answer is scored against the others in its group:

    advantage_i = (reward_i − mean of the 4) / (std of the 4 + eps)
    loss        = − mean_i( advantage_i × mean log-prob of answer_i's tokens )

Answers that beat their siblings become more likely, worse ones less likely. The group average replaces PPO's value
network. If all 4 answers get the same reward (all wrong, or all right) the advantages are 0 and that problem teaches
nothing. One gradient step per batch of fresh samples (on-policy, so no ratio clipping needed) and no KL penalty.

Laptop tricks: the 4 samples of a problem share the prompt, so they're generated as one batch with the KV cache (step 11);
log-probs are computed with gradient checkpointing and only for answer positions, so the 151,936-word output layer
never runs on the prompt.

## Run (`logs/grpo_train.txt`, `logs/grpo_train.png`)

Qwen3-0.6B (my code, step 12) + LoRA r=16 (paper scaling, alpha/r = 1) in all 28 blocks: 10,092,544 trainable (1.67%).
20 steps × 2 problems × 4 samples = 160 sampled answers, temperature 0.8, at most 96 new tokens, lr 5e-5.
Training 12.3 min, whole run 22 min, peak RAM 3.43 GB.

| | Before | After 20 steps |
|---|---|---|
| Greedy accuracy, 30 held-out problems | **0%** | **30%** (9 / 30) |
| Answers ending in `Answer: N` | 0% | 43% (13 / 30) |
| Mean answer length | 83 tokens | 93 tokens |
| Answers that changed | | 30 / 30 |

During training only 11 of the 160 samples were right, and only **6 of the 40 problems** had a mix of right and wrong
answers, so only 6 groups ever produced a gradient. Those few updates were enough to change all 30 test answers and
take accuracy from 0% to 30%.

## Read the 0% carefully

The baseline isn't "Qwen3 can't add". Its answers before training are long markdown explanations (`$$ 9 \times 48 = 432 $$ ...`)
that hit the 96-token limit before ever writing an `Answer:` line, so the checker found no answer at all: format 0%.
The model can do much of this arithmetic (step 12 got 7 × 12 = 84 right); with a bigger token budget the baseline
would be well above 0%. What GRPO taught in 20 steps is mainly **to finish**: reach a final line in a form the checker
can read, e.g. "### Final Answer: **328 pages**". That's typical of early RL with verifiable rewards: format and
termination come first, better reasoning later and with far more steps. The answers also became a bit longer (83 → 93 tokens),
the start of the length growth seen in reasoning models.

The reward is sparse here (most groups all-wrong). More samples per problem (G = 8–16), easier problems at first, or a larger
token budget would give many more groups with signal; that and more steps is where a GPU (Kaggle) would come in.

## Interview points

- GRPO vs PPO: no value model; the baseline is the group's mean reward. Cheaper and simpler for LLMs.
- Verifiable rewards (math answers, unit tests) avoid reward-model hacking, but the checker defines what "right" means:
  here a correct number without `Answer:` scores 0.
- Groups with identical rewards give zero gradient: sample diversity (temperature, G) and task difficulty control how much signal you get.
- Compare with step 14: DPO learned from fixed preference pairs and over-optimised a style; GRPO learns from its own samples graded by a program.
