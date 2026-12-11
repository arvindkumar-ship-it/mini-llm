"""
GRPO (Group Relative Policy Optimization, DeepSeekMath 2024), written from scratch for llm/qwen3.py.

For one question the model writes G answers by sampling. A program checks each one (reward 1 if the final
number is right, else 0). Each answer's advantage is how much better it did than its group:

    advantage_i = (reward_i - mean(group)) / (std(group) + eps)
    loss        = - mean_i( advantage_i * mean_t log p(token_t of answer_i) )

Answers better than their siblings get pushed up, worse ones down. No value network (unlike PPO): the group
average is the baseline. If all G answers score the same there is nothing to learn from that question.
This version does one gradient step per batch of samples (fully on-policy), so PPO's ratio clipping is not
needed, and uses no KL penalty (beta = 0), like several recent GRPO variants.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@torch.no_grad()
def sample_group(model, prompt_ids, g, max_new, eos_ids, temperature=0.8, generator=None):
    """G samples for ONE prompt, as one batch with the KV cache (all rows share the prompt length)."""
    model.reset_cache()
    eos_fill = next(iter(eos_ids))
    logits = model(torch.tensor([prompt_ids] * g), use_cache=True)[:, -1]
    outs, done = [[] for _ in range(g)], [False] * g
    for _ in range(max_new):
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator)            # (g, 1)
        for i in range(g):
            if not done[i]:
                t = int(nxt[i])
                outs[i].append(t)                                          # keep the end token: it teaches stopping
                done[i] = t in eos_ids
        if all(done):
            break
        feed = torch.tensor([[int(nxt[i]) if not done[i] else eos_fill] for i in range(g)])
        logits = model(feed, use_cache=True)[:, -1]
    model.reset_cache()
    return outs


def forward_hidden(model, ids):
    """Qwen3 forward without cache, with gradient checkpointing per layer; returns final hidden states."""
    n = ids.shape[1]
    cos, sin = model.cos[:n], model.sin[:n]
    x = model.embed_tokens(ids)
    for layer in model.layers:
        x = checkpoint(layer, x, cos, sin, False, use_reentrant=False)
    return model.norm(x)


def completion_logprobs(model, prompt_ids, completions, pad_id):
    """Mean log-prob per token of each completion given the prompt (with gradients)."""
    p = len(prompt_ids)
    longest = max(len(c) for c in completions)
    ids = torch.full((len(completions), p + longest), pad_id)
    mask = torch.zeros((len(completions), longest))
    for i, c in enumerate(completions):
        ids[i, :p] = torch.tensor(prompt_ids)
        ids[i, p:p + len(c)] = torch.tensor(c)
        mask[i, :len(c)] = 1
    h = forward_hidden(model, ids[:, :-1])[:, p - 1:]                       # only positions that predict answer tokens
    logits = model.lm_head(h).float()                                       # (g, longest, vocab)
    logp = -F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, p:].reshape(-1),
                            reduction="none").view(len(completions), longest)
    return (logp * mask).sum(1) / mask.sum(1)


def group_advantages(rewards, eps=1e-4):
    r = torch.tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / (r.std(unbiased=False) + eps)
