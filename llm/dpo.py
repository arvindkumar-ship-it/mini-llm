"""
DPO (Direct Preference Optimization, Rafailov et al. 2023), written from scratch.

Each example has one prompt and two answers: 'chosen' (preferred) and 'rejected'.
The policy is the model being trained; the reference is the same model before training, frozen.

    reward(answer) = beta * ( log p_policy(answer | prompt) - log p_reference(answer | prompt) )
    loss           = -log sigmoid( reward(chosen) - reward(rejected) )

So the policy is pushed to make the chosen answer MORE likely and the rejected one LESS likely,
relative to where it started. The reference term keeps it from drifting far from the original model.
No reward model and no reinforcement-learning loop are needed (unlike RLHF with PPO).
"""
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from llm.instruction import format_input

PREF_URL = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/"
            "04_preference-tuning-with-dpo/instruction-data-with-preference.json")


class PreferenceDataset(Dataset):
    """Token ids of prompt + chosen and prompt + rejected, and where the answer starts."""

    def __init__(self, data, tokenizer):
        self.items = []
        for e in data:
            prompt = format_input(e)
            p_ids = tokenizer.encode(prompt)
            c_ids = tokenizer.encode(f"{prompt}\n\n### Response:\n{e['chosen']}")
            r_ids = tokenizer.encode(f"{prompt}\n\n### Response:\n{e['rejected']}")
            self.items.append({"prompt_len": len(p_ids), "chosen": c_ids, "rejected": r_ids})

    def __getitem__(self, i):
        return self.items[i]

    def __len__(self):
        return len(self.items)


def _pad(seqs, prompt_lens, pad_id=50256, max_len=None):
    longest = max(len(s) for s in seqs)
    if max_len:
        longest = min(longest, max_len)
    ids = torch.full((len(seqs), longest), pad_id)
    mask = torch.zeros((len(seqs), longest), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(seqs, prompt_lens)):
        s = s[:longest]
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, p:len(s)] = True                          # only the ANSWER tokens count, not prompt or padding
    return ids, mask


def collate(batch, max_len=None):
    p = [b["prompt_len"] for b in batch]
    c_ids, c_mask = _pad([b["chosen"] for b in batch], p, max_len=max_len)
    r_ids, r_mask = _pad([b["rejected"] for b in batch], p, max_len=max_len)
    return c_ids, c_mask, r_ids, r_mask


def checkpointed(model):
    """GPTModel forward that keeps only each block's INPUT for backward and recomputes the inside of the
    block during backward (gradient checkpointing): far less RAM, roughly 30% more time."""
    from torch.utils.checkpoint import checkpoint

    def forward(ids):
        x = model.tok_emb(ids) + model.pos_emb(torch.arange(ids.shape[1], device=ids.device))
        x = model.drop_emb(x)
        for block in model.trf_blocks:
            x = checkpoint(block, x, use_reentrant=False)
        return model.out_head(model.final_norm(x))
    return forward


def answer_logprob(model, ids, mask):
    """Sum of log p(token) over the answer tokens, one number per sequence."""
    logits = model(ids[:, :-1])
    logp = torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (logp * mask[:, 1:]).sum(dim=-1)


def dpo_loss(pc, pr, rc, rr, beta):
    """pc/pr: policy log-probs of chosen/rejected; rc/rr: reference log-probs."""
    chosen_reward = beta * (pc - rc)
    rejected_reward = beta * (pr - rr)
    loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()
    return loss, chosen_reward.detach(), rejected_reward.detach()
