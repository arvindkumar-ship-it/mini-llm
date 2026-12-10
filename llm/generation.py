"""
Decoding: greedy, temperature scaling and top-k sampling.

    temperature > 1  -> flatter distribution, more random / creative
    temperature < 1  -> sharper distribution, more confident / repetitive
    temperature = 0  -> greedy (argmax)
    top_k            -> keep only the k most likely tokens, set the rest to -inf
"""
import torch


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # 1) top-k: everything below the k-th largest logit becomes -inf (probability 0)
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        # 2) temperature scaling + sample from the multinomial distribution
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if eos_id is not None and (idx_next == eos_id).all():
            break                                       # stop early at <|endoftext|>

        idx = torch.cat((idx, idx_next), dim=1)
    return idx
