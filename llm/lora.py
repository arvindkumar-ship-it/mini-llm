"""
LoRA (Low-Rank Adaptation), written from scratch.

Idea: keep every original weight matrix W frozen and learn a small update next to it.

    y = x W  +  alpha * (x A B)
        |            |
        frozen       trainable: A is (in x r), B is (r x out), r is small (e.g. 16)

A starts random, B starts at zero, so at step 0 the model is exactly the pretrained model.
For a 1024 x 1024 layer, full fine-tuning trains 1,048,576 numbers; LoRA with r=16 trains
16 x (1024 + 1024) = 32,768.

Scaling note: this follows the book (Raschka, appendix E) and multiplies by alpha. The LoRA paper
(Hu et al., 2021) multiplies by alpha / r. With r = alpha = 16 the book's update is 16x larger.

    from llm.lora import freeze, add_lora, count_params, lora_state_dict, merge_lora
"""
import math

import torch
import torch.nn as nn


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))     # same init as nn.Linear
        self.B = nn.Parameter(torch.zeros(rank, out_dim))     # zero: no change at step 0
        self.alpha = alpha

    def forward(self, x):
        return self.alpha * (x @ self.A @ self.B)


class LinearWithLoRA(nn.Module):
    """A frozen nn.Linear plus a trainable LoRA update."""

    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)

    def merged(self):
        """One plain nn.Linear with W + alpha * A B folded in: same output, no extra cost at inference."""
        out = nn.Linear(self.linear.in_features, self.linear.out_features, bias=self.linear.bias is not None)
        with torch.no_grad():
            delta = self.lora.alpha * (self.lora.A @ self.lora.B)          # (in, out)
            out.weight.copy_(self.linear.weight + delta.T)                  # nn.Linear stores (out, in)
            if self.linear.bias is not None:
                out.bias.copy_(self.linear.bias)
        return out


def freeze(model):
    for p in model.parameters():
        p.requires_grad = False


def add_lora(model, rank=16, alpha=16):
    """Replace every nn.Linear inside model (recursively) with LinearWithLoRA. Returns the model."""
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            add_lora(module, rank, alpha)
    return model


def merge_lora(model):
    """Undo add_lora by folding every LoRA update into its Linear (for fast generation)."""
    for name, module in model.named_children():
        if isinstance(module, LinearWithLoRA):
            setattr(model, name, module.merged())
        else:
            merge_lora(module)
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def lora_state_dict(model, extra_prefixes=()):
    """Only the LoRA matrices (+ any extra layers named by prefix): a few MB instead of the full model."""
    return {k: v for k, v in model.state_dict().items()
            if ".lora." in k or any(k.startswith(p) for p in extra_prefixes)}
