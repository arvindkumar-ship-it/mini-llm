"""
A GPT-2 style model built from scratch in PyTorch.

    data.py       sliding-window input/target pairs + DataLoader
    attention.py  self, causal and multi-head attention
    model.py      LayerNorm, GELU, FeedForward, TransformerBlock, GPTModel
    training.py   loss, evaluation and the pretraining loop
"""
