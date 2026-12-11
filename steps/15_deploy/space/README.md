---
title: Qwen3 on my own code
emoji: 🧩
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: apache-2.0
preload_from_hub:
  - Qwen/Qwen3-0.6B config.json,tokenizer.json,model.safetensors
---

Qwen3-0.6B running on a Llama-style decoder written from scratch in PyTorch
(RMSNorm, RoPE, SwiGLU, grouped-query attention, KV cache), not on the transformers library.

- Code: https://github.com/arvindkumar-ship-it/mini-llm (step 12 builds the model, step 15 deploys it)
- Weights: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0
- Free CPU hardware, greedy decoding, thinking mode off.
