# mini-llm: a GPT trained from scratch on a laptop CPU

A 162M-parameter GPT-2-style model written in plain PyTorch (no Hugging Face, no training library),
trained on one short story in about 4 minutes on an Intel i5-12500H CPU.

It learns to write fluent sentences, and then turns out to be reciting them from the book.
This repo has the code, my training logs and the experiments that showed it.

Blog series on Medium:
- [Part 1: Building an LLM from Scratch](https://medium.com/@arvindkumar.acad/building-an-llm-from-scratch-a0ded30fb26f) (steps 1-9)
- [Part 2: smaller, faster, modern](https://medium.com/@arvindkumar.acad/building-an-llm-from-scratch-part-2-smaller-faster-modern-2f674f6869df) (steps 10-13: LoRA, KV cache, Llama-style parts, BPE)
- [Part 3: manners, muscle, and a public link](https://medium.com/@arvindkumar.acad/building-an-llm-from-scratch-part-3-manners-muscle-and-a-public-link-a9a434dbae44) (steps 14-16: DPO, deployment, 2-GPU training)
- [Part 4: from talker to agent](https://medium.com/@arvindkumar.acad/building-an-llm-from-scratch-part-4-from-talker-to-agent-fa1debdecb27) (steps 17-20: RAG, tool calling, MCP agent, GRPO)

Live demo: [Qwen3-0.6B running on my own Llama-style code](https://arvind-qwen3-own-code.streamlit.app) (step 15)

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python steps/05_pretraining/pretrain.py     # train (10 epochs, ~4-5 min on CPU)
python steps/06_generation/generate.py      # generate with the trained model

# step 7: inspect the checkpoint, load OpenAI's GPT-2 (needs: pip install tensorflow), compare
python steps/07_pretrained_gpt2/inspect_checkpoint.py
python steps/07_pretrained_gpt2/load_openai_gpt2.py
python steps/07_pretrained_gpt2/compare_with_gpt2.py

# step 8: fine-tune GPT-2 as an SMS spam classifier (~12-14 min per run on CPU)
python steps/08_spam_classifier/prepare_data.py
python steps/08_spam_classifier/finetune_spam.py --base gpt2 --train last_block
python steps/08_spam_classifier/compare_runs.py

# step 9: instruction fine-tuning GPT-2 medium (355M); needs ~7 GB free RAM
python steps/09_instruction_finetuning/prepare_data.py
python steps/09_instruction_finetuning/load_gpt2_medium.py                    # downloads 1.4 GB
python steps/09_instruction_finetuning/finetune_instructions.py --train_blocks 12   # ~24 min on CPU
python steps/09_instruction_finetuning/generate_responses.py                  # answers the 110 test instructions
python steps/09_instruction_finetuning/score_with_ollama.py                   # Llama 3 grades them (needs Ollama)

# step 10: LoRA (needs psutil: pip install psutil)
python steps/10_lora/lora_spam.py --rank 16 --alpha 16          # spam classifier with LoRA (~24 min)
python steps/10_lora/lora_instructions.py                       # GPT-2 medium with LoRA on all 24 blocks (~25 min)
python steps/10_lora/lora_answer_and_score.py                   # 110 answers + Llama 3 grading (needs Ollama, ~10 min)
python steps/10_lora/compare_lora.py                            # step 8/9 vs LoRA table and chart

# step 11: KV cache
python steps/11_kv_cache/kv_benchmark.py --model 124M --new_tokens 500   # with vs without cache (~2 min)
python steps/11_kv_cache/kv_benchmark.py --model 355M --new_tokens 500   # (~6 min)
python steps/11_kv_cache/kv_instruct_answers.py                          # step 9's 110 answers again, with cache (~3 min)

# step 12: Llama-style architecture (needs: pip install safetensors tokenizers)
python steps/12_llama_arch/parts_demo.py          # RMSNorm, RoPE, SwiGLU, GQA checked one by one (seconds)
python steps/12_llama_arch/download_qwen3.py      # Qwen3-0.6B weights, 1.4 GB
python steps/12_llama_arch/chat_qwen3.py          # Qwen3-0.6B running in my own code

# step 13: my own BPE tokenizer (seconds)
python steps/13_bpe/train_bpe.py

# step 14: DPO preference tuning of the step 9 model with LoRA (~35 min, ~2.5 GB RAM)
python steps/14_dpo/dpo_train.py

# step 15: web app for Qwen3-on-my-code (Streamlit Community Cloud runs steps/15_deploy/streamlit_app.py from this repo)
streamlit run steps/15_deploy/streamlit_app.py    # local test; needs: pip install streamlit huggingface_hub

# step 16: pretraining on 2 GPUs with DDP (run on Kaggle, GPU T4 x2; not on the laptop)
python steps/16_multi_gpu/prepare_tinystories.py                                     # 300 MB of TinyStories -> 76M tokens
torchrun --standalone --nproc_per_node=1 steps/16_multi_gpu/train_ddp.py --bench     # 1-GPU speed
torchrun --standalone --nproc_per_node=2 steps/16_multi_gpu/train_ddp.py --bench     # 2-GPU speed
torchrun --standalone --nproc_per_node=2 steps/16_multi_gpu/train_ddp.py             # 3,000 steps, ~30 min

# step 17: RAG over my own NOTES.md files with BM25 (~2 min)
python steps/17_rag/rag_eval.py

# step 18: tool calling: calculator, letter counter, notes search (~2 min)
python steps/18_tool_calling/tool_eval.py

# step 19: agent loop with tools from my own MCP server (~3 min)
python steps/19_agent/agent.py

# step 20: GRPO with a programmatic reward on arithmetic word problems (~22 min, ~3.5 GB RAM)
python steps/20_grpo/grpo_train.py
```

The seed is fixed (`torch.manual_seed(123)`), so you should get exactly these numbers:

```text
Parameters: 162,419,712
Ep 1 (Step 000000): Train loss 9.781, Val loss 9.933
...
Ep 7 (Step 000055): Train loss 2.104, Val loss 6.134     <- best validation loss
...
Ep 10 (Step 000085): Train loss 0.391, Val loss 6.452
Every effort moves you know," was one of the axioms he laid down across the Sevres and silver of an
exquisitely appointed luncheon-table, when, on a later day, I had again run over from Monte Carlo; and Mrs. Gis
```

I ran it three times (4.27, 4.35 and 4.36 minutes); every loss and every sentence was identical.

## What's inside

| Path | What it does |
|---|---|
| `steps/01_tokenizer` | How text becomes token IDs (BPE merges demo + GPT-2 tokenizer) |
| `steps/02_data_loader` | Input/target pairs: the target is the input shifted by one token |
| `steps/03_gpt_model` | The full GPT-2 model and its parameter count |
| `steps/04_loss` | Cross-entropy loss and perplexity of the untrained model (10.79, ~48.7k) |
| `steps/05_pretraining` | The training loop |
| `steps/06_generation` | Text generation with top-k and temperature |
| `steps/07_pretrained_gpt2` | What's inside a checkpoint, loading OpenAI's GPT-2 weights, my model vs GPT-2 |
| `steps/08_spam_classifier` | Fine-tuning GPT-2 into a spam / not-spam classifier, and what changes with the starting weights |
| `steps/09_instruction_finetuning` | Teaching GPT-2 medium (355M) to follow instructions, then grading its answers with Llama 3 |
| `steps/10_lora` | LoRA written from scratch: the spam classifier and GPT-2 medium again, with 2.7x and 26x fewer trainable weights |
| `steps/11_kv_cache` | A KV cache for faster generation: same tokens, 7.6x-9.7x faster |
| `steps/12_llama_arch` | RMSNorm, RoPE, SwiGLU and grouped-query attention from scratch; Qwen3-0.6B's weights loaded into that code |
| `steps/13_bpe` | A byte-level BPE tokenizer trained from scratch, compared with GPT-2's |
| `steps/14_dpo` | DPO preference tuning with LoRA, and how it over-optimised |
| `steps/15_deploy` | Chat app for Qwen3 on my code: Streamlit version (free) and a Hugging Face Space version (now needs PRO) |
| `steps/16_multi_gpu` | My GPT pretrained from scratch on TinyStories on 2 GPUs: DDP, fp16, gradient accumulation, cosine LR |
| `steps/17_rag` | Retrieval-augmented generation over this repo's notes: chunking + BM25 from scratch, evaluated question by question |
| `steps/18_tool_calling` | Qwen3 writes tool calls, my loop runs them (safe calculator, letter count, notes search) and feeds results back |
| `steps/19_agent` | An MCP server and client written from scratch (JSON-RPC over stdio) and an agent loop that discovers and chains tools |
| `steps/20_grpo` | GRPO (reinforcement learning with a reward Python can check) on Qwen3-0.6B + LoRA |
| `llm/` | The code the scripts share: data, attention, model, training, generation, GPT-2 weight loader, classification, instruction data, LoRA, KV cache, Qwen3 (Llama-style), BPE, DPO, RAG (BM25), tools, MCP client, GRPO, peak-RAM meter, run logs |
| `data/the-verdict.txt` | The entire training set: *The Verdict* by Edith Wharton (1908, public domain) |
| `logs/` | The unedited logs from my runs (they show the file names the scripts had at the time) |

Each `steps/` folder has a `NOTES.md` with the concepts behind that step.

## My experiments

| Experiment | Command | Result | Log |
|---|---|---|---|
| Baseline, 10 epochs | `pretrain.py` | train 0.391, val 6.452; epoch-10 output copied from the book | `logs/run1_10epochs.txt` |
| A: 3 epochs | `pretrain.py --epochs 3` | val 6.348; "and I had been." | `logs/expA_3epochs.txt` |
| A: 7 epochs | `pretrain.py --epochs 7` | best val 6.134; story-like but not copied | `logs/expA_7epochs.txt` |
| B: learning rate x10 | `pretrain.py --lr 0.004` | train 5.687, val 7.451; "the the the..." | `logs/expB_lr_0.004.txt` |
| C: temperature 0.1 / 1.4 / 3.0 | `generate.py --temperature 0.1` | recites line 17 / new text / falls apart | in the blog post |
| Checkpoint anatomy | `inspect_checkpoint.py` | 1,861.9 MB = 622.6 MB weights + 2 x 619.6 MB AdamW state; reload is bit-identical | `logs/inspect_checkpoint.txt` |
| OpenAI GPT-2 in my class | `load_openai_gpt2.py` | 124,439,808 unique params; "Every effort moves you forward." | `logs/load_openai_gpt2.txt` |
| Mine vs GPT-2 | `compare_with_gpt2.py` | loss on unseen text: 8.308 (mine) vs 3.444 (GPT-2) | `logs/compare_with_gpt2.txt` |
| Spam classifier | `finetune_spam.py --base gpt2 --train last_block` | test accuracy 95.67% (matches the book) | `logs/spam_gpt2_last_block.txt` |
| Does pretraining matter? | `--base random` / `--base mini` | 94.00% / 92.00% with the same recipe | `logs/spam_random_last_block.txt`, `logs/spam_mini_last_block.txt` |
| Head only, padding side | `--train head`, `--pad left` | GPT-2 80.67% -> 89.33% by moving the padding; random 83.67% | `logs/spam_compare_runs.txt` |
| Instruction fine-tuning | `finetune_instructions.py --train_blocks 12` | GPT-2 medium, last 12 of 24 blocks; val loss 3.762 -> 0.657 in 23.9 min | `logs/instruct_finetune.txt` |
| Grading the answers | `score_with_ollama.py` | Llama 3 average 42.15 / 100 on 109 of 110 test answers; median 20 | `logs/instruct_scores.txt` |
| LoRA spam classifier | `lora_spam.py --rank 16` | 2,666,528 trainable (vs 7,090,946); test accuracy 97.00%; 10.2 MB file | `logs/lora_spam_r16.txt` |
| LoRA instruction fine-tuning | `lora_instructions.py` | all 24 blocks, 7,898,384 trainable (26x fewer); val loss 0.654; 30.2 MB file; peak RAM 4.60 GB | `logs/lora_instruct.txt` |
| Grading the LoRA answers | `lora_answer_and_score.py` | Llama 3 average 46.80 / 100 on 110 of 110; median 37 (one run, one judge) | `logs/lora_answer_and_score.txt` |
| KV cache, GPT-2 124M | `kv_benchmark.py --model 124M` | same 500 tokens; 114.4 s -> 15.1 s (7.6x); 72 KB of cache per token | `logs/kv_benchmark_124M.txt` |
| KV cache, GPT-2 355M | `kv_benchmark.py --model 355M` | same 500 tokens; 322.6 s -> 33.2 s (9.7x); token 500 took 1,300 ms -> 71 ms | `logs/kv_benchmark_355M.txt` |
| KV cache on step 9's answers | `kv_instruct_answers.py` | 110 / 110 answers identical; 9.2 -> 2.9 min | `logs/kv_instruct_answers.txt` |
| Llama-style parts | `parts_demo.py` | RoPE score depends only on distance (+7.7215 at 5/2 and 105/102); GQA halves the KV cache (448 -> 224 KB/token) | `logs/llama_parts_demo.txt` |
| Qwen3-0.6B in my code | `chat_qwen3.py` | 596M params, 3.12 GB peak RAM, ~10 tokens/s; "Jane Austen", "cumulonimbus", 7 x 12 = 84 all right | `logs/qwen3_chat.txt` |
| My BPE tokenizer | `train_bpe.py` | 110 / 110 lossless; 2,000-token vocab: 3.01 bytes/token vs GPT-2's 3.76; Hindi falls back to 1 token per byte | `logs/bpe_train.txt` |
| DPO | `dpo_train.py` | val reward accuracy 0% -> 87%, margin +3.38, chosen preferred 51% -> 73%; but answers turned into repeated "kindly... happy" text (over-optimisation) | `logs/dpo_train.txt` |
| DDP speed, 1 vs 2 T4 | `train_ddp.py --bench` | 17,281 -> 30,295 tokens/s: 1.75x faster, 88% scaling efficiency | `logs/ddp_bench_2gpu.txt` |
| Pretraining on TinyStories | `train_ddp.py` | 77M params, 49M tokens in 28.4 min on 2x T4; train 1.730 / val 1.725 (step 5: 0.39 / 6.13) | `logs/ddp_train.txt` |
| RAG over my notes | `rag_eval.py` | 12 questions about my runs: 0 / 12 right without retrieval, 4 / 12 with (5 by hand); answer in top-3 pieces 9 / 12 | `logs/rag_eval.txt` |
| Live web app | `streamlit_app.py` | Qwen3-0.6B on my code in bfloat16 on Streamlit's free 2-core server: loads in 7.4 s, ~4 tokens/s ([link](https://arvind-qwen3-own-code.streamlit.app)) | `steps/15_deploy/NOTES.md` |
| Tool calling | `tool_eval.py` | 1 / 8 right alone, 5 / 8 with tools; every tool call it made was correct, all 3 misses were "didn't call a tool" | `logs/tool_eval.txt` |
| Agent + MCP | `agent.py` | 6 multi-step tasks, 11 tool calls via my MCP server: 2 / 6 solved (the script's check says 3; one was a false match) | `logs/agent_eval.txt` |
| GRPO | `grpo_train.py` | 20 steps, 160 samples, only 6 problems gave a gradient: held-out accuracy 0% -> 30%, `Answer: N` format 0% -> 43% (mostly learned to finish within 96 tokens) | `logs/grpo_train.txt` |

To check the memorisation yourself, search the training data for the model's epoch 8-10 sentences:

```powershell
Select-String -Path data\the-verdict.txt -Pattern "axioms he laid down", "self-confident moustache", "quite insensible to the irony"
```

They are lines 17, 55 and 119 of the book.

## Credits

- Book: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
  The code follows its [reference implementation](https://github.com/rasbt/LLMs-from-scratch) (Apache License 2.0).
- Data: *The Verdict*, Edith Wharton (1908, public domain), as distributed with the book's repository.
- Data: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), Almeida and Hidalgo,
  UCI Machine Learning Repository (CC BY 4.0). Downloaded by `prepare_data.py`, not stored in this repo.
- Data: the 1,100-example instruction dataset from the book's repository (Apache License 2.0).
  Downloaded by `steps/09_instruction_finetuning/prepare_data.py`.
- Judge: Meta Llama 3 8B, run locally with [Ollama](https://ollama.com).
