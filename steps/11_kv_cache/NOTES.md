# Step 11 — KV cache: stop re-reading the whole sentence for every new word

## The idea

Generation adds one token at a time. Without a cache, each step feeds the **whole** sequence
through the model again, so the 500th token re-processes all 503 tokens before it. But inside
attention, the keys and values of the old tokens come out exactly the same as last step.
Only the new token is new.

A KV cache keeps them:

- **Prefill:** the prompt goes through the model once; every attention layer stores K and V for every prompt token.
- **Decode:** each step feeds only the ONE new token. Its key and value are appended to the cache,
  and its query attends over all cached keys and values.
- The causal mask still applies: the new token at position `p` may look at positions `0..p`.
  Positional embeddings continue from `p` instead of restarting at 0.

Cost: memory. Per token the cache holds K and V for every layer: `2 x layers x emb_dim x 4 bytes` (float32).

Code: `llm/kv_cache.py`. `GPTModelKV` has the same parameter names as `GPTModel`, so the step 7 and
step 9 checkpoints load unchanged. The benchmark even shares the same weight tensors between the two
models (`load_state_dict(..., assign=True)`), so it needs no second copy in RAM.

## Run 1 and 2 — same model, same prompt, with and without cache

Prompt "Every effort moves you" (4 tokens), 500 new tokens, greedy, no early stop. OpenAI's GPT-2 weights.

| | GPT-2 124M | GPT-2 355M |
|---|---|---|
| Same 500 tokens with and without cache | True | True |
| Without cache | 114.4 s (4.4 tokens/s) | 322.6 s (1.6 tokens/s) |
| With KV cache | 15.1 s (33.1 tokens/s) | 33.2 s (15.1 tokens/s) |
| Speed-up | **7.6x** | **9.7x** |
| Time for token 1 / 100 / 250 / 500, no cache | 22 / 108 / 212 / 515 ms | 84 / 283 / 699 / 1,300 ms |
| Time for token 1 / 100 / 250 / 500, KV cache | 24 / 26 / 31 / 76 ms | 73 / 65 / 66 / 71 ms |
| Cache after 503 tokens | 35.4 MB (72 KB per token) | 94.3 MB (192 KB per token) |
| Full 1,024-token context | 72 MB | 192 MB |
| Peak RAM (process) | 1.52 GB | 3.41 GB |

![per-token time, 355M](../../logs/kv_benchmark_355M_steps.png)

Without a cache, each new token costs more than the last, because the sequence it re-reads keeps
growing. With the cache the 355M model spends about 70 ms on every token, the 1st and the 500th alike.
The 124M cached line creeps up a little at the end (median 29 ms, last token 76 ms): attention still
looks at every cached token, and the cache is grown with `torch.cat`, which copies it each step.
Both get more noticeable for longer sequences; pre-allocating the cache would remove the copying.

The bigger model gains more (9.7x vs 7.6x): 24 layers of repeated work saved instead of 12.

The text itself is classic greedy decoding: GPT-2 124M wrote "The first/second/.../ninth step is to
understand the importance of your work." and GPT-2 355M wrote "I will not let you down." 17 times.
The cache made it faster, not smarter.

Logs: `logs/kv_benchmark_124M.txt`, `logs/kv_benchmark_355M.txt` (+ `.json` with every step's time, `_steps.png`)

## Run 3 — the real job: step 9's 110 test answers again

The step 9 model (`gpt2_355M_instruct.pth`) answered the same 110 test instructions, same settings
(greedy, up to 256 tokens, stop at `<|endoftext|>`), now with the cache, and each answer was compared
with the answer step 9 saved.

| | Step 9, no cache | KV cache |
|---|---|---|
| Time for 110 answers | 9.2 min | **2.9 min** |
| Identical to step 9's answers | — | **110 / 110** |
| Tokens generated | | 2,596 (14.9 tokens/s) |
| Peak RAM (process) | not measured | 3.33 GB |

All 110 answers came out word for word the same, which is the real proof the cache is correct.

3.2x here vs 9.7x in run 2 because the answers are short: 2,596 tokens over 110 answers is about
24 tokens each, after a prompt of roughly 50 to 90 tokens. The longer the generation, the more
repeated work the cache removes. Also, step 9 ran on a different day, so this speed comparison is rough;
runs 1 and 2 timed both versions back to back.

Log: `logs/kv_instruct_answers.txt` (+ `.json`)

## Interview points

- Why only K and V, not Q? The query of an old token is never used again: only the newest token
  asks "what should come next". Keys and values of old tokens are read at every step.
- Why are the outputs identical? Same weights, same math; the cache only skips recomputing numbers
  that would come out the same. Tiny float differences are possible in principle (different matmul
  shapes), but here all 500 + 500 tokens and all 110 answers matched exactly.
- What does the cache cost? Memory that grows with sequence length, layers, width and batch size.
  For big models with long contexts the KV cache, not the weights, is often what fills GPU memory.
  That's why newer models share K/V across heads (grouped-query attention), which comes up in the Llama step.
- Prefill vs decode: prefill processes the whole prompt in parallel (compute-heavy); decode is one token
  at a time (memory-bandwidth-heavy). Servers optimise them separately.
- What happens at the context limit? This version stops at 1,024 tokens. Sliding the window would
  invalidate the cached positions, so the cache would have to be rebuilt.
