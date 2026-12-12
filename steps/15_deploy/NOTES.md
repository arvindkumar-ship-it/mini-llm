# Step 15 — Putting my Qwen3 code online

**Live app: https://arvind-qwen3-own-code.streamlit.app**

Anyone with the link can chat with Qwen3-0.6B running on `llm/qwen3.py`, the Llama-style decoder from step 12
(RMSNorm, RoPE, SwiGLU, grouped-query attention, KV cache), not on the transformers library. The weights are Qwen's
(Apache 2.0), downloaded from the Hugging Face Hub by the server on first start.

## Where it runs, and why there

| Tried | What happened |
|---|---|
| Hugging Face Space (Gradio), `space/` + `push_space.py` | The upload script logged in and called the Hub, which answered `402 Payment Required`: Gradio and Docker Spaces on free CPU now need a PRO subscription (`logs/deploy_space.txt`). The code is kept in `space/` in case that changes. |
| **Streamlit Community Cloud**, `streamlit_app.py` | Free, builds straight from this GitHub repo, no Docker on my laptop. This is the live one. |

Streamlit's free tier gives an app at most about 2.7 GB of RAM and 2 CPU cores. Qwen3-0.6B in float32 is 2.4 GB of
weights alone, so the app keeps them in **bfloat16 (1.2 GB)**. That needed one fix in `llm/qwen3.py`: the RoPE cos/sin
tables are float32, so they are now cast to the weights' dtype before rotating q and k. On a small random model the
bfloat16 and float32 versions gave the same greedy tokens.

## The app (`steps/15_deploy/streamlit_app.py`)

- Loads the model once per server (`st.cache_resource`) and keeps it for every visitor.
- Chat history of the last few turns goes into Qwen3's chat format; thinking mode is switched off for short answers.
- Answers stream token by token, generated with the KV cache; each answer shows its token count and speed.
- One KV cache is shared, so a lock lets one answer run at a time.
- CPU-only PyTorch in `requirements.txt` keeps the build small.

## First run (12 Dec 2026)

Deployed from `main`, Python 3.12. The page reports **596,049,920 parameters in bfloat16, loaded in 7.4 s**.

| Question | Answer | Speed |
|---|---|---|
| Name the author of 'Pride and Prejudice'. | The author of *Pride and Prejudice* is **Jane Austen**. | 18 tokens in 4.3 s (4.2 tokens/s), 24-token prompt |

4.2 tokens/s on the free 2-core server, against about 9.5 on my laptop's 16 threads in float32 (step 12):
fewer cores, and bfloat16 matrix maths on a CPU without native bfloat16 support.

Screenshot: `blog/part10/streamlit_live.jpg` (outside the repo).

## Poking at it myself (same session, later turns)

| Question | Answer | Right? |
|---|---|---|
| which is greater 9.9 or 9.11 | 9.9 is greater than 9.11. | ✓ (a classic trap for language models) |
| for example?? (after "what can you do") | Sure! For example, I can help with tasks like writing, math problems, coding... | fine, generic |
| number of "R" in strawberry | The number of "R" in "strawberry" is **1**. | ✗ (it's 3) |

The strawberry answer took 17 tokens in 8.9 s (**1.9 tokens/s**) with a **122-token prompt**, against 4.2 tokens/s with a
24-token prompt on the first question. The app sends the last few turns as context, so every new question carries the
whole chat: a longer prefill and a bigger KV cache to attend over at every step, on 2 cores.

The letter count fails for the same reason as in step 18: the model sees tokens (pieces like `straw` + `berry`), not
letters, so it can't count them by looking. In step 18, with a `count_letter` tool, it got exactly this question right (3).
This app has no tools, so the wrong answer stays, and it's kept here as found.

Screenshots: `blog/part10/live_test_strawberry_speed.png`, `blog/part10/live_test_chat.png`.

## Limits, honestly

- Free hosting sleeps when unused; the first visitor after a sleep waits for the model to load again.
- One answer at a time: a second visitor waits for the first answer to finish.
- No quantization, API server or Docker image here (they were on my first plan for this step); the goal was a public
  link to my own model code, and this is the smallest thing that does that for free.

## Interview points

- Memory decides the hosting: weights × bytes per parameter + runtime; bfloat16 halves it with little quality loss.
- Load once, serve many: cache the model at process level, not per request.
- A shared KV cache must be locked (or kept per request) when requests can overlap.
- Streaming tokens makes a slow model feel usable: the first words show after the prompt is processed, not after the whole answer.
