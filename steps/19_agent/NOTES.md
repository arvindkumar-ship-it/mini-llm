# Step 19 — An agent loop and an MCP server, both from scratch

Step 18 let the model make one tool call. An **agent** keeps going: call a tool, read the result, decide the next call,
and stop when it can answer. **MCP** (Model Context Protocol) moves the tools out of the agent into a separate program
that any MCP client can plug into.

## The pieces

- `steps/19_agent/mcp_server.py`: an MCP server with no SDK. JSON-RPC 2.0, one message per line on stdin/stdout.
  Implements `initialize`, `notifications/initialized`, `ping`, `tools/list` and `tools/call`. Tools: calculator,
  count_letter, search_notes (BM25 over the NOTES files) and read_note. Tool errors come back as results with `isError`,
  unknown tools/methods as JSON-RPC errors.
- `llm/mcp_client.py`: starts the server as a subprocess, does the handshake, lists and calls tools, and converts MCP tool
  descriptions to the function format Qwen3's prompt expects. The agent never has the tools hard-coded: it discovers them.
- `steps/19_agent/agent.py`: Qwen3-0.6B (my code) in a loop of up to 6 steps, with a system instruction learned from step 18's
  misses: "use the tools for every calculation, letter count and question about my project; never guess".

The real handshake from the run (`logs/agent_eval.txt`):

    -> {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", ...}}
    <- {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {...}}, ...}}
    -> {"jsonrpc": "2.0", "method": "notifications/initialized"}
    -> {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    <- {"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "calculator", ...}]}}

## Six tasks, each needing at least two steps

2.3 min, peak RAM 3.94 GB, 27 MCP messages, 11 tool calls (1 returned an error).

| Task | What the agent did | Final answer | Right? |
|---|---|---|---|
| (48213 × 7129) − 2^20 | `calculator("48213 * 7129 - 2^20")` = 342661901 | 342661901 | ✓ |
| s in mississippi + r in strawberry | `count_letter` → 4, `count_letter` → 3 | "The sum ... is 3" | ✗ (7) |
| e in "reference" × 12 | `count_letter` → 4, then no calculator | "The final result is 4" | ✗ (48) |
| LoRA spam accuracy − step 8 accuracy (from my notes) | `search_notes` ×2 | 97.00% and 95.67%, difference 1.33 | ✓ |
| 202,619,904 ÷ LoRA's trainable params (from my notes) | `search_notes`; `calculator("202619904 / (number of trainable parameters...)")` → SyntaxError; `search_notes` again | found 7,898,384, then wrote "28,700,000" without calculating | ✗ (25.65) |
| 500 tokens ÷ seconds with the KV cache, 355M (from my notes) | `search_notes`; `calculator("500 * 355 / 60")` | "15.1 seconds ... 33.1 tokens/s" (the 124M numbers) | ✗ (15.06) |

**Solved: 2 / 6.** The script printed 3 / 6: its string check accepted "15.1" (one of the allowed roundings of 15.06) when it
appeared as "15.1 seconds" in a wrong answer. I'm counting it as a miss; a checker that only looks for a number in the
text can be fooled by the same number meaning something else.

## What the agent got right, and where it broke

- **Tool use improved over step 18.** With the instruction, it now called `search_notes` for questions about my runs
  (step 18: 0 of 2) and retrieved the right step's notes in all 3 such tasks. It called `count_letter` correctly every time.
- **It stops one step too early.** Twice it had the right intermediate numbers (4 and 3; 4) and then wrote the final
  answer itself instead of calling the calculator, and the 0.6B model's own arithmetic was wrong ("3", "4").
- **It doesn't carry results into the next call.** `calculator("202619904 / (number of trainable parameters LoRA used...)")`:
  it put a description instead of the number it had just found. The error came back, it searched again, and then guessed.
- **Wrong row, again.** As in step 17, it pulled the 124M numbers from a table that also holds the 355M ones.

Planning several steps and passing values between them is where small models fall down; this is why agents use larger
models, and why agent evaluations score the whole trajectory (right tools, right arguments, right final answer), not only
the last sentence.

## Interview points

- MCP separates tools from the model app: the same server works with any MCP client; the protocol is plain JSON-RPC 2.0
  with an initialize handshake, capability negotiation, `tools/list` and `tools/call`.
- Agent loop = generate → parse tool calls → execute → append results → repeat, with a step limit and errors fed back.
- The host (my code) is the security boundary: the calculator accepts only arithmetic syntax; `read_note` only reads known files.
- Evaluate trajectories: tool choice, argument correctness, recovery from errors, final answer, and how the checker can be fooled.
