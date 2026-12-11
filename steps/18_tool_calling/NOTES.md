# Step 18 — Tool calling: the model asks, my code does

A language model can't multiply big numbers reliably or count letters (it sees tokens, not characters), and it
doesn't know my project. Tool calling lets it ask for help: it writes a structured request, my code runs a real
function, and the result goes back into the conversation.

    model writes   <tool_call>{"name": "calculator", "arguments": {"expression": "48213 * 7129"}}</tool_call>
    my code runs   calculator("48213 * 7129")  ->  343710477
    model sees     <tool_response>343710477</tool_response>   and writes the final answer

`llm/tools.py` has three tools, Qwen3's own tool prompt format, and the parser:

- **calculator**: walks the Python syntax tree and allows only numbers and + − × ÷ // % **; no `eval`, no names, no calls.
  `__import__('os')`, `open('x')` and `2**1000` are all refused.
- **count_letter**: case-insensitive letter count.
- **search_notes**: the BM25 retriever from step 17 over my NOTES.md files.

`steps/18_tool_calling/tool_eval.py` asks 8 questions twice: model alone, then with the tools in a loop (up to 3 calls).
Expected answers are computed by Python.

## Result (`logs/tool_eval.txt`)

| Question | Alone | Tool call | With tools |
|---|---|---|---|
| 48213 × 7129 | "343, 800, 707" ✗ | `calculator("48213 * 7129")` = 343710477 | 343710477 ✓ |
| 987654 ÷ 321, 2 decimals | "≈ 309.85" ✗ | `calculator("987654 / 321")` = 3076.803738 | 3076.80 ✓ |
| 17.5% of 2480, + 333 | 0.175 × 2480 = "433", then stops ✗ | `calculator("2480 * 0.175 + 333")` = 767.0 | "17.5% of 2480 is 429, and 429 plus 333 is 767" ✓* |
| 2^20 − 12345 | 1,036,231 ✓ | `calculator("2**20 - 12345")` = 1036231 | 1036231 ✓ |
| r in "strawberry" | "once" ✗ | `count_letter("strawberry", "r")` = 3 | 3 ✓ |
| s in "mississippi" | "once" ✗ | **no call** | "contains 13 letters" ✗ |
| my LoRA spam accuracy | "not provided" ✗ | **no call** | "I don't have access..." ✗ |
| my KV cache speed-up | "approximately 10 times" ✗ | **no call** | "tools do not include a function..." ✗ |

**Alone 1 / 8, with tools 5 / 8.** 1.4 min, peak RAM 4.42 GB, 5 tool calls in total, every one well-formed JSON with the right arguments.

What it shows:
- **When it calls a tool, the answer is right**: 5 calls, 5 correct answers. The work moved from the model's weak spot
  (arithmetic on tokens) to code that can't get it wrong.
- *The 767 answer is right, but its explanation invents "429" for 17.5% of 2480 (it's 434). The model copied the tool's final
  number and made up the step in between. Correct answer, wrong reasoning: exactly the case a string check can't catch.
- **The failures are all "didn't call the tool".** For mississippi it answered a different question (13 letters, really 11).
  For my project facts it said it had no such tool, although `search_notes` was listed and described as "Arvind's mini-llm
  project... his own training runs". Choosing *which* tool fits a question is the hard part for a 0.6B model; bigger models,
  a clearer tool description ("use this for any question about 'my' runs") or a system prompt telling it to prefer tools would help.

## Interview points

- The model never executes anything; the host program does. That's where permissions, timeouts and input checks belong
  (here: the calculator's whitelist of syntax nodes).
- Tool calling = structured output + a loop: generate → parse → run → append result → generate again, with a cap on iterations.
- Errors are returned to the model as text so it can retry (`run_tool` turns exceptions into "error: ...").
- Evaluate tool selection (did it call, which tool, which arguments) separately from the final answer.
