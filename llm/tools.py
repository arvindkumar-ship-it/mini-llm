"""
Tool calling, from scratch: the model doesn't run anything itself. It writes a request like

    <tool_call>
    {"name": "calculator", "arguments": {"expression": "48213 * 7129"}}
    </tool_call>

my code parses it, runs the real function, and feeds the result back as <tool_response>...</tool_response>;
then the model continues and writes the final answer. This file has the tools, the Qwen3 prompt format
for them, and the parser.
"""
import ast
import json
import operator
import re

TOOLS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression exactly. Supports + - * / // % ** and parentheses.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "e.g. (2480 * 0.175) + 333"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "count_letter",
        "description": "Count how many times a letter occurs in a word or text (case-insensitive).",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}, "letter": {"type": "string"}}, "required": ["text", "letter"]}}},
    {"type": "function", "function": {
        "name": "search_notes",
        "description": "Search the notes of Arvind's mini-llm project (his own training runs and their numbers). "
                       "Returns the 3 most relevant passages.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}}, "required": ["query"]}}},
]

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculator(expression):
    """Safe: walks the syntax tree and only allows numbers and arithmetic (no eval, no names, no calls)."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"not allowed: {ast.dump(node)[:40]}")
    value = ev(ast.parse(expression.replace("^", "**").replace(",", ""), mode="eval").body)
    return round(value, 6) if isinstance(value, float) else value


def count_letter(text, letter):
    return text.lower().count(letter.lower())


def system_prompt(tools=TOOLS, instruction=""):
    """Qwen3's own tool-use format (from its chat template); an optional instruction goes before the tools."""
    lines = "\n".join(json.dumps(t) for t in tools)
    head = f"{instruction}\n\n" if instruction else ""
    return (f"<|im_start|>system\n{head}# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            f"{lines}\n</tools>\n\nFor each function call, return a json object with function name and arguments "
            "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
            "<args-json-object>}\n</tool_call><|im_end|>\n")


def parse_tool_calls(text):
    calls = []
    for raw in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.S):
        try:
            obj = json.loads(raw)
            calls.append((obj["name"], obj.get("arguments", {})))
        except (json.JSONDecodeError, KeyError, TypeError):
            calls.append(("__invalid__", {"raw": raw[:200]}))
    return calls


def run_tool(name, args, registry):
    try:
        if name not in registry:
            return f"error: unknown tool {name}"
        return json.dumps(registry[name](**args), ensure_ascii=False)
    except Exception as e:                               # the model sees the error and can try again
        return f"error: {type(e).__name__}: {e}"
