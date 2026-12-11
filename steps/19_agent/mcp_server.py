"""
A Model Context Protocol (MCP) server written from scratch: JSON-RPC 2.0 messages, one per line, over stdin/stdout.
No MCP SDK. Any MCP client (including my own in llm/mcp_client.py) can start it as a subprocess and use its tools.

Methods implemented: initialize, notifications/initialized, ping, tools/list, tools/call.
Tools: calculator, count_letter, search_notes (BM25 over this repo's NOTES.md files), read_note.

Run by the agent:  python steps/19_agent/agent.py   (it starts this server itself)
Try it by hand:    python steps/19_agent/mcp_server.py   then paste one JSON request per line
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.rag import BM25, chunk_markdown
from llm.tools import calculator, count_letter

PROTOCOL = "2025-06-18"
NOTES = {p.parent.name: p for p in sorted(ROOT.glob("steps/*/NOTES.md"))}
_chunks = [c for name, p in NOTES.items() for c in chunk_markdown(p.read_text(encoding="utf-8"), name)]
_index = BM25(_chunks)

TOOLS = {
    "calculator": {
        "fn": lambda expression: calculator(expression),
        "description": "Evaluate an arithmetic expression exactly (+ - * / // % ** and parentheses).",
        "inputSchema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    },
    "count_letter": {
        "fn": lambda text, letter: count_letter(text, letter),
        "description": "Count how many times a letter occurs in a word or text (case-insensitive).",
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}, "letter": {"type": "string"}},
                        "required": ["text", "letter"]},
    },
    "search_notes": {
        "fn": lambda query: [f"({c['source']}) {c['text']}" for c, _ in _index.search(query, k=3)],
        "description": "Search the notes of the user's own mini-llm project (his training runs, results and numbers). "
                       "Use for any question about 'my' runs, models or results. Returns 3 passages.",
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    "read_note": {
        "fn": lambda step: NOTES[step].read_text(encoding="utf-8")[:3000] if step in NOTES
        else f"unknown step; available: {', '.join(NOTES)}",
        "description": f"Read the first 3,000 characters of one step's NOTES.md. Steps: {', '.join(NOTES)}.",
        "inputSchema": {"type": "object", "properties": {"step": {"type": "string"}}, "required": ["step"]},
    },
}


def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:                                       # a notification: no reply allowed
        return None
    if method == "initialize":
        result = {"protocolVersion": PROTOCOL, "capabilities": {"tools": {"listChanged": False}},
                  "serverInfo": {"name": "mini-llm-tools", "version": "1.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [{"name": n, "description": t["description"], "inputSchema": t["inputSchema"]}
                            for n, t in TOOLS.items()]}
    elif method == "tools/call":
        name, args = msg["params"]["name"], msg["params"].get("arguments", {})
        if name not in TOOLS:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool: {name}"}}
        try:
            out = TOOLS[name]["fn"](**args)
            result = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}
        except Exception as e:                            # tool errors go back as results, so the model can react
            result = {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main():
    sys.stdin.reconfigure(encoding="utf-8")               # Windows pipes default to the local code page
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = handle(json.loads(line))
        except Exception as e:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {e}"}}
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
