"""
A minimal MCP client, from scratch: start a server as a subprocess and talk JSON-RPC 2.0 over its stdin/stdout.

    with MCPClient([sys.executable, "steps/19_agent/mcp_server.py"]) as mcp:
        tools = mcp.list_tools()
        text, is_error = mcp.call_tool("calculator", {"expression": "2 + 2"})
"""
import json
import subprocess


class MCPClient:
    def __init__(self, command, log=None):
        self.command, self.log, self.next_id = command, log, 1

    def __enter__(self):
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     encoding="utf-8", bufsize=1)
        self.server = self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                                  "clientInfo": {"name": "mini-llm-agent", "version": "1.0"}})
        self.notify("notifications/initialized")
        return self

    def __exit__(self, *exc):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)

    def _send(self, msg):
        line = json.dumps(msg, ensure_ascii=False)
        if self.log is not None:
            self.log.append(("->", line))
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def notify(self, method, params=None):
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method, params=None):
        mid, self.next_id = self.next_id, self.next_id + 1
        self._send({"jsonrpc": "2.0", "id": mid, "method": method, **({"params": params} if params else {})})
        line = self.proc.stdout.readline()
        if self.log is not None:
            self.log.append(("<-", line.strip()))
        reply = json.loads(line)
        if reply.get("id") != mid:
            raise RuntimeError(f"reply id {reply.get('id')} != request id {mid}")
        if "error" in reply:
            raise RuntimeError(reply["error"]["message"])
        return reply["result"]

    def list_tools(self):
        return self.request("tools/list")["tools"]

    def call_tool(self, name, arguments):
        r = self.request("tools/call", {"name": name, "arguments": arguments})
        return "\n".join(c.get("text", "") for c in r["content"]), r.get("isError", False)


def as_qwen_tools(mcp_tools):
    """MCP tool descriptions -> the OpenAI-style function schema Qwen3's prompt expects."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["inputSchema"]}} for t in mcp_tools]
