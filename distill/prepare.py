"""Turn saved 30B sessions into training text: python prepare.py sessions.jsonl meta.json tasks/train.jsonl OUT.jsonl

Keeps one session per task: passed, no repeated calls, no shortened history, test files left alone, and something was run after the last
code edit. Of those, the one with the least text. The text follows Ollama's qwen3:4b-instruct template, not the Hugging Face one, which would
put an empty <think> block in the final answer that the model never sees in use. Each row is a list of [text, train on it?] parts.
"""
import collections, json, re, sys
from pathlib import Path

WRITES = ("edit_file", "write_file", "append_file")
TOOLS = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
%s
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


def calls(s):
    return [(i, c["function"]["name"], json.loads(c["function"]["arguments"])) for i, m in enumerate(s["messages"]) for c in m.get("tool_calls") or []]


def problem(s, files):
    """Why a session is not used, or None."""
    if not s["pass"]: return "failed"
    if s.get("repeated"): return "repeated calls"
    text = json.dumps(s["messages"])
    if "[old output" in text or "[Background" in text: return "shortened history"
    if s["messages"][-1]["role"] != "assistant" or s["messages"][-1].get("tool_calls"): return "no final answer"
    c = calls(s); code = [i for i, n, a in c if n in WRITES and str(a.get("path")).endswith(".py")]
    if any(n in WRITES and Path(str(a.get("path"))).name.startswith("test") and Path(str(a.get("path"))).name in files for _, n, a in c): return "changed a given test"
    if code and not any(n == "run" and i > max(code) for i, n, _ in c): return "did not run its last code edit"


def clean(text):
    return re.sub(r"\s*</?tool_call>\s*$", "", text or "").strip()   # qwen3-coder often ends its last answer with a stray tag


def go_json(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render(s, meta):
    tools = "\n".join('{"type": "function", "function": %s}' % go_json(t["function"]) for t in meta["tools"])
    parts = [[f"<|im_start|>system\n{meta['system'].replace('{ROOT}', s['root'])}\n\n{TOOLS % tools}<|im_end|>\n", False]]
    for m in s["messages"]:
        if m["role"] == "user": parts.append([f"<|im_start|>user\n{m['content']}<|im_end|>\n", False])
        elif m["role"] == "tool": parts.append([f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n", False])
        elif m["role"] == "assistant":
            blocks = [clean(m.get("content"))] if clean(m.get("content")) else []
            blocks += ['<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>' % (c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
            parts += [["<|im_start|>assistant\n", False], ["\n".join(blocks) + "<|im_end|>", True], ["\n", False]]
        else: raise ValueError(m["role"])
    return parts


def main(sessions, meta, tasks, out):
    meta = json.loads(Path(meta).read_text())
    files = {t["id"]: {Path(f).name for f in t["files"]} for t in map(json.loads, Path(tasks).read_text().splitlines())}
    why, best = collections.Counter(), {}
    for s in map(json.loads, Path(sessions).read_text().splitlines()):
        p = problem(s, files[s["id"]]); why[p or "usable"] += 1
        if p: continue
        size = len(json.dumps(s["messages"]))
        if s["id"] not in best or size < best[s["id"]][0]: best[s["id"]] = (size, s)
    rows = [dict(id=i, family=s["family"], parts=render(s, meta)) for i, (_, s) in sorted(best.items())]
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("sessions:", dict(why)); print("kept:", len(rows), dict(collections.Counter(r["family"] for r in rows)))


if __name__ == "__main__":
    main(*sys.argv[1:])
