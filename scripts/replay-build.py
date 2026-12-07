#!/usr/bin/env python3
"""Build a replay set of real Qwen4 agent requests from pi session logs (Phase 4.2).

Each pi session (~/.pi/agent/sessions/*/*.jsonl) stores the system prompt sections and every message. The request
for an assistant step is the system prompt plus all messages before it, which this rebuilds in OpenAI chat format:
thinking -> reasoning_content, toolCall -> tool_calls, toolResult -> role "tool". Screenshots in tool results become
a text placeholder (the replay server is started without the vision projector). pi does not log its tool schemas,
so the five tools it used (read, bash, edit, write, task_complete) get schemas built from the argument names seen.

Selection: SESSIONS sessions per project with at least MIN_STEPS Qwen4 steps, and in each a run of RUN consecutive
steps from a random start (seeded), skipping steps that ended in an error or whose prompt was over MAX_INPUT tokens.
Consecutive steps let the server reuse the cached prefix, as it does in a real agent loop.

  replay-build.py --out results/<dir>/replay.jsonl [--seed 7]
"""
import argparse, glob, json, os, random
from pathlib import Path

SESSIONS_DIR = Path.home() / ".pi/agent/sessions"
PROJECTS = ("--home-nipuna-code-pi-hill-drive--", "--home-nipuna-code-pi-lanka-village--")
SECTION_ORDER = ("preamble", "tools", "rules", "docs", "project_context", "skills", "cwd")

TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read file contents", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"},
                                         "limit": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Execute bash commands (ls, grep, find, etc.)",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
                    "required": ["command"]}}},
    {"type": "function", "function": {"name": "edit", "description": "Make precise file edits with exact text "
     "replacement, including multiple disjoint edits in one call", "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object", "properties": {
             "oldText": {"type": "string"}, "newText": {"type": "string"}}, "required": ["oldText", "newText"]}}},
         "required": ["path", "edits"]}}},
    {"type": "function", "function": {"name": "write", "description": "Create or overwrite files", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "task_complete", "description": "Record that the current task is done "
     "or partially done", "parameters": {"type": "object", "properties": {"task_id": {"type": "string"},
         "status": {"type": "string"}, "summary": {"type": "string"}}, "required": ["task_id", "status", "summary"]}}},
]


def text_of(content):
    if isinstance(content, str):
        return content
    out = []
    for c in content:
        if c["type"] == "text":
            out.append(c["text"])
        elif c["type"] == "image":
            out.append("[screenshot omitted in replay]")
    return "\n".join(out)


def convert(m):
    role = m["role"]
    if role == "user":
        return {"role": "user", "content": text_of(m["content"])}
    if role == "toolResult":
        return {"role": "tool", "tool_call_id": m["toolCallId"], "content": text_of(m["content"])}
    if role == "assistant":
        out = {"role": "assistant", "content": ""}
        thinking = [c["thinking"] for c in m["content"] if c["type"] == "thinking"]
        texts = [c["text"] for c in m["content"] if c["type"] == "text"]
        calls = [c for c in m["content"] if c["type"] == "toolCall"]
        if thinking:
            out["reasoning_content"] = "\n".join(thinking)
        out["content"] = "\n".join(texts)
        if calls:
            out["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                "name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in calls]
        return out
    raise ValueError(role)


def load(path):
    system, history, steps = None, [], []
    for line in open(path):
        r = json.loads(line)
        m = r.get("message")
        if not m:
            continue
        if m["role"] == "system":
            secs = m["sections"]
            system = "\n\n".join(secs[k] for k in SECTION_ORDER if secs.get(k))
            continue
        if m["role"] == "assistant":
            if m.get("stopReason") == "error":
                continue
            if "qwen4" in str(m.get("model", "")):
                u = m.get("usage") or {}
                steps.append({"history": [{"role": "system", "content": system}] + list(history),
                              "orig_output_tokens": u.get("output", 0),
                              "orig_input_tokens": u.get("input", 0) + u.get("cacheRead", 0),
                              "thinking_level": m.get("thinkingLevel", "medium")})
        history.append(convert(m))
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sessions", type=int, default=4, help="sessions per project")
    ap.add_argument("--run", type=int, default=5, help="consecutive steps per session")
    ap.add_argument("--min-steps", type=int, default=30)
    ap.add_argument("--max-input", type=int, default=100000)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = []
    for proj in PROJECTS:
        files = sorted(glob.glob(str(SESSIONS_DIR / proj / "*.jsonl")))
        cands = []
        for f in files:
            steps = load(f)
            if len(steps) >= a.min_steps:
                cands.append((f, steps))
        for f, steps in rng.sample(cands, a.sessions):
            ok = [i for i, s in enumerate(steps) if s["orig_input_tokens"] <= a.max_input]
            starts = [i for i in ok if all(j in ok for j in range(i, i + a.run))]
            i0 = rng.choice(starts)
            for i in range(i0, i0 + a.run):
                s = steps[i]
                out.append({"id": f"{Path(f).stem[:19]}#{i}", "session": os.path.relpath(f, SESSIONS_DIR),
                            "step": i, "messages": s["history"], "tools": TOOLS,
                            "orig_output_tokens": s["orig_output_tokens"],
                            "orig_input_tokens": s["orig_input_tokens"], "thinking_level": s["thinking_level"]})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in out:
        print(r["id"], "input", r["orig_input_tokens"], "output", r["orig_output_tokens"], r["thinking_level"])
    print(len(out), "requests ->", a.out)


if __name__ == "__main__":
    main()
