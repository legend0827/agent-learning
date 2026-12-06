from pathlib import Path

import p1_v01 as P

root = Path("/Users/kevin/WorkBuddy/AI学习")
notes = P.scan_notes(root)["notes"]
plan = P.plan_session(
    P.QUESTIONS[0],
    notes,
    budget_tokens=P.BUDGET_TOKENS,
    reserve_tokens=P.RESERVE_TOKENS,
)
print("问题：", P.QUESTIONS[0])
print("索引坐位：", plan["est_tokens"], "/", plan["usable"], "\n")


def model(messages):
    r = P.call_model(messages, P.TOOLS, max_tokens=512)
    msg = r.get("message") or {}
    for c in msg.get("tool_calls") or []:
        f = c.get("function") or {}
        print("  → 调用", f.get("name"), "|", (f.get("arguments") or "")[:180])
    if (msg.get("content") or "").strip():
        print("  → 文本", str(msg["content"])[:160].replace("\n", " "))
    return r


_orig = P.execute_note_tool


def traced(name, args, corpus_root):
    out = _orig(name, args, corpus_root)
    print("  ← 返回", str(out)[:220].replace("\n", " "))
    return out


P.execute_note_tool = traced

res = P.run_session(
    P.QUESTIONS[0],
    model=model,
    notes=notes,
    corpus_root=root,
    budget_tokens=P.BUDGET_TOKENS,
    reserve_tokens=P.RESERVE_TOKENS,
    max_turns=5,
)
print(
    "\nstop_reason:",
    res["stop_reason"],
    "| turns:",
    res["turns"],
    "| task_ok:",
    res["task_ok"],
)
