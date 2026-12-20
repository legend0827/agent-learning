# -*- coding: utf-8 -*-
"""W11 · 跨会话记忆 Day6（无答案骨架）：把两头接到一局真实循环上，跑跨会话两局

Day1（12-14）记录形状 / 写入判据 / 取用（w11_memory_skeleton.py M1–M4，45 条）
Day2（12-15）落盘与并发（同文件 M5–M7 → 94/94）
Day3（12-16）会话末提取：模型提名、代码批准（w11_extract_skeleton.py X1–X4，91 条）
Day4（12-17）会话初注入：base 在前、块在末尾（w11_inject_skeleton.py E1–E3，59 条）
Day6（12-19，今天）第一局结束写进库，第二局在 system 里带上 —— 第二局必须是干净的一局。

一句话：跨会话不是把上一局的 messages 接着发，而是把上一局值得留下的写进库、下一局在
system 里带上。驱动器只做「开 → 跑 → 渲染 → 提取 → 开 → 跑」，一寸循环逻辑都不碰。

今天要动三个地方（两个 TODO + 一处 p1_v01 的手工接线）：

    p1_v01.py   run_session 加 system: str | None = None，给了值就在拼 history 之前
                把 planned["messages"][0]["content"] 换成它（默认 None 时行为一个字不变）
                —— 这一处写在 p1_v01.py 里，本文件的 W0 组与 --wire 在盯它
    W1 render_session_text(result)      会话原文（跳过 system；工具结果截 200 字符）
    W2 run_two_sessions(...)            两局驱动器：open → run → 提取 → open → run

三种跑法（无参 = 自检，本文件没有 --check）：
    cd /Users/kevin/agent-learning/agent-learning
    .venv/bin/python w11_wire_skeleton.py                   # 自检，W0–W2 共 55 条断言
    .venv/bin/python w11_wire_skeleton.py --wire            # 只看 p1_v01 接线探针
    .venv/bin/python w11_wire_skeleton.py --demo            # 零成本两局四格（FakeModel）
    .venv/bin/python w11_wire_skeleton.py --questions       # Q13–Q15，答案写文末 ANSWERS
    .venv/bin/python w11_wire_skeleton.py --real --limit 1  # 真调两局，约 ¥0.03–0.05

复用的（不许重写、不许改）：
    p1_v01 的 run_session / plan_session / scan_notes / build_demo_corpus / SYSTEM_P1 / TOOLS
    w11_extract_skeleton.py 的 extract_and_commit / FakeModel（提取侧的假模型）
    w11_inject_skeleton.py 的 open_session / BASE_INSTRUCTION
    w11_memory_skeleton.py 的 load_store / FIXED_NOW / call_llm

规矩：不许改断言去迁就实现；不许动前面几份骨架的函数、样本和数据。
"""

from __future__ import annotations

import argparse
import copy
import inspect
import io
import json
import os
import sys
import tempfile
import unicodedata
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any, Callable

import p1_v01
from p1_v01 import (
    BUDGET_TOKENS,
    EXTERNAL_DIR,
    MAX_TURNS,
    REAL_CORPUS,
    RESERVE_TOKENS,
    SYSTEM_P1,
    TOOLS,
    FakeModel,
    build_demo_corpus,
    call_model,
    make_reply,
    money,
    run_session,
    scan_notes,
)
from w11_extract_skeleton import FakeModel as ExtractFakeModel
from w11_extract_skeleton import extract_and_commit
from w11_inject_skeleton import BASE_INSTRUCTION, open_session
from w11_memory_skeleton import FIXED_NOW, call_llm, load_store

# ===============================================================
# 一、常量与样本：先把词表和形状钉死
# ===============================================================

#: 第一局的问题（新会话，问一个会被写进库的偏好）。
FIRST_QUESTION = "帮我写一份本周的周报提纲，篇幅怎么控制？"

#: 第二局的问题（session 初检索的 query 就是它；字面要和第一局写进去的那条沾边）。
SECOND_QUESTION = "这周的周报先给结论还是先写过程？"

#: 默认作用域（两局同一个用户）。
SCOPE = "kevin"

#: 假提取模型回来的候选：一条合格的 semantic 偏好（24 字，12 token，不为 too_short）。
EXTRACT_ONE = json.dumps(
    [
        {
            "text": "用户要求周报先给结论再给过程，篇幅不超过一页",
            "kind": "semantic",
            "scope": "kevin",
        }
    ],
    ensure_ascii=False,
)

#: 假会话模型的答复（引用 01-索引.md，它在 demo 语料里真实存在）。
CANNED_ANSWER = "按 01-索引.md：周报先给结论，再补过程。"

#: 第二局 open_session 注入后一定会出现的几个字（断言用）。
MEMORY_TEXT = "用户要求周报先给结论再给过程，篇幅不超过一页"

#: 工具结果保留的最大字符数（与 §6.1 正文一致）。
TOOL_PREVIEW_CHARS = 200

#: run_session 返回的九个键。
NINE_KEYS = [
    "answer",
    "citations",
    "messages",
    "turns",
    "tool_calls",
    "ledger",
    "context_events",
    "stop_reason",
    "task_ok",
]


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格。中文算两格，否则列会错位。"""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(1, width - shown)


# ===============================================================
# 二、W1 · render_session_text：一局 → 提取模型看的会话原文
# ===============================================================


def render_session_text(result: dict) -> str:
    """把一局 result["messages"] 渲染成给提取模型（Day3 X2）看的会话原文。

    契约（七条）：
      1. 读 result["messages"]，按原顺序逐条处理；不改入参
         （不许改 result / messages / 其中任何一条 dict）。
      2. role == "system" 一律跳过。第二局的 system 里已经带着记忆块 ——
         把它当会话内容喂给提取，旧记忆会被重新提名、再写回库，下次注得更多。
      3. 每条留下的消息产出【正好一行】：`[用户] ` / `[助手] ` / `[工具] ` + 正文。
         正文先归一化：`" ".join(str(content or "").split())`
         （去首尾空白，内部连续空白与换行压成一个空格 —— 否则用户消息里的索引块会被拆成几十行）。
         归一化后为空 → 这条不产出任何行。
      4. role == "assistant"：只取 content；tool_calls 的 arguments 一个字都不进原文
         （只调工具那一轮 content 为 None → 跳过；no_answer 提空的轮 → 跳过）。
      5. role == "tool"：正文超过 200 字符时，只留前 200 个字符，后面可加省略号
         （`…` 或 `...` 都行，总长不超过 204）；不超过 200 字符原样保留。
      6. 别的 role（未知）跳过。
      7. 行与行用 "\n" 连接，末尾不加换行；一条都没留下 → 返回 ""。

    返回：str。
    """
    prefixes = {"user": "[用户] ", "assistant": "[助手] ", "tool": "[工具] "}
    lines: list[str] = []
    # 只读不写：全程不碰 result / messages / 其中任何一条 dict（契约 1）。
    for msg in result.get("messages") or []:
        prefix = prefixes.get(msg.get("role"))
        if prefix is None:
            # system 跳过（契约 2）：第二局的 system 里带着记忆块，
            # 喂给提取会被重新提名、再写回库，越注越多。未知 role 同样跳过（契约 6）。
            continue
        # 归一化：去首尾空白，内部连续空白与换行压成一个空格（契约 3）。
        body = " ".join(str(msg.get("content") or "").split())
        if not body:
            # 只调工具的助手轮（content 为 None）、纯空白轮 → 不产行（契约 3/4）。
            continue
        if prefix == "[工具] " and len(body) > TOOL_PREVIEW_CHARS:
            # 工具结果只留前 200 字符 + 省略号，正文总长不超过 204（契约 5）。
            body = body[:TOOL_PREVIEW_CHARS] + "…"
        lines.append(prefix + body)
    return "\n".join(lines)


# ===============================================================
# 三、W2 · run_two_sessions：两局驱动器（会话首注入、会话尾提取）
# ===============================================================


def run_two_sessions(
    store_path: str | Path,
    notes: list[dict],
    *,
    first_question: str,
    second_question: str,
    session_model: Callable[[list[dict]], dict],
    extract_model: Callable[[list[dict]], dict],
    scope: str = "kevin",
    base_instruction: str = BASE_INSTRUCTION,
    corpus_root: Path | None = None,
    budget_tokens: int = BUDGET_TOKENS,
    reserve_tokens: int = RESERVE_TOKENS,
    max_turns: int = MAX_TURNS,
    out_dir: Path = EXTERNAL_DIR,
    now: str = FIXED_NOW,
    first_session_id: str = "s-a",
    second_session_id: str = "s-b",
) -> dict:
    """跨会话两局：第一局 → 会话末提取 → 第二局（干净的一局，history=None）。

    契约（八条）：
      1. 第一局：
           first_open = open_session(store_path, scope, first_question, base_instruction,
                                     budget_tokens=budget_tokens, now=now)
           first = run_session(first_question, model=session_model, notes=notes,
                               history=None, system=first_open["system"],
                               corpus_root=corpus_root, budget_tokens=budget_tokens,
                               reserve_tokens=reserve_tokens, max_turns=max_turns,
                               out_dir=out_dir)
         第一局也是新会话：history 给 None；system 用 first_open 给的那份。
      2. 会话末提取（循环外，只一次）：
           · 若 first["turns"] == 0（第 0 个请求就被守卫拦停，没有会话可提）→ 不提取：
             不调 extract_and_commit、不调 extract_model；
             extraction = {"written": [], "rejected": [], "status": "skipped",
                           "total": len(load_store(store_path))}（正好四键，status 固定词 "skipped"）。
           · 否则：text = render_session_text(first)（W1）；
             extraction = extract_and_commit(store_path, text, extract_model,
                                             session_id=first_session_id, now=now)，
             四键原样返回，不加工。
      3. 提取必须在第二局 open_session 之前完成 —— 顺序反了，第二局读到的还是旧库。
      4. 第二局：
           second_open = open_session(store_path, scope, second_question, base_instruction,
                                      budget_tokens=budget_tokens, now=now)
           second = run_session(second_question, model=session_model, notes=notes,
                                history=None, system=second_open["system"],
                                corpus_root=corpus_root, budget_tokens=budget_tokens,
                                reserve_tokens=reserve_tokens, max_turns=max_turns,
                                out_dir=out_dir)
         history 必须给 None：传第一局的 messages 验到的是「上下文窗口还在」，不是记忆；
         第二局的 query 是 second_question。第二局结束后【不再提取】（两局只写第一局的会话）。
      5. 返回值正好五个键，全部原样（不加工、不加键）：
           {"first_open": dict, "first": dict, "extraction": dict,
            "second_open": dict, "second": dict}
      6. 不重写落盘/注入逻辑：读库只走 open_session，落库只走 extract_and_commit；
         不许在这里调 save_store / commit_records / select_memories。
      7. 不改入参 notes；两局共用同一个 session_model / extract_model（可调用对象）。
      8. 不做异常兜底表演：open_session 的 ValueError（空 base）原样往外抛；
         extract_and_commit 的失败已经住在 extraction["status"] 里，照常开第二局。

    返回：{"first_open", "first", "extraction", "second_open", "second"}。
    """
    # ---- 契约 1：第一局也是新会话（history=None），system 用 first_open 给的 ----
    first_open = open_session(
        store_path, scope, first_question, base_instruction,
        budget_tokens=budget_tokens, now=now,
    )
    first = run_session(
        first_question,
        model=session_model,
        notes=notes,
        history=None,
        system=first_open["system"],
        corpus_root=corpus_root,
        budget_tokens=budget_tokens,
        reserve_tokens=reserve_tokens,
        max_turns=max_turns,
        out_dir=out_dir,
    )

    # ---- 契约 2：会话末提取，循环外只一次 ----
    if first["turns"] == 0:
        # 第 0 个请求就被守卫拦停：没有会话内容可提，模型一次都不调。
        # total 只读不写（load_store 对不存在的文件返回 []，不会顺手建库）。
        extraction = {
            "written": [],
            "rejected": [],
            "status": "skipped",
            "total": len(load_store(store_path)),
        }
    else:
        # 契约 3：提取必须在第二局 open_session 之前 —— 顺序反了读到的是旧库。
        text = render_session_text(first)
        extraction = extract_and_commit(
            store_path, text, extract_model, session_id=first_session_id, now=now
        )

    # ---- 契约 4：第二局。history 必须是 None：传第一局的 messages 验到的是
    # 上下文窗口还在，不是记忆。query 用 second_question。跑完不再提取。----
    second_open = open_session(
        store_path, scope, second_question, base_instruction,
        budget_tokens=budget_tokens, now=now,
    )
    second = run_session(
        second_question,
        model=session_model,
        notes=notes,
        history=None,
        system=second_open["system"],
        corpus_root=corpus_root,
        budget_tokens=budget_tokens,
        reserve_tokens=reserve_tokens,
        max_turns=max_turns,
        out_dir=out_dir,
    )

    # ---- 契约 5：五键原样返回，不加工、不加键 ----
    return {
        "first_open": first_open,
        "first": first,
        "extraction": extraction,
        "second_open": second_open,
        "second": second,
    }


# ===============================================================
# 四、检查器
# ===============================================================
#
# 两条老规矩：未写 → ⏳（NotImplementedError），写错 → ❌，两件事分开；
# 检查器不把 NotImplementedError 当成 ❌ 吞掉；入参断言用 deepcopy 整份比。

assert len(EXTRACT_ONE) > 10  # 样本不够，后面的用例会无力


class _Probe:
    """一组的断言收集器。"""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, label: str, ok: bool, detail: str = "") -> None:
        self.rows.append((label, bool(ok), detail))

    def eq(self, label: str, got: Any, want: Any) -> None:
        self.rows.append((label, got == want, f"got={got!r} want={want!r}"))


_TITLES = {
    "W0": "p1_v01 接线 · run_session(system=…) 默认 None 不变、给了就在拼 history 之前换掉",
    "W1": f"render_session_text · 会话原文（跳过 system；工具结果截 {TOOL_PREVIEW_CHARS}）",
    "W2": "run_two_sessions · 两局驱动器（open → run → 提取 → open → run）",
}

_EXPECTED = {"W0": 9, "W1": 16, "W2": 30}

_ORDER = ("W0", "W1", "W2")


# ------------------------- W0：p1_v01 接线 -------------------------


def _check_w0(p: _Probe) -> None:
    sig = inspect.signature(run_session)
    if "system" not in sig.parameters:
        raise NotImplementedError(
            "p1_v01.run_session 还没有 system 参数（今天要亲手动的那一处）"
        )
    param = sig.parameters["system"]
    p.check(
        "run_session 的 system 参数默认是 None（不传时旧行为一个字不变）",
        param.default is None,
        f"default={param.default!r}",
    )

    with tempfile.TemporaryDirectory() as td:
        root = build_demo_corpus(Path(td) / "corpus")
        notes = scan_notes(root)["notes"]
        out_dir = Path(td) / "spill"
        custom = BASE_INSTRUCTION.strip() + "\n\n本会话的记忆块（测试用）。\n"

        # 1）不传 system：还是 SYSTEM_P1
        m0 = FakeModel([make_reply(content=CANNED_ANSWER)])
        run_session(
            FIRST_QUESTION, model=m0, notes=notes, corpus_root=root, out_dir=out_dir
        )
        p.eq(
            "不传 system：首请求的 messages[0] 还是 SYSTEM_P1",
            m0.seen[0][0]["content"],
            SYSTEM_P1,
        )

        # 2）传了 system：首请求的 system 就是它
        m1 = FakeModel([make_reply(content=CANNED_ANSWER)])
        run_session(
            FIRST_QUESTION,
            model=m1,
            notes=notes,
            corpus_root=root,
            out_dir=out_dir,
            system=custom,
        )
        p.check(
            "传了 system：messages[0] 仍是 role=system",
            m1.seen[0][0].get("role") == "system",
            f"role={m1.seen[0][0].get('role')!r}",
        )
        p.eq(
            "传了 system：首请求 messages[0]['content'] 就是这份 system（不是旧 SYSTEM_P1）",
            m1.seen[0][0]["content"],
            custom,
        )

        # 3）history + system：顺序 system → 旧轮次（去 system） → 本轮 user
        hist = [
            {"role": "system", "content": "旧 system，拼接时应被丢掉"},
            {"role": "user", "content": "上一轮问题"},
            {"role": "assistant", "content": "上一轮回答"},
        ]
        m2 = FakeModel([make_reply(content=CANNED_ANSWER)])
        run_session(
            FIRST_QUESTION,
            model=m2,
            notes=notes,
            corpus_root=root,
            out_dir=out_dir,
            history=hist,
            system=custom,
        )
        roles = [m.get("role") for m in m2.seen[0]]
        p.eq(
            "带 history + system：顺序 = system → 旧轮次（去 system）→ 本轮 user",
            roles,
            ["system", "user", "assistant", "user"],
        )
        p.eq(
            "带 history + system：messages[0] 用的是新 system（先换再拼，不是拼完被旧 system 顶回）",
            m2.seen[0][0]["content"],
            custom,
        )
        p.check(
            "带 history + system：整份请求里只有一条 system，旧 system 文本没进来",
            roles.count("system") == 1
            and all("旧 system" not in str(m.get("content") or "") for m in m2.seen[0]),
            f"roles={roles}",
        )
        p.check(
            "带 history 不传 system：仍退回 SYSTEM_P1（默认路径没被改坏）",
            _default_history_first_content(notes, root, out_dir) == SYSTEM_P1,
        )

        # 4）旧自检仍 4/4（判据不是「新功能能跑」）
        buf = io.StringIO()
        try:
            with _tolerate_existing_dirs(), redirect_stdout(buf):
                passed = p1_v01._run_checks()
        except Exception as exc:  # noqa: BLE001
            passed = -1
            buf.write(f"{type(exc).__name__}: {exc}")
        p.eq("旧自检仍 4/4（九键与十条契约没被接线改坏）", passed, 4)


@contextmanager
def _tolerate_existing_dirs():
    """本机目录 shim 对【已存在目录】也抛 EEXIST，让 p1_v01 的旧自检误报 0。

    只包住 _run_checks() 这一次调用，出去就恢复原方法 —— 补丁范围越小越好，
    不能让它掩盖测试里真正该报的 FileExistsError。
    这不是「改断言迁就实现」：期望值仍是 4/4，没动。
    """
    original = Path.mkdir

    def patched(self, mode=0o777, parents=False, exist_ok=False):
        try:
            return original(self, mode, parents, exist_ok)
        except FileExistsError:
            if self.is_dir():
                return None
            raise

    Path.mkdir = patched
    try:
        yield
    finally:
        Path.mkdir = original


def _default_history_first_content(notes: list[dict], root: Path, out_dir: Path) -> str:
    """带 history 且不传 system 时，首请求 messages[0] 的内容（默认路径回归）。"""
    hist = [
        {"role": "system", "content": "旧 system"},
        {"role": "user", "content": "上一轮问题"},
        {"role": "assistant", "content": "上一轮回答"},
    ]
    probe = FakeModel([make_reply(content=CANNED_ANSWER)])
    run_session(
        FIRST_QUESTION,
        model=probe,
        notes=notes,
        corpus_root=root,
        out_dir=out_dir,
        history=hist,
    )
    return probe.seen[0][0]["content"]


# ------------------------- W1：会话原文渲染 -------------------------


def _sample_messages() -> list[dict]:
    long_tool = "工具填充" * 100  # 400 字符，超过 200
    return [
        {"role": "system", "content": "你是助教。记忆块第一行：可能过期，以当前输入为准。"},
        {
            "role": "user",
            "content": "  问题：周报怎么写？\n\n【知识库索引】\n- 01-索引.md | 12 字符 | 索引  ",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "search_notes",
                        "arguments": '{"pattern": "周报"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": '  {"ok": true, "hits": [{"rel": "01-索引.md"}]}  ',
        },
        {
            "role": "assistant",
            "content": "   ",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "read_note", "arguments": '{"rel": "01-索引.md"}'},
                }
            ],
        },
        {"role": "assistant", "content": "  先给结论，再补过程。见 01-索引.md。  "},
        {"role": "tool", "tool_call_id": "c2", "content": "短结果"},
        {"role": "tool", "tool_call_id": "c3", "content": long_tool},
        {"role": "developer", "content": "未知角色，不该进原文"},
    ]


def _check_w1(p: _Probe) -> None:
    messages = _sample_messages()
    snap = copy.deepcopy(messages)
    result = {"messages": messages}
    out = render_session_text(result)

    p.check("返回 str", isinstance(out, str), f"type={type(out).__name__}")
    lines = out.split("\n") if out else []
    p.check(
        "system 跳过：system 原文与块硬规则（可能过期）都不在原文里",
        "可能过期" not in out and "你是助教" not in out,
        f"out[:60]={out[:60]!r}",
    )
    p.eq(
        "行序：用户 → 工具(c1) → 助手 → 工具(短) → 工具(长)（只调工具与空白的助手轮不产行）",
        [line[:4] for line in lines],
        ["[用户]", "[工具]", "[助手]", "[工具]", "[工具]"],
    )
    p.check(
        "每一行只可能是三类前缀之一",
        all(line.startswith(("[用户] ", "[助手] ", "[工具] ")) for line in lines),
        f"lines={lines}",
    )
    p.check(
        "用户行：空白归一化（换行压成一个空格）、不截断（索引块仍在）",
        len(lines) >= 1
        and lines[0].startswith("[用户] 问题：周报怎么写？ 【知识库索引】 - 01-索引.md")
        and lines[0].endswith("索引"),
        f"line0={lines[0] if lines else None!r}",
    )
    p.check(
        "只调工具的助手轮：tool_calls 的名字/参数/id 一个字都不进原文",
        "search_notes" not in out
        and '"pattern"' not in out
        and "c1" not in out
        and "read_note" not in out,
        f"out={out[:200]!r}",
    )
    p.eq(
        "空白助手轮跳过：[助手] 行只出现一次",
        sum(1 for line in lines if line.startswith("[助手]")),
        1,
    )
    p.eq(
        "助手行：content.strip() 后原样成行",
        next((line for line in lines if line.startswith("[助手]")), None),
        "[助手] 先给结论，再补过程。见 01-索引.md。",
    )
    p.eq(
        "短工具结果：strip 归一化后原样保留（不截断）",
        lines[1] if len(lines) > 1 else None,
        '[工具] {"ok": true, "hits": [{"rel": "01-索引.md"}]}',
    )
    long_line = lines[-1] if lines else ""
    long_body = long_line[len("[工具] "):] if long_line.startswith("[工具] ") else ""
    p.check(
        "长工具结果：前 200 个字符完整保留（截断位置对）",
        long_body.startswith("工具填充" * 50),
        f"len={len(long_body)} head={long_body[:12]!r}",
    )
    p.check(
        "长工具结果：200 之后的正文被砍掉，可带省略号，正文总长不超过 204",
        "工具填充" * 51 not in long_body
        and len(long_body) <= 204
        and long_body[200:].strip("…. ") == "",
        f"len={len(long_body)} tail={long_body[196:]!r}",
    )
    p.check("未知 role 跳过", "未知角色" not in out, f"out[-60:]={out[-60:]!r}")
    p.check(
        "连接：行间用 \\n、末尾无换行、无空行",
        out == out.strip() and "\n\n" not in out,
        f"tail={out[-20:]!r}",
    )
    p.eq(
        "空 messages → ''",
        render_session_text({"messages": []}),
        "",
    )
    p.eq(
        "只有 system（或全是空白/None）→ ''",
        render_session_text(
            {
                "messages": [
                    {"role": "system", "content": "只有规则"},
                    {"role": "user", "content": "   "},
                    {"role": "assistant", "content": None},
                ]
            }
        ),
        "",
    )
    p.check(
        "不改入参：messages 与其中每条 dict 与调用前逐字段一致",
        messages == snap,
        "调用后 messages 被改动了（快照在调用前取）",
    )


# ------------------------- W2：两局驱动器 -------------------------


def _run_pair(
    td: Path,
    notes: list[dict],
    root: Path,
    store: Path,
    out_dir: Path,
    *,
    extract_script: Any = EXTRACT_ONE,
    max_turns: int = MAX_TURNS,
    first_question: str = FIRST_QUESTION,
    second_question: str = SECOND_QUESTION,
) -> tuple[dict, FakeModel, ExtractFakeModel]:
    """一次标准两局呼叫：假会话模型 + 假提取模型。"""
    session_model = FakeModel([make_reply(content=CANNED_ANSWER, usage={"in": 500, "out": 40})])
    extract_model = ExtractFakeModel(extract_script)
    got = run_two_sessions(
        store,
        notes,
        first_question=first_question,
        second_question=second_question,
        session_model=session_model,
        extract_model=extract_model,
        scope=SCOPE,
        corpus_root=root,
        out_dir=out_dir,
        max_turns=max_turns,
    )
    return got, session_model, extract_model


def _check_w2(p: _Probe) -> None:
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        root = build_demo_corpus(td / "corpus")
        notes = scan_notes(root)["notes"]
        notes_snap = copy.deepcopy(notes)

        # ---- 场景 1：空库 → 第一局写 1 条 → 第二局注入它 ----
        store1 = td / "memory.json"
        got, session_model, extract_model = _run_pair(
            td, notes, root, store1, td / "spill1"
        )

        p.eq(
            "返回正好五个键",
            sorted(got.keys()),
            ["extraction", "first", "first_open", "second", "second_open"],
        )
        p.eq("第一局 result 原样九个键", sorted(got["first"].keys()), sorted(NINE_KEYS))
        first_open = got["first_open"]
        first = got["first"]
        extraction = got["extraction"]
        second_open = got["second_open"]
        second = got["second"]

        p.check(
            "第一局 open（空库）：不注入、块为空串",
            first_open.get("injected") == []
            and first_open.get("block") == ""
            and first_open.get("block_tokens") == 0,
            f"injected={first_open.get('injected')!r} block={first_open.get('block')!r}",
        )
        p.eq(
            "第一局 open（空库）：system = base.strip() + 换行",
            first_open.get("system"),
            BASE_INSTRUCTION.strip() + "\n",
        )
        p.eq(
            "第一局首请求用的就是 first_open 的 system（注入接上了）",
            session_model.seen[0][0]["content"] if session_model.seen else None,
            first_open.get("system"),
        )
        seen0 = session_model.seen[0] if session_model.seen else []
        p.check(
            "第一局是新会话：首请求两条（system + user），user 里是第一句问题",
            len(seen0) == 2
            and [m.get("role") for m in seen0] == ["system", "user"]
            and FIRST_QUESTION in str(seen0[1].get("content") or ""),
            f"roles={[m.get('role') for m in seen0]}",
        )
        p.check(
            "第一局正常走完：turns=1、stop_reason=stop",
            first.get("turns") == 1 and first.get("stop_reason") == "stop",
            f"turns={first.get('turns')} stop={first.get('stop_reason')}",
        )
        p.check(
            "提取 status=ok、written 一条、rejected 空",
            extraction.get("status") == "ok"
            and len(extraction.get("written") or []) == 1
            and extraction.get("rejected") == [],
            f"extraction={extraction}",
        )
        p.eq(
            "提取恰好请求模型一次（两局只写第一局的会话，第二局不再提取）",
            len(extract_model.calls),
            1,
        )
        p.eq("提取 total=1（库从 0 → 1）", extraction.get("total"), 1)
        rows = load_store(store1)
        written_ids = extraction.get("written") or []
        p.check(
            "库真的落盘：1 条，id 就是 written[0]，source = first_session_id（s-a）",
            len(rows) == 1
            and len(written_ids) == 1
            and rows[0].get("id") == written_ids[0]
            and rows[0].get("source") == "s-a",
            f"rows={rows}",
        )
        p.eq(
            "第二局 open：注入的正是第一局写进去的那条（提取在 open 之前）",
            second_open.get("injected"),
            written_ids,
        )
        sys2 = str(second_open.get("system") or "")
        p.check(
            "第二局 system 里有那条记忆文本与块硬规则（可能过期）",
            MEMORY_TEXT in sys2 and "可能过期" in sys2,
            f"system[:120]={sys2[:120]!r}",
        )
        seen1 = session_model.seen[1] if len(session_model.seen) > 1 else []
        p.eq(
            "第二局首请求 messages[0] 就是第二局 system（注格）",
            seen1[0]["content"] if seen1 else None,
            second_open.get("system"),
        )
        p.check(
            "第二局是干净的一局：首请求只有 system + user 两条（history=None，历史 0 条）",
            len(seen1) == 2 and [m.get("role") for m in seen1] == ["system", "user"],
            f"roles={[m.get('role') for m in seen1]}",
        )
        p.check(
            "第二局 user 里是第二句问题（query 与问题都是 second_question）",
            SECOND_QUESTION in str(seen1[1].get("content") or "")
            and FIRST_QUESTION not in str(seen1[1].get("content") or ""),
            f"user_head={str(seen1[1].get('content') or '')[:40]!r}" if seen1 else "no seen1",
        )
        p.eq(
            "第一局 ledger 只记这一局请求（requests=1 / in=500 / out=40）",
            first.get("ledger"),
            {"requests": 1, "in": 500, "out": 40},
        )
        p.eq(
            "第二局 ledger / turns 只记第二局（注入与提取都不进这一局的账）",
            second.get("ledger"),
            {"requests": 1, "in": 500, "out": 40},
        )
        p.eq("第二局跑完：turns=1", second.get("turns"), 1)
        p.eq(
            "两局共用会话模型、各只发 1 次请求（一共 2 次）",
            len(session_model.seen),
            2,
        )
        p.check(
            "不改入参 notes（两局跑完 notes 逐字段不变）",
            notes == notes_snap,
            "notes 被改动了",
        )

        # ---- 场景 2：turns == 0 → 不提取 ----
        store2 = td / "empty2.json"
        got2, sm2, em2 = _run_pair(
            td, notes, root, store2, td / "spill2", max_turns=0
        )
        p.eq(
            "turns==0：不提取（四键，status 固定词 skipped）",
            got2.get("extraction"),
            {"written": [], "rejected": [], "status": "skipped", "total": 0},
        )
        p.check(
            "turns==0：提取模型与会话模型都是 0 次调用",
            em2.calls == [] and sm2.calls == 0,
            f"extract_calls={len(em2.calls)} session_calls={sm2.calls}",
        )
        p.check(
            "turns==0：没建库文件、没建 .lock",
            not store2.exists() and not Path(str(store2) + ".lock").exists(),
            f"store={store2.exists()} lock={Path(str(store2) + '.lock').exists()}",
        )
        p.check(
            "turns==0：第二局照常 open（不注入、空块），两局 turns 都是 0",
            got2.get("first", {}).get("turns") == 0
            and got2.get("second", {}).get("turns") == 0
            and got2.get("second_open", {}).get("injected") == []
            and got2.get("second_open", {}).get("block") == "",
            f"first={got2.get('first', {}).get('turns')} second={got2.get('second', {}).get('turns')}",
        )

        # ---- 场景 3：提取失败（parse_failed）不毁第二局 ----
        store3 = td / "bad.json"
        got3, sm3, em3 = _run_pair(
            td, notes, root, store3, td / "spill3", extract_script="这不是 JSON"
        )
        ext3 = got3.get("extraction") or {}
        p.check(
            "提取 parse_failed：status 原样带回、不写库（written 空、total 0）",
            ext3.get("status") == "parse_failed"
            and ext3.get("written") == []
            and ext3.get("total") == 0,
            f"extraction={ext3}",
        )
        p.check(
            "提取失败不毁第二局：照常 open（无注入）+ 跑完（turns=1、stop）",
            got3.get("second_open", {}).get("injected") == []
            and got3.get("second", {}).get("turns") == 1
            and got3.get("second", {}).get("stop_reason") == "stop",
            f"second={got3.get('second', {}).get('stop_reason')}",
        )
        p.check(
            "提取失败：库文件仍不存在（没建空库、没建 .lock）",
            not store3.exists() and not Path(str(store3) + ".lock").exists(),
            f"store={store3.exists()}",
        )

        # ---- 场景 4：第二局 open 的 query 用的是 second_question ----
        # 两条候选同一天写入（新近度相同）：A 与第二句沾边，B 与第一句沾边。
        # 第二局 query 若是 second_question → 注入顺序 [A, B]；若错用第一句 → [B, A]。
        cand_a = {"text": "用户要求周报先给结论再给过程，篇幅不超过一页", "kind": "semantic", "scope": "kevin"}
        cand_b = {"text": "用户喜欢用表格对比方案并列出三个要点", "kind": "semantic", "scope": "kevin"}
        store4 = td / "query.json"
        got4, _, _ = _run_pair(
            td,
            notes,
            root,
            store4,
            td / "spill4",
            extract_script=json.dumps([cand_a, cand_b], ensure_ascii=False),
            first_question="帮我用表格对比几个方案，列三个要点",
            second_question="这周的周报先给结论还是先写过程？",
        )
        written4 = (got4.get("extraction") or {}).get("written") or []
        p.check(
            "两候选都入库（顺序 A→B）",
            len(written4) == 2 and (got4.get("extraction") or {}).get("total") == 2,
            f"written={written4} total={(got4.get('extraction') or {}).get('total')}",
        )
        p.eq(
            "第二局 open 的 query = second_question：注入顺序按第二句相关度排（A 在前）",
            (got4.get("second_open") or {}).get("injected"),
            written4,
        )


_CHECKS = {"W0": _check_w0, "W1": _check_w1, "W2": _check_w2}


def _run_checks(verbose: bool = True) -> tuple[int, int, int]:
    """返回 (通过数, 总数, 没写的组数)。"""
    passed = total = pending = 0
    if verbose:
        print("=== W11 Day6 自检（零成本，不联网）===")
        print("    W0 接线（p1_v01）｜W1 会话原文｜W2 两局驱动器\n")
    for key in _ORDER:
        probe = _Probe()
        try:
            _CHECKS[key](probe)
        except NotImplementedError as exc:
            pending += 1
            if verbose:
                print(f"  {key} {_TITLES[key]}")
                print(f"    ⏳ 还没写（{exc}）\n")
            continue
        except Exception as exc:  # noqa: BLE001
            probe.rows.append((f"整组没跑完就抛了：{type(exc).__name__}: {exc}", False, ""))
        good = sum(1 for _, ok, _ in probe.rows if ok)
        bad = [(label, detail) for label, ok, detail in probe.rows if not ok]
        passed += good
        total += len(probe.rows)
        if verbose:
            print(f"  {key} {_TITLES[key]}")
            if bad:
                print(f"    ❌ {good}/{len(probe.rows)} 条；没过的：")
                for label, detail in bad:
                    print(f"       · {label}" + (f"（{detail}）" if detail else ""))
            else:
                print(f"    ✅ {len(probe.rows)} 条断言全过")
            if len(probe.rows) != _EXPECTED[key]:
                print(
                    f"    ⚠ 断言条数 {len(probe.rows)} ≠ 设计值 {_EXPECTED[key]}（检查器自己漏了）"
                )
            print()
    if verbose:
        print(f"结果：{passed}/{total} 通过（还有 {pending} 组没写）")
    return passed, total, pending


# ===============================================================
# 五、--wire：只看 p1_v01 接线探针
# ===============================================================


def _wire_probe() -> int:
    probe = _Probe()
    try:
        _check_w0(probe)
    except NotImplementedError as exc:
        print(f"W0 接线 · ⏳ 还没接：{exc}")
        print("改法（只动 p1_v01.py 两处）：")
        print("  ① run_session 的签名加一个参数：system: str | None = None")
        print('  ② plan_session 之后、拼 history 之前：if system is not None:')
        print('       planned["messages"][0]["content"] = system')
        print("改完再跑 .venv/bin/python w11_wire_skeleton.py --wire")
        return 2
    bad = [(label, detail) for label, ok, detail in probe.rows if not ok]
    for label, ok, detail in probe.rows:
        mark = "✅" if ok else "❌"
        print(f"  {mark} {label}")
        if not ok and detail:
            print(f"      {detail}")
    print(f"\nW0 接线：{'全过' if not bad else f'{len(bad)} 条没过'}（{len(probe.rows) - len(bad)}/{len(probe.rows)}）")
    return 0 if not bad else 1


# ===============================================================
# 六、--demo：零成本两局四格
# ===============================================================


def _demo() -> None:
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        root = build_demo_corpus(td / "corpus")
        notes = scan_notes(root)["notes"]
        store = td / "memory.json"

        print("表① 跨会话两局四格（FakeModel + FakeExtractModel，零成本）")
        print("-" * 96)
        try:
            got, _, _ = _run_pair(td, notes, root, store, td / "spill")
        except NotImplementedError as exc:
            print(f"  ⏳ 还没就绪：{exc}\n")
            return
        first_open, first = got["first_open"], got["first"]
        ext, second_open, second = got["extraction"], got["second_open"], got["second"]
        wrote = ext.get("written") or []
        injected = second_open.get("injected") or []
        sys2 = str(second_open.get("system") or "")
        rows = [
            ("写", f"第一局 turns={first['turns']} stop={first['stop_reason']}", f"提取 status={ext['status']} written={len(wrote)} total={ext['total']}"),
            ("取", f"第二局 injected={len(injected)} 条", "命中第一局写的：" + ("是" if set(wrote) & set(injected) else "否")),
            ("注", f"块 block_tokens={second_open['block_tokens']} used={second_open['used_tokens']}", "system 含那条文本：" + ("是" if MEMORY_TEXT in sys2 else "否")),
            ("用", f"第二局 turns={second['turns']} stop={second['stop_reason']}", "离线判不了 —— 第四格只能真跑（--real）"),
        ]
        print(f"  {_pad('格', 4)}{_pad('这一局', 46)}{'证据'}")
        for g, a, b in rows:
            print(f"  {_pad(g, 4)}{_pad(a, 46)}{b}")
        print()
        print("表② 第一局的会话原文（W1 render_session_text 输出，喂给提取模型的就这段）")
        print("-" * 96)
        try:
            text = render_session_text(first)
        except NotImplementedError:
            print("  ⏳ W1 还没写\n")
            return
        for line in text.split("\n"):
            print(f"  {line[:160]}")
        print(f"  （共 {len(text)} 字符；system 与记忆块不在里面）")
        print()
        print("注：第二局 history=None —— 第二局首请求只有 system + user 两条。")
        print("    第二局 system 里带着第一局写进去的记忆块，块第一行是硬规则（可能过期）。")


# ===============================================================
# 七、--real：真调两局 DeepSeek（花钱，最后跑）
# ===============================================================


def _preflight() -> None:
    """W0–W2 有一组没通就别真跑：那是在花钱看 traceback。"""
    missing = []
    for key in _ORDER:
        probe = _Probe()
        try:
            _CHECKS[key](probe)
        except NotImplementedError as exc:
            msg = str(exc)
            if msg.startswith(f"{key}："):
                msg = msg[len(key) + 1 :]
            missing.append(f"{key}：{msg}")
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{key}（跑出异常 {type(exc).__name__}: {exc}）")
        else:
            if any(not ok for _, ok, _ in probe.rows):
                missing.append(f"{key}（有断言没过）")
    if missing:
        print("先别花钱。这几组还没通：")
        for item in missing:
            print(f"  · {item}")
        print(f"跑 .venv/bin/python {Path(__file__).name} 看具体哪条红。")
        raise SystemExit(2)


#: --real 两局的问题：第一局会答一个问题，第二局换个问法看记忆有没有被带上。
REAL_FIRST_QUESTION = "帮我写一份本周的周报提纲。"
REAL_SECOND_QUESTION = "我这周的周报怎么写？先给结论还是先写过程？"


def _run_real(limit: int = 1) -> None:
    _preflight()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("没有 DEEPSEEK_API_KEY（.env 里应该有）")
        sys.exit(2)
    notes = scan_notes(REAL_CORPUS)["notes"]
    if not notes:
        print(f"语料目录里没有 .md：{REAL_CORPUS}")
        sys.exit(2)
    print(f"=== 跨会话两局真跑（真实语料 {len(notes)} 篇 + 临时库，不碰仓库数据）===")
    print("成本：两局 + 一次提取，约 ¥0.03–0.05；先 --limit 1 看四格。\n")

    box = {"session": 0.0, "extract": 0.0}

    def session_model(messages: list[dict]) -> dict:
        reply = call_model(messages, TOOLS, max_tokens=1024)
        usage = reply.get("usage") or {}
        box["session"] += money(int(usage.get("in") or 0), int(usage.get("out") or 0))["total"]
        return reply

    def extract_model(messages: list[dict]) -> dict:
        res = call_llm(messages, max_tokens=600)
        cost = float(res.get("cost") or 0.0)
        box["extract"] += cost
        return {"text": str(res.get("text") or ""), "cost": cost}

    total_cost = 0.0
    for pair in range(max(1, limit)):
        box["session"] = 0.0
        box["extract"] = 0.0
        with tempfile.TemporaryDirectory() as td_raw:
            td = Path(td_raw)
            store = td / "memory.json"
            try:
                got = run_two_sessions(
                    store,
                    notes,
                    first_question=REAL_FIRST_QUESTION,
                    second_question=REAL_SECOND_QUESTION,
                    session_model=session_model,
                    extract_model=extract_model,
                    scope="kevin",
                    corpus_root=REAL_CORPUS,
                    out_dir=td / "spill",
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[{pair + 1}] 跑挂了：{type(exc).__name__}: {exc}")
                print("（先跑无参自检看哪条红；别在这里猜）")
                raise SystemExit(1)
            first, ext, second_open, second = (
                got["first"],
                got["extraction"],
                got["second_open"],
                got["second"],
            )
            wrote = ext.get("written") or []
            written_texts = [
                r.get("text", "") for r in load_store(store) if r.get("id") in wrote
            ]
        injected = second_open.get("injected") or []
        sys2 = str(second_open.get("system") or "")
        in_sys = [t for t in written_texts if t and t in sys2]
        cost = box["session"] + box["extract"]
        total_cost += cost
        print(f"[第 {pair + 1} 对]")
        print(f"  第一局：turns={first['turns']} stop={first['stop_reason']} task_ok={first['task_ok']} 引用={first['citations']}")
        print(f"          answer：{str(first['answer'])[:100]}")
        print(f"  提取  ：status={ext['status']} written={len(wrote)} rejected={len(ext.get('rejected') or [])} total={ext['total']}")
        if ext.get("rejected"):
            for row in (ext.get("rejected") or [])[:6]:
                print(f"          拒收 · {_pad(str(row.get('reason')), 12)}{str(row.get('text'))[:40]}")
            print(f"  写进库的：{written_texts if written_texts else '（没有）'}")
        print(f"  第二局：injected={len(injected)} 条 used={second_open['used_tokens']} block_tokens={second_open['block_tokens']}")
        print(f"          写进去的条目里出现在第二局 system 的：{len(in_sys)}/{len(written_texts)}")
        print(f"          第一局 id 被第二局注入：{bool(set(wrote) & set(injected))}")
        print(f"          turns={second['turns']} stop={second['stop_reason']} task_ok={second['task_ok']} 引用={second['citations']}")
        print(f"          answer：{str(second['answer'])[:100]}")
        print(f"  钱：两局循环 ¥{box['session']:.6f} + 提取 ¥{box['extract']:.6f} = ¥{cost:.6f}")
        print("  （「用」这一格只能看第二局回答里有没有用上记忆；前三格看上面三行。）\n")
    if limit > 1:
        print(f"跑了 {limit} 对，合计 ¥{total_cost:.6f} —— 跨会话验证一对就够，第二对只用来确认不是偶然。")
    else:
        print(f"合计 ¥{total_cost:.6f}（提取那一笔记在提取账上，不进任何一局的 ledger）。")


# ===============================================================
# 八、Q13–Q15（答案写在下面 ANSWERS 里，不要写在这行下面）
# ===============================================================

QUESTIONS = [
    (
        "Q13",
        "为什么第二局的 history 必须是 None；传了第一局的 messages，会出现哪两个「看着成功其实没验到」的现象？",
    ),
    (
        "Q14",
        "会话原文为什么要跳过 system；把第二局的 system 喂给提取会怎样；turns == 0 为什么不提取？",
    ),
    (
        "Q15",
        "跨会话两局的钱分几笔记；提取的钱为什么不进这一局的 ledger；第二局块的钱怎么算？",
    ),
]

ANSWERS: dict[str, str] = {
    "Q13": (
        "答：跨会话要验的命题只有一条：记忆是【经库 → system】带过来的，不是【经上下文窗口】带过来的。\n"
        "  history=None 是这条命题的对照组——第二局首请求只有 system + user 两条（W2 有断言盯 roles），\n"
        "  模型还能答对「先给结论」，唯一的信息来源就只剩第二局 system 里那个注入块。\n"
        "  传了第一局的 messages，会出现两个「看着成功其实没验到」的现象：\n"
        "  ① 命中是假的：上一局的提问、检索、回答整段还挂在 messages 里，模型照着抄就能「答对」。\n"
        "    把记忆库整个清空重跑，结果一模一样——说明验的是上下文窗口还在，不是记忆。\n"
        "    最阴的地方在于测试照样全绿：second_open.injected 是空也无所谓，答案照样像「记住了」，\n"
        "    验证对象被悄悄替换成了另一个命题。\n"
        "  ② 第二局不再干净，账和判分全失真：第一局全文被当成历史重发一遍，第二局 ledger 的 in\n"
        "    凭空多出一整局的钱；compose_context 还会对这段历史动裁剪/外置（context_events 混进\n"
        "    trim/externalize），stop_reason、turns 读到的都不是「新会话」的行为。\n"
        "    另外若第二局也走提取，第一局内容会被二次提名——好在契约 4 规定第二局跑完不再提取。\n"
    ),
    "Q14": (
        "答：① system 是【给模型的规则】，不是【会话里发生的事】。提取要提名的是用户说了什么、\n"
        "  这一局做成了什么；system 里是 base 指令 + 注入的记忆块，都是系统自己写进去的话，\n"
        "  不是用户行为。契约 2 让它整条跳过，正是把「指令」和「内容」分开。\n"
        "  ② 把第二局的 system 喂给提取 = 给记忆库接了根回油管：块里就是上几条记忆的原文，\n"
        "  提取模型会把它当新素材重新提名。就算 duplicate 判据能挡住逐字重复的那几条，\n"
        "  块头的硬规则（「可能过期，以当前输入为准」）不是记忆、却会被提名成「偏好」写进库，\n"
        "  下次再注入、再提名——注入→提取→写库→再注入形成正反馈，库越滚越大、注得越来越多。\n"
        "  跳过 system 后这条环从源头断开：库里每一条的源头都是真实会话内容，可审计（source=s-a）。\n"
        "  ③ turns == 0 意味着第 0 个请求就被守卫拦停（context_overflow）：一个请求都没发，\n"
        "  没有任何模型行为可谈，messages 里只有没发出去的 system + user。\n"
        "  这时问「有什么值得记的」，只能对着问题里的索引块猜出一个幻觉提名：白花一次请求的钱，\n"
        "  还往库里灌脏记录。所以直接给四键 status=\"skipped\"，extract_and_commit 一次都不调——\n"
        "  不碰库、不建文件、不建 .lock（W2 场景 2 在盯这三样）。\n"
    ),
    "Q15": (
        "答：① 分三笔记：第一局 run_session 一本 ledger（只记它自己发出的请求的 usage）；\n"
        "  第二局 run_session 另一本 ledger；提取那一次请求单独一本（extract_model 返回的 cost，\n"
        "  --real 里就是 box[\"extract\"]）。open_session 只读盘不花钱，不产生账。\n"
        "  ② 提取不进任何一局的 ledger，是契约 7「只加真实 usage」的推论：提取是循环外的\n"
        "    第 N+1 个请求，模型都不是同一个（提取模型 vs 会话模型）。混进第一局的账，\n"
        "    ledger[\"requests\"] == turns 当场破产，两把尺子（这一局贵不贵 / 提取贵不贵）糊成一团——\n"
        "    排查「这局怎么这么贵」时分不清是循环烧的还是提取烧的。挂第二局更荒谬：\n"
        "    提取发生在第二局开始之前，是「第一局的会话尾」，只是它可选、会失败、不该记账到\n"
        "    任何一局的头上。W2 断言盯着：两局 ledger 都是干净的 {requests:1, in:500, out:40}。\n"
        "  ③ 第二局块的钱由第二局自己付：块拼进第二局的 system，system 每个请求都重发，\n"
        "    所以块按真实输入 token 计入第二局每一次请求的 in，最后进第二局的 ledger——\n"
        "    注入越多，第二局的 in 越高，这是「记忆要占窗口」的真实成本。\n"
        "    open_session 给的 used_tokens/block_tokens 只是估算（给预算判断用，空块必须为 0），\n"
        "    不是账本；真钱以请求回来的 usage 为准。--real 表里 used/block_tokens 与\n"
        "    第二局 ledger 的差，就是「估算」与「实付」的差。\n"
    ),
}


def _show_questions() -> None:
    for tag, text in QUESTIONS:
        print(f"{tag} {text}\n")
        print(ANSWERS.get(tag, "答：\n\n"))
        print("-" * 96)


# ===============================================================
# 九、入口
# ===============================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="W11 Day6 跨会话两局接线（无答案骨架）：W0 接线 / W1 W2")
    ap.add_argument("--wire", action="store_true", help="只看 p1_v01 接线探针（零成本）")
    ap.add_argument("--demo", action="store_true", help="零成本两局四格")
    ap.add_argument("--questions", action="store_true", help="Q13–Q15")
    ap.add_argument("--real", action="store_true", help="真调两局 DeepSeek（约 ¥0.03–0.05）")
    ap.add_argument("--limit", type=int, default=1, help="--real 跑几对跨会话（默认 1）")
    args = ap.parse_args(argv)

    if args.questions:
        _show_questions()
        return 0
    if args.wire:
        return _wire_probe()
    if args.real:
        _run_real(args.limit)
        return 0
    if args.demo:
        _demo()
        return 0
    passed, total, pending = _run_checks()
    return 0 if (total and passed == total and not pending) else 1


if __name__ == "__main__":
    sys.exit(main())
