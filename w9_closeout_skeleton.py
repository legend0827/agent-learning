#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""W9 Day7（12-06）收口：给「只搜不读」做一次归因，再把「引用有据」变成机器判据。

昨天（12-05）的事实，先记住三条，今天的活全从这里长出来：
    1. p1_v01.py 4/4，但 4 次真跑全部 stop_reason="max_turns"
    2. 工具列从头到尾只有 search_notes，read_note 一次没调
    3. 两把尺子差 1.7 倍：真实每请求 in ≈ 3639，开局估算 1630

所以今天不录屏。理由：机器还走不完一局，录 10 步只是把同一个失败录 10 遍。
今天要拿到的是「能不能录」的判据 —— 三条：
    ① 归因：到底是模型不行，还是工具设计不行（C1）
    ② 硬约束：怎么让「不读就交不出合格引用」变成机器能判、且判完有后果（C2）
    ③ 两把尺子：估算差多少倍时该动手（C3，加分）

本文件的三段分工（别混）：
    · 给好的部分：真调 / 跑一局 / 假数据 / 打表 —— 不许改，改了断言会红
    · TODO：C1 attribute / C2 audit_grounding / C3 explain_gap（加分行）
    · 检查器：跑 python w9_closeout_skeleton.py（无参 = 自检，零成本、不联网）

命令：
    .venv/bin/python w9_closeout_skeleton.py                  # 自检（零成本）
    .venv/bin/python w9_closeout_skeleton.py --demo           # 三张表（零成本）
    .venv/bin/python w9_closeout_skeleton.py --ab             # 真跑 A/B 各一局（≈¥0.06，先看下面单价）
    .venv/bin/python w9_closeout_skeleton.py --questions      # 文末 Q19–Q21

成本口径（2026-12-05 实测，deepseek-flash）：
    一局 3 次请求 ≈ ¥0.012；5 次请求（全 max_turns）≈ ¥0.05–0.08
    --ab 两个模型各一局 ≈ ¥0.06（pro 的单价没抄，见 MODEL_PRICES）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from copy import deepcopy
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from p1_v01 import (  # noqa: F401  （给好的部分：昨天你自己的实现）
    BUDGET_TOKENS,
    REAL_CORPUS,
    RESERVE_TOKENS,
    TOOLS,
    call_model,
    find_citations,
    plan_session,
    run_session,
    scan_notes,
)
from w5_budget_skeleton import API_URL, cost_of, estimate_messages_tokens

load_dotenv()

# ===============================================================
# 常量
# ===============================================================

#: 对照实验的两个模型。变量只许这一个不同（同代码、同问题、同 max_turns）
MODEL_A = "deepseek-flash"
MODEL_B = "deepseek-v4-pro"

#: 单价快照（元 / 百万 token）。flash 是 W5 抄的；pro 空着 —— 跑之前花 2 分钟
#: 去官方文档抄一次，别拿 flash 的价去估 pro（会低估，而且低估的方向正好是「看起来便宜」）。
#: 空着不影响逻辑：成本列显示「—」，token 与工具序列照常比。
MODEL_PRICES: dict[str, tuple[float, float] | None] = {
    MODEL_A: (1.0, 4.0),
    MODEL_B: None,
}

#: 两条 run 的轮次上限。故意给同一个数：轮次上限不同，A 的 max_turns 可能只是「少给了额度」
MAX_TURNS = 5

#: 今天问的那一个问题。A/B 必须一模一样，差一个字就不是对照实验
QUESTION = "窗口预算（usable）是怎么算的？为什么分母算错会一直 impossible？"

#: 里程碑要求「10 步不崩」。v0.1 的 max_turns=5 连一局都走不完，
#: 所以今天只验「能不能走完」，步数留给 W10
MILESTONE_STEPS = 10

#: 机器坏了的三种 stop_reason（归因前必须先排除）
HARNESS_BAD = {"context_overflow", "truncated", "model_error"}


# ===============================================================
# 给好的部分 1：宽度对齐（中文双宽，不按字符数算）
# ===============================================================


def _w(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(text))


def _pad(text: Any, width: int) -> str:
    s = str(text)
    return s + " " * max(0, width - _w(s))


# ===============================================================
# 给好的部分 2：假数据（零成本验逻辑用，别改）
# ===============================================================
#
# 一条 run 就是一次「同一问题、某个模型、跑一局」的结果。字段固定九个：
#     label / model / question / turns / tool_seq / reads
#     stop_reason / task_ok / tokens_in / tokens_out / citations
#
# 六条假数据是从昨天 4 次真跑里挑出来的形状（数字略有改动，别当实测值引用）。


def _run(
    label: str,
    model: str,
    turns: int,
    tool_seq: list[str],
    reads: int,
    stop_reason: str,
    task_ok: bool,
    tokens_in: int,
    tokens_out: int,
    citations: list[str] | None = None,
    question: str = QUESTION,
) -> dict:
    return {
        "label": label,
        "model": model,
        "question": question,
        "turns": turns,
        "tool_seq": list(tool_seq),
        "reads": reads,
        "stop_reason": stop_reason,
        "task_ok": task_ok,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "citations": list(citations or []),
    }


FAKE_RUNS: list[dict] = [
    # 昨天的真实形状：5 轮全 search，read 0 次，死在 max_turns
    _run(
        "A-flash-1", MODEL_A, 5, ["search_notes"] * 5, 0, "max_turns", False, 49216, 310
    ),
    # 假想：pro 读了、答了（这是「能力足够」那一支的样子）
    _run(
        "B-pro-1",
        MODEL_B,
        3,
        ["search_notes", "read_note"],
        1,
        "stop",
        True,
        9800,
        420,
        ["03-长文档-窗口实验.md"],
    ),
    # 同一模型的第二次：形状一模一样（重复，不是对照）
    _run(
        "A-flash-2", MODEL_A, 5, ["search_notes"] * 5, 0, "max_turns", False, 50100, 305
    ),
    # 机器坏了的那一条：守卫在发请求前就停了（pro 也救不了）
    _run(
        "B-pro-broken",
        MODEL_B,
        2,
        ["search_notes"],
        0,
        "context_overflow",
        False,
        31000,
        120,
    ),
    # pro 也不读：这就是「设计问题」那一支的样子
    _run(
        "B-pro-noread",
        MODEL_B,
        5,
        ["search_notes"] * 5,
        0,
        "max_turns",
        False,
        47800,
        330,
    ),
    # flash 也读了（两个模型都读 → 说明设计够用，问题不在这）
    _run(
        "A-flash-read",
        MODEL_A,
        3,
        ["search_notes", "read_note"],
        1,
        "stop",
        True,
        9500,
        380,
        ["03-长文档-窗口实验.md"],
    ),
]

RUNS_BY_LABEL: dict[str, dict] = {r["label"]: r for r in FAKE_RUNS}


def _pick(*labels: str) -> list[dict]:
    return [deepcopy(RUNS_BY_LABEL[x]) for x in labels]


# ===============================================================
# 给好的部分 3：假 messages（验 C2 用）
# ===============================================================


def _read_ok(rel: str, start: int = 10) -> str:
    return json.dumps(
        {
            "ok": True,
            "rel": rel,
            "total_lines": 1200,
            "range": [start, start + 40],
            "body": "   10 | ...（正文）",
        },
        ensure_ascii=False,
    )


def _read_fail(rel: str) -> str:
    """读失败的返回。

    注意这里【回显了 rel】：好工具都会告诉你「你要的那个文件我读不了」。
    也正因为回显了 rel，「只认 rel、不看 ok」的实现会把读失败当成读成功 ——
    G4 就是拿这一点验你的实现。
    """
    return json.dumps(
        {"ok": False, "rel": rel, "error": f"没有这个文件：{rel}"}, ensure_ascii=False
    )


def _search_ok() -> str:
    return json.dumps(
        {
            "ok": True,
            "hits": [{"rel": "03-长文档-窗口实验.md", "line": 42}],
            "truncated": False,
        },
        ensure_ascii=False,
    )


def _tool_turn(*items: tuple[str, str, dict, str]) -> list[dict]:
    """造一条 assistant（带 tool_calls）+ 对应 tool 消息。

    items 每项 = (call_id, tool_name, args, result_str)。
    tool 消息的顺序按你给的来 —— 想验「按 id 配」就给个乱序。
    """
    calls: list[dict] = []
    msgs: list[dict] = []
    for cid, name, args, result in items:
        calls.append(
            {
                "id": cid,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
        msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
    return [{"role": "assistant", "content": None, "tool_calls": calls}] + msgs


SYS = [{"role": "system", "content": "你是本地知识库助手。"}]
USER = [{"role": "user", "content": QUESTION}]

#: G1 只搜不读，却引用了搜到的那篇（昨天的形状）
G1_MSGS = (
    SYS + USER + _tool_turn(("c1", "search_notes", {"pattern": "分母"}, _search_ok()))
)
G1_CITES = ["03-长文档-窗口实验.md"]

#: G2 搜了也读了，引用的正是读过的那篇
G2_MSGS = (
    SYS
    + USER
    + _tool_turn(
        ("c1", "search_notes", {"pattern": "分母"}, _search_ok()),
        (
            "c2",
            "read_note",
            {"rel": "03-长文档-窗口实验.md"},
            _read_ok("03-长文档-窗口实验.md"),
        ),
    )
)
G2_CITES = ["03-长文档-窗口实验.md"]

#: G3 读了 A，却引用 B（B 在索引里、存在，但没读过）
G3_MSGS = (
    SYS
    + USER
    + _tool_turn(
        ("c1", "read_note", {"rel": "05-上下文预算.md"}, _read_ok("05-上下文预算.md")),
    )
)
G3_CITES = ["03-长文档-窗口实验.md"]

#: G4 读了但读失败（ok=False），仍引用
G4_MSGS = (
    SYS
    + USER
    + _tool_turn(
        ("c1", "read_note", {"rel": "99-不存在.md"}, _read_fail("99-不存在.md")),
    )
)
G4_CITES = ["99-不存在.md"]

#: G5 两条 tool 消息乱序 + 一条 search 混在里面（验「按 id 配」）
G5_MSGS = SYS + USER
G5_MSGS += [
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "read_note",
                    "arguments": json.dumps(
                        {"rel": "05-上下文预算.md"}, ensure_ascii=False
                    ),
                },
            },
            {
                "id": "c2",
                "type": "function",
                "function": {
                    "name": "search_notes",
                    "arguments": json.dumps({"pattern": "分母"}, ensure_ascii=False),
                },
            },
        ],
    },
    # tool 消息故意反着放：c2 在前、c1 在后
    {"role": "tool", "tool_call_id": "c2", "content": _search_ok()},
    {"role": "tool", "tool_call_id": "c1", "content": _read_ok("05-上下文预算.md")},
]
G5_CITES = ["05-上下文预算.md"]


# ===============================================================
# 给好的部分 4：真调（只换模型名，其余照抄 p1_v01）
# ===============================================================


def call_model_as(
    model_name: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    max_tokens: int = 512,
) -> dict:
    """和 p1_v01.call_model 一样，只是模型名可换。已给好，别改。

    为什么不复用 p1_v01.call_model：它把 MODEL 写死在模块里（W5 常量），
    而今天唯一的变量就是模型名 —— 不能为了换模型去改 W5 的常量。
    """
    payload: dict = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "thinking": {"type": "disabled"},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    with httpx.Client(timeout=90) as client:
        resp = client.post(
            API_URL,
            headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
    choice = data["choices"][0]
    message = choice.get("message") or {}
    usage = data.get("usage") or {}
    return {
        "message": {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": message.get("tool_calls") or None,
        },
        "finish_reason": choice.get("finish_reason"),
        "usage": {
            "in": usage.get("prompt_tokens", 0),
            "out": usage.get("completion_tokens", 0),
        },
        "raw_usage": usage,
    }


def run_one(model_name: str, question: str, corpus: Path) -> dict:
    """真跑一局，返回和 FAKE_RUNS 同形状的一条 run。已给好，别改。"""
    notes = scan_notes(corpus)["notes"]
    planned = plan_session(
        question, notes, budget_tokens=BUDGET_TOKENS, reserve_tokens=RESERVE_TOKENS
    )
    result = run_session(
        question,
        model=lambda m: call_model_as(model_name, m, TOOLS, max_tokens=512),
        notes=notes,
        corpus_root=corpus,
        budget_tokens=BUDGET_TOKENS,
        reserve_tokens=RESERVE_TOKENS,
        max_turns=MAX_TURNS,
    )
    seq: list[str] = []
    reads = 0
    for message in result["messages"]:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            name = (call.get("function") or {}).get("name") or "?"
            seq.append(name)
            if name == "read_note":
                reads += 1
    return {
        "label": f"{model_name}",
        "model": model_name,
        "question": question,
        "turns": result["turns"],
        "tool_seq": seq,
        "reads": reads,
        "stop_reason": result["stop_reason"],
        "task_ok": result["task_ok"],
        "tokens_in": result["ledger"]["in"],
        "tokens_out": result["ledger"]["out"],
        "citations": list(result["citations"]),
        "_planned_est": planned["est_tokens"],
    }


def money_of(run: dict) -> float | None:
    """按 MODEL_PRICES 算这一局的钱；单价没抄就返回 None（不猜）。"""
    price = MODEL_PRICES.get(run["model"])
    if price is None:
        return None
    p_in, p_out = price
    return cost_of(run["tokens_in"], run["tokens_out"], p_in, p_out)["total"]


# ===============================================================
# 给好的部分 5：打表
# ===============================================================


def render_runs(runs: list[dict]) -> str:
    head = (
        _pad("run", 18)
        + _pad("模型", 18)
        + _pad("轮", 5)
        + _pad("工具序列", 30)
        + _pad("read", 6)
        + _pad("stop", 18)
        + _pad("in", 8)
        + _pad("¥", 10)
    )
    lines = [head, "-" * 112]
    for run in runs:
        cost = money_of(run)
        lines.append(
            _pad(run["label"], 18)
            + _pad(run["model"], 18)
            + _pad(run["turns"], 5)
            + _pad(
                "→".join(
                    s.replace("_notes", "").replace("_note", "")
                    for s in run["tool_seq"]
                )[:28],
                30,
            )
            + _pad(run["reads"], 6)
            + _pad(run["stop_reason"], 18)
            + _pad(run["tokens_in"], 8)
            + _pad("—" if cost is None else f"{cost:.4f}", 10)
        )
    return "\n".join(lines)


# ===============================================================
# TODO C1（必修）：归因
# ===============================================================


def attribute(runs: list[dict]) -> dict:
    """TODO C1：把「两条对照」判成一句能行动的话。

    返回 {"verdict": str, "reason": str, "reads": {label: reads}}
        · verdict 只许这五个值之一
        · reason 是一句人话，必须提到「差在哪个字段」或「哪个 stop_reason」
        · reads 是 {label: run["reads"]}，方便后面直接引用

    判定顺序【固定】，顺序错了结论会变（W8/W9 第五次同源）：

        1. "insufficient"   —— 数据不可比，谈不上归因。三种情形：
                               ① 不是正好两条（对照实验就是两格）
                               ② 两条 question 不同（问的不是一件事）
                               ③ 两条 model 相同（同一个模型跑两次是重复，不是对照）
        2. "harness"        —— 机器坏了。任一条 stop_reason ∈ HARNESS_BAD。
                               必须排在 3–5 之前：坏掉那条的 reads 一定是 0，
                               不先排除就会被当成「工具设计不行」的证据。
        3. "no_gap"         —— 两条都 reads > 0：设计对两个模型都够用，问题不在这
        4. "model_capability" —— 一条 reads > 0、另一条 reads == 0：差在模型
        5. "tool_design"    —— 两条 reads 都 == 0：差在工具/契约

    动笔提示（不是实现）：
        先把「三条 insufficient 的判据」写成三个 if，再用 HARNESS_BAD 做一次集合判断，
        最后把两条的 reads 变成 (bool, bool) 两格 —— 三格真值表对应 3/4/5 三个值。
        不要用 `runs[0]["reads"] > runs[1]["reads"]`：那是「谁读得多」，不是「谁读了」。
    """
    # 【为什么 reads 最先算、而且每个分支都带上】
    # reads 是「原始观测」，verdict 是「对观测的解释」。数据不可比（insufficient）时，
    # 解释给不出，但观测照样得交出去 —— demo 表要照常打印 reads，
    # 缺了这一列你就看不出「到底是没跑还是读数为 0」。
    # 用推导式重建新 dict，不碰 runs 里的任何对象（检查器会 deepcopy 逐字节比）。
    reads: dict[str, int] = {
        str(r.get("label")): int(r.get("reads") or 0) for r in runs
    }

    def _say(verdict: str, reason: str) -> dict:
        # 出口收敛成一个：五个分支都从这里返回，
        # 少写一个键（比如漏了 reads）就是 None，下游 demo/--ab 当场 KeyError。
        return {"verdict": verdict, "reason": reason, "reads": dict(reads)}

    # ---------- 1. insufficient：三种「根本不可比」，全排在归因之前 ----------
    # 为什么先判它：后面四格真值表的前提是「两条 run 只差一个变量」。
    # 前提不成立还往下走，等于给噪声配了一个听起来很专业的结论。
    if len(runs) != 2:
        # 单条输入是【返回值】不是异常：数据不足是事实，抛异常会让 demo 整张表崩掉。
        return _say(
            "insufficient",
            f"对照实验就是两格，现在只有 {len(runs)} 条，没有比较轴，谈不上归因",
        )

    q0, q1 = runs[0].get("question"), runs[1].get("question")
    if q0 != q1:
        # 问的不是一件事，reads 的差异可能来自「这题本来不用读」，与模型/设计都无关。
        return _say(
            "insufficient",
            f"两条 question 不同（{str(q0)[:14]!r} vs {str(q1)[:14]!r}），"
            "变量不止 model 一个，差在哪个字段无从谈起",
        )

    m0, m1 = runs[0].get("model"), runs[1].get("model")
    if m0 == m1:
        # 同模型跑两次是【重复】：它只能压缩采样噪声，造不出比较轴。
        # 判成 tool_design 是最容易犯的错 —— 两条都不读看着很像「设计不行」，
        # 但缺的正是 pro 那一格，无法区分「能力不够」和「设计不逼它读」。
        return _say(
            "insufficient",
            f"两条 model 相同（都是 {m0}），同一模型跑两次是重复不是对照",
        )

    # ---------- 2. harness：机器坏了，必须先于 3–5 判掉 ----------
    # 为什么顺序不能反：坏掉那条的 reads【一定】是 0（守卫在发请求前就停了）。
    # 不先摘掉，这个 0 就会被当成「不读」的证据喂给真值表 ——
    # 同一个 reads=0 会分别推出 tool_design 和 model_capability 两个互斥行动。
    broken = [r for r in runs if r.get("stop_reason") in HARNESS_BAD]
    if broken:
        first = broken[0]
        return _say(
            "harness",
            f"{first.get('label')} 的 stop_reason={first.get('stop_reason')} "
            "属于机器故障：它的 reads=0 是守卫停手造成的，不是模型/设计的证据，"
            "这一局的数据不能拿来归因",
        )

    # ---------- 3–5. 三格真值表：只看「读没读」这个布尔，不看读了几次 ----------
    # 为什么不用 runs[0]["reads"] > runs[1]["reads"]：那是「谁读得多」。
    # 读 3 次 vs 读 1 次 属于 no_gap（两个模型都会读，设计够用），
    # 用大小比较会被判成 model_capability —— 结论直接指错方向。
    a_read = int(runs[0].get("reads") or 0) > 0
    b_read = int(runs[1].get("reads") or 0) > 0
    la = runs[0].get("label")
    lb = runs[1].get("label")
    ra = reads.get(str(la), 0)
    rb = reads.get(str(lb), 0)

    if a_read and b_read:
        return _say(
            "no_gap",
            f"两条的 reads 都 > 0（{la}={ra}, {lb}={rb}）：差不在 read_note 这个字段上，"
            "当前设计对两个模型都够用，别在这上面继续找问题",
        )
    if a_read != b_read:
        reader, loser, n_ok, n_bad = (
            (la, lb, ra, rb) if a_read else (lb, la, rb, ra)
        )
        # 能走到这里，说明 question / max_turns / 代码都一样，且两条都不是机器故障
        # → 唯一还活着的变量就是模型。这是「换模型」唯一的合法证据形状。
        return _say(
            "model_capability",
            f"差在 reads 字段：{reader}={n_ok} 读了，{loser}={n_bad} 一次没读，"
            "同问题同 max_turns 且无机器故障，剩下的唯一变量是模型",
        )
    # 两条都 0，而且【都正常停在 max_turns】（机器故障已在第 2 步排掉）：
    # 换更强的模型也救不了 —— B-pro-noread 就是这个形状，pro 只是把失败买贵一遍。
    return _say(
        "tool_design",
        f"两条 reads 都是 0（{la}={ra}, {lb}={rb}）且 stop_reason 都不是机器故障："
        "差在工具契约不逼它读，换模型无用，要改的是「不读就交不出合格引用」",
    )


# ===============================================================
# TODO C2（必修）：引用有没有据
# ===============================================================


def audit_grounding(
    messages: list[dict],
    citations: list[str],
    *,
    text_results_ok: bool = False,
) -> dict:
    """TODO C2：这条答复的引用，是「读过」还是「只见过名字」。

    返回 {"grounded": [...], "ungrounded": [...], "read_rels": [...], "reads": int}
        · grounded / ungrounded：按 citations 原顺序、去重保序
        · read_rels：本次真的读成功过的 rel，去重保序
        · reads：read_note 成功次数（= len(read_rels)，两次读同一篇也只算 1 个 rel）

    四条契约：

        1. 【按 tool_call_id 配，不按位置配】。tool 消息的顺序不保证与 tool_calls 一致
           （W8 ⑤ 的配对、W7 的 id 对账，同一个规矩）。zip 一遍就能让 A 的读记到 B 头上。
        2. 只认 name == "read_note" 且结果 ok=True 的那条。
           search_notes 的结果里有 rel，但那是【命中】，不是【读过】—— 昨天就是死在这一步。
        3. 结果不是合法 JSON / 缺 ok 键 → 当没读到，不许抛。
           一条 read 都没有 → read_rels 空、reads=0，citations 全部进 ungrounded。
        4. 不许改入参（messages 与 citations 都是调用方的状态）。

    为什么今天才做这件事：
        P3 的 task_ok 只查「citation 在索引里存在」（存在性）；
        这一条查「那篇你真读过」（可达性）。存在 ≠ 有据 —— Q21 就是问这个。
    """
    def _dedup(seq: list[str]) -> list[str]:
        # 去重【保序】：citations 的原顺序要留着（回答里第几条依据是对话的一部分），
        # 用 set() 一把梭会把顺序打乱，检查器按 == 比列表，顺序错了就是失败。
        seen: set[str] = set()
        out: list[str] = []
        for x in seq:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    # ---- 第一遍：把「谁下的单」按 id 存起来 ----
    # 为什么必须先建索引而不是边扫边 zip：
    # tool 消息的顺序【不保证】与 tool_calls 一致（G5 就是故意反着放的）。
    # 按位置配会让 A 的读记到 B 头上 —— 而且错得毫无声响，reads 数字照样好看。
    calls_by_id: dict[str, tuple[str, dict]] = {}
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            args_raw = fn.get("arguments")
            # arguments 是【字符串】（W6 Q2 那条）：这里必须自己 loads。
            # 坏 JSON 不能抛 —— 模型被 max_tokens 截断是常态，
            # 审计器一崩，整局判分就没了，等于把「失败可见」降级成「整局作废」。
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except (ValueError, TypeError):
                args = None
            calls_by_id[str(call.get("id"))] = (
                str(fn.get("name") or ""),
                args if isinstance(args, dict) else {},
            )

    # ---- 第二遍：按 id 找回结果，只认 read_note 且 ok=True ----
    read_rels: list[str] = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        # 配不上的（孤儿 tool 消息）直接跳过：不知道是谁的返回，就不许给任何一篇记功。
        pair = calls_by_id.get(str(message.get("tool_call_id")))
        if pair is None:
            continue
        name, args = pair
        # search_notes 的结果里也有 rel，但那是【命中】不是【读过】—— 昨天就死在这。
        if name != "read_note":
            continue
        raw = message.get("content") or ""
        # 外置：工具调用成功，只是结果太大被搬到磁盘，content 换成一行纯文本引用。
        # 它不是 JSON，但也不能算「没读到」—— 证据在调用参数里（rel 是请求时给的），
        # 而且外置只会在【成功】结果上发生。P3 那个用例就是被这条挡住的任务。
        if isinstance(raw, str) and raw.startswith("【工具结果已外置】"):
            rel = args.get("rel")
            if isinstance(rel, str) and rel:
                read_rels.append(rel)
            continue
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            # MCP 的 read_note 返回的是【带行号的纯文本】，不是 JSON。
            # 那不是坏数据，是另一种合法结果形状（W10 接线后才会遇到）。
            # text_results_ok=True 时按「读到」记；rel 仍取请求参数里的那个。
            # 默认 False：W9 的本地分发器只回 JSON，坏 JSON 继续按契约 3 当没读到。
            if text_results_ok:
                rel = args.get("rel")
                if isinstance(rel, str) and rel:
                    read_rels.append(rel)
            continue  # 坏了就是没读到，不抛（契约 3）
        if not isinstance(payload, dict):
            continue
        # 必须显式看 ok：_read_fail 也【回显了 rel】，
        # 只认 rel 不看 ok，就会把「读失败」记成「读成功」—— G4 验的正是这一点。
        # 用 is True 而不是 truthy：ok="false" / ok=1 这类脏值不该蒙混过关。
        if payload.get("ok") is not True:
            continue
        # rel 取【请求参数】里的那个，不是结果里回显的那个：
        # 记的是「我确实打开过我要读的那一篇」，以请求为准才对得上模型的意图。
        rel = args.get("rel") or payload.get("rel")
        if isinstance(rel, str) and rel:
            read_rels.append(rel)

    read_rels = _dedup(read_rels)
    read_set = set(read_rels)
    # reads 取去重后的 rel 数（契约里写明 = len(read_rels)）：
    # 同一篇读两遍不算「有据」两倍，只是多花了一次钱。
    cites = _dedup([str(c) for c in citations])
    grounded = [c for c in cites if c in read_set]
    ungrounded = [c for c in cites if c not in read_set]
    return {
        "grounded": grounded,
        "ungrounded": ungrounded,
        "read_rels": read_rels,
        "reads": len(read_rels),
    }


# ===============================================================
# TODO C3（加分）：两把尺子差几倍
# ===============================================================


def explain_gap(est_tokens: int, real_tokens: int, usable: int) -> dict:
    """TODO C3（加分）：估算和真实差 1.7 倍时，守卫该怎么办。

    返回 {"ratio": float, "safe_usable": int, "action": str}
        · ratio = real_tokens / est_tokens，保留 2 位小数（round(x, 2)）
        · safe_usable = int(usable / ratio)，用【没四舍五入的 ratio】算
          （用 round 过的 2.23 去算，会差几十 token —— 这里要算准一个值，不写不等式）
        · action 三档：
            ratio <= 1.1  → "keep"      估算够用，守卫照旧
            ratio <= 1.5  → "discount"  把 usable 按 1/ratio 打折
            否则          → "wire_c2"   估算不可信，把 C2 的预测式接进守卫

    异常：
        est_tokens <= 0 或 usable <= 0 → raise ValueError（除以 0 不是「无穷大」，是错数据）
        real_tokens < 0 → raise ValueError

    昨天的实测：est 1630 / real 3639 / usable 62000 —— 算完你就知道今天该报哪一档。
    """
    # ---- 先挡错数据，再算数 ----
    # 为什么用 raise 而不是返回 0 / inf：
    # est=0 或 usable=0 说明【量错了】，不是「很小」。除出来的 inf 会被下游
    # 当成「预算无限」照发请求，最后炸在 context_overflow 上 —— 那已经是最贵的地方了。
    # 错数据必须在算之前就打断，别让它伪装成一个正常的数字。
    if est_tokens <= 0 or usable <= 0:
        raise ValueError(
            f"est_tokens={est_tokens} / usable={usable} 必须为正：分母为 0 不是「无穷大」，是错数据"
        )
    if real_tokens < 0:
        # 注意是 < 0 而不是 <= 0：real=0 合法（这一局没计费），负数不可能存在。
        raise ValueError(f"real_tokens={real_tokens} 不可能为负")

    # raw 是【没四舍五入】的那把尺子，只用于换算；round 过的只用于对外报数。
    # 为什么要分开：safe_usable 要 int(usable / raw)，用 round 过的 2.23 去除
    # 会差出几十 token —— 守卫判的就是那几十 token 够不够，这里必须算准一个值。
    raw = real_tokens / est_tokens
    ratio = round(raw, 2)

    if raw > 0:
        # int() 是【向下取整】，方向正好对：打折后的预算宁少不多，
        # 用 round() 有 50% 概率把预算放大，守卫就变成摆设。
        safe_usable = int(usable / raw)
    else:
        # real=0 时 raw=0，usable/0 会 ZeroDivisionError。
        # 语义上「实测一个 token 都没花」= 估算偏保守，预算不用打折，原样给出。
        safe_usable = usable

    # 三档动作按 ratio 从松到紧排，判的是【对外那个 ratio】，保持报出来的数
    # 和给出的结论永远自洽（报 1.5 却让你 wire_c2，就没人信这张表了）。
    if ratio <= 1.1:
        # 10% 以内是估算器本身的噪声量级，动守卫只会引入新的不确定性。
        action = "keep"
    elif ratio <= 1.5:
        # 偏差稳定但不小：直接把 usable 按 1/ratio 打折，改一个常数就能继续跑。
        action = "discount"
    else:
        # 昨天实测 3639/1630 ≈ 2.23 —— 已经越过 1.5。
        # 到这个量级说明估算【系统性漏了东西】（每轮重发的 tools schema、
        # 工具返回的正文），打折只是把同一个错乘一个魔数；
        # 该做的是把 C2 那种「按实际会发生什么」的预测式接进守卫。
        action = "wire_c2"

    return {"ratio": ratio, "safe_usable": safe_usable, "action": action}


# ===============================================================
# 给好的部分 6：三张 demo 表（零成本）
# ===============================================================


def _demo_c1() -> None:
    print("=== demo ① 同一批数据，放哪两条进去，结论就变（C1）===")
    print("真值表（左边是喂进去的 run，右边是应该判出的 verdict）：")
    combos = [
        (("A-flash-1",), "insufficient（只有一条）"),
        (("A-flash-1", "A-flash-2"), "insufficient（同模型=重复，不是对照）"),
        (("A-flash-1", "B-pro-broken"), "harness（有 context_overflow）"),
        (("A-flash-read", "B-pro-broken"), "harness（坏数据会被误读成「能力差异」）"),
        (("A-flash-1", "B-pro-1"), "model_capability（差在模型）"),
        (("A-flash-1", "B-pro-noread"), "tool_design（两条都不读）"),
        (("A-flash-read", "B-pro-1"), "no_gap（两条都读，设计够用）"),
    ]
    for labels, expect in combos:
        print(f"  {'+'.join(labels):42} → {expect}")
    print()
    print("现在用你写的 attribute 跑一遍：")
    print(f"  {_pad('组合', 44)}{_pad('verdict', 20)}{_pad('reads', 14)}reason")
    print("-" * 112)
    for labels, _ in combos:
        runs = _pick(*labels)
        try:
            got = attribute(runs)
        except NotImplementedError:
            print(f"  {_pad('+'.join(labels), 44)}⏳ 还没写")
            continue
        except Exception as exc:  # 异常穿透会把整张表带崩
            print(f"  {_pad('+'.join(labels), 44)}❌ {type(exc).__name__}: {exc}")
            continue
        reads = ",".join(f"{k}={v}" for k, v in (got.get("reads") or {}).items())
        print(
            f"  {_pad('+'.join(labels), 44)}{_pad(got.get('verdict'), 20)}"
            f"{_pad(reads or '—', 14)}{got.get('reason', '')[:46]}"
        )
    print()


def _demo_c2() -> None:
    print("=== demo ② 引用是「读过」还是「只见过名字」（C2）===")
    cases = [
        ("G1 只搜没读，引用了搜到的那篇", G1_MSGS, G1_CITES),
        ("G2 搜了也读了，引用读过的那篇", G2_MSGS, G2_CITES),
        ("G3 读了 A 却引用 B", G3_MSGS, G3_CITES),
        ("G4 读了但读失败，仍引用", G4_MSGS, G4_CITES),
        ("G5 tool 消息乱序（验按 id 配）", G5_MSGS, G5_CITES),
    ]
    print(
        f"  {_pad('用例', 36)}{_pad('reads', 7)}{_pad('read_rels', 22)}{_pad('grounded', 20)}ungrounded"
    )
    print("-" * 112)
    for title, msgs, cites in cases:
        try:
            got = audit_grounding(msgs, cites)
        except NotImplementedError:
            print(f"  {_pad(title, 36)}⏳ 还没写")
            continue
        except Exception as exc:
            print(f"  {_pad(title, 36)}❌ {type(exc).__name__}: {exc}")
            continue
        rels = ",".join(got.get("read_rels") or []) or "—"
        grounded = ",".join(got.get("grounded") or []) or "—"
        ungrounded = ",".join(got.get("ungrounded") or []) or "—"
        print(
            f"  {_pad(title, 36)}{_pad(got.get('reads'), 7)}"
            f"{_pad(rels, 22)}{_pad(grounded, 20)}{ungrounded}"
        )
    print()
    print("注意 G1 与 G2 的唯一区别：G2 多了一条 read_note。")
    print("所以「只搜不读」在机器上是可以判的 —— 不需要靠人看 trace。")
    print()


def _demo_c3() -> None:
    print("=== demo ③ 两把尺子差几倍（C3 加分）===")
    cases = [
        ("昨天的实测", 1630, 3639, 62000),
        ("估算准的时候", 3000, 3150, 62000),
        ("偏差中等", 3000, 3900, 62000),
    ]
    print(
        f"  {_pad('场景', 20)}{_pad('est', 9)}{_pad('real', 9)}{_pad('usable', 10)}{_pad('ratio', 8)}{_pad('safe_usable', 13)}action"
    )
    print("-" * 112)
    for title, est, real, usable in cases:
        try:
            got = explain_gap(est, real, usable)
        except NotImplementedError:
            print(f"  {_pad(title, 20)}⏳ 还没写")
            continue
        except Exception as exc:
            print(f"  {_pad(title, 20)}❌ {type(exc).__name__}: {exc}")
            continue
        print(
            f"  {_pad(title, 20)}{_pad(est, 9)}{_pad(real, 9)}{_pad(usable, 10)}"
            f"{_pad(got.get('ratio'), 8)}{_pad(got.get('safe_usable'), 13)}{got.get('action')}"
        )
    print()


# ===============================================================
# 给好的部分 7：真跑 A/B
# ===============================================================


def _run_ab(corpus: Path, model_b: str) -> None:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("没有 DEEPSEEK_API_KEY（.env 里应该有）")
        sys.exit(2)
    print("=== A/B 对照实验：同代码、同问题、同 max_turns，只换模型 ===")
    print(f"问题：{QUESTION}")
    print(f"max_turns={MAX_TURNS}｜语料：{corpus}")
    print(f"单价快照：{MODEL_PRICES}（pro 是 None 就只报 token，不猜钱）")
    print("预计花费：flash 一局 ≈ ¥0.01–0.08；pro 未抄单价，跑之前自己核一次")
    print()
    runs = []
    for name in (MODEL_A, model_b):
        print(f"--- 跑 {name} ---")
        run = run_one(name, QUESTION, corpus)
        runs.append(run)
        print(render_runs([run]))
        print()
    print("=== 两条并排 ===")
    print(render_runs(runs))
    print()
    try:
        got = attribute(runs)
        print(f"归因：{got.get('verdict')}")
        print(f"理由：{got.get('reason')}")
        print(f"reads：{got.get('reads')}")
    except NotImplementedError:
        print("归因：⏳ C1 还没写 —— 真跑的数据先记进任务单，别浪费")
    print()
    print("下一步动作按 verdict 走（不要一上来就改代码）：")
    print("  harness          → 先修机器（守卫/预算），这一局的数据不能当证据")
    print("  insufficient     → 补数据：问题抄错？模型抄成同一个？")
    print("  model_capability → 换 pro 当主力，flash 留作便宜档；再跑一次确认不是偶发")
    print(
        "  tool_design      → 别换模型。改契约：让「不读」交不出合格引用（C2 就是它的判据）"
    )
    print("  no_gap           → 问题不在这，去看别的（10 步里程碑可以直接试）")


# ===============================================================
# 文末 3 道题
# ===============================================================

QUESTIONS = """\
Q19 · demo ① 那张真值表里，同一批 run 换个组合，verdict 就变了。
     ① 为什么 harness 要排在 model_capability / tool_design 之前？用 B-pro-broken 那条说清
        「不先排除它会得出什么错结论」；
     ② 为什么「同一个模型跑两次」要判 insufficient，而不是判 tool_design？
     ③ 如果 A/B 两条都只搜不读，你的下一步动作是什么？为什么不是「换一个更强的模型」？

    答：
    ① B-pro-broken 那条 reads=0 是因为守卫在发请求前就 context_overflow 停了，
       不是模型不想读。不先排除它，reads 就同时兼容「机器坏了」和「设计不行」两种因：
       A-flash-1 + B-pro-broken 两格都是 0 → 误判 tool_design（去改契约，而真因是预算/守卫）；
       A-flash-read + B-pro-broken 是 (1, 0) → 误判 model_capability（去换模型，而真因还是守卫）。
       同一个 reads=0 能推出两个互相冲突的行动，说明它在归因前必须被摘掉：
       stop_reason ∈ HARNESS_BAD 的那条不是证据，是噪声。
    ② A-flash-1 + A-flash-2 都是 reads=0，按第 5 格会判 tool_design —— 但这两条
       model 相同，唯一的变量没被打开，重复只能压缩噪声，造不出比较轴。
       它证明的只是「flash 不读是可复现的」，完全无法区分「flash 能力不够」和
       「设计不逼它读」，而 tool_design 恰恰是这两者里挑了一个。缺的是 pro 那一格。
    ③ 下一步是改契约，不是换模型：把 C2 的 audit_grounding 接进 p1_v01.run_session
       的 task_ok（ungrounded 非空即判 False），让「不读」交不出合格引用。
       换模型已被数据证伪 —— B-pro-noread 同样是 5 轮全 search_notes、reads=0、
       in=47800，pro 只是把同一个失败买贵一遍（A/B 两条 reads 都是 0 = 变量不在模型上）。

Q20 · system 里已经写了「只搜不读同样算没依据」，可它照旧搜了 5 轮。
     ① 这句话为什么没起作用？（用「谁在读它、读完之后有没有代价」回答）
     ② 把「必须读过才能引用」变成硬约束，最小改法是什么？（说清改哪个函数、判什么字段）
     ③ 为什么「干脆把 search_notes 从 tools 里摘掉」不是好办法？（W8 熔断那条给过答案）

    答：
    ① 因为读它的不是执行器，是模型 —— system 里那句话只是影响下一个 token 的概率，
       没有任何一段代码在 it 上拦人。而「读完之后」的代价是反向的：
       不读也能吐出一句通顺的话、citations 也能填上真实路径、task_ok 照样 True
       （昨天 4/4 就是这个状态）；读了要多花一次 read_note、多一轮请求、
       多付 ≈3639 token 的输入。违规零成本、守约要付钱，5 轮 search_notes
       是这个激励下的最优解，不是模型不听话。
    ② 改 p1_v01.run_session 的判分那一段（现在只有 task_ok = bool(answer) and
       bool(citations) and all(c in known_set ...)）：加一条 and not ungrounded，
       ungrounded 来自 audit_grounding(messages, citations)。判的字段是
       read_note 那条 tool 结果里的 ok==True，取其 rel 汇成 read_rels，
       再和 citations 求差。这样「不读」直接交不出 True 的 task_ok —— 代价落在判分上。
    ③ 一是模型失去「这个能力存在但暂时不可用」的信息，看到 tools 里没有它，
       会编一个不存在的工具名或者干脆弃任务，而不是走别的路；二是 tools 是
       prompt 缓存前缀和 schema 校验的依据，运行中动态增删让缓存失效、
       每轮重建 schema（约 400 token/轮），反而更贵，而且没有恢复路径。
       更根本的是：熔断的前提是「这个工具连败 3 次」，而 search_notes 一次都没失败过，
       它返回的 hits 是对的 —— 坏的是「把命中当读过」这个用法，摘工具治不到它。

Q21 · P3 的 task_ok 已经查了「citation 在索引里存在」，C2 又查了一遍「真读过」。
     ① 这两种检查各能挡住什么、各漏掉什么？给一个「存在但没据」的具体例子；
     ② C2 返回 ungrounded 非空时，你该改的是提示词、还是工具、还是模型？判据是什么；
     ③ 阶段 2 里程碑写的是「跑 10 步不崩」，为什么它要求的是「有据」而不是「存在」？

    答：
    ① task_ok（p1_v01.run_session 第 9 条）查 all(c in known_set)，挡的是【编造路径】
       —— liar 用例 citations=['99-根本没有这篇.md'] 直接 False；它漏的是
       「路径真实但从没打开过」。C2（audit_grounding）查 citations ⊆ read_rels，
       挡的正是这一类（G1：5 次 search_notes、reads=0、grounded=[]）；
       它自己漏的是「rel 对上了但内容不支撑」—— 它只比 rel 集合，
       不看 _read_ok 里的 range=[10,50] 覆没覆盖被引的那一句。
       存在但没据的具体例子 = G3：读的是 05-上下文预算.md，引用 03-长文档-窗口实验.md，
       03 在索引里 → task_ok=True，C2 判 ungrounded=['03-长文档-窗口实验.md']。
    ② 判据不是 ungrounded 本身（它只是症状），是拿这局数据走一遍 C1 attribute，
       看 reads 那一格：两条 reads 都=0 → tool_design，改契约/工具
       （把 C2 接进 task_ok、read_note 的 description 写清「引用前必须调我」）；
       一 reads>0 一=0 → model_capability，才换模型；stop_reason ∈ HARNESS_BAD
       → 先修守卫，这局数据不算证据。只有 reads>0 却仍 ungrounded（读了 A 引 B）
       才是提示词该改的那一格。顺序不能反：直接改提示词等于在第 5 格上治第 3 格的病。
    ③ 因为「10 步不崩」要买的是【过程可复制】，不是这一局的答案。
       昨天 4/4 task_ok=True 但 4 次全 stop_reason="max_turns"、reads=0 ——
       按存在性口径，同样的机器跑 10 步照样能报「10/10 通过」，
       而它靠的是 search_notes 的标题命中 + 索引里现成的路径，换语料或换问题立刻归零。
       有据的定义是 read_rels 非空且 citations ⊆ read_rels（G2/G5 那种），
       每一步的引用都能追回一次 ok=True 的 read_note —— 这正是 p1_v01 判定器那句话：
       只有 task_ok 绿 = 你可能养了一个靠蒙的 Agent。

--------------------------------------------------------------------
答题位置：就写在上面的「答：」下面（每题 4–6 行）。
判分口径：每题至少一个数字 + 一个字段名/函数名；只有形容词算没答。
答不出 → 回读 W9-阅读清单 §二十六（正文 26.1–26.6）。
"""


def _show_questions() -> None:
    print(QUESTIONS)


# ===============================================================
# 检查器
# ===============================================================


def _fail(msg: str) -> None:
    raise AssertionError(msg)


def _check_c1() -> None:
    try:
        got = attribute(_pick("A-flash-1"))
    except NotImplementedError:
        raise
    except Exception as exc:
        _fail(
            f"C1 单条输入抛了 {type(exc).__name__}: {exc}（数据不足是返回值，不是异常）"
        )
    if got.get("verdict") != "insufficient":
        _fail(f"只有一条时应判 insufficient，实际 {got.get('verdict')}")

    got = attribute(_pick("A-flash-1", "A-flash-2"))
    if got.get("verdict") != "insufficient":
        _fail(f"同一模型两条应判 insufficient（重复≠对照），实际 {got.get('verdict')}")

    got = attribute(_pick("A-flash-1", "B-pro-broken"))
    if got.get("verdict") != "harness":
        _fail(
            f"含 context_overflow 应先判 harness，实际 {got.get('verdict')}（顺序反了会误判成 tool_design）"
        )

    # 关键区分用例：一条读了 + 一条机器坏了。
    # harness 排最后 → 会判成 model_capability（把「守卫停手」误读成「模型能力差」）
    got = attribute(_pick("A-flash-read", "B-pro-broken"))
    if got.get("verdict") != "harness":
        _fail(
            f"读了的那条 + 机器坏的那条，仍应先判 harness，实际 {got.get('verdict')}（坏数据被当成证据）"
        )

    got = attribute(_pick("A-flash-1", "B-pro-1"))
    if got.get("verdict") != "model_capability":
        _fail(f"一条读一条不读应判 model_capability，实际 {got.get('verdict')}")

    got = attribute(_pick("A-flash-1", "B-pro-noread"))
    if got.get("verdict") != "tool_design":
        _fail(f"两条都不读应判 tool_design，实际 {got.get('verdict')}")

    got = attribute(_pick("A-flash-read", "B-pro-1"))
    if got.get("verdict") != "no_gap":
        _fail(f"两条都读应判 no_gap，实际 {got.get('verdict')}")

    # 问题不同 → 不可比
    left = _pick("A-flash-1")[0]
    right = _pick("B-pro-1")[0]
    right["question"] = "另一个问题？"
    got = attribute([left, right])
    if got.get("verdict") != "insufficient":
        _fail(f"两条问题不同应判 insufficient，实际 {got.get('verdict')}")

    # reads 必须逐条对上（不是求和）
    got = attribute(_pick("A-flash-1", "B-pro-1"))
    reads = got.get("reads") or {}
    if reads.get("A-flash-1") != 0 or reads.get("B-pro-1") != 1:
        _fail(f"reads 应是逐条的 {{A-flash-1:0, B-pro-1:1}}，实际 {reads}")

    # 不许改入参
    sample = _pick("A-flash-1", "B-pro-1")
    snap = deepcopy(sample)
    attribute(sample)
    if sample != snap:
        _fail("attribute 改了入参（runs 是调用方的状态，改了就再也对不上原始数据）")


def _check_c2() -> None:
    try:
        got = audit_grounding(deepcopy(G1_MSGS), list(G1_CITES))
    except NotImplementedError:
        raise
    except Exception as exc:
        _fail(f"C2 只搜不读时抛了 {type(exc).__name__}: {exc}（缺读是结论，不是异常）")
    if got.get("reads") != 0 or got.get("read_rels"):
        _fail(
            f"G1 没读过任何东西，reads 应为 0、read_rels 应为空，实际 {got.get('reads')} / {got.get('read_rels')}"
        )
    if got.get("grounded"):
        _fail(
            f"G1 的引用是搜到的、不是读过的，grounded 必须为空，实际 {got.get('grounded')}"
        )
    if got.get("ungrounded") != ["03-长文档-窗口实验.md"]:
        _fail(
            f"G1 的 ungrounded 应是 [03-长文档-窗口实验.md]，实际 {got.get('ungrounded')}"
        )

    got = audit_grounding(deepcopy(G2_MSGS), list(G2_CITES))
    if got.get("reads") != 1:
        _fail(f"G2 读了 1 次，reads 应为 1，实际 {got.get('reads')}")
    if got.get("grounded") != ["03-长文档-窗口实验.md"] or got.get("ungrounded"):
        _fail(f"G2 的引用正是读过的那篇，应全部 grounded，实际 {got}")

    got = audit_grounding(deepcopy(G3_MSGS), list(G3_CITES))
    if got.get("grounded"):
        _fail(
            f"G3 读的是 05、引用的是 03，grounded 必须为空，实际 {got.get('grounded')}"
        )
    if got.get("ungrounded") != ["03-长文档-窗口实验.md"]:
        _fail(
            f"G3 的 03 在索引里存在但没读过，应进 ungrounded，实际 {got.get('ungrounded')}"
        )

    got = audit_grounding(deepcopy(G4_MSGS), list(G4_CITES))
    if got.get("reads") != 0:
        _fail(
            f"G4 的 read_note 返回 ok=False，reads 应为 0（读了但失败不算读过），实际 {got.get('reads')}"
        )
    if got.get("ungrounded") != ["99-不存在.md"]:
        _fail(f"G4 引用的是读失败的那篇，应进 ungrounded，实际 {got.get('ungrounded')}")

    got = audit_grounding(deepcopy(G5_MSGS), list(G5_CITES))
    if got.get("grounded") != ["05-上下文预算.md"]:
        _fail(
            f"G5 的 tool 消息是乱序的，按 id 配才能对上；实际 grounded={got.get('grounded')}"
        )

    # 空 citations：两个空列表，reads 照数
    got = audit_grounding(deepcopy(G2_MSGS), [])
    if got.get("grounded") or got.get("ungrounded"):
        _fail(f"没有引用时两个列表都应为空，实际 {got}")
    if got.get("reads") != 1:
        _fail(f"没有引用不影响 reads，应仍为 1，实际 {got.get('reads')}")

    # 去重保序
    got = audit_grounding(
        deepcopy(G2_MSGS), ["03-长文档-窗口实验.md", "03-长文档-窗口实验.md"]
    )
    if got.get("grounded") != ["03-长文档-窗口实验.md"]:
        _fail(f"重复引用要去重保序，实际 {got.get('grounded')}")

    # 坏 JSON 不许抛
    bad = deepcopy(G1_MSGS)
    bad[-1]["content"] = "not a json"
    got = audit_grounding(bad, list(G1_CITES))
    if got.get("reads") != 0:
        _fail("工具结果是坏 JSON 时应按「没读到」处理，不许抛、也不许算成功")

    # 不许改入参
    msgs = deepcopy(G2_MSGS)
    cites = list(G2_CITES)
    snap_msgs, snap_cites = deepcopy(msgs), list(cites)
    audit_grounding(msgs, cites)
    if msgs != snap_msgs or cites != snap_cites:
        _fail("audit_grounding 改了入参（messages / citations 都是调用方的状态）")


def _check_c3() -> None:
    try:
        got = explain_gap(1630, 3639, 62000)
    except NotImplementedError:
        raise
    raw = 3639 / 1630
    if abs((got.get("ratio") or 0) - round(raw, 2)) > 1e-9:
        _fail(f"ratio 应是 round(real/est, 2)={round(raw, 2)}，实际 {got.get('ratio')}")
    expect_safe = int(62000 / raw)
    if got.get("safe_usable") != expect_safe:
        _fail(
            f"safe_usable 应= int(usable / 未四舍五入的 ratio) = {expect_safe}，实际 {got.get('safe_usable')}"
        )
    if got.get("action") != "wire_c2":
        _fail(
            f"ratio≈{round(raw, 2)} 已超过 1.5，应判 wire_c2，实际 {got.get('action')}"
        )

    got = explain_gap(3000, 3150, 62000)
    if got.get("action") != "keep":
        _fail(f"ratio=1.05 应判 keep，实际 {got.get('action')}")

    got = explain_gap(3000, 3900, 62000)
    if got.get("action") != "discount":
        _fail(f"ratio=1.3 应判 discount，实际 {got.get('action')}")

    for args in [(0, 100, 62000), (1000, 1200, 0), (1000, -1, 62000)]:
        try:
            explain_gap(*args)
        except ValueError:
            continue
        except Exception as exc:
            _fail(f"explain_gap{args} 应抛 ValueError，实际抛了 {type(exc).__name__}")
        _fail(f"explain_gap{args} 应抛 ValueError（错数据不许算出数来），实际没抛")


CHECKS = [
    ("C1 attribute（必修）", _check_c1),
    ("C2 audit_grounding（必修）", _check_c2),
    ("C3 explain_gap（加分）", _check_c3),
]


def _run_checks() -> int:
    print("=== 收口自检（零成本，不联网）===")
    print(
        f"    归因 C1 ｜ 引用有据 C2 ｜ 两把尺子 C3（加分）｜ 里程碑目标 {MILESTONE_STEPS} 步"
    )
    print()
    ok = 0
    total = len(CHECKS)
    for title, fn in CHECKS:
        try:
            fn()
        except NotImplementedError:
            print(f"  {title} ⏳ 还没写")
            continue
        except AssertionError as exc:
            print(f"  {title} ❌ {exc}")
            continue
        except Exception as exc:  # 异常穿透会把检查器带崩，这里兜住并写清后果
            print(f"  {title} ❌ 抛了 {type(exc).__name__}: {exc}")
            print("       （检查器不许被带崩：一个函数抛异常，其余两项还得能跑完）")
            continue
        print(f"  {title} ✅")
        ok += 1
    print()
    print(f"结果：{ok}/{total} 通过（还有 {total - ok} 项没写）")
    print("自检全绿不等于学会 —— 文末 Q19–Q21 能答出来才算（--questions）")
    return 0 if ok == total else 1


# ===============================================================
# main
# ===============================================================


def main() -> int:
    ap = argparse.ArgumentParser(description="W9 Day7 收口：归因 + 引用有据")
    ap.add_argument("--demo", action="store_true", help="三张表（零成本）")
    ap.add_argument("--ab", action="store_true", help="真跑 A/B 各一局（花钱）")
    ap.add_argument("--model-b", default=MODEL_B, help=f"B 组模型名（默认 {MODEL_B}）")
    ap.add_argument(
        "--corpus", default=str(REAL_CORPUS), help="语料目录（默认你的资料目录）"
    )
    ap.add_argument("--questions", action="store_true", help="打印 Q19–Q21")
    a = ap.parse_args()

    if a.questions:
        _show_questions()
        return 0
    if a.demo:
        _demo_c1()
        _demo_c2()
        _demo_c3()
        return 0
    if a.ab:
        _run_ab(Path(a.corpus), a.model_b)
        return 0
    return _run_checks()


if __name__ == "__main__":
    sys.exit(main())
