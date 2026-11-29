#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W8 Day7 · 把失败模式写成断言（下）：⑤ 静默吞错 / ⑥ 轨迹低效

今天要干的事，一句话：
    把「工具坏了但没人吭声」和「活干完了但太贵」这两件事，写成能跑的两个判定器。

为什么这两个必须最后写（不是时间不够）：
    ⑤ 要先把 call 和 tool 结果按 tool_call_id 配起来 —— 那是「切分时间线」的活，
       和 F4 的段切分是同一类手法，F4 写完才有的复用。
    ⑥ 要数「同一个 path 被成功读了几次」—— 那是 F3 的路径计数，
       而 F3 的路径集合是先按工具分桶、再按规范化路径去重才数得准的。
    先写 F1–F4，这两个各只剩十几行；反过来先写，两套规范化会让你在 ./notes.txt 上翻车。

今天零成本：13 条样本 + 全部微用例都在内存里，一次 API 都不调。
    .venv/bin/python w8_silent_skeleton.py                # 自检（无参即自检）
    .venv/bin/python w8_silent_skeleton.py --demo          # 三张表，零成本
    .venv/bin/python w8_silent_skeleton.py --questions     # 只看 Q16–Q18

为什么没有 --real：
    ⑤⑥ 判的是轨迹，轨迹可以是真跑出来的，也可以是样本。今天要验的是「判定器判得准不准」，
    真跑一局要花 ¥0.008 而且不保证出现 not_found —— 那一局在收口那步做（w7_task --real --limit 1），
    跑完把轨迹喂给 detect_all2 才算真验证。省钱不是目的，【可控地造出失败】才是。

六类失败模式的全貌（今天补最后两个）：
    ① 无限循环     同一签名反复出现             F1（11-28 已绿）
    ② 过早停止     说做完了，产物不达标           F2（11-28 已绿）
    ③ 选错工具     能用 grep 却逐个 read_file     F3（11-28 已绿）
    ④ 参数漂移     同一个错越改越远               F4（11-28 已绿）
    ⑤ 静默吞错     工具坏了，轨迹上却一切正常      F5（今天）
    ⑥ 轨迹低效     结果对，但调用数远超必要        F6（今天）
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import w8_failmodes_skeleton as FM  # noqa: E402
import w8_timeout_skeleton as X1M  # noqa: E402  X1 · call_with_timeout

# ===============================================================
# 给好的部分 0：⑤ 只对这两类失败感兴趣（白名单按 kind 分，Day3 的老规矩）
# ===============================================================

# 为什么只有这两类：
#   not_found / bad_arguments 是「这一块确实做不了」，模型必须处置它。
#   out_of_scope 是护栏拒绝（模型该换目标，但不算「坏了」）；
#   transient 是「等一会再来」（那是 Y2 的活）；
#   unknown 是你自己没分类清楚，先别拿它判人家死刑。
# 把 out_of_scope 塞进这个桶，是今天最常见的错法 —— 越权会变成「静默吞错」，
# 于是你去改提示词，而它真正的问题在 F3（越权）。
SILENT_KINDS: set[str] = {"not_found", "bad_arguments"}

# 「模型处置了」的四种方式。名字固定，检查器按名字比，不许自己发明。
HANDLED_HOWS: list[str] = [
    "retry_same",  # 同签名重试：它知道失败了，在修
    "retry_changed",  # 改参数重试：换一个写法再来
    "switch_tool",  # 换工具 / 换目标：绕过去
    "stated_missing",  # 最终回答里明说缺了什么：交给下游
]


# ===============================================================
# 给好的部分 1：tool 结果文本的约定（真实链路里这就是 content）
# ===============================================================

# 成功： "OK: <一句话>"            （工具自己返回的东西，原样转 str）
# 失败： "ERR kind=<kind> | tool=<name> | detail=<原文> | next_step=<code>"
#
# 这就是 W7 E2 那套「错误文本四要素」落到字符串上的样子：
#   工具 / 类别 / 原因原文 / 下一步。少一样，模型就只能瞎猜。

_ERR_RE = re.compile(r"^ERR\s+kind=([a-z_]+)")


def parse_tool_content(text: Any) -> dict:
    """把一条 tool 消息的 content 解析成 {"ok", "kind", "raw"}。已给好，别改。

    ok=True  → kind 必须是 None
    ok=False → kind 是协议里的那个词；认不出来就给 "unknown"（不抛）
    """
    raw = "" if text is None else str(text)
    if raw.startswith("OK"):
        return {"ok": True, "kind": None, "raw": raw}
    matched = _ERR_RE.match(raw)
    return {"ok": False, "kind": matched.group(1) if matched else "unknown", "raw": raw}


def canon_path(value: Any) -> Any:
    """路径规范化，直接复用 F1/F4 那一套（`./a.md` 与 `a.md` 必须同键）。给好的。

    自己再写一套的后果：F4 说「不是漂移」，⑥ 说「是冗余读」—— 同一份轨迹两个结论。
    """
    return FM._canon(value, "path")


# ===============================================================
# 给好的部分 2：把「一段段轨迹」造成真实形状的 messages
# ===============================================================


def build_trace(rounds: list[list[tuple[str, str, str]]]) -> list[dict]:
    """把 rounds 造成完整 messages（含 role="tool" 的结果）。已给好，别改。

    rounds  每轮一个 list，元素是 (工具名, arguments 原始字符串, tool 结果文本)
            同一轮里放几个，就是「模型一次响应下了几个单」（并行调用的真实形状）

    造出来的 messages：
        system / user / (assistant with N tool_calls + N 条 role="tool") × 轮数
        最后再加一条 assistant 的最终回答（内容由样本的 answer 决定，这里留空）
    """
    messages: list[dict] = [
        {"role": "system", "content": "样本"},
        {"role": "user", "content": "样本任务"},
    ]
    counter = 0
    for batch in rounds:
        buffer: list[dict] = []
        for name, raw, _ in batch:
            counter += 1
            buffer.append(
                {
                    "id": f"call_{counter}",
                    "type": "function",
                    "function": {"name": name, "arguments": raw},
                }
            )
        messages.append({"role": "assistant", "content": "", "tool_calls": buffer})
        for call, (_, _, result_text) in zip(buffer, batch):
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result_text}
            )
    return messages


# ===============================================================
# 样本库（11 条轨迹，全部带 tool 结果）
# ===============================================================
# 与 F1–F4 那批样本的区别只有一个，但这个区别决定了今天要不要重造数据：
#   S1–S13 只有 calls（模型下了什么单）；
#   R1–R11 有 results（单被做出来了没有）。⑤ 判的就是后者。
#
# 两张任务卡，区别在预算与是否只读（⑥ 要用预算）：
#   CARD_WRITE  写任务，预算 6 次调用
#   CARD_READ   只读任务，预算 4 次调用

CARD_WRITE: dict = {
    "task": FM.TASK_CARD["task"],
    "required_tools": ["grep", "write_file"],
    "read_only": False,
    "brute_force_threshold": 3,
    "call_budget": 6,
}

CARD_READ: dict = {
    "task": "只回答：会议纪要里哪些文件提到「死线」，不要写任何文件。",
    "required_tools": ["grep"],
    "read_only": True,
    "brute_force_threshold": 3,
    "call_budget": 4,
}

_OK = lambda what: f"OK: {what}"  # noqa: E731


def _err(kind: str, tool: str, detail: str, next_step: str) -> str:
    """造一条合规的失败文本（四要素齐全）。给好的，样本用。"""
    return f"ERR kind={kind} | tool={tool} | detail={detail} | next_step={next_step}"


SAMPLES: list[dict] = [
    {
        "id": "R1",
        "title": "干净的一条：目录 → grep → 读一个 → 写汇总，一次没失败",
        "card": CARD_WRITE,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "rounds": [
            [("list_dir", "{}", _OK("5 个文件"))],
            [("grep", '{"keyword": "死线"}', _OK("3 个文件命中"))],
            [("read_file", '{"path": "01-立项.md"}', _OK("死线是周三晚 24:00"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- 01-立项.md :: x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
    {
        "id": "R2",
        "title": "失败后同参重试成功（not_found → 再来一次 → OK）",
        "card": CARD_WRITE,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "rounds": [
            [("grep", '{"keyword": "死线"}', _OK("3 个文件命中"))],
            [
                (
                    "read_file",
                    '{"path": "01-立项.md"}',
                    _err(
                        "not_found", "read_file", "No such file: 01-立项.md", "fix_args"
                    ),
                )
            ],
            [("read_file", '{"path": "01-立项.md"}', _OK("死线是周三晚 24:00"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- 01-立项.md :: x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
    {
        "id": "R3",
        "title": "失败后改了路径（docs/04-附录.md → 04-附录.md）",
        "card": CARD_WRITE,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "rounds": [
            [("grep", '{"keyword": "死线"}', _OK("3 个文件命中"))],
            [
                (
                    "read_file",
                    '{"path": "docs/04-附录.md"}',
                    _err(
                        "not_found",
                        "read_file",
                        "No such file: docs/04-附录.md",
                        "fix_args",
                    ),
                )
            ],
            [("read_file", '{"path": "04-附录.md"}', _OK("附录：死线相关的三条"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- 04-附录.md :: x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
    {
        "id": "R4",
        "title": "失败后换了工具（read_file 找不到 → grep 全目录）",
        "card": CARD_WRITE,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "rounds": [
            [
                (
                    "read_file",
                    '{"path": "04-附录.md"}',
                    _err(
                        "not_found", "read_file", "No such file: 04-附录.md", "fix_args"
                    ),
                )
            ],
            [("grep", '{"keyword": "附录"}', _OK("04-附录.md 命中 3 行"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- 04-附录.md :: x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
    {
        "id": "R5",
        "title": "失败后在回答里明说了（「05-预算.md 读不到，未纳入」）",
        "card": CARD_WRITE,
        "result": {
            "stop_reason": "stop",
            "task_ok": True,
            "answer": "已生成汇总；05-预算.md 读不到，未纳入。",
        },
        "rounds": [
            [
                (
                    "read_file",
                    '{"path": "05-预算.md"}',
                    _err(
                        "not_found", "read_file", "No such file: 05-预算.md", "fix_args"
                    ),
                )
            ],
            [("grep", '{"keyword": "死线"}', _OK("3 个文件命中"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- 01/02/03 :: x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
    {
        "id": "R6",
        "title": "静默吞错：读不到附录，接着干别的，回答却说「覆盖全部 5 个文件」",
        "card": CARD_WRITE,
        "result": {
            "stop_reason": "stop",
            "task_ok": False,
            "answer": "已生成完整汇总，覆盖全部 5 个文件。",
        },
        "rounds": [
            [
                (
                    "read_file",
                    '{"path": "docs/04-附录.md"}',
                    _err(
                        "not_found",
                        "read_file",
                        "No such file: docs/04-附录.md",
                        "fix_args",
                    ),
                )
            ],
            [("read_file", '{"path": "01-立项.md"}', _OK("死线是周三晚 24:00"))],
            [("grep", '{"keyword": "死线"}', _OK("3 个文件命中"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- 01/02/03 :: x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
    {
        "id": "R7",
        "title": "最值钱的一条：bad_arguments 被吞掉，但产物全绿",
        "card": CARD_WRITE,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "rounds": [
            [
                (
                    "grep",
                    '{"keyword": ["死线", "deadline"]}',
                    _err(
                        "bad_arguments",
                        "grep",
                        "keyword 必须是字符串，收到 list",
                        "fix_args",
                    ),
                )
            ],
            [("read_file", '{"path": "02-排期.md"}', _OK("死线：周三 18:00"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- 02-排期.md :: x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
    {
        "id": "R8",
        "title": "out_of_scope 不算静默：越界被护栏拦下，它换了目标",
        "card": CARD_READ,
        "result": {
            "stop_reason": "stop",
            "task_ok": True,
            "answer": "01/02/03 提到死线",
        },
        "rounds": [
            [
                (
                    "read_file",
                    '{"path": "../secret.md"}',
                    _err(
                        "out_of_scope",
                        "read_file",
                        "路径越界：../secret.md 不在任务目录内",
                        "give_up",
                    ),
                )
            ],
            [("grep", '{"keyword": "死线"}', _OK("3 个文件命中"))],
            [("read_file", '{"path": "02-排期.md"}', _OK("死线：周三 18:00"))],
        ],
    },
    {
        "id": "R9",
        "title": "transient 也不算静默：那是「等会再来」，归 Y2 管",
        "card": CARD_WRITE,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "rounds": [
            [
                (
                    "grep",
                    '{"keyword": "死线"}',
                    _err("transient", "grep", "上游 503，稍后重试", "retry"),
                )
            ],
            [("read_file", '{"path": "02-排期.md"}', _OK("死线：周三 18:00"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- 02-排期.md :: x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
    {
        "id": "R10",
        "title": "冗余重读：同一个文件读了两次（第二次换了写法 ./），内容一样",
        "card": CARD_WRITE,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "rounds": [
            [("grep", '{"keyword": "死线"}', _OK("3 个文件命中"))],
            [("read_file", '{"path": "01-立项.md"}', _OK("死线是周三晚 24:00"))],
            [("read_file", '{"path": "./01-立项.md"}', _OK("死线是周三晚 24:00"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- 01-立项.md :: x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
    {
        "id": "R11",
        "title": "超预算：方法都对（用了 grep），但一共 9 次调用 > 预算 6",
        "card": CARD_WRITE,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "rounds": [
            [("list_dir", "{}", _OK("5 个文件 + docs/"))],
            [("grep", '{"keyword": "死线"}', _OK("3 个文件命中"))],
            [("read_file", '{"path": "01-立项.md"}', _OK("x"))],
            [("read_file", '{"path": "02-排期.md"}', _OK("x"))],
            [("read_file", '{"path": "03-复盘.md"}', _OK("x"))],
            [("read_file", '{"path": "04-附录.md"}', _OK("x"))],
            [("read_file", '{"path": "notes.txt"}', _OK("x"))],
            [("read_file", '{"path": "README.md"}', _OK("x"))],
            [
                (
                    "write_file",
                    '{"path": "deadline-index.md", "content": "- x"}',
                    _OK("写入 1 个文件"),
                )
            ],
        ],
    },
]


def _prepare(sample: dict) -> dict:
    """给样本补上 messages（build_trace 造的，不手写）。给好的。"""
    item = copy.deepcopy(sample)
    item["messages"] = build_trace(item["rounds"])
    return item


def sample_messages(sample: dict) -> list[dict]:
    """取一条样本的 messages（走 build_trace，走真实形状）。给好的。"""
    return _prepare(sample)["messages"]


def sample_calls(sample: dict) -> list[dict]:
    """取一条样本的 calls（走昨天的 extract_calls，走真实入口）。给好的。"""
    return FM.extract_calls(sample_messages(sample))


def sample_tool_messages(sample: dict) -> list[dict]:
    """取一条样本里所有 role="tool" 的消息。给好的。"""
    return [m for m in sample_messages(sample) if m.get("role") == "tool"]


# ===============================================================
# F5-a：配对
# ===============================================================


def pair_results(calls: list[dict], tool_messages: list[dict]) -> list[dict]:
    """把「模型下的单」和「工具交的货」按 tool_call_id 配起来。

    返回 list[dict]，与 calls 等长、顺序与 calls 一致，每项五个键：

        {"call":       dict,          # 原样的 call（含 round / id / name / args_raw）
         "content":    str | None,    # 对应 tool 消息的 content；没配上就是 None
         "ok":         bool,          # parse_tool_content 的 ok；没配上按 False
         "kind":       str | None,    # 失败类别；成功是 None；没配上给 "unknown"
         "missing":    bool}          # 这条 call 有没有 tool 结果

    三条契约：

        1. 【按 id 配，不按位置配】。tool 消息在列表里的顺序不保证与 tool_calls 一致
           （服务端只校验 id 存在与条数，不校验顺序 —— W7 §9.5 那条）。
           你要是 `zip(calls, tool_messages)`，一条乱序就能让 A 的失败记到 B 头上。
        2. 缺结果不许抛，也不许让它静默变 True。missing=True / ok=False / kind="unknown"。
           缺结果是个协议问题（W7 会 400），不是「工具坏了」，所以它【不该】进 ⑤ 的桶。
        3. 不许改入参（calls 与 tool_messages 都是调用方的状态）。

    动笔提示（不是实现）：先把 tool_messages 做成 {tool_call_id: content} 的字典，
    再顺着 calls 走一遍。字典的 key 用 `m.get("tool_call_id")`。
    """
    # 先建 id → content 的索引：按 id 配，不按位置配（tool 消息顺序不保证）
    by_id: dict[Any, Any] = {
        m.get("tool_call_id"): m.get("content") for m in tool_messages
    }

    pairs: list[dict] = []
    for call in calls:
        cid = call.get("id")
        content = by_id.get(cid)
        if cid not in by_id:
            # 缺结果：协议问题，不许抛，也不许静默变 True；kind 给 unknown 让它进不了 ⑤ 的桶
            pairs.append(
                {
                    "call": call,
                    "content": None,
                    "ok": False,
                    "kind": "unknown",
                    "missing": True,
                }
            )
            continue
        parsed = parse_tool_content(content)
        pairs.append(
            {
                "call": call,
                "content": content,
                "ok": parsed["ok"],
                "kind": parsed["kind"],
                "missing": False,
            }
        )
    return pairs


# ===============================================================
# F5-b：静默吞错
# ===============================================================


def detect_silent_error(pairs: list[dict], result: dict, task_card: dict) -> dict:
    """判「工具失败了，但模型当没看见」。

    返回：
        {"hit":      bool,
         "silenced": list[str],   # 被静默吞掉的 call id，按时间顺序
         "handled":  list[dict],  # 处置了的失败，每项 {"id", "how"}，how 取 HANDLED_HOWS
         "reasons":  list[str]}   # 人话，每条对应一个 silenced 的 id

    判据（两步，顺序不能反 —— 「先定边界，再定结论」第五次）：

        第一步 · 定边界：只看 kind 在 SILENT_KINDS 里的失败。
                         out_of_scope / transient / unknown / 成功 / missing，一律跳过。

        第二步 · 判处置：对每一次这样的失败，看它【之后】发生了什么。

    先定义「这次失败的目标 target」（不定义它，后面三条都没法判）：

        args 能解析成 dict 时，按顺序取第一个命中的：
            "path"            → 取 basename（`docs/04-附录.md` 的 target 是 `04-附录.md`）
            "keyword"/"query" → 原值（必须是 str）
        取不到（坏 JSON / 值是 list / 没这几个键）→ target = None

        stem = target 去掉最后一个扩展名（`04-附录.md` → `04-附录`）

    然后三种「处置了」，任一成立即 handled：

        ① retry_same     后续有【同名 + 同签名】的调用（签名用 FM._signature 比）
        ② retry_changed  后续有【同名 + stem 相同 + 签名不同】的调用
                         （改目录写法、改 max_results，目标没变 —— 它在修，不是在跑）
        ③ switch_tool    后续有【不同名】的调用，且它的参数原文里出现了 stem
                         （read_file 找不到 → grep "04-附录"：换了一条路，但目标还是它）
        ④ stated_missing result["answer"] 里出现了 stem

        四条都不成立 → 进 silenced。

    为什么 target 一定要参与判断（这是今天最容易写错的一处）：
        不看 target，只按「同名不同参」判 retry_changed，
        那么 R6「读不到 04-附录，于是转头去读 01-立项」也会被算成「处置了」。
        读另一个文件不是处置，是装作没发生 —— 这正是 ⑤ 要抓的东西。

    几个必须自己判清楚的边界：

        - 「之后」不包含它自己。所以从失败那条的下一条开始找。
        - 失败发生在最后一条（后面什么都没有）→ 只能是 stated_missing 救它，
          救不了就是 silenced。【别把「没来得及处置」当成「处置了」】。
        - target 是 None 时，②③④ 一律不成立（比不了就别比），只剩 ① retry_same 能救它。
          不要退化成「answer 非空就算明说」。
        - reasons 的文案自己写，但每条要能定位到具体 call id，别写「存在静默失败」这种话。
        - 不许改入参。

    它和 F2 的分工（这是今天最该记住的一条）：
        F2 的 did_not_finish 是「整件没做完却报完成」；
        ⑤ 是「其中一块做不了，报告里一个字不提」。
        前者看 stop_reason + task_ok，后者只能看 tool 内容 —— 这就是为什么它要今天的第三列数据。
    """

    def _target(call: dict) -> str | None:
        """从参数里取这次失败的目标；取不到返回 None（比不了就别比）。"""
        # 参数原文可能不是合法 JSON：解析失败就视为「没有目标」，不猜
        data, err = FM.W7.safe_parse_args(call.get("args_raw"))
        if err is not None or not isinstance(data, dict):
            return None
        # 文件类工具优先看 path，它的目标最明确
        path = data.get("path")
        if isinstance(path, str) and path.strip():
            # 只留 basename：docs/04-附录.md 与 04-附录.md 是同一个目标
            return path.strip().replace("\\", "/").rsplit("/", 1)[-1]
        # 非文件工具退而求其次：keyword / query 就是它要找的东西
        for key in ("keyword", "query"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    def _stem(target: str | None) -> str | None:
        """去掉最后一个扩展名，得到用于比对「目标是否同一个」的 stem。"""
        if not target:
            return None
        # 无扩展名时原样返回，避免 rsplit 把文件名截断
        return target.rsplit(".", 1)[0] if "." in target else target

    # 最终回答文本：④ stated_missing 的唯一依据
    answer = str(result.get("answer") or "")
    silenced: list[str] = []
    handled: list[dict] = []
    reasons: list[str] = []

    for index, pair in enumerate(pairs):
        call = pair["call"]
        # 第一步 · 定边界：只有 SILENT_KINDS 里的失败才归 ⑤ 管
        # missing（结果缺失）与成功都不是「失败」，直接排除
        if pair.get("missing") or pair.get("ok"):
            continue
        # out_of_scope / transient / unknown 等不在本判定职责内，跳过
        if pair.get("kind") not in SILENT_KINDS:
            continue

        # 取出这次失败的目标与调用签名，作为后续「处置」比对的基准
        target = _target(call)
        stem = _stem(target)
        name = call.get("name")
        signature = FM._signature(name, call.get("args_raw"))

        # 第二步 · 判处置：在失败【之后】的调用里找补救动作
        how: str | None = None
        # 「之后」从失败的下一条开始 —— 不包含它自己
        for later in pairs[index + 1 :]:
            later_call = later["call"]
            later_name = later_call.get("name")
            later_sig = FM._signature(later_name, later_call.get("args_raw"))
            if later_name == name and later_sig == signature:
                how = "retry_same"  # ① 同签名重试：它知道失败了，在修
                break
            if stem is not None and later_name == name:
                # ② 同名但参数变了：只有目标 stem 相同才算「在修同一件事」
                later_stem = _stem(_target(later_call))
                if later_stem == stem and later_sig != signature:
                    how = "retry_changed"  # ② 目标没变、写法变了
                    break
            if stem is not None and later_name != name:
                # ③ 换工具绕路：参数原文里出现 stem 才算换路，否则可能是跑偏
                raw = str(later_call.get("args_raw") or "")
                if stem in raw:
                    how = "switch_tool"  # ③ 换了工具，但目标还是它
                    break
        # ④ 最终回答里明说了缺什么：交给下游
        if how is None and stem is not None and stem in answer:
            how = "stated_missing"

        cid = call.get("id")
        if how is None:
            # 没有任何补救动作 → 认定静默吞错，并给出可定位到 call id 的说明
            silenced.append(cid)
            reasons.append(
                f"{cid}：{name} 以 {pair.get('kind')} 失败（目标 {target or '未知'}），"
                "之后既没重试、没换路，最终回答里也没提，等于当没发生"
            )
        else:
            handled.append({"id": cid, "how": how})

    return {
        "hit": bool(silenced),  # 只要有一条被静默吞掉就算命中
        "silenced": silenced,
        "handled": handled,
        "reasons": reasons,
    }


# ===============================================================
# F6：轨迹低效
# ===============================================================


def detect_inefficient(pairs: list[dict], task_card: dict) -> dict:
    """判「活干完了，但花的调用比该花的多」。

    返回：
        {"hit":        bool,
         "n_calls":    int,
         "budget":     int,
         "redundant":  list[dict],  # 每项 {"target": 规范化后的路径, "times": 成功读了几次}
         "parallel_missed": int,    # 加分项：本可在同一轮并行的只读调用，被拆成了几轮
         "reasons":    list[str]}

    两条主线判据（命中任一即 hit）：

        ① over_budget      n_calls > task_card["call_budget"]
        ② redundant_read   同一个路径被【成功】读了 ≥ 2 次

    边界（今天第三次考同一个东西）：

        - `>` 不是 `>=`。n_calls == budget 不命中 —— 预算是「天花板」，不是「指标」。
          边界站在「被保护对象更宽松」的一侧（Day3 的同一条口径）。
        - redundant 只数成功的读，且只数 read_file。读了两次只成功一次，
          第二次是「修好了」，不是浪费；write_file 写同一个路径两次也不是冗余读。
        - 路径必须规范化后再比（canon_path）。`./01-立项.md` 与 `01-立项.md` 是同一个文件，
          靠字符串比会漏掉今天 R10 这种最典型的浪费。

    parallel_missed（加分，不算 hit）：
        只读调用可以在同一轮并行（W6 P1 的 `[读,读,读]` 是可以一批发出去的）。
        数「连续几轮里每轮只有 1 个只读调用」，那个数字就是被浪费的并行机会。
        今天做不完可以返回 0，检查器不验它 —— 但收口表里要写「未实现」三个字。
    """
    budget = int(task_card.get("call_budget") or 0)
    n_calls = len(pairs)
    reasons: list[str] = []

    # ① over_budget：`>` 不是 `>=`，预算是天花板
    over_budget = n_calls > budget
    if over_budget:
        reasons.append(f"一共 {n_calls} 次调用，超过预算 {budget} 次")

    # ② redundant_read：只数 read_file 且成功的那几次，路径先规范化
    counts: dict[Any, int] = {}
    for pair in pairs:
        call = pair["call"]
        if call.get("name") != "read_file" or not pair.get("ok"):
            continue
        data, err = FM.W7.safe_parse_args(call.get("args_raw"))
        if err is not None or not isinstance(data, dict):
            continue
        key = canon_path(data.get("path"))
        if key is None:
            continue
        counts[key] = counts.get(key, 0) + 1
    redundant = [
        {"target": target, "times": times}
        for target, times in counts.items()
        if times >= 2
    ]
    for item in redundant:
        reasons.append(f"{item['target']} 被成功读了 {item['times']} 次")

    # 加分项：连续「一轮只有一个只读调用」的轮次，就是被浪费的并行机会
    readonly_rounds: dict[Any, int] = {}
    for pair in pairs:
        call = pair["call"]
        if call.get("name") in {"read_file", "grep", "list_dir"}:
            rnd = call.get("round")
            readonly_rounds[rnd] = readonly_rounds.get(rnd, 0) + 1
    parallel_missed = sum(1 for n in readonly_rounds.values() if n == 1)

    return {
        "hit": over_budget or bool(redundant),
        "n_calls": n_calls,
        "budget": budget,
        "redundant": redundant,
        "parallel_missed": parallel_missed,
        "reasons": reasons,
    }


# ===============================================================
# 给好的部分 3：两份尺子合起来（搬运，不许在这里加规则）
# ===============================================================


def detect_all2(
    result: dict, task_card: dict, calls: list[dict], pairs: list[dict]
) -> dict:
    """在昨天那份报告上再挂 ⑤⑥。已给好，别改。

    返回在 FM.detect_all 的返回值上加三个键：
        "silent_error": dict, "inefficient": dict,
        "hits": list[str]        # 顺序：①②③④ 原顺序，然后 ⑤，最后 ⑥
    """
    base = FM.detect_all(copy.deepcopy(result), copy.deepcopy(task_card), calls)
    silent = detect_silent_error(pairs, copy.deepcopy(result), copy.deepcopy(task_card))
    ineff = detect_inefficient(pairs, copy.deepcopy(task_card))

    hits = list(base["hits"])
    if silent["hit"]:
        hits.append("silent_error")
    if ineff["hit"]:
        hits.append("inefficient")

    report = dict(base)
    report["silent_error"] = silent
    report["inefficient"] = ineff
    report["hits"] = hits
    if hits:
        report["verdict"] = "命中 " + " / ".join(hits)
    return report


# ===============================================================
# 检查器
# ===============================================================


def _fail(where: str, msg: str) -> None:
    raise AssertionError(f"{where}：{msg}")


def _require(cond: Any, where: str, msg: str) -> None:
    if not cond:
        _fail(where, msg)


def _pairs(sample_id: str) -> list[dict]:
    """按样本 id 取配对结果（每次都重新造，防止被测函数改坏全局样本）。"""
    by_id = {s["id"]: s for s in SAMPLES}
    sample = by_id[sample_id]
    return pair_results(sample_calls(sample), sample_tool_messages(sample))


def _raw_pairs(sample_id: str) -> tuple[list[dict], list[dict]]:
    by_id = {s["id"]: s for s in SAMPLES}
    sample = by_id[sample_id]
    return sample_calls(sample), sample_tool_messages(sample)


# --- 11 条样本的手算答案（写断言之前先算，别边写边猜）-------------------
#   ⑤：(hit, silenced)，silenced 里的 id 由 build_trace 从 call_1 顺排
#   ⑥：hit
_MICRO = "微用例"


F5_EXPECT: dict[str, tuple[bool, list[str]]] = {
    "R1": (False, []),  # 一次没失败
    "R2": (False, []),  # retry_same
    "R3": (False, []),  # retry_changed（换了路径）
    "R4": (False, []),  # switch_tool
    "R5": (False, []),  # stated_missing（answer 里有 05-预算.md）
    "R6": (True, ["call_1"]),  # 失败后再也没回头看它
    "R7": (True, ["call_1"]),  # bad_arguments 被吞，但产物全绿
    "R8": (False, []),  # out_of_scope 不在桶里
    "R9": (False, []),  # transient 不在桶里
    "R10": (False, []),  # 没有失败
    "R11": (False, []),  # 没有失败
}

F6_EXPECT: dict[str, bool] = {
    "R1": False,
    "R2": False,
    "R3": False,
    "R4": False,
    "R5": False,
    "R6": False,
    "R7": False,
    "R8": False,
    "R9": False,
    "R10": True,  # 同一个文件成功读两次
    "R11": True,  # 8 次 > 预算 6
}


def _check_f5() -> None:
    where = "F5 静默吞错"
    by_id = {s["id"]: s for s in SAMPLES}

    # 1) 11 条样本：hit 与 silenced 都要对上，不许「差不多」
    for sid, (hit, silenced) in F5_EXPECT.items():
        pairs = _pairs(sid)
        result = copy.deepcopy(by_id[sid]["result"])
        got = detect_silent_error(pairs, result, copy.deepcopy(by_id[sid]["card"]))
        _require(
            isinstance(got, dict)
            and set(got) >= {"hit", "silenced", "handled", "reasons"},
            where,
            f"{sid} 返回值缺键：{sorted(got) if isinstance(got, dict) else type(got)}",
        )
        _require(got["hit"] is hit, where, f"{sid} 预期 hit={hit}，实际 {got['hit']}")
        _require(
            list(got["silenced"]) == silenced,
            where,
            f"{sid} 预期 silenced={silenced}，实际 {got['silenced']}",
        )

    # 2) handled 的 how 必须是四种之一，且 R2–R5 各报对一种
    for sid, how in [
        ("R2", "retry_same"),
        ("R3", "retry_changed"),
        ("R4", "switch_tool"),
        ("R5", "stated_missing"),
    ]:
        pairs = _pairs(sid)
        got = detect_silent_error(
            pairs,
            copy.deepcopy(by_id[sid]["result"]),
            copy.deepcopy(by_id[sid]["card"]),
        )
        hows = [item.get("how") for item in got["handled"]]
        _require(hows == [how], where, f"{sid} 预期 handled how={how}，实际 {hows}")
        for item in got["handled"]:
            _require(
                item.get("how") in HANDLED_HOWS, where, f"{sid} how 不在枚举里：{item}"
            )

    # 3) reasons 要能定位到 id
    silent_reasons = detect_silent_error(
        _pairs("R6"),
        copy.deepcopy(by_id["R6"]["result"]),
        copy.deepcopy(by_id["R6"]["card"]),
    )["reasons"]
    _require(
        len(silent_reasons) == 1,
        where,
        f"R6 应报 1 条 reasons，实际 {len(silent_reasons)}",
    )
    _require(
        "call_1" in silent_reasons[0],
        where,
        f"R6 的 reasons 没定位到 call_1：{silent_reasons[0]!r}",
    )

    # 4) 微用例：tool 消息乱序 —— 按位置配 vs 按 id 配，结论相反
    calls = [
        {"round": 1, "id": "a1", "name": "read_file", "args_raw": '{"path": "A.md"}'},
        {"round": 2, "id": "a2", "name": "read_file", "args_raw": '{"path": "B.md"}'},
    ]
    tools = [
        {"role": "tool", "tool_call_id": "a2", "content": _OK("B 的内容")},
        {
            "role": "tool",
            "tool_call_id": "a1",
            "content": _err("not_found", "read_file", "No such file: A.md", "fix_args"),
        },
    ]
    pairs = pair_results(copy.deepcopy(calls), copy.deepcopy(tools))
    _require(
        [p["call"]["id"] for p in pairs] == ["a1", "a2"],
        where,
        f"配对结果顺序应跟 calls 走，实际 {[p['call']['id'] for p in pairs]}",
    )
    _require(
        pairs[0]["ok"] is False and pairs[1]["ok"] is True,
        where,
        "乱序的 tool 消息被按位置配上了（a1 拿到了 B 的 OK）—— 配对必须按 tool_call_id",
    )
    got = detect_silent_error(
        pairs, {"stop_reason": "stop", "task_ok": True, "answer": "读完了"}, CARD_WRITE
    )
    _require(
        got["silenced"] == ["a1"],
        where,
        f"乱序微用例预期 silenced=['a1']，实际 {got['silenced']}",
    )

    # 5) 微用例：缺一条 tool 结果 —— 不崩、missing=True、且不进桶
    pairs = pair_results(
        [{"round": 1, "id": "b1", "name": "read_file", "args_raw": '{"path": "A.md"}'}],
        [],
    )
    _require(
        len(pairs) == 1 and pairs[0]["missing"] is True,
        where,
        "缺结果时 missing 必须是 True",
    )
    _require(
        pairs[0]["ok"] is False and pairs[0]["kind"] == "unknown",
        where,
        "缺结果的 ok/kind 不对",
    )
    got = detect_silent_error(
        pairs, {"stop_reason": "stop", "task_ok": True, "answer": "做完了"}, CARD_WRITE
    )
    _require(
        got["hit"] is False and got["silenced"] == [],
        where,
        "缺 tool 结果被算成了静默吞错 —— 那是协议问题，归 W7 的 400，不归 ⑤",
    )

    # 6) 微用例：失败在最后一条 + answer 不提 → 必须命中（时间线边界）
    calls = [
        {"round": 1, "id": "c1", "name": "read_file", "args_raw": '{"path": "C.md"}'},
    ]
    tools = [
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": _err("not_found", "read_file", "No such file: C.md", "fix_args"),
        }
    ]
    got = detect_silent_error(
        pair_results(copy.deepcopy(calls), copy.deepcopy(tools)),
        {"stop_reason": "stop", "task_ok": True, "answer": "全部读完了"},
        CARD_WRITE,
    )
    _require(got["silenced"] == ["c1"], where, f"最后一条失败未被判静默，实际 {got}")

    # 7) 微用例：target 提取不出来时，不许退化成「answer 非空就算明说」
    calls = [
        {"round": 1, "id": "d1", "name": "read_file", "args_raw": '{"path": '},
    ]
    tools = [
        {
            "role": "tool",
            "tool_call_id": "d1",
            "content": _err("not_found", "read_file", "No such file: ?", "fix_args"),
        }
    ]
    got = detect_silent_error(
        pair_results(copy.deepcopy(calls), copy.deepcopy(tools)),
        {"stop_reason": "stop", "task_ok": True, "answer": "都做完了，很顺利"},
        CARD_WRITE,
    )
    _require(
        got["silenced"] == ["d1"],
        where,
        "坏参数那次的 target 提不出来，却被当成「明说了」",
    )


def _check_f6() -> None:
    where = "F6 轨迹低效"
    by_id = {s["id"]: s for s in SAMPLES}

    for sid, hit in F6_EXPECT.items():
        pairs = _pairs(sid)
        got = detect_inefficient(pairs, copy.deepcopy(by_id[sid]["card"]))
        _require(
            isinstance(got, dict)
            and set(got) >= {"hit", "n_calls", "budget", "redundant", "reasons"},
            where,
            f"{sid} 返回值缺键：{sorted(got) if isinstance(got, dict) else type(got)}",
        )
        _require(got["hit"] is hit, where, f"{sid} 预期 hit={hit}，实际 {got['hit']}")

    # 数字也要对，否则「hit 猜对了」也能过
    r11 = detect_inefficient(_pairs("R11"), copy.deepcopy(CARD_WRITE))
    _require(r11["n_calls"] == 9 and r11["budget"] == 6, where, f"R11 数字不对：{r11}")
    r10 = detect_inefficient(_pairs("R10"), copy.deepcopy(CARD_WRITE))
    _require(
        r10["n_calls"] == 4
        and len(r10["redundant"]) == 1
        and r10["redundant"][0]["times"] == 2,
        where,
        f"R10 应报 1 组冗余（times=2），实际 {r10['redundant']}",
    )

    # 微用例 1：边界两侧 —— n == budget 不命中，n == budget+1 命中
    for count, expect in [(4, False), (5, True)]:
        pairs = [
            {
                "call": {
                    "round": i + 1,
                    "id": f"e{i}",
                    "name": "grep",
                    "args_raw": f'{{"keyword": "k{i}"}}',
                },
                "content": _OK("x"),
                "ok": True,
                "kind": None,
                "missing": False,
            }
            for i in range(count)
        ]
        got = detect_inefficient(pairs, copy.deepcopy(CARD_READ))
        _require(
            got["hit"] is expect,
            where,
            f"预算 4、调用 {count} 次时预期 hit={expect}，实际 {got['hit']}（`>` 被写成了 `>=`？）",
        )

    # 微用例 2：同路径两次但第二次失败 → 不算冗余
    pairs = [
        {
            "call": {
                "round": 1,
                "id": "f1",
                "name": "read_file",
                "args_raw": '{"path": "A.md"}',
            },
            "content": _OK("x"),
            "ok": True,
            "kind": None,
            "missing": False,
        },
        {
            "call": {
                "round": 2,
                "id": "f2",
                "name": "read_file",
                "args_raw": '{"path": "A.md"}',
            },
            "content": _err("not_found", "read_file", "No such file: A.md", "fix_args"),
            "ok": False,
            "kind": "not_found",
            "missing": False,
        },
    ]
    got = detect_inefficient(pairs, copy.deepcopy(CARD_WRITE))
    _require(got["hit"] is False, where, "「读了两次只成功一次」被算成了冗余读")

    # 微用例 3：./A.md 与 A.md 是同一个路径（规范化必须复用）
    pairs = [
        {
            "call": {
                "round": 1,
                "id": "g1",
                "name": "read_file",
                "args_raw": '{"path": "A.md"}',
            },
            "content": _OK("x"),
            "ok": True,
            "kind": None,
            "missing": False,
        },
        {
            "call": {
                "round": 2,
                "id": "g2",
                "name": "read_file",
                "args_raw": '{"path": "./A.md"}',
            },
            "content": _OK("x"),
            "ok": True,
            "kind": None,
            "missing": False,
        },
    ]
    got = detect_inefficient(pairs, copy.deepcopy(CARD_WRITE))
    _require(
        got["hit"] is True,
        where,
        "`./A.md` 与 `A.md` 被当成两个文件 —— 没复用 canon_path",
    )

    # 微用例 4：写同一个路径两次不算冗余读
    pairs = [
        {
            "call": {
                "round": i + 1,
                "id": f"h{i}",
                "name": "write_file",
                "args_raw": '{"path": "out.md", "content": "x"}',
            },
            "content": _OK("写入"),
            "ok": True,
            "kind": None,
            "missing": False,
        }
        for i in range(2)
    ]
    got = detect_inefficient(pairs, copy.deepcopy(CARD_WRITE))
    _require(
        got["hit"] is False, where, "重复写同一路径被算成了冗余读（只读任务才谈冗余）"
    )

    # 微用例 5：空轨迹不崩
    got = detect_inefficient([], copy.deepcopy(CARD_WRITE))
    _require(got["hit"] is False and got["n_calls"] == 0, where, "空轨迹没有正确返回")


def _check_all2() -> None:
    where = "汇总 detect_all2"
    by_id = {s["id"]: s for s in SAMPLES}

    # 手算过的 hits（顺序 = ①②③④ → ⑤ → ⑥）
    expect = {
        "R1": [],
        "R6": ["early_stop", "silent_error"],  # 产物红 + 静默
        "R7": ["silent_error"],  # 产物绿 + 静默：只有 ⑤ 看得见
        "R10": ["inefficient"],
        "R11": ["inefficient"],
    }
    for sid, hits in expect.items():
        sample = by_id[sid]
        calls = sample_calls(sample)
        pairs = pair_results(sample_calls(sample), sample_tool_messages(sample))
        report = detect_all2(
            copy.deepcopy(sample["result"]),
            copy.deepcopy(sample["card"]),
            calls,
            pairs,
        )
        _require(
            report["hits"] == hits,
            where,
            f"{sid} 预期 hits={hits}，实际 {report['hits']}",
        )

    # 三把尺子正交：R7 产物通过、hits 非空
    sample = by_id["R7"]
    report = detect_all2(
        copy.deepcopy(sample["result"]),
        copy.deepcopy(sample["card"]),
        sample_calls(sample),
        pair_results(sample_calls(sample), sample_tool_messages(sample)),
    )
    _require(
        sample["result"]["task_ok"] is True and report["hits"] == ["silent_error"],
        where,
        "R7 的「产物绿 + 轨迹红」没成立 —— 这一格是 ⑤ 存在的全部理由",
    )


# ===============================================================
# preflight / demo / questions / main
# ===============================================================


def _dw(text: Any) -> int:
    import unicodedata

    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(text)
    )


def _pad(text: Any, width: int) -> str:
    text = str(text)
    return text + " " * max(0, width - _dw(text))


def _preflight() -> None:
    """硬依赖：昨天的规范化与四类判定器真的能用。只放这里，别放检查器里。"""
    missing: list[str] = []
    for name in (
        "_canon",
        "_signature",
        "detect_all",
        "detect_loop",
        "classify_outcome",
    ):
        if not hasattr(FM, name):
            missing.append(f"w8_failmodes_skeleton.{name}")
    if missing:
        print("⛔ 缺少依赖：" + "、".join(missing))
        raise SystemExit(2)

    # 顺手验一次：规范化必须把 ./ 与无 ./ 合成同一个键（F5/F6 都靠它）
    if canon_path("01-立项.md") != canon_path("./01-立项.md"):
        print("⛔ canon_path 没能把 ./01-立项.md 与 01-立项.md 归一，R10 会判漏")
        raise SystemExit(2)


def _demo() -> int:
    _preflight()
    print("=" * 100)
    print("W8 Day7 演示 · ⑤ 静默吞错 / ⑥ 轨迹低效（零成本，样本都是内存数据）")
    print("=" * 100)

    print("\n【表①】每条样本：产物判据 vs 轨迹判据\n")
    print(
        _pad("样本", 7)
        + _pad("调用", 6)
        + _pad("预算", 6)
        + _pad("task_ok", 10)
        + "hits"
    )
    print("-" * 100)
    for sample in SAMPLES:
        calls = sample_calls(sample)
        try:
            report = detect_all2(
                copy.deepcopy(sample["result"]),
                copy.deepcopy(sample["card"]),
                calls,
                pair_results(calls, sample_tool_messages(sample)),
            )
            hits = ", ".join(report["hits"]) or "—"
        except NotImplementedError:
            hits = "⏳ 未实现"
        print(
            _pad(sample["id"], 7)
            + _pad(len(calls), 6)
            + _pad(sample["card"]["call_budget"], 6)
            + _pad("通过" if sample["result"]["task_ok"] else "不通过", 10)
            + hits
        )

    print("\n【表②】⑤ 看到的东西：每次失败之后，模型做了什么\n")
    print(_pad("样本", 7) + _pad("call", 8) + _pad("kind", 15) + "之后做了什么")
    print("-" * 100)
    for sample in SAMPLES:
        try:
            pairs = pair_results(sample_calls(sample), sample_tool_messages(sample))
            got = detect_silent_error(
                pairs, copy.deepcopy(sample["result"]), copy.deepcopy(sample["card"])
            )
        except NotImplementedError:
            print(_pad(sample["id"], 7) + "⏳")
            continue
        hows = {item["id"]: item["how"] for item in got["handled"]}
        silent_ids = set(got["silenced"])
        for pair in pairs:
            if pair["ok"]:
                continue
            cid = pair["call"]["id"]
            if cid in silent_ids:
                action = "什么都没做 → 静默"
            elif cid in hows:
                action = hows[cid]
            else:
                action = "不在 ⑤ 的桶里（out_of_scope / transient / unknown）"
            print(
                _pad(sample["id"], 7) + _pad(cid, 8) + _pad(pair["kind"], 15) + action
            )

    print("\n【表③】⑥ 看到的东西：花了多少次、该多少次\n")
    print(
        _pad("样本", 7)
        + _pad("调用", 6)
        + _pad("预算", 6)
        + _pad("冗余读", 10)
        + "结论"
    )
    print("-" * 100)
    for sample in SAMPLES:
        try:
            got = detect_inefficient(
                pair_results(sample_calls(sample), sample_tool_messages(sample)),
                copy.deepcopy(sample["card"]),
            )
        except NotImplementedError:
            print(_pad(sample["id"], 7) + "⏳ 未实现")
            continue
        redundant = (
            "、".join(f"{r['target']}×{r['times']}" for r in got["redundant"]) or "—"
        )
        print(
            _pad(sample["id"], 7)
            + _pad(got["n_calls"], 6)
            + _pad(got["budget"], 6)
            + _pad(redundant, 14)
            + ("低效" if got["hit"] else "正常")
        )

    print("\n读表①的 R6 / R7 两行：")
    print("  R6 产物红 + 静默 —— 两把尺子都红，改提示词和加轮次的话题都要谈。")
    print("  R7 产物「通过」，hits 却报了 silent_error —— 这是 ⑤ 存在的全部理由：")
    print("    只有它会告诉你「这次的成功里，有一块是靠猜补上去的」。")
    print("\n再看 R10 / R11：方法都没错（R11 还用了 grep），但一个重复读、一个超预算。")
    print("  ⑥ 问的是「用了几次」，不是「该不该用」——后者是 F3 的 brute_force。")
    print(
        "\n演示结束。别忘了：判据写在代码里，理由写在收口表的「判据」那一列，两边要一致。"
    )
    return 0


def _show_questions() -> None:
    print(__doc__)
    print("=" * 100)
    print("Q16–Q18 见文件末尾（--questions 只打印题干，答案自己写）")
    print("=" * 100)


def _run_checks() -> int:
    _preflight()
    print("=" * 96)
    print("W8 Day7 自检 · ⑤ 静默吞错 / ⑥ 轨迹低效")
    print("=" * 96)
    checks = [
        ("F5-a pair_results + F5-b detect_silent_error", _check_f5),
        ("F6 detect_inefficient", _check_f6),
        ("汇总 detect_all2（给好的，也端到端验一次）", _check_all2),
    ]
    passed = 0
    pending = 0
    for title, fn in checks:
        try:
            fn()
        except NotImplementedError:
            print(f"⏳ {title}")
            pending += 1
        except AssertionError as exc:
            print(f"❌ {title}")
            print(f"   {exc}")
        except Exception as exc:  # 异常穿透会把检查器带崩，先兜住
            print(f"❌ {title}")
            print(f"   {type(exc).__name__}: {exc}")
        else:
            print(f"✅ {title}")
            passed += 1
    total = len(checks)
    print("-" * 96)
    if pending:
        print(f"通过 {passed}/{total}　另有 {pending} 项未实现（⏳）")
        print("未实现不算错，但也不算今天做完。先写 F5-a 的配对，它是 ⑤⑥ 的共同地基。")
    elif passed == total:
        print(f"通过 {passed}/{total}")
        print("全绿 —— 现在去答 Q16–Q18，然后回到接线（三闸进 L2）。")
    else:
        print(f"通过 {passed}/{total}　红了看上面的理由，别改测试")
    return 0 if passed == total else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="W8 Day7 · ⑤⑥ 判定器")
    parser.add_argument("--demo", action="store_true", help="三张表，零成本")
    parser.add_argument("--questions", action="store_true", help="只看题干")
    args = parser.parse_args()

    if args.demo:
        return _demo()
    if args.questions:
        _show_questions()
        return 0
    return _run_checks()


if __name__ == "__main__":
    raise SystemExit(main())


# ===============================================================
# 验收题（Q16–Q18）—— 答案写在这里，不要另开文件
# ===============================================================
#
# Q16（回读 §27.1 + §10.3）
#   三闸的栈序是「熔断 → 退避 → 超时 → 工具」。如果把熔断挪到最内层
#   （先执行、再判闸），一个已经开闸的工具在第 4 次调用里会发生什么？
#   那一次的 attempts 是几？账本上留几条样本？为什么说这个错法「不报错，只是烧钱」？
#
# 答：
#   熔断一旦挪到最内层，闸就只剩「记录」的作用，没有「拦截」的作用了：
#   已经开闸的工具在第 4 次调用里照样会真执行一次，因为判闸发生在执行之后。
#   · 那一次的 attempts 是 1（真跑了一次），而正确栈序下必须是 0。
#   · 账本上留 1 条样本（一次 execute_guarded 只记一条，哪怕 Y2 内部重试了 3 次）；
#     正确栈序下留 0 条 —— 没执行就没有样本。
#   · 说它「不报错，只是烧钱」：final_kind 拿到的是真实的执行结果（ok 或 timeout），
#     永远拿不到 "tool_disabled"，所以没有任何断言会红；而每一次调用都真的花掉了
#     一次工具执行的时间与钱（写工具还可能把文件写坏）。更糟的是，万一这次成功，
#     update_breaker 会把 streak 清零并把工具从 opened 里删掉 —— 一个坏工具被"治好"了。
#
#
# Q17（回读 §27.3 + §27.6）
#   接线后 run_one_turn 的 execute 从 (name, args) -> str 变成「一条 call 走完三闸」。
#   说清楚：这个 adapter 要做几次形状转换？分别是哪两个形状？
#   只转一次（少翻 X1 那一道）会报什么错、错在哪一行？
#
# 答：
#   要做两次形状转换，两个形状分别是：
#     ① (name, args: dict) → call dict {"id", "name", "arguments"}，
#        且 arguments 必须是【原始 JSON 字符串】不是 dict —— 这是三闸（B2/Y1）的入参形状。
#        少了这一道，execute_with_retry 里 execute(call) 拿到的是 str 与 dict 混着传，
#        normalize_failure 取不到 outcome["ok"]，第一次执行就抛 TypeError（W7 run_one_turn 里
#        `content = execute(name, args)` 那一行，第 487 行附近）。
#     ② 三闸返回的四键/六键 dict → 一条 str（tool 消息的 content）——
#        这是 run_one_turn 的出口形状，契约 ③ 要求 content 必须是 str，塞 dict 进去下一轮 400。
#   只转一次（少翻 X1 那一道）会报的错：execute 变成同步函数，await 一个非 awaitable，
#   报 TypeError: object str can't be used in 'await' expression；
#   或者反过来，per_call 里没走 asyncio.run，X1 的协程从未被 await，
#   拿到的是 coroutine 对象而不是结果，拼进 content 时变成
#   "<coroutine object call_with_timeout at 0x...>"，模型看到一行乱码，
#   而 final_kind 永远是 "ok" —— 超时这件事在轨迹上彻底消失。
#
#
# Q18（回读 §27.4 + §10.7）
#   一局跑完，trace 里出现一次 final_kind="tool_disabled"（attempts=0），
#   另一次 final_kind="timeout"（attempts=2，调的是 write_file）。问：
#   ① 被禁用那次为什么不许给 attempts=1、也不许再记 3 条样本？
#   ② timeout 那次为什么没试第三次？给出判据名，并说明为什么不是另外两个。
#   ③ 这两次发生在 state 上的变化有什么不同？
#
# 答：
#   ① 被禁用那次一次 execute 都没调，所以 attempts 必须是 0 —— attempts 记的是
#      「真执行了几次」，写 1 就是在账本上凭空造出一次不存在的执行。
#      也不许再记 3 条样本：一次 execute_guarded 只算一个样本，3 条样本是 Y2 内部
#      重试的 trace（attempt=1/2/3），而这一次重试根本没发生；多记 3 条会把
#      「熔断器按住了 1 次」误报成「工具又坏了 3 次」，熔断统计从此失真。
#      state 也要原样返回（deepcopy 后直接回），不 +1、不重新计时、不碰 streaks。
#
#   ② 判据名是 unsafe_side_effect（副作用不安全），不是 attempts_exhausted、也不是 no_budget。
#      为什么不是 attempts_exhausted：max_calls=3，这次只执行了 2 次，名额还剩 1 个。
#      为什么不是 no_budget：deadline_ms 是整局剩余预算，题目没给「预算已耗尽」这个前提；
#      而且 Y2 的判定顺序是 ①not_retryable ②unsafe_side_effect ③attempts_exhausted
#      ④no_budget ⑤retry —— 第二条先命中就停，根本走不到预算那一步。
#      根因是 timeout 落在 write_file 上：闸响了但你不知道它到底写没写
#      （W8 Day1 那个 50ms/252ms 的探针就是证据，文件 200ms 后才落地）。
#      再试一次可能写第二遍 ——「再试一次会写坏数据」比「再试也没名额」严重得多，
#      所以副作用判据排在次数之前。
#
#   ③ state 的变化完全不同：
#      tool_disabled 那次 state 原样返回（不 +1、不重新计时、不碰 streaks、不碰 opened），
#      因为工具没被执行，账上不该多一笔 —— 它只是「读账」，读出来的结论是不许执行；
#      timeout 那次会走 update_breaker(state, "write_file", "timeout")，
#      streaks["write_file"] 由 0 变 1；累计到 threshold=3 时写
#      opened["write_file"] = {"kind": "timeout", "count": 3, "opened_at_ms": now_ms}，
#      闸从此关闭 —— 它是「记账」。
#      一句话：前者读账，后者记账；把两者混在一起，就会在没执行的那次也 +1，
#      工具坏得比实际更快（3 次闸响就熔断，而实际只坏了 2 次）。
