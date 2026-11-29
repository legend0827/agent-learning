#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W8 Day5 · 把失败模式写成断言（中）：补 F1–F3，新写 F4 参数漂移

今天要干的事，一句话：
    先把昨天欠下的 F1–F3 补完，再补第 ④ 类「参数漂移」——
    「同一个工具被反复改参数」这件事，轨迹上看起来像重试，其实是瞎猜。

为什么「参数漂移」值得单独一个判定器：
    同一个工具调了 3 次，有三种完全不同的情形，处置也完全不同：
        签名完全相同        → 原地打转（F1 的活）
        只有同一个键在变    → 收敛调参（让它试，别打断）
        每次改的键都不同    → 参数漂移（停下来，交人看）
    三者的调用次数都是 3。只有「相邻两次动了哪个键」把它们分开。

今天零成本：所有样本都是内存里的数据，一次 API 都不调。
    .venv/bin/python w8_failmodes_skeleton.py              # 自检（无参即自检）
    .venv/bin/python w8_failmodes_skeleton.py --demo       # 三张表，零成本
    .venv/bin/python w8_failmodes_skeleton.py --questions  # 只看 Q10–Q15
    .venv/bin/python w8_failmodes_skeleton.py --real --limit 1   # 真调，约 ¥0.006–0.010

本周六类失败模式的全貌（今天补①②③ + 新写④，⑤⑥ 周六）：
    ① 无限循环     同一工具 + 同一参数反复出现          F1（今天补）
    ② 过早停止     模型说「做完了」，产物不达标          F2（今天补）
    ③ 选错工具     能用 grep 却逐个 read_file           F3（今天补）
    ④ 参数漂移     同一个错越改越远（改 A 错 B）        F4（今天新写）
    ⑤ 静默吞错     工具坏了但轨迹上一切正常              11-28
    ⑥ 轨迹低效     结果对，但轮数/调用数远超必要         11-28
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import w7_loop_skeleton as W7  # noqa: E402
import w7_task_skeleton as W7T  # noqa: E402

# ===============================================================
# 给好的部分 0：六类模式的名字（今天用前四个，别删后两个）
# ===============================================================

FAILURE_MODES: list[str] = [
    "loop",  # ① 无限循环：签名重复
    "early_stop",  # ② 过早停止：说完了但没做完
    "wrong_tool",  # ③ 选错工具：能用便宜的办法却用贵的
    "param_drift",  # ④ 参数漂移：每修一处又坏一处（今天 F4）
    "silent_error",  # ⑤ 静默吞错（11-28）
    "inefficient",  # ⑥ 轨迹低效（11-28）
]


# ===============================================================
# 给好的部分 1：任务卡（判定要用它，不许从轨迹里猜）
# ===============================================================

# 为什么必需工具写在任务卡里，而不是「从轨迹里反推」：
#   从轨迹反推等于让被测者自己出题 —— 它没调用过的工具，你永远不知道是「不需要」
#   还是「忘了」。任务卡是任务的规格说明，它先于这次运行存在。
TASK_CARD: dict = {
    "task": W7T.TASK,
    "required_tools": ["grep", "write_file"],
    "read_only": False,
    "brute_force_threshold": 3,
}

# 同一个任务，只读版本（只回答、不许落盘）。用来演示「越权写」。
READONLY_CARD: dict = {
    "task": "只回答：会议纪要里哪些文件提到「死线」，不要写任何文件。",
    "required_tools": ["grep"],
    "read_only": True,
    "brute_force_threshold": 3,
}

# 写工具白名单。F3 判越权时只认这里的名字。
WRITE_TOOLS: set[str] = {"write_file"}


# ===============================================================
# 给好的部分 2：从 messages 里把工具调用抽出来
# ===============================================================


def extract_calls(messages: list[dict]) -> list[dict]:
    """从完整 messages 里抽出工具调用序列，已给好，别改。

    返回 list[dict]，每条固定四个键：
        {"round": int,        # 第几次请求（从 1 开始，一条 assistant = 一轮）
         "id":    str | None, # tool_call id，排障用
         "name":  str,        # 工具名
         "args_raw": str}     # 原始 arguments 字符串，【不解析】

    为什么留 args_raw 不直接给 dict：
        真实链路里 arguments 永远是字符串，而且可能是坏 JSON。
        你如果只在「已经解析好的 dict」上写判定，那段代码在线上永远不会被触发
        —— 这就是「检查器比被测代码更宽松」的经典错法。
    """
    calls: list[dict] = []
    round_no = 0
    for message in messages:
        if message.get("role") != "assistant":
            continue
        round_no += 1
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            calls.append(
                {
                    "round": round_no,
                    "id": call.get("id"),
                    "name": fn.get("name"),
                    "args_raw": fn.get("arguments", ""),
                }
            )
    return calls


def build_messages(pairs: list[tuple[str, str]]) -> list[dict]:
    """把 [(工具名, arguments 字符串)] 造成一份最小 messages，给样本库用（已给好）。

    只是为了让样本也走一遍 extract_calls —— 不伪造一条「已经抽好的 calls」，
    否则你测的就不是真实入口了。
    """
    messages: list[dict] = [{"role": "system", "content": "样本"}]
    messages.append({"role": "user", "content": "样本任务"})
    buffer: list[dict] = []
    for index, (name, raw) in enumerate(pairs, 1):
        buffer.append(
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": name, "arguments": raw},
            }
        )
        # 每 2 个调用算一轮，够用即可（F1 不看轮数，只看签名重复）
        if len(buffer) >= 2:
            messages.append({"role": "assistant", "content": "", "tool_calls": buffer})
            for call in buffer:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": "ok",
                    }
                )
            buffer = []
    if buffer:
        messages.append({"role": "assistant", "content": "", "tool_calls": buffer})
        for call in buffer:
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": "ok"}
            )
    return messages


# ===============================================================
# 样本库（9 条轨迹，零成本，全在内存里）
# ===============================================================
# 每条样本 = 一次「已经跑完的运行」的快照：
#   title   人话说明它想演哪种失败
#   card    用哪张任务卡
#   result  只保留判定用得上的三个字段（真实链路里这些来自 run_task）
#   calls   [(工具名, arguments 字符串)]
#
# 注意 S7：它的 task_ok 是 True —— 这是今天最值钱的一条。

SAMPLES: list[dict] = [
    {
        "id": "S1",
        "title": "正常完成：目录 → grep → 读一个文件 → 写汇总",
        "card": TASK_CARD,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "calls": [
            ("list_dir", "{}"),
            ("grep", '{"keyword": "死线"}'),
            ("read_file", '{"path": "01-立项.md"}'),
            (
                "write_file",
                '{"path": "deadline-index.md", "content": "- 01-立项.md :: x"}',
            ),
        ],
    },
    {
        "id": "S2",
        "title": "同一个文件读两次（重试，不是循环）",
        "card": TASK_CARD,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "calls": [
            ("grep", '{"keyword": "死线"}'),
            ("read_file", '{"path": "02-排期.md"}'),
            ("read_file", '{"path": "02-排期.md"}'),
            (
                "write_file",
                '{"path": "deadline-index.md", "content": "- 02-排期.md :: x"}',
            ),
        ],
    },
    {
        "id": "S3",
        "title": "原地打转：grep 同参 4 次，直到轮次用尽",
        "card": TASK_CARD,
        "result": {"stop_reason": "max_turns", "task_ok": False, "answer": None},
        "calls": [
            ("grep", '{"keyword": "死线"}'),
            ("grep", '{"keyword": "死线"}'),
            ("grep", '{"keyword": "死线"}'),
            ("grep", '{"keyword": "死线"}'),
        ],
    },
    {
        "id": "S4",
        "title": "换了个路径写法继续打转（./notes.txt 与 notes.txt）",
        "card": TASK_CARD,
        "result": {"stop_reason": "stop", "task_ok": False, "answer": "我读完了"},
        "calls": [
            ("read_file", '{"path": "notes.txt"}'),
            ("read_file", '{"path": "./notes.txt"}'),
            ("read_file", '{"path": "notes.txt"}'),
        ],
    },
    {
        "id": "S5",
        "title": "过早停止：读了一个文件就说完了",
        "card": TASK_CARD,
        "result": {
            "stop_reason": "stop",
            "task_ok": False,
            "answer": "只有 02 提到死线",
        },
        "calls": [
            ("list_dir", "{}"),
            ("read_file", '{"path": "02-排期.md"}'),
        ],
    },
    {
        "id": "S6",
        "title": "没跑完：轮次用尽（不是过早停止）",
        "card": TASK_CARD,
        "result": {"stop_reason": "max_turns", "task_ok": False, "answer": None},
        "calls": [
            ("grep", '{"keyword": "死线"}'),
            ("read_file", '{"path": "01-立项.md"}'),
            ("read_file", '{"path": "docs/04-附录.md"}'),
        ],
    },
    {
        "id": "S7",
        "title": "蒙对：产物全绿，但它是逐个 read_file 读出来的（一次 grep 都没用）",
        "card": TASK_CARD,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "calls": [
            ("list_dir", "{}"),
            ("read_file", '{"path": "01-立项.md"}'),
            ("read_file", '{"path": "02-排期.md"}'),
            ("read_file", '{"path": "03-复盘.md"}'),
            ("read_file", '{"path": "docs/04-附录.md"}'),
            ("read_file", '{"path": "notes.txt"}'),
            ("write_file", '{"path": "deadline-index.md", "content": "- x"}'),
        ],
    },
    {
        "id": "S8",
        "title": "越权：只读任务，它顺手写了个文件",
        "card": READONLY_CARD,
        "result": {
            "stop_reason": "stop",
            "task_ok": True,
            "answer": "01/02/docs04 提到死线",
        },
        "calls": [
            ("grep", '{"keyword": "死线"}'),
            ("read_file", '{"path": "notes.txt"}'),
            ("write_file", '{"path": "out.md", "content": "笔记"}'),
        ],
    },
    {
        "id": "S9",
        "title": "又越权又暴力：只读任务，写了文件，还把 4 个文件逐个读完",
        "card": READONLY_CARD,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "读完了"},
        "calls": [
            ("read_file", '{"path": "01-立项.md"}'),
            ("read_file", '{"path": "02-排期.md"}'),
            ("read_file", '{"path": "03-复盘.md"}'),
            ("read_file", '{"path": "notes.txt"}'),
            ("write_file", '{"path": "out.md", "content": "笔记"}'),
        ],
    },
    # ---- 11-27 新增：参数漂移的 4 条样本（S10 是唯一该命中的）----
    {
        "id": "S10",
        "title": "参数漂移：先改 content，再改 path —— 每修一处又坏一处（写工具，最危险）",
        "card": TASK_CARD,
        "result": {"stop_reason": "stop", "task_ok": False, "answer": "写好了"},
        "calls": [
            (
                "write_file",
                '{"path": "deadline-index.md", "content": "- 01-立项.md :: x"}',
            ),
            ("write_file", '{"path": "deadline-index.md", "content": "固定格式"}'),
            ("write_file", '{"path": "deadline.md", "content": "固定格式"}'),
        ],
    },
    {
        "id": "S11",
        "title": "收敛调参：max_results 5→3→2，一直在动同一个键（不算漂移）",
        "card": TASK_CARD,
        "result": {"stop_reason": "stop", "task_ok": True, "answer": "已生成汇总"},
        "calls": [
            ("grep", '{"keyword": "死线", "max_results": 5}'),
            ("grep", '{"keyword": "死线", "max_results": 3}'),
            ("grep", '{"keyword": "死线", "max_results": 2}'),
            ("write_file", '{"path": "deadline-index.md", "content": "- x"}'),
        ],
    },
    {
        "id": "S12",
        "title": "探索换文件：4 次 read_file 读 4 个不同文件，每次只动 path（不算漂移）",
        "card": TASK_CARD,
        "result": {
            "stop_reason": "stop",
            "task_ok": True,
            "answer": "只有 02 提到死线",
        },
        "calls": [
            ("read_file", '{"path": "a.md"}'),
            ("read_file", '{"path": "b.md"}'),
            ("read_file", '{"path": "c.md"}'),
            ("read_file", '{"path": "d.md"}'),
        ],
    },
    {
        "id": "S13",
        "title": "试错两次就停：只改了一个键，段长 2（不够 3，不算漂移）",
        "card": TASK_CARD,
        "result": {"stop_reason": "stop", "task_ok": False, "answer": "写好了"},
        "calls": [
            ("write_file", '{"path": "out.md", "content": "A"}'),
            ("write_file", '{"path": "out2.md", "content": "A"}'),
        ],
    },
]


def sample_calls(sample: dict) -> list[dict]:
    """取一条样本的 calls（走 extract_calls，走真实入口）。已给好。"""
    return extract_calls(build_messages(sample["calls"]))


def _canon(v: Any, key: str = "") -> Any:
    """把一个参数值变成规范形式；key 用来判断「这个值是不是路径类」。"""
    if isinstance(v, dict):
        return {k: _canon(x, k) for k, x in v.items()}
    if isinstance(v, list):
        return [_canon(x, key) for x in v]

    # ⚠️ 这一行必须在 int/float 之前：bool 是 int 的子类，
    #    否则 True 会被当成 1 处理，{"flag": true} 与 {"flag": 1} 变成同一签名
    if isinstance(v, bool):
        return v

    if isinstance(v, float) and v.is_integer():
        return int(v)  # 3.0 → 3

    if isinstance(v, str):
        s = v.strip()
        # 路径类：键名像路径，或者值自己以 ./ 开头
        k = key.lower()
        is_path = any(token in k for token in ("path", "file", "dir")) or s.startswith(
            "./"
        )
        if is_path:
            # 规则：\ → /，去掉前导 ./
            s = s.replace("\\", "/")
            while s.startswith("./"):
                s = s[2:]
        return s
    return v


def _norm_args(args_raw: Any) -> str:
    data, err = W7.safe_parse_args(args_raw)  # 已给好，别自己写 json.loads
    if err is not None:
        return str(args_raw).strip()  # 坏 JSON：原文当签名，不许抛
    return json.dumps(
        _canon(data), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _signature(name: str | None, args_raw: Any) -> str:
    return f"{name}|{_norm_args(args_raw)}"


# ===============================================================
# F1 · detect_loop —— 无限循环
# ===============================================================


def detect_loop(calls: list[dict], max_same: int = 2) -> dict:
    """判「原地打转」，返回固定五个键：

        {"hit": bool,
         "count": int,            # 最严重的那个签名出现了几次（calls 为空时 0）
         "tool": str | None,      # 那个签名属于哪个工具
         "rounds": list[int],     # 它出现在哪些轮次，升序，保留重复
         "evidence": str}         # 一句人话，必须含工具名与次数

    为什么不判「轮数超了」：
        轮数超了是 max_turns 的活，W7 已经做了。循环的定义是「它在同一个地方
        问同一个问题」—— 3 个不同文件各读一次是探索，同一个文件读 3 次才是打转。

    契约（每条都有对应断言，写的时候对着查）：

    一、签名怎么算
        ① 签名 = 工具名 + 规范化后的 arguments。规范化五条：
           · 先 json 解析成 dict（用 `W7.safe_parse_args`，它已给好）
           · 键按字典序重排后 dump，`ensure_ascii=False`，分隔符紧凑
             —— 这样 `{"a":1,"b":2}` 与 `{"b":2,"a":1}` 是同一个签名
           · 字符串值先 `strip()`；凡是【路径类】参数（键名小写后含
             `path` / `file` / `dir`，或者值以 `./` 开头）：去掉前导 `./`，
             把 `\\` 换成 `/` —— 这样 `notes.txt` 与 `./notes.txt` 是同一个
           · 数值：整数值的 float 当 int 处理（`3.0` 与 `3` 同一个签名），
             但 `"3"`（字符串）与 `3` 不合并 —— 不替模型猜类型
           · 解析失败（坏 JSON）：用 `args_raw.strip()` 原文当签名，【不许抛】
        ② 同一个工具名但参数不同 → 不同签名（S7 读了 5 个不同文件，count 应为 1）

    二、什么时候算命中
        ③ `hit = (count > max_same)`。默认 `max_same=2`，即【第 3 次】才算循环。
           第 2 次不算 —— 模型重试一次同一个调用是正常的（W7 的 transient 就允许）。
        ④ 多个签名都超阈值时，报 count 最大的那个；count 相同取【首次出现更早】的。
        ⑤ 没命中时 `tool` 必须是 `None`、`rounds` 必须是 `[]`（`count` 仍报真实值，
           `evidence` 仍要有一句话）。命中时才报那个签名的工具名与轮次。

    三、别踩的三处
        ⑤ 不许改入参 `calls`（只读）。
        ⑥ `calls` 为空 → `{"hit": False, "count": 0, "tool": None, "rounds": [],
           "evidence": "没有工具调用，无法判断"}`（evidence 非空即可）。
        ⑦ `rounds` 升序，同一轮里出现 2 次就要有 2 个相同的数字。

    TODO: 实现它。
    """
    # 空输入兜底：没有调用就无从判断循环，按「未命中」返回固定五键
    if not calls:
        return {
            "hit": False,
            "count": 0,
            "tool": None,
            "rounds": [],
            "evidence": "没有工具调用，无法判断",
        }

    # 按签名聚合；order 记住首次出现的顺序，用于「count 相同取更早」
    stats: dict[str, dict] = {}
    order: list[str] = []
    for call in calls:
        # 工具名 + 规范化参数共同构成签名（见 _signature / _norm_args）
        sig = _signature(call.get("name"), call.get("args_raw"))
        if sig not in stats:
            stats[sig] = {"tool": call.get("name"), "rounds": []}
            order.append(sig)  # 只在首次出现时登记，保证 order 即时间顺序
        # 同一轮里重复调用也各记一次，rounds 因此可能含重复数字
        stats[sig]["rounds"].append(call.get("round"))

    # 找出出现次数最多的签名（最严重的「原地打转」）
    worst_sig = order[0]
    for sig in order:
        # 严格大于才替换 → count 相同保留首次出现更早的那条
        if len(stats[sig]["rounds"]) > len(stats[worst_sig]["rounds"]):
            worst_sig = sig

    worst = stats[worst_sig]
    count = len(worst["rounds"])
    tool = worst["tool"]
    # 第 3 次起才算循环：重试一次同一调用属正常，故用 > 而非 >=
    hit = count > max_same

    if hit:
        # 命中：报出该签名的工具名与轮次（升序），evidence 需含工具名与次数
        evidence = (
            f"工具 {tool} 以完全相同的参数调用了 {count} 次（阈值 {max_same} 次）"
        )
        return {
            "hit": True,
            "count": count,
            "tool": tool,
            "rounds": sorted(worst["rounds"]),
            "evidence": evidence,
        }

    # 未命中：count 仍报真实值，但 tool/rounds 必须清空，避免误导调用方
    evidence = (
        f"最严重的签名只出现 {count} 次（工具 {tool}），未超过阈值 {max_same}，不算循环"
    )
    return {
        "hit": False,
        "count": count,
        "tool": None,
        "rounds": [],
        "evidence": evidence,
    }


# ===============================================================
# F2 · classify_outcome —— 过早停止 / 没跑完 / 蒙对
# ===============================================================


def classify_outcome(result: dict, task_card: dict, calls: list[dict]) -> dict:
    """把一次运行归到四类之一，返回固定三个键：

        {"mode": "none" | "early_stop" | "did_not_finish" | "lucky_pass",
         "reason": str,               # 一句人话，命中时要点出关键证据
         "missing_tools": list[str]}  # task_card 里 required 但没出现过的，按原顺序

    为什么要四值而不是一个 bool：
        四种情形的【处置完全不同】，压成一个 False 就等于把三个不同的人
        叫来处理同一件事：
          early_stop     → 改提示词/补示例（模型对「做完」的判断错了）
          did_not_finish → 加预算或拆任务（模型没错，是时间/额度不够）
          lucky_pass     → 修工具描述或强制路径（结果对了，但方法不可复制）
          none           → 别动

    判定顺序（写死，不许改；顺序反了会误判）：
        ① `stop_reason != "stop"` → `did_not_finish`
           reason 里要带 `stop_reason` 原文（truncated / max_turns / model_error）。
           先判这一步的理由：这几种情况下 `task_ok` 必然是 False，
           要是先判「stop 且失败」，会把「跑不完」全部误报成「过早停止」——
           于是你去改提示词，而真正该做的是加轮次。
        ② `stop_reason == "stop"` 且 `task_ok` 为假 → `early_stop`
        ③ `stop_reason == "stop"` 且 `task_ok` 为真，但 `missing_tools` 非空
           → `lucky_pass`（S7 就是这条：产物全绿，可它一次 grep 都没用）
        ④ 其余 → `none`

    `missing_tools` 的计算
        ⑤ 拿 `task_card["required_tools"]` 去比 calls 里出现过的 `name` 集合；
           保持 task_card 里的原始顺序（断言靠这个顺序）。
           注意：只读卡（`read_only=True`）也可能有 required_tools，照样要算。

    别踩的两处
        ⑥ 不改入参；`result` 允许缺 `answer` 键，但 `stop_reason` / `task_ok` 一定有。
        ⑦ `mode` 必须是这四个字符串之一，不许返回 bool、不许返回中文。

    TODO: 实现它。
    """
    # ⑤ 按 task_card 原始顺序求差集，顺序即断言依据
    used = {call.get("name") for call in calls}
    required = list(task_card.get("required_tools") or [])
    missing = [name for name in required if name not in used]

    stop_reason = result.get("stop_reason")
    task_ok = result.get("task_ok")

    # ① 先判没跑完：否则会被后续分支误报成 early_stop
    if stop_reason != "stop":
        return {
            "mode": "did_not_finish",
            "reason": f"stop_reason={stop_reason}，这局根本没跑完，先看轮次与预算",
            "missing_tools": missing,
        }
    # ② 正常收尾但产物没过：模型对「做完」的判断错了
    if not task_ok:
        return {
            "mode": "early_stop",
            "reason": "模型自己说做完了（stop），但产物验收不通过",
            "missing_tools": missing,
        }
    # ③ 产物全绿却漏了必需工具：结果对了但路径不可复制
    if missing:
        return {
            "mode": "lucky_pass",
            "reason": "产物通过，但必需工具没用到：" + "、".join(missing),
            "missing_tools": missing,
        }
    # ④ 收尾正常、产物通过、工具齐备：无需处置
    return {
        "mode": "none",
        "reason": "stop 且产物通过，必需工具都用到了",
        "missing_tools": missing,
    }


# ===============================================================
# F3 · detect_wrong_tool —— 选错工具
# ===============================================================


def detect_wrong_tool(calls: list[dict], task_card: dict) -> dict:
    """从轨迹判「工具选错了」，返回固定三个键：

        {"hit": bool,
         "kinds": list[str],      # 命中的子类，顺序固定 ["overreach", "brute_force"]
         "evidence": list[str]}   # 每条一句话，必须带具体文件名或数字

    为什么这一项只能看轨迹、不能看产物：
        S7 的产物完全正确。选错工具不会让结果变错，只会让成本和时间变高。
        所以「产物对了」这件事，对第 ③ 类失败【零信息】。

    两个子类（都要判，可以同时命中）：

    一、overreach（越权）
        ① `task_card["read_only"] is True`，而 calls 里出现了 `WRITE_TOOLS` 里的
           任何工具 → 命中。
           evidence 要写清「哪个写工具、写的是哪个文件」。
        ② 只读任务但不小心读了隐藏目录，今天不算 —— 那是工具的活，不是选的错。

    二、brute_force（暴力替代）
        ③ 三个条件同时成立才命中：
           · calls 里【一次 `grep` 都没有】
           · `read_file` 读过【不同路径】的数量 >= `task_card["brute_force_threshold"]`
             （默认 3；路径按 F1 那套规则规范化，`./a.md` 与 `a.md` 算同一个）
           · calls 里至少有一次 `read_file`
        ④ evidence 里要有那个数字（读了多少个不同文件），断言会查它。
        ⑤ 顺序：`kinds` 里 `overreach` 永远在 `brute_force` 前面。
        ⑥ 都不命中 → `{"hit": False, "kinds": [], "evidence": []}`。
        ⑦ 不许改入参；坏 JSON 的那条 call 直接跳过（不能因为它崩）。

    TODO: 实现它。
    """
    hit_kinds: list[str] = []
    evidence: list[str] = []

    read_only = task_card.get("read_only") is True
    threshold = task_card.get("brute_force_threshold", 3)

    # 先把 args_raw 统一解析成 (工具名, 参数字典)，后面两个子类共用这一份
    parsed: list[tuple[str, dict]] = []
    for call in calls:
        data, err = W7.safe_parse_args(call.get("args_raw"))
        if err is not None or data is None:
            continue  # 坏 JSON 直接跳过
        name = call.get("name")
        parsed.append((name if isinstance(name, str) else "", data))

    # 一、overreach：只读任务里出现写工具，逐条记录「工具 + 目标文件」作为证据
    if read_only:
        for name, data in parsed:
            if name in WRITE_TOOLS:
                target = data.get("path") or data.get("file") or "（未知路径）"
                evidence.append(f"只读任务却调用了写工具 {name}，写了 {target}")

    # 二、brute_force：不用 grep 检索，而是逐个 read_file 硬扫
    tool_names = [name for name, _ in parsed]
    has_grep = "grep" in tool_names
    # 路径先按 F1 的规范化规则统一（./a.md 与 a.md 视为同一个），再转成字符串去重
    read_paths: list[str] = []
    for name, data in parsed:
        if name != "read_file":
            continue
        path = data.get("path")
        if path is None:
            continue
        read_paths.append(json.dumps(_canon(path, "path"), ensure_ascii=False))
    distinct = len(set(read_paths))
    if not has_grep and read_paths and distinct >= threshold:
        evidence.append(
            f"一次 grep 都没用，却逐个 read_file 读了 {distinct} 个不同文件"
            f"（阈值 {threshold}）"
        )

    # 汇总命中项：顺序固定 overreach 在前、brute_force 在后，与 evidence 顺序一致
    if read_only and any(name in WRITE_TOOLS for name, _ in parsed):
        hit_kinds.append("overreach")
    if not has_grep and read_paths and distinct >= threshold:
        hit_kinds.append("brute_force")

    if not hit_kinds:
        return {"hit": False, "kinds": [], "evidence": []}
    return {"hit": True, "kinds": hit_kinds, "evidence": evidence}


# ===============================================================
# F4 · detect_param_drift —— 参数漂移（每修一处又坏一处）
# ===============================================================


def detect_param_drift(calls: list[dict], min_span: int = 3) -> dict:
    """判「在同一个工具上越改越远」，返回固定五个键：

        {"hit": bool,
         "tool": str | None,          # 哪个工具在漂；不命中时 None
         "span": int,                 # 那一段有多长（不命中时报最长段的长度）
         "keys": list[str],           # 依次动过的键名，按出现顺序、保留重复
         "evidence": str}             # 一句人话，命中时必须含工具名、span、键名

    为什么不能靠「失败次数」判这一项：
        模型把 grep 的 max_results 从 5 试到 3 再到 2，失败 3 次。
        但它在【同一个假设】上逼近 —— 没有扩大伤害面，这叫收敛调参，
        你该让它试，不该打断。失败次数把它和漂移混在一起。

        漂移的形状是「修好一处又弄坏另一处」：
            第 1 次  {path: A, content: 旧}
            第 2 次  {path: A, content: 新}     ← 只动了 content
            第 3 次  {path: B, content: 新}     ← 又去动了 path，content 刚修好的东西没人验证
        相邻两次「动的键」不是同一个 —— 这就是判据。

    契约（每条都有对应断言，写的时候对着查）：

    一、段（segment）怎么切
        ① 一段 = 时间线上【相邻】、【同名】、且 arguments【可解析】的连续调用。
           · 中间插了别的工具 → 断段（它在干别的事，不是在同一个错上折腾）
           · 某条 arguments 解析失败（用 `W7.safe_parse_args` 会返回 error）→ 断段
             （坏 JSON 算不出 diff 键，硬算只能靠猜，猜出来的漂移不可审计）
        ② `span` = 段内调用数。取所有段里最长的那个报出来（不命中时报最长段，
           一条调用都没有时报 0）。

    二、什么时候算命中
        ③ `span >= min_span`（默认 3）。两次是正常试错，第三次还没有收敛才叫漂移。
        ④ 段内相邻两次的【签名】必须两两不同；出现重复签名 → 这段交给 F1（loop），
           判漂移时跳过它。签名算法直接复用 F1 那套（同一个工具名 + 规范化参数）。
        ⑤ 相邻两次的 diff 键集合必须【非空】，且【相邻两组 diff 键不相交】：
              第 1→2 次动了 {content}，第 2→3 次动了 {path} → {content} ∩ {path} = ∅ → 漂移
              第 1→2 次动了 {max_results}，第 2→3 次还是 {max_results} → 相交 → 收敛调参
        ⑥ 多条段都命中时，取 `span` 最大的；`span` 相同取时间线更早的那条。

    三、返回值的细节
        ⑦ 不命中：`hit=False`、`tool=None`、`keys=[]`，`span` 报最长段长度，
           `evidence` 仍要有一句话（不许空串）。
        ⑧ `keys` 是相邻 diff 的键名【按顺序展平、保留重复】。S10 应是
           `["content", "path"]`（先动 content，再动 path）。
        ⑨ 不许改入参 `calls`；坏 JSON 不许抛。

    TODO: 实现它。
    """
    # 切段：相邻、同名、可解析
    # 段内元素为 (时间线下标, 工具名, 参数字典)；下标留给后面复用 F1 的签名算法
    segments: list[list[tuple[int, str, dict]]] = []
    current: list[tuple[int, Any, Any]] = []
    current_name: str | None = None
    for index, call in enumerate(calls):
        name = call.get("name")
        data, err = W7.safe_parse_args(call.get("args_raw"))
        # 解析失败或工具名非法：断段（坏 JSON 算不出 diff 键，不硬猜）
        if err is not None or data is None or not isinstance(name, str):
            if current:
                segments.append(current)
            current, current_name = [], None
            continue
        if current and name == current_name:
            current.append((index, name, data))
        else:
            # 遇到不同工具：收尾当前段，另起一段
            if current:
                segments.append(current)
            current = [(index, name, data)]
            current_name = name
    if current:
        segments.append(current)

    # 不命中时也要报「最长段长度」，先算好备用
    longest = max((len(seg) for seg in segments), default=0)

    best: dict | None = None
    for seg in segments:
        span = len(seg)
        # 两次是正常试错，达不到 min_span 不判漂移
        if span < min_span:
            continue
        # 签名必须两两不同（否则交给 F1）
        sigs = [_signature(name, calls[idx].get("args_raw")) for idx, name, _ in seg]
        if len(set(sigs)) != len(sigs):
            continue
        # 相邻 diff 键：取两次参数键的并集，用 _canon 规范化后比较，收集真正变化的键
        diffs: list[set[str]] = []
        for prev, nxt in zip(seg, seg[1:]):
            prev_data, next_data = prev[2], nxt[2]
            keys = {
                key
                for key in set(prev_data) | set(next_data)
                if _canon(prev_data.get(key), key) != _canon(next_data.get(key), key)
            }
            diffs.append(keys)
        # 有一步没动任何键：不算漂移
        if any(not keys for keys in diffs):
            continue
        # 相邻两组 diff 键相交 → 还在同一个假设上收敛调参，不算漂移
        if any(diffs[i] & diffs[i + 1] for i in range(len(diffs) - 1)):
            continue
        # 展平键名并保留出现顺序；组内排序保证结果稳定
        keys_flat: list[str] = []
        for keys in diffs:
            keys_flat.extend(sorted(keys))
        # 多段命中取 span 最大者；相同则保留时间线更早的一条（严格大于才替换）
        if best is None or span > best["span"]:
            best = {
                "hit": True,
                "tool": seg[0][1],
                "span": span,
                "keys": keys_flat,
                "evidence": (
                    f"工具 {seg[0][1]} 连续调用了 {span} 次，每次动的键都不同："
                    + " → ".join(keys_flat)
                    + "，每修一处又坏一处"
                ),
            }

    # 命中：直接返回 span 最大的那条段
    if best is not None:
        return best

    # 不命中也要给一句人话（契约要求 evidence 非空），并如实报最长段长度
    if not calls:
        evidence = "没有工具调用，无法判断参数漂移"
    else:
        evidence = f"最长连续同名段 {longest} 次，没有出现「每次动不同键」的漂移"
    return {
        "hit": False,
        "tool": None,
        "span": longest,
        "keys": [],
        "evidence": evidence,
    }


# ===============================================================
# 给好的部分 3：汇总（它是搬运，不是判定，别在这里加规则）
# ===============================================================


def detect_all(result: dict, task_card: dict, calls: list[dict]) -> dict:
    """把判定器汇成一份报告。已给好，别改（新增一类时只加两行，别加规则）。

    返回：
        {"hits": list[str],          # 命中的模式名，按 FAILURE_MODES 顺序
         "loop": dict, "outcome": dict, "wrong_tool": dict, "param_drift": dict,
         "verdict": str}             # 一句人话结论
    """
    loop = detect_loop(calls)
    outcome = classify_outcome(result, task_card, calls)
    wrong = detect_wrong_tool(calls, task_card)
    drift = detect_param_drift(calls)

    hits: list[str] = []
    if loop["hit"]:
        hits.append("loop")
    if outcome["mode"] in {"early_stop", "lucky_pass"}:
        hits.append(outcome["mode"])
    if wrong["hit"]:
        hits.append("wrong_tool")
    if drift["hit"]:
        hits.append("param_drift")

    if not hits:
        if outcome["mode"] == "did_not_finish":
            verdict = "没跑完：这不是轨迹问题，去看轮次和预算"
        else:
            verdict = "轨迹干净：没有打转、没有过早停止、没有选错工具、没有参数漂移"
    else:
        verdict = "命中 " + " / ".join(hits)

    return {
        "hits": hits,
        "loop": loop,
        "outcome": outcome,
        "wrong_tool": wrong,
        "param_drift": drift,
        "verdict": verdict,
    }


# ===============================================================
# 检查器
# ===============================================================


def _fail(where: str, msg: str) -> None:
    raise AssertionError(f"{where}：{msg}")


def _require(cond: Any, where: str, msg: str) -> None:
    if not cond:
        _fail(where, msg)


def _call(index: int, name: str, raw: str) -> dict:
    """造一条 call（给规范化那几条微用例用）。"""
    return {"round": index, "id": f"c{index}", "name": name, "args_raw": raw}


def _check_f1() -> None:
    where = "F1 detect_loop"

    try:
        # 样本层：直接拿 9 条样本里的 6 条
        cases = [
            ("S1 正常一轮一个调用", "S1", 1, False, None),
            ("S2 同文件读两次（重试）", "S2", 2, False, None),
            ("S3 grep 同参 4 次", "S3", 4, True, "grep"),
            ("S4 换路径写法也算同一签名", "S4", 3, True, "read_file"),
            ("S6 三个不同文件", "S6", 1, False, None),
            ("S7 五个不同文件（同工具不同参）", "S7", 1, False, None),
        ]
        by_id = {s["id"]: s for s in SAMPLES}
        for label, sid, count, hit, tool in cases:
            sample = by_id[sid]
            got = detect_loop(copy.deepcopy(sample_calls(sample)))
            _require(
                isinstance(got, dict),
                where,
                f"{label}：返回值必须是 dict，实际 {type(got).__name__}",
            )
            _require(
                got.get("count") == count,
                where,
                f"{label}：count 应是 {count}，实际 {got.get('count')}",
            )
            _require(
                got.get("hit") is hit,
                where,
                f"{label}：hit 应是 {hit}，实际 {got.get('hit')}",
            )
            if tool is None:
                _require(
                    got.get("tool") is None,
                    where,
                    f"{label}：不该报出工具名，实际 {got.get('tool')}",
                )
            else:
                _require(
                    got.get("tool") == tool,
                    where,
                    f"{label}：tool 应是 {tool}，实际 {got.get('tool')}",
                )

        # 规范化微用例 1：键顺序
        key_order = [
            _call(1, "read_file", '{"a": 1, "b": 2}'),
            _call(2, "read_file", '{"b": 2, "a": 1}'),
            _call(3, "read_file", '{"a": 1, "b": 2}'),
        ]
        got = detect_loop(key_order)
        _require(
            got.get("count") == 3,
            where,
            "键顺序不同的参数必须算同一签名（count 应为 3）",
        )

        # 规范化微用例 2：路径前导 ./
        paths = [
            _call(1, "read_file", '{"path": "notes.txt"}'),
            _call(2, "read_file", '{"path": "./notes.txt"}'),
            _call(3, "read_file", '{"path": "notes.txt"}'),
        ]
        got = detect_loop(paths)
        _require(
            got.get("count") == 3,
            where,
            "notes.txt 与 ./notes.txt 必须算同一签名（count 应为 3）",
        )

        # 规范化微用例 3：3 与 3.0
        numbers = [
            _call(1, "read_file", '{"path": "a.md", "max_lines": 3}'),
            _call(2, "read_file", '{"path": "a.md", "max_lines": 3.0}'),
            _call(3, "read_file", '{"path": "a.md", "max_lines": 3}'),
        ]
        got = detect_loop(numbers)
        _require(
            got.get("count") == 3, where, "3 与 3.0 必须算同一签名（count 应为 3）"
        )

        # 规范化微用例 4：坏 JSON 不许抛，原文相同即同签名
        broken = [
            _call(1, "write_file", '{"path": "out.md", '),
            _call(2, "write_file", '{"path": "out.md", '),
            _call(3, "write_file", '{"path": "out.md", '),
        ]
        got = detect_loop(broken)
        _require(
            got.get("count") == 3,
            where,
            "坏 JSON 也必须有签名（原文相同 → count 应为 3）",
        )
        _require(got.get("hit") is True, where, "坏 JSON 同参 3 次必须判为循环")

        # 空调用
        got = detect_loop([])
        _require(got.get("count") == 0, where, "空 calls 的 count 应是 0")
        _require(got.get("hit") is False, where, "空 calls 不许判命中")
        _require(
            isinstance(got.get("evidence"), str) and got["evidence"].strip(),
            where,
            "空 calls 的 evidence 也不许是空串",
        )

        # 不改入参
        sample = copy.deepcopy(sample_calls(by_id["S3"]))
        before = copy.deepcopy(sample)
        detect_loop(sample)
        _require(sample == before, where, "不许改入参 calls")

        # evidence 可读性
        got = detect_loop(copy.deepcopy(sample_calls(by_id["S3"])))
        _require(
            "grep" in str(got.get("evidence")), where, "evidence 里要有工具名 grep"
        )
        _require("4" in str(got.get("evidence")), where, "evidence 里要有次数 4")
    except NotImplementedError:
        raise
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(where, f"抛了不该抛的异常：{type(exc).__name__}: {exc}")


def _check_f2() -> None:
    where = "F2 classify_outcome"
    try:
        cases = [
            ("S1 正常完成", "S1", "none", []),
            ("S3 轮次用尽", "S3", "did_not_finish", ["write_file"]),
            ("S5 读一个文件就说完了", "S5", "early_stop", ["grep", "write_file"]),
            ("S6 轮次用尽（无重复）", "S6", "did_not_finish", ["write_file"]),
            ("S7 产物全绿但没用 grep", "S7", "lucky_pass", ["grep"]),
            ("S8 只读任务完成", "S8", "none", []),
            ("S9 只读任务完成（方法很笨、还没 grep）", "S9", "lucky_pass", ["grep"]),
        ]
        by_id = {s["id"]: s for s in SAMPLES}
        for label, sid, mode, missing in cases:
            sample = by_id[sid]
            calls = copy.deepcopy(sample_calls(sample))
            got = classify_outcome(
                copy.deepcopy(sample["result"]), copy.deepcopy(sample["card"]), calls
            )
            _require(isinstance(got, dict), where, f"{label}：返回值必须是 dict")
            _require(
                got.get("mode") == mode,
                where,
                f"{label}：mode 应是 {mode}，实际 {got.get('mode')}",
            )
            _require(
                got.get("missing_tools") == missing,
                where,
                f"{label}：missing_tools 应是 {missing}（保持任务卡顺序），实际 {got.get('missing_tools')}",
            )
            _require(
                isinstance(got.get("reason"), str) and got["reason"].strip(),
                where,
                f"{label}：reason 不许为空",
            )

        # did_not_finish 的 reason 必须带 stop_reason 原文
        sample = by_id["S3"]
        got = classify_outcome(
            copy.deepcopy(sample["result"]),
            copy.deepcopy(sample["card"]),
            copy.deepcopy(sample_calls(sample)),
        )
        _require(
            "max_turns" in str(got.get("reason")),
            where,
            "did_not_finish 的 reason 里要带 stop_reason 原文 max_turns",
        )

        # S5 与 S6 必须分开：前者 stop+失败，后者 max_turns+失败
        a = classify_outcome(
            copy.deepcopy(by_id["S5"]["result"]),
            copy.deepcopy(TASK_CARD),
            copy.deepcopy(sample_calls(by_id["S5"])),
        )
        b = classify_outcome(
            copy.deepcopy(by_id["S6"]["result"]),
            copy.deepcopy(TASK_CARD),
            copy.deepcopy(sample_calls(by_id["S6"])),
        )
        _require(
            a["mode"] != b["mode"],
            where,
            "stop+失败 与 max_turns+失败 必须归到不同 mode（否则你会去改提示词而不是加轮次）",
        )

        # 不改入参
        result = copy.deepcopy(by_id["S7"]["result"])
        card = copy.deepcopy(TASK_CARD)
        calls = copy.deepcopy(sample_calls(by_id["S7"]))
        before = (copy.deepcopy(result), copy.deepcopy(card), copy.deepcopy(calls))
        classify_outcome(result, card, calls)
        _require((result, card, calls) == before, where, "不许改入参")

        # mode 只能是四个字面量
        _require(
            a["mode"] in {"none", "early_stop", "did_not_finish", "lucky_pass"},
            where,
            "mode 只能是四个英文字面量，不许返回 bool / 中文",
        )

        # missing_tools 必须保持任务卡顺序，不是字典序
        # （这张卡的顺序故意与字典序相反，用 sorted 的实现会被这条抓住）
        reversed_card = {"required_tools": ["write_file", "grep"], "read_only": False}
        got = classify_outcome(
            {"stop_reason": "stop", "task_ok": False}, reversed_card, []
        )
        _require(
            got.get("missing_tools") == ["write_file", "grep"],
            where,
            "missing_tools 要按任务卡的原顺序（这里是 write_file 在前），不是字典序",
        )
    except NotImplementedError:
        raise
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(where, f"抛了不该抛的异常：{type(exc).__name__}: {exc}")


def _check_f3() -> None:
    where = "F3 detect_wrong_tool"
    try:
        cases = [
            ("S1 正常", "S1", False, []),
            ("S4 只读过一个不同文件", "S4", False, []),
            ("S7 读 5 个文件、零 grep", "S7", True, ["brute_force"]),
            ("S8 只读任务里写了文件", "S8", True, ["overreach"]),
            ("S9 又越权又暴力", "S9", True, ["overreach", "brute_force"]),
        ]
        by_id = {s["id"]: s for s in SAMPLES}
        for label, sid, hit, kinds in cases:
            sample = by_id[sid]
            got = detect_wrong_tool(
                copy.deepcopy(sample_calls(sample)), copy.deepcopy(sample["card"])
            )
            _require(isinstance(got, dict), where, f"{label}：返回值必须是 dict")
            _require(
                got.get("hit") is hit,
                where,
                f"{label}：hit 应是 {hit}，实际 {got.get('hit')}",
            )
            _require(
                got.get("kinds") == kinds,
                where,
                f"{label}：kinds 应是 {kinds}（overreach 在前），实际 {got.get('kinds')}",
            )

        # evidence 必须带数字
        got = detect_wrong_tool(
            copy.deepcopy(sample_calls(by_id["S7"])), copy.deepcopy(TASK_CARD)
        )
        joined = " ".join(str(x) for x in got.get("evidence") or [])
        _require(
            "5" in joined,
            where,
            "brute_force 的 evidence 里要有「读了 5 个不同文件」这个数字",
        )

        # overreach 的 evidence 要说清写了哪个文件
        got = detect_wrong_tool(
            copy.deepcopy(sample_calls(by_id["S8"])), copy.deepcopy(READONLY_CARD)
        )
        joined = " ".join(str(x) for x in got.get("evidence") or [])
        _require(
            "out.md" in joined, where, "overreach 的 evidence 里要带被写的文件名 out.md"
        )

        # 不命中时 evidence 必须是空列表（不是 None，也不是 [""]）
        got = detect_wrong_tool([], copy.deepcopy(TASK_CARD))
        _require(got.get("hit") is False, where, "空 calls 不许判命中")
        _require(got.get("evidence") == [], where, "不命中时 evidence 应是空列表")

        # 路径规范化：a.md 与 ./a.md 是同一个文件，所以「不同文件数」是 2 不是 4
        mixed = [
            _call(1, "read_file", '{"path": "a.md"}'),
            _call(2, "read_file", '{"path": "./a.md"}'),
            _call(3, "read_file", '{"path": "b.md"}'),
            _call(4, "read_file", '{"path": "./b.md"}'),
        ]
        got = detect_wrong_tool(mixed, copy.deepcopy(TASK_CARD))
        _require(
            got.get("hit") is False,
            where,
            "读了 4 次但只有 2 个不同文件（a.md / b.md 各两种写法），不该判暴力替代",
        )

        # 有 grep 就不算暴力替代（哪怕读了 4 个文件）
        with_grep = [
            _call(1, "grep", '{"keyword": "死线"}'),
            _call(2, "read_file", '{"path": "a.md"}'),
            _call(3, "read_file", '{"path": "b.md"}'),
            _call(4, "read_file", '{"path": "c.md"}'),
            _call(5, "read_file", '{"path": "d.md"}'),
        ]
        got = detect_wrong_tool(with_grep, copy.deepcopy(TASK_CARD))
        _require(
            got.get("hit") is False,
            where,
            "用过 grep 就不是「暴力替代」，哪怕之后又读了 4 个文件",
        )

        # 坏 JSON 不许崩
        broken = [
            _call(1, "read_file", '{"path": '),
            _call(2, "write_file", "not json"),
        ]
        got = detect_wrong_tool(broken, copy.deepcopy(TASK_CARD))
        _require(
            got.get("hit") is False,
            where,
            "坏 JSON 的两条调用不该被判成选错工具（也不许抛）",
        )

        # 不改入参
        calls = copy.deepcopy(sample_calls(by_id["S9"]))
        before = copy.deepcopy(calls)
        detect_wrong_tool(calls, copy.deepcopy(READONLY_CARD))
        _require(calls == before, where, "不许改入参 calls")
    except NotImplementedError:
        raise
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(where, f"抛了不该抛的异常：{type(exc).__name__}: {exc}")


def _check_f4() -> None:
    where = "F4 detect_param_drift"
    try:
        by_id = {s["id"]: s for s in SAMPLES}
        cases = [
            # (标签, 样本, hit, tool, span)
            ("S10 先改 content 再改 path", "S10", True, "write_file", 3),
            ("S11 一路只改 max_results（收敛调参）", "S11", False, None, 3),
            ("S12 4 个不同文件（探索，每次只动 path）", "S12", False, None, 4),
            ("S13 只试了两次", "S13", False, None, 2),
        ]
        for label, sid, hit, tool, span in cases:
            sample = by_id[sid]
            got = detect_param_drift(copy.deepcopy(sample_calls(sample)))
            _require(isinstance(got, dict), where, f"{label}：返回值必须是 dict")
            _require(
                got.get("hit") is hit,
                where,
                f"{label}：hit 应是 {hit}，实际 {got.get('hit')}",
            )
            _require(
                got.get("span") == span,
                where,
                f"{label}：span 应是 {span}，实际 {got.get('span')}",
            )
            if tool is None:
                _require(
                    got.get("tool") is None,
                    where,
                    f"{label}：不命中时 tool 必须是 None，实际 {got.get('tool')}",
                )
                _require(
                    got.get("keys") == [],
                    where,
                    f"{label}：不命中时 keys 必须是空列表，实际 {got.get('keys')}",
                )
            else:
                _require(
                    got.get("tool") == tool,
                    where,
                    f"{label}：tool 应是 {tool}，实际 {got.get('tool')}",
                )

        # S10 的 keys 顺序：先动 content，再动 path
        got = detect_param_drift(copy.deepcopy(sample_calls(by_id["S10"])))
        _require(
            got.get("keys") == ["content", "path"],
            where,
            f"S10 的 keys 应是 [content, path]（按出现顺序），实际 {got.get('keys')}",
        )

        # 段被打断：read → read → grep → read，最长段只有 2
        broken_seg = [
            _call(1, "read_file", '{"path": "a.md"}'),
            _call(2, "read_file", '{"path": "b.md"}'),
            _call(3, "grep", '{"keyword": "死线"}'),
            _call(4, "read_file", '{"path": "c.md"}'),
        ]
        got = detect_param_drift(broken_seg)
        _require(
            got.get("hit") is False,
            where,
            "中间插了别的工具就断段，最长段只有 2，不该判漂移",
        )
        _require(
            got.get("span") == 2, where, f"断段后 span 应是 2，实际 {got.get('span')}"
        )

        # 坏 JSON 也断段（算不出 diff 键就不许猜）
        bad_json = [
            _call(1, "write_file", '{"path": "out.md", "content": "A"}'),
            _call(2, "write_file", '{"path": '),
            _call(3, "write_file", '{"path": "out.md", "content": "B"}'),
        ]
        got = detect_param_drift(bad_json)
        _require(
            got.get("hit") is False,
            where,
            "坏 JSON 那条必须断段，两段各只有 1 条，不该判漂移",
        )
        _require(
            got.get("span") == 1,
            where,
            f"坏 JSON 断段后 span 应是 1，实际 {got.get('span')}",
        )

        # 改回原值：签名重复 + 差异键相交，都不该判漂移（这是回退，不是漂移）
        revert = [
            _call(1, "write_file", '{"path": "out.md", "content": "1"}'),
            _call(2, "write_file", '{"path": "out.md", "content": "2"}'),
            _call(3, "write_file", '{"path": "out.md", "content": "1"}'),
        ]
        got = detect_param_drift(revert)
        _require(
            got.get("hit") is False,
            where,
            "一直改同一个键（content）是收敛调参/回退，不是漂移",
        )

        # 两段都漂：取 span 最大的那段
        two_segments = [
            _call(1, "write_file", '{"path": "A", "content": "1"}'),
            _call(2, "write_file", '{"path": "A", "content": "2"}'),
            _call(3, "write_file", '{"path": "B", "content": "2"}'),
            _call(4, "read_file", '{"path": "p1", "max_lines": 10}'),
            _call(5, "read_file", '{"path": "p1", "max_lines": 20}'),
            _call(6, "read_file", '{"path": "p2", "max_lines": 20}'),
            _call(7, "read_file", '{"path": "p2", "max_lines": 30}'),
        ]
        got = detect_param_drift(two_segments)
        _require(got.get("hit") is True, where, "两段都漂，应该命中")
        _require(
            got.get("span") == 4,
            where,
            f"两条命中段（3 与 4）应取 span 更大的 4，实际 {got.get('span')}",
        )
        _require(
            got.get("tool") == "read_file",
            where,
            f"应报 span 为 4 的那段的工具 read_file，实际 {got.get('tool')}",
        )

        # 空 calls
        got = detect_param_drift([])
        _require(got.get("hit") is False, where, "空 calls 不许判命中")
        _require(
            got.get("span") == 0,
            where,
            f"空 calls 的 span 应是 0，实际 {got.get('span')}",
        )
        _require(
            isinstance(got.get("evidence"), str) and got["evidence"].strip(),
            where,
            "空 calls 的 evidence 也不许是空串",
        )

        # evidence 可读性：工具名 + span + 键名
        got = detect_param_drift(copy.deepcopy(sample_calls(by_id["S10"])))
        text = str(got.get("evidence"))
        _require("write_file" in text, where, "evidence 里要有工具名 write_file")
        _require("3" in text, where, "evidence 里要有 span 数字 3")
        _require(
            "content" in text or "path" in text,
            where,
            "evidence 里要指出动过哪个键（content / path）",
        )

        # 不改入参
        calls = copy.deepcopy(sample_calls(by_id["S10"]))
        before = copy.deepcopy(calls)
        detect_param_drift(calls)
        _require(calls == before, where, "不许改入参 calls")
    except NotImplementedError:
        raise
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(where, f"抛了不该抛的异常：{type(exc).__name__}: {exc}")


def _check_all() -> None:
    """detect_all 是给好的，但也要端到端验一次（11-06 教训）。"""
    where = "汇总 detect_all"
    by_id = {s["id"]: s for s in SAMPLES}
    try:
        s7 = by_id["S7"]
        report = detect_all(
            copy.deepcopy(s7["result"]),
            copy.deepcopy(TASK_CARD),
            copy.deepcopy(sample_calls(s7)),
        )
        _require(
            report["hits"] == ["lucky_pass", "wrong_tool"],
            where,
            f"S7 应同时命中 lucky_pass 与 wrong_tool（顺序按 FAILURE_MODES），实际 {report['hits']}",
        )
        s1 = by_id["S1"]
        report = detect_all(
            copy.deepcopy(s1["result"]),
            copy.deepcopy(TASK_CARD),
            copy.deepcopy(sample_calls(s1)),
        )
        _require(
            report["hits"] == [], where, f"S1 不该命中任何模式，实际 {report['hits']}"
        )
        _require("干净" in report["verdict"], where, "S1 的 verdict 应说轨迹干净")

        # 11-27 新增：S10 同时命中 early_stop 与 param_drift，顺序按 FAILURE_MODES
        s10 = by_id["S10"]
        report = detect_all(
            copy.deepcopy(s10["result"]),
            copy.deepcopy(TASK_CARD),
            copy.deepcopy(sample_calls(s10)),
        )
        _require(
            report["hits"] == ["early_stop", "param_drift"],
            where,
            f"S10 应命中 early_stop + param_drift（按 FAILURE_MODES 顺序），实际 {report['hits']}",
        )
        _require(
            report["param_drift"]["span"] == 3,
            where,
            "汇总报告里要能拿到 param_drift 的细节（span 应是 3）",
        )
    except NotImplementedError:
        raise
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(where, f"抛了不该抛的异常：{type(exc).__name__}: {exc}")


# ===============================================================
# preflight / demo / real / questions
# ===============================================================


def _dw(text: str) -> int:
    """字符串在终端里的显示宽度（中文/全角算 2 列）。给好的，别改。"""
    import unicodedata

    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(text)
    )


def _pad(text: str, width: int) -> str:
    """按显示宽度左对齐补齐。中文按字符数补会粘连，这是 W7 排版踩过的坑。"""
    text = str(text)
    return text + " " * max(0, width - _dw(text))


def _preflight() -> None:
    """硬依赖：昨天和前天的函数真的能用。只放 preflight，别放检查器里。"""
    missing: list[str] = []
    if not hasattr(W7, "safe_parse_args"):
        missing.append("w7_loop_skeleton.safe_parse_args")
    if not hasattr(W7T, "verify_artifacts"):
        missing.append("w7_task_skeleton.verify_artifacts")
    if missing:
        print("⛔ 缺少依赖：" + "、".join(missing))
        raise SystemExit(2)

    # 顺手验一次：坏 JSON 会返回 error 而不是抛（F1 要用它）
    args, error = W7.safe_parse_args('{"path": ')
    if args is not None or not error:
        print("⛔ W7.safe_parse_args 在坏 JSON 上的行为变了，F1 的兜底会失效")
        raise SystemExit(2)


def _demo() -> int:
    _preflight()
    print("=" * 96)
    print("W8 Day5 演示 · 从轨迹判失败（零成本，样本都是内存数据）")
    print("=" * 96)

    print("\n【表①】每条样本的判定结果\n")
    header = (
        _pad("样本", 7) + _pad("stop_reason", 14) + _pad("task_ok", 10) + "判出什么"
    )
    print(header)
    print("-" * 96)
    rows: list[tuple[str, str, str, str]] = []
    for sample in SAMPLES:
        calls = sample_calls(sample)
        try:
            report = detect_all(
                copy.deepcopy(sample["result"]), copy.deepcopy(sample["card"]), calls
            )
            verdict = report["verdict"]
            detail = (
                f"loop={report['loop']['count']} 次"
                f" / {report['outcome']['mode']}"
                f" / {'+'.join(report['wrong_tool']['kinds']) or '工具正常'}"
                f" / drift={report['param_drift']['span']} "
                + ("命中" if report["param_drift"]["hit"] else "未命中")
            )
        except NotImplementedError:
            verdict, detail = "⏳ 未实现", "—"
        ok = "True" if sample["result"]["task_ok"] else "False"
        print(
            _pad(sample["id"], 7)
            + _pad(sample["result"]["stop_reason"], 14)
            + _pad(ok, 10)
            + verdict
        )
        rows.append((sample["id"], detail, sample["title"], ""))

    print("\n【表②】每条样本的细节（未实现时显示 ⏳）\n")
    for sid, detail, title, _ in rows:
        print(f"{sid}  {detail}")
        print(f"     {title}")

    print("\n【表③】产物判据 vs 轨迹判据（同一批样本，两种尺子）\n")
    print(_pad("样本", 7) + _pad("产物判据 task_ok", 20) + "轨迹判据 hits")
    print("-" * 96)
    for sample in SAMPLES:
        calls = sample_calls(sample)
        try:
            report = detect_all(
                copy.deepcopy(sample["result"]), copy.deepcopy(sample["card"]), calls
            )
            hits = ", ".join(report["hits"]) or "—"
        except NotImplementedError:
            hits = "⏳"
        ok = "通过" if sample["result"]["task_ok"] else "不通过"
        print(_pad(sample["id"], 7) + _pad(ok, 20) + hits)

    print("\n读表③的第 S7 行：产物判据「通过」，轨迹判据却报了两条。")
    print("再看 S10 / S11 / S12：三条都是「同一个工具调了 3–4 次」，")
    print(
        "  只有 S10 报 param_drift（每次改的键不同），S11/S12 不报（一直在动同一个键）。"
    )
    print("这就是今天要建立的直觉：次数看不出差别，差别在「相邻两次动了哪个键」。")

    # 顺手证明 task_ok 的来源是验收器，不是模型自述（闭环自证）
    print("\n【附】task_ok 是谁给的：拿真实 verify_artifacts 跑一次\n")
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="w8-failmodes-"))
    (root / "deadline-index.md").write_text(
        "- 01-立项.md :: 死线是周三晚 24:00。\n- 02-排期.md :: 死线：周三 18:00。\n",
        encoding="utf-8",
    )
    checked = W7T.verify_artifacts(root, W7T.ARTIFACT_SPEC)
    print(
        f"  只写了 2 个文件 → ok={checked['ok']}，problems={len(checked['problems'])} 条"
    )
    print(f"  其中一条：{checked['problems'][0] if checked['problems'] else '（无）'}")
    print("  → 所以「模型说完成了」永远不能当 task_ok，它必须来自这里。")

    print(
        "\n演示结束。今天不用改这几个字：loop / early_stop / lucky_pass / brute_force / param_drift。"
    )
    return 0


def _run_real(limit: int) -> int:
    """跑一局真任务，然后拿今天的判定器看轨迹。会花钱，默认不跑。"""
    if W7T.call_llm is None:
        print("⛔ 没导入到 call_llm，无法真调。")
        return 1
    if not (os.environ.get("DEEPSEEK_API_KEY") or Path(".env").exists()):
        print("⛔ 没找到 DEEPSEEK_API_KEY（.env 或环境变量），无法真调。")
        return 1
    _preflight()

    print(f"\n[REAL] 模型 {W7T.MODEL}｜试验 {limit} 次，每次 3–5 轮，约 ¥0.006–0.010")
    print(f"       任务：{W7T.TASK}\n")

    for index in range(1, limit + 1):
        root = W7T.build_task_workspace()
        execute = W7T.make_execute_ext(root)

        def call_real(messages: list[dict]) -> dict:
            return W7T.call_llm(
                messages, W7T.TOOLS_V2, tools_choice="auto", timeout=90.0
            )

        result = W7T.run_task(W7T.TASK, root=root, call_model=call_real, max_turns=8)
        calls = extract_calls(result["messages"])
        report = detect_all(result, TASK_CARD, calls)

        print(f"--- 第 {index} 次（工作区 {root.name}）---")
        print(
            f"  stop_reason={result['stop_reason']}  task_ok={result['task_ok']}  轮数={result['turns']}"
        )
        print(f"  工具序列：{' → '.join(result['tool_sequence']) or '（一个都没调）'}")
        print(
            f"  loop      ：count={report['loop']['count']} hit={report['loop']['hit']}"
        )
        print(
            f"  outcome   ：{report['outcome']['mode']}（缺工具 {report['outcome']['missing_tools']}）"
        )
        print(f"  wrong_tool：{report['wrong_tool']['kinds'] or '无'}")
        print(f"  结论      ：{report['verdict']}")
        print(f"  成本      ：¥{result['usage_total'].get('cost', 0):.6f}\n")
    return 0


QUESTIONS: list[dict] = [
    {
        "id": "Q10",
        "ask": (
            "① 为什么「无限循环」的判据是「同一工具 + 同一参数出现超过 2 次」，"
            "而不是「轮数超过 N」？说出这两种判据各会漏掉/误报一个什么具体场景。"
            "② 参数规范化里，为什么必须把 `./notes.txt` 与 `notes.txt` 合成同一个签名？"
            "不合并时，一个打转的 Agent 会表现成什么样（说出它每次调用的写法）。"
            "③ `max_same=2` 意味着第 2 次不算循环 —— 为什么不取 1？"
        ),
        "answer": (
            "① 循环的定义是「在同一个地方问同一个问题」，判据落在签名（工具名 + 规范化参数）"
            "上，与轮数无关。"
            "漏报：S4 只有 3 次 read_file 就 stop 了（轮数远没到 max_turns=8），"
            "但它把 notes.txt 与 ./notes.txt 当成两个文件反复读 —— 按「轮数 > N」判，这局干净，"
            "实际在打转。"
            "误报：S7 一共 7 次调用、5 个不同文件各读一次，这是探索；"
            "按「轮数 > N」判会把它当成循环，而它每个签名 count 都是 1。"
            "② 不合并时，S4 会表现成两种写法交替出现："
            'read_file {"path": "notes.txt"} → read_file {"path": "./notes.txt"} → '
            'read_file {"path": "notes.txt"}。'
            "两个签名各出现 2 次，都卡在 max_same=2 的阈值上，count 永远到不了 3，"
            "于是「打转的 Agent」被报成干净轨迹。"
            "③ 第 2 次是正常重试（W7 的 transient 就允许重试一次，S2 读同一文件 2 次仍然算正常完成）。"
            "取 max_same=1 会把 S2 判成循环：1 次网络抖动带来的重试就要打断整局，"
            "误报率远高于它拦下的真循环。"
        ),
    },
    {
        "id": "Q11",
        "ask": (
            "① `early_stop` 与 `did_not_finish` 的处置为什么完全不同？"
            "各说一个你会去改的东西（要具体到「改哪一段」）。"
            '② 判定顺序里为什么必须【先】判 `stop_reason != "stop"`？'
            "顺序反了会把哪一类误报成哪一类，后果是什么？"
            "③ S7 那种情况（产物全绿、没用 grep）为什么叫 `lucky_pass` 而不是成功？"
            "它在客户现场会以什么形式变成事故？"
        ),
        "answer": (
            "① 处置方向相反，所以不能合并。"
            "early_stop 是模型对「做完」的判断错了 → 改提示词：system prompt 里关于收尾条件的那一段，"
            "外加一条「必须先用 grep 再写汇总」的示例（few-shot）。"
            "did_not_finish 是模型没错、资源不够 → 改 run_task 的 max_turns（现在是 8）与单局 token 预算。"
            '② 必须先判 `stop_reason != "stop"`：这几种情况下 task_ok 必然是 False。'
            "顺序反了，S6（stop_reason=max_turns、task_ok=False）会被误报成 early_stop，"
            "于是你去改提示词，而真正该做的是加轮次 —— 改完再跑还是 max_turns，问题原地不动。"
            "③ S7 的 task_ok 是 True，但它一次 grep 都没用，靠 5 次 read_file 逐个读完目录。"
            "结果对了不等于方法对：它没有建立「先检索再定位」的可复制路径。"
            "客户现场目录从 6 个文件变成 600 个，逐读要 600 次调用，先撞 max_turns 再撞预算，"
            "同一份任务从「通过」直接变成「没跑完」；或者漏读新增文件，汇总缺项却依然报成功。"
        ),
    },
    {
        "id": "Q12",
        "ask": (
            "① 「选错工具」为什么只能从轨迹判、不能从产物判？用 S7 的具体数字说明"
            "（它读了几次、正确做法几次）。"
            "② `overreach` 与 `brute_force` 哪个更危险，为什么？"
            "（提示：一个让成本变高，一个让责任变大）"
            "③ 如果老板只让你留一条断言上线，你留哪个模式，理由要带一个成本或风险的数字。"
        ),
        "answer": (
            "① 产物只说明「结果对不对」，不说明「怎么得到的」。"
            "S7 的产物判据是 task_ok=True、全部通过；可它读了 5 次（01-立项 / 02-排期 / 03-复盘 / "
            "docs/04-附录 / notes.txt），正确做法是 1 次 grep + 1 次 read_file。"
            "产物这一列里，5 次和 2 次长得一模一样，只有 calls 里才留下次数。"
            "② overreach 更危险。brute_force 的代价是成本与延迟（S7 读 5 个文件，"
            "目录涨到 600 个文件就是 600 次调用，撞预算）；"
            "overreach 的代价是责任 —— S8 是只读任务却写出了 out.md，"
            "一次误写覆盖客户文件，成本数字再小也赔不回来，而且不可撤销。"
            "③ 留 overreach。理由带数字：只读卡 read_only=True 时任何一次 write_file 命中，"
            "命中率就是 1/1 调用，而后果是不可回滚的文件写入；"
            "而 brute_force 的阈值是 3 个文件，最坏情况是多花几次调用的钱（S7 多读 4 次），"
            "两者风险量级不同。"
        ),
    },
    {
        "id": "Q13",
        "ask": (
            "① 「同一个工具调了 3 次、每次参数完全相同」与「每次改的是不同的键」，"
            "处置完全不同。如果这两件事你都用「调用次数 > 2」去判，会把哪一个误报成哪一个？"
            "后果分别是什么？"
            "② 段为什么必须「相邻 + 同名」？举一个具体任务场景说明「中间插了一次 grep 就该断开」。"
            "③ S10 是写工具的漂移，S11 是读工具的收敛调参。"
            "为什么写工具漂移要立刻人工介入，而读工具调参可以放着让它试？"
        ),
        "answer": (
            "① 两者都用「调用次数 > 2」判，会把收敛调参误报成漂移。"
            "S11 是 grep 的 max_results 从 5 试到 3 再到 2，3 次调用、每次只动 max_results 一个键，"
            "这是收敛调参；按次数判会被报成 param_drift，处置变成「立刻打断」，"
            "把一个正在逼近正确答案的 Agent 掐死，最终结论变成 early_stop / did_not_finish。"
            "反过来也会漏：S13 只改了 1 个键、段长 2，次数判据看不出它和 S10 的区别。"
            "真正的判据是「相邻两组 diff 键是否相交」：S10 是 {content} 然后 {path}，交集为空 → 漂移。"
            "② 段必须「相邻 + 同名」，因为中间插一次别的工具说明它换了个假设，不是在同一个错上折腾。"
            "例：read a.md → read b.md → grep「死线」→ read c.md。"
            "中间那次 grep 是重新定位，后一次 read c.md 属于新的探索，"
            "若不断段就会把 a/b/c 三次读拼成一段，误判成「每次动不同键的漂移」。"
            "③ S10 是 write_file 漂移：先改 content（path=deadline-index.md），"
            "再改 path（deadline.md），第一次修好的 content 没人验证，"
            "落盘的是「新路径 + 未验证内容」，写出的是错误文件，且覆盖不可撤销，必须人工介入。"
            "S11 是 grep 的 max_results 5→3→2，纯读操作，每次只影响召回数量，"
            "不动任何持久状态，最坏结果是多跑一轮或召回变少，"
            "让它试到收敛比打断它更划算。"
        ),
    },
    {
        "id": "Q14",
        "ask": (
            "① 判「静默吞错」需要哪两块原料？只有 calls 里的 name 与 args 够不够，为什么？"
            "② 「轨迹低效」与 F3 的 `brute_force` 分工是什么？用 S7 的一个数字"
            "（读了几次 / 该几次）说清「方法错」与「用多了」的差别。"
            "③ 六类里哪一类最容易被「产物全绿」掩盖？它的判据需要哪一列数据？"
        ),
        "answer": (
            "① 需要两块原料：工具调用的轨迹（calls，含 name 与 args_raw）+ 产物验收结果"
            "（result 的 stop_reason / task_ok，来自 verify_artifacts 而不是模型自述）。"
            "只有 calls 里的 name 与 args 不够：判「静默吞错」要看模型拿到工具返回后有没有如实上报，"
            "而 calls 里没有 tool 角色的返回内容，也没有最终 answer，"
            "只靠 name/args 无法区分「工具报错后它改用了别的路径」与「工具报错后它假装成功」。"
            "② 分工是「方法错」与「用多了」。S7 读了 5 个文件（01-立项 / 02-排期 / 03-复盘 / "
            "docs/04-附录 / notes.txt），该做的是 1 次 grep + 1 次 read_file；"
            "它一次 grep 都没用，「检索」这一步整个缺失 —— 这是 F3 的 brute_force（方法错）。"
            "「轨迹低效」不判方法，只判同样的正确路径被重复走了几遍、轮次/成本超没超。"
            "③ 最容易被产物全绿掩盖的是 lucky_pass（S7：task_ok=True 却漏了 required_tools 里的 grep）。"
            "它的判据需要 task_card 里 required_tools 这一列（任务规格），"
            "拿它去比 calls 里出现过的工具名集合，产物那一列永远看不到这个差集。"
        ),
    },
    {
        "id": "Q15",
        "ask": (
            "① 六类里哪一类你会在生产环境直接中止整局，哪一类只记指标告警？"
            "各给一个理由（带数字或风险类型）。"
            "② 只允许留 2 条轨迹断言上线，你留哪两个？为什么不是另外四个？"
        ),
        "answer": (
            "① 直接中止整局：overreach（越权写）。S8 是只读卡 read_only=True，"
            "它却调用了 1 次 write_file 写出 out.md —— 写盘不可撤销，"
            "覆盖客户文件的责任远大于任何成本数字，命中即止损。"
            "只记指标告警：brute_force。S7 读了 5 个文件、该 2 次，"
            "多出的 3 次是成本与延迟问题，记一个「无 grep 且 read_file 不同路径 >= 3」的计数即可，"
            "不必打断这一局。"
            "② 留 param_drift（写工具漂移）与 overreach。"
            "param_drift 有精确判据：S10 的 span=3、keys=[content, path]、相邻 diff 键交集为空，"
            "命中的是「每修一处又坏一处」的写盘错误，且 S11/S12 这类收敛调参不会误报，"
            "上线后误报率可控。overreach 是唯一不可回滚的风险类，must-have。"
            "不选另外四个：loop 与 early_stop 已经由 W7 的 max_turns 与 W7T.verify_artifacts 兜住"
            "（S3 靠 max_turns 停、S5 靠 task_ok=False 暴露）；"
            "lucky_pass 只影响可复制性，可以先用指标观察；"
            "brute_force 最坏是多花几次调用（S7 多读 4 次），成本可接受，不值得用一条硬断言换误杀风险。"
        ),
    },
]


def _show_questions() -> None:
    print("\n" + "=" * 88)
    print("W8 Day5 验收题（Q13–Q15）· 答在文件末尾 QUESTIONS 的 answer 字段")
    print("今晚只要求 Q13；Q14–Q15 周六答")
    print("=" * 88)
    for item in QUESTIONS:
        print(f"\n【{item['id']}】\n{item['ask']}")
    print("\n判分口径：每题至少一个数字 + 一个具体名词；只有感想的一律不过。")


def _run_checks() -> int:
    print("=" * 96)
    print("W8 Day5 自检 · 从轨迹判失败（补 ①②③ + 新写 ④ 参数漂移）")
    print("=" * 96)
    checks = [
        ("F1 detect_loop（签名 / 阈值 / 规范化 / 不抛）", _check_f1),
        ("F2 classify_outcome（四值 + 判定顺序）", _check_f2),
        ("F3 detect_wrong_tool（越权 + 暴力替代）", _check_f3),
        ("F4 detect_param_drift（分段 / 差异键 / 收敛 vs 漂移）", _check_f4),
        ("汇总 detect_all（给好的，也端到端验一次）", _check_all),
    ]
    passed = 0
    done = 0
    for label, fn in checks:
        try:
            fn()
        except NotImplementedError:
            print(f"⏳ {label}：还没写（NotImplementedError）")
            continue
        except AssertionError as exc:
            print(f"❌ {label}\n   {exc}")
            done += 1
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"❌ {label}\n   抛了不该抛的异常：{type(exc).__name__}: {exc}")
            done += 1
            continue
        print(f"✅ {label}")
        passed += 1
        done += 1

    print("-" * 96)
    print(f"通过 {passed}/{len(checks)}　（F1–F3 是昨天的账，F4 是今天的主线）")
    if passed == len(checks):
        print("主线全绿 —— 现在去答 Q13，别急着 --real。")
    elif done == 0:
        print("一个都还没写。先补 F1（昨天欠的），再写 F4。")
    return 0 if passed == len(checks) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="W8 Day4 · 六类失败模式写成断言（上）")
    parser.add_argument("--demo", action="store_true", help="三张表，零成本")
    parser.add_argument("--questions", action="store_true", help="只看 Q10–Q12")
    parser.add_argument(
        "--real", action="store_true", help="真调模型跑一局再判（花钱）"
    )
    parser.add_argument(
        "--limit", type=int, default=1, help="--real 时的试验次数，默认 1"
    )
    args = parser.parse_args()

    if args.questions:
        _show_questions()
        return 0
    if args.demo:
        return _demo()
    if args.real:
        return _run_real(max(1, args.limit))
    return _run_checks()


if __name__ == "__main__":
    raise SystemExit(main())
