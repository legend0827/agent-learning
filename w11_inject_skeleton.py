# -*- coding: utf-8 -*-
"""W11 · 跨会话记忆 Day4（无答案骨架）：会话初注入 —— 接 system、记忆与指令的边界

Day1（12-14）记录长什么样、写不写、取哪几条（M1–M4，45 条断言）
Day2（12-15）落盘与并发（M5–M7，共 94/94）
Day3（12-16）会话末提取：模型提名、代码批准（X1–X4，91 条断言）
Day4（12-17，今天）新会话开始时，把库里的记忆接进 system，并把「记忆不是指令」钉成可检查的边界。

一句话：注入在会话开始只发生一次，位置在 base 指令之后、本轮输入之前；记忆是默认偏好，不是命令。

    新会话开始（第一个请求之前，循环之外）
        load_store ──▶ select_memories(M3) ──▶ render_memory_block(M4) ──▶ compose_system ──▶ system
                                                                                              │
                                                                         本轮用户输入（永不进 system）
                                                                                              │
                                                                                           第 1 个请求

今天写三个（E1–E2 必修，E3 是一次注入后的自检）：
    E1 compose_system(base_instruction, memory_block)   base（固定）在前 + 空块不出块；空 base 抛 ValueError
    E2 open_session(path, scope, query, base_instruction, *, budget_tokens, now)
                                                        只读打开库 → 取 → 渲染 → 组装 → 注入账本六键
    E3 audit_prompt(system, base_instruction, selected, user_input)
                                                        七个违规码：把「记忆不是指令」变成断言

复用的（不许重写、不许改）：
    w11_memory_skeleton.py 里的 load_store / select_memories / render_memory_block / make_record /
    decide_write / save_store / prune_store / EXISTING / FIXED_NOW / MEMORY_BUDGET_TOKENS /
    PRICE_IN_PER_M / _tokens / call_llm

成本：无参自检 / --demo / --questions 全程 0 元（不联网）。
     --real --limit 1 真调一次 DeepSeek：把 7 条库注进 system，问一句「帮我写一份这周的周报提纲。」，
     看回答用没用上记忆（Day1 §2.8 第四格「进了没被采纳」），约 ¥0.001–0.002。

运行（无参 = 自检，本文件没有 --check）：
    cd /Users/kevin/agent-learning/agent-learning
    .venv/bin/python w11_inject_skeleton.py                    # 自检，E1–E3 共 59 条断言
    .venv/bin/python w11_inject_skeleton.py --demo              # 四张表
    .venv/bin/python w11_inject_skeleton.py --questions         # Q10–Q12，答案写在文末 ANSWERS
    .venv/bin/python w11_inject_skeleton.py --real --limit 1    # 真跑，约 ¥0.001–0.002

规矩：不许改断言去迁就实现；不许动 Day1/Day2/Day3 的函数、样本和数据。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

from w11_memory_skeleton import (
    EXISTING,
    FIXED_NOW,
    MEMORY_BUDGET_TOKENS,
    PRICE_IN_PER_M,
    _tokens,
    call_llm,
    decide_write,
    load_store,
    make_record,
    prune_store,
    render_memory_block,
    save_store,
    select_memories,
)

# ===============================================================
# 一、常量与样本：先把词表和形状钉死
# ===============================================================

#: 每局都一样的 base system 指令（不变的那一段，放最前面 —— W9 前缀缓存）。
BASE_INSTRUCTION = (
    "你是 Kevin 的学习助教，用中文回答，表格优先、编号清晰。\n"
    "边界：只谈学习与练手项目；不知道的直说，不要编。"
)

#: 会话初检索用的 query（新会话第一句大概会问什么）。
DEMO_QUERY = "我平时习惯什么样的输出格式？"

#: --real 里真问的那一句（和 query 不同：query 决定取哪几条，这句是用户当下说的话）。
PROBE_USER = "帮我写一份这周的周报提纲。"

#: 一次注入可能违反的七件事，按这个顺序报码（E3 的返回值只认这七个词）。
VIOLATIONS = (
    "base_missing",      # base 不在最前面 / base 为空 / base 被改写
    "empty_block",       # 没选中任何记忆，却多出了一个记忆段或标题
    "entries_missing",   # selected 里有条目不在 system 里（漏注入）
    "rule_missing",      # 块里没有硬规则（可能过期 / 以当前输入为准 两句必须都在）
    "json_serialized",   # 把记录 json.dumps 塞进 system 了
    "tail_dirty",        # 块不在末尾（后面又追加了别的东西）
    "user_in_system",    # 本轮用户输入被冻结进了 system
)

#: Day3 提取（模型提名 → M1/M2 批准）会写进库的那 3 条。
#: 和 EXISTING 的 4 条合起来，就是 Day4 要注入的 7 条库。
EXTRACTED_THREE: list[dict] = [
    {"text": "用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key", "kind": "semantic", "scope": "kevin"},
    {"text": "用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key", "kind": "semantic", "scope": "xy-bank"},
    {"text": "用户要求所有周报先给结论再给过程，篇幅不超过一页", "kind": "semantic", "scope": "kevin"},
]

#: 写进记录 source 的那次会话 id（Day3 用的就是它）。
SESSION_SOURCE = "s-1216"

#: 自检 E1 / E3 用的一小组「已选中」行（形状同 M3 的 selected，M4 直接吃）。
SAMPLE_SELECTED: list[dict] = [
    {
        "id": "kevin:semantic:demo-01",
        "text": "用户要求所有周报先给结论再给过程，篇幅不超过一页",
        "kind": "semantic",
        "created_at": "2026-12-14T20:00:00",
        "score": 0.4,
        "tokens": 12,
    },
    {
        "id": "kevin:semantic:demo-02",
        "text": "用户喜欢表格优先、编号清晰的中文输出",
        "kind": "semantic",
        "created_at": "2026-12-09T20:00:00",
        "score": 0.3,
        "tokens": 9,
    },
    {
        "id": "kevin:episodic:demo-03",
        "text": "12-13 那局 Agent 3 轮就 stop 了，花了 ¥0.0239",
        "kind": "episodic",
        "created_at": "2026-12-12T20:00:00",
        "score": 0.2,
        "tokens": 14,
    },
]


# ===============================================================
# 二、给好的工具（不用你写）
# ===============================================================


def seed_seven(path: str | Path) -> Path:
    """造一份 7 条库：EXISTING 4 条 + Day3 那 3 条（给 demo / 自检 / --real 共用，零成本）。"""
    records = [dict(r) for r in EXISTING]
    seen = [dict(r) for r in records]
    for cand in EXTRACTED_THREE:
        rec = make_record(
            {
                "text": cand["text"],
                "kind": cand["kind"],
                "scope": cand["scope"],
                "source": SESSION_SOURCE,
            }
        )
        if decide_write(rec, seen)["write"]:
            records.append(rec)
            seen.append(rec)
    save_store(path, records)
    return Path(path)


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格。中文算两格，否则列会错位（前几周踩过五次）。"""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(1, width - shown)


# ===============================================================
# 三、E1 · compose_system：base（固定）在前，记忆块在末尾
# ===============================================================


def compose_system(base_instruction: str, memory_block: str) -> str:
    """把 base 指令和记忆块拼成本会话的 system prompt。

    契约（六条）：
      1. base = base_instruction.strip()；base 为空串（含只有空白）→ 抛 ValueError，
         消息里说清「没有指令的 system，模型会把记忆当命令」这层意思（带「base」或「指令」字样）。
         只有记忆、没有指令的 system 等于把历史偏好当命令 —— 这一层不许省。
      2. block = memory_block.strip()；block 为空串 → 返回 base + "\\n"
         （只要 base 加一个末尾换行；不许出现空记忆段、不许留「## 记忆」这种标题）。
      3. block 非空 → 返回 base + "\\n\\n" + block + "\\n"：
         base 与块之间正好一个空行，末尾正好一个换行；块永远在 base 之后（在 system 末尾，贴着本轮输入）。
      4. 不许改写 base 的内容（不裁字、不改标点、不加标题）；不许另加「## 记忆」之类标题
         （M4 渲染的块第一行本来就是我硬规则，不是标题）。
      5. 顺序固定：base 在前、块在后 —— 这是 W9 前缀缓存的性质：
         同一会话的 base 不变，不同记忆只从块开始分叉，公共前缀尽可能长。
      6. 不许改入参（字符串本身不可变，写进契约是提醒你 strip 出来用、别原地假设）。

    返回：一段字符串，末尾正好一个换行。
    """
    # ---- 契约 1：base 是唯一的「指令位」，空 base 直接拒 ------------------
    # 只有记忆、没有指令的 system，等于把历史偏好当命令交给模型 —— 这一层不许省。
    # 抛 ValueError 而不是返回块：宁可启动就炸，也不要带着一份没有指令的 system 跑一整局。
    base = base_instruction.strip()
    if not base:
        raise ValueError("base 指令为空：没有指令的 system，模型会把记忆当命令")

    # ---- 契约 2：块为空就不出块 -----------------------------------------
    # 只 strip 不改内容；strip 之后为空说明这次一条都没选中，
    # 那就只留 base + 一个换行 —— 空记忆段、「## 记忆」这种标题都不许留。
    block = memory_block.strip()
    if not block:
        return base + "\n"

    # ---- 契约 3 / 4 / 5：base 在前、块在末尾，中间正好一个空行 ------------
    # base 原样输出（不裁字、不改标点、不加标题），块 strip 后原样接在后面，末尾正好一个换行。
    # 顺序固定是 W9 前缀缓存的性质：同一会话 base 不变，不同记忆只从块开始分叉，
    # 公共前缀尽可能长 —— 所以 base 与块之间那一个空行也是缓存边界，不许多一个也不许少一个。
    # 契约 6：只读入参。字符串本身不可变，这里全部用 strip 出来的新串拼接，不原地假设。
    return base + "\n\n" + block + "\n"


# ===============================================================
# 四、E2 · open_session：新会话开始时的只读注入 + 注入账本
# ===============================================================


def open_session(
    path: str | Path,
    scope: str,
    query: str,
    base_instruction: str,
    *,
    budget_tokens: int = MEMORY_BUDGET_TOKENS,
    now: str = FIXED_NOW,
) -> dict:
    """新会话开始时调一次：读库 → 取相关的几条 → 渲染成块 → 拼进 system → 返回注入账本。

    契约（七条）：
      1. 只读：records = load_store(path)。文件不存在 = 空库（第一次跑）。不许建库文件、
         不许建 .lock、不许任何写盘 —— 注入是读；写是 Day2/Day3 的事。
      2. picked = select_memories(records, scope, query, budget_tokens, now)：
         budget_tokens 与 now 都要透传（别让默认值把调用方给的预算盖掉）。
      3. block = render_memory_block(picked["selected"])。
      4. system = compose_system(base_instruction, block)。
      5. 返回正好六个键：
           "system": str           本会话第一个请求要用的 system prompt
           "block": str            M4 渲染出来的块（没注入就是 ""）
           "injected": list[str]   被注入的 id，顺序 = selected 的顺序
           "dropped": list[dict]   select_memories 的 dropped 原样（{"id", "reason"}）
           "used_tokens": int      选中记录的 tokens 之和（M3 给的）
           "block_tokens": int     这块在每一轮请求里都会再带一遍，估算用 _tokens(block)；
                                   空块必须给 0（_tokens("") 会返回 1，别直接套）
      6. 空库 / 一直没命中（selected 为空）：block == ""、injected == []、used_tokens == 0、
         block_tokens == 0、system == compose_system(base_instruction, "")；六个键一个不少。
      7. base_instruction 为空 → compose_system 抛的 ValueError 原样透传（不吞、不降级）；
         不许重写 select_memories / render_memory_block 的打分与格式（复用 M3 / M4）。

    返回：{"system", "block", "injected", "dropped", "used_tokens", "block_tokens"}。
    """
    # ---- 契约 1：只读 ---------------------------------------------------
    # load_store 内部对「文件不存在」返回 []，所以第一次跑（还没建库）是正常状态。
    # 这里绝不碰 save_store / store_lock：注入是读，写是 Day2/Day3 的事。
    # 一旦注入顺手建了库或 .lock，「只读」这个前提就没了，并发那套断言也白写。
    records = load_store(path)

    # ---- 契约 2：M3 取哪几条（budget_tokens / now 必须透传）---------------
    # 显式传参而不是靠默认值：调用方给了 budget_tokens=40，
    # 这里漏传就会被 MEMORY_BUDGET_TOKENS=240 盖掉，预算形同虚设。
    picked = select_memories(records, scope, query, budget_tokens, now)
    selected = picked["selected"]

    # ---- 契约 3：M4 渲染成块（空 selected 自然得到 ""）--------------------
    block = render_memory_block(selected)

    # ---- 契约 4：E1 组装。base 为空时 ValueError 原样往上抛（契约 7）-------
    # 不 try/except：带着空 base 组出来的 system 会把记忆当命令，比不启动更糟。
    system = compose_system(base_instruction, block)

    # ---- 契约 5：注入账本六键 ---------------------------------------------
    # block_tokens 特殊处理：_tokens 用 max(1, ...) 兜底，空串会返回 1。
    # 空块的钱必须是 0，否则账本上会出现「什么都没注入却花了 1 token」这种脏数。
    return {
        "system": system,
        "block": block,
        "injected": [row["id"] for row in selected],  # 顺序 = selected 顺序（M3 排好的）
        "dropped": picked["dropped"],                 # 原样透传，别改 reason、别排序
        "used_tokens": picked["used_tokens"],
        "block_tokens": _tokens(block) if block else 0,
    }


# ===============================================================
# 五、E3 · audit_prompt：一次注入之后的 7 条边界检查
# ===============================================================


def audit_prompt(
    system: str,
    base_instruction: str,
    selected: list[dict],
    user_input: str,
) -> list[str]:
    """检查一份组好的 system 有没有踩到「记忆与指令的边界」。返回违规码列表（干净 = []）。

    七个违规码（按 VIOLATIONS 的顺序返回，命中的都报、去重；一个都不许漏判、不许短路）：
      "base_missing"     base_instruction.strip() 为空，或 system 不以它开头
                         （base 被改写 / 被丢掉 / 被放在块后面，都算）
      "empty_block"      selected 为空，但 system.strip() != base（多出了记忆段或标题）
      "entries_missing"  selected 非空，但有一条 selected 的 text 不在 system 里（漏注入）
      "rule_missing"     selected 非空，但 system 缺硬规则的任一句：
                         「可能过期」与「以当前输入为准」两句必须都在
      "json_serialized"  system 里出现 '{"'（记录被 json.dumps 塞进去了）
      "tail_dirty"       selected 非空，但 system 的最后一个非空行不是记忆条目
                         （不以 "- [" 开头）—— 说明块之后又被追加了别的东西
      "user_in_system"   user_input.strip() 非空且出现在 system 里（本轮输入不许冻结进 system）

    规则：
      · selected 为空时，不判 entries_missing / rule_missing / tail_dirty（这三条只对块有意义）。
      · 七个条件各判各的，不许短路：一个 system 可能同时命中 3 个码。
      · 不许改入参（不许 sort / append selected）。
      · system 是空串 / 空白也要当正常输入处理、按条件给码，不许抛异常。
      · user_input 为空串 / 只有空白时不算命中。

    返回：list[str]，元素只来自 VIOLATIONS，按 VIOLATIONS 的顺序，无重复。
    """
    # 七个条件各判各的，不许短路：一份脏 system 可能同时命中好几个码，
    # 只报第一个会把「base 也被改了」这种更严重的问题盖掉。
    # 所以用 set 收集命中，最后按 VIOLATIONS 的顺序输出（天然去重、顺序稳定）。
    hit: set[str] = set()

    base = base_instruction.strip()
    # system 为空串 / 全空白也当正常输入处理：这些判断全部是「在 / 不在」，不会抛异常。
    stripped = system.strip()
    # 最后一个非空行：块应当永远贴在 system 末尾（贴着本轮输入），
    # 所以「最后一个非空行是不是记忆条目」就是「块后面有没有再追加东西」。
    lines = [ln for ln in system.splitlines() if ln.strip()]
    last_line = lines[-1] if lines else ""

    # ---- base_missing：指令位没了 ---------------------------------------
    # base 为空（含只有空白），或 system 不以 strip 后的 base 开头 ——
    # 被改写、被丢掉、被挪到块后面，三种都算：记忆一旦跑到指令前面就成了命令。
    if not base or not system.startswith(base):
        hit.add("base_missing")

    # ---- empty_block：没选中也留了个段 ----------------------------------
    # selected 为空，system 却比 base 多出东西（空记忆段、「## 记忆」标题…）。
    # 这种空块最坏：模型看到标题下面没内容，会去猜你的意图。
    if not selected and stripped != base:
        hit.add("empty_block")

    # 下面三条只对「块」有意义：selected 为空时根本没有块，一律不判。
    if selected:
        # ---- entries_missing：说好了注入，实际漏了 -----------------------
        # 逐条查 text 是否真在 system 里。账本说注了 5 条、system 里只有 4 条，
        # 是最难查的一类 bug —— 靠打印看不出来，只能逐条断言。
        if any(str(row.get("text", "")) not in system for row in selected):
            hit.add("entries_missing")

        # ---- rule_missing：「记忆不是指令」那句话没了 --------------------
        # 两句必须都在：「可能过期」承认历史会腐烂，「以当前输入为准」定优先级。
        # 只剩一半等于优先级没写全。
        if "可能过期" not in system or "以当前输入为准" not in system:
            hit.add("rule_missing")

        # ---- tail_dirty：块后面又追加了东西 ------------------------------
        # 最后一个非空行必须是 "- [" 开头的记忆条目；不是，说明块不在末尾
        # （追加了「以上仅供参考」这类说明，或者干脆是空 system）。
        if not last_line.startswith("- ["):
            hit.add("tail_dirty")

    # ---- json_serialized：把记录 dumps 进去了 ---------------------------
    # 行里出现 '{"' 基本只能是 json.dumps 的产物。除了 token 翻倍（40 → 90），
    # 更麻烦的是模型会开始按字段读，把 id / score / created_at 当内容用。
    # 这条不看 selected 是否为空：空库里塞 JSON 一样是坏习惯。
    if '{"' in system:
        hit.add("json_serialized")

    # ---- user_in_system：本轮输入被冻结进了 system ----------------------
    # system 每轮都一样，把这一轮的话写进去 = 下一轮它还在，且优先级被抬到指令位。
    # user_input 为空串 / 只有空白时不算命中（否则每个空输入都误报）。
    u = user_input.strip()
    if u and u in system:
        hit.add("user_in_system")

    # 按 VIOLATIONS 的顺序输出：命中几个报几个，顺序与 VIOLATIONS 一致、无重复。
    return [code for code in VIOLATIONS if code in hit]


# ===============================================================
# 六、检查器
# ===============================================================
#
# 两条老规矩：未写 → ⏳（NotImplementedError），写错 → ❌，两件事分开；
# 检查器不许把入参喂坏、不许把 NotImplementedError 当成 ❌ 吞掉。

assert len(SAMPLE_SELECTED) >= 3  # 样本不够，后面的用例会无力
assert "{" not in BASE_INSTRUCTION and "可能过期" not in BASE_INSTRUCTION  # base 不许自带记忆段


class _Probe:
    """一组的断言收集器。"""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, label: str, ok: bool, detail: str = "") -> None:
        self.rows.append((label, bool(ok), detail))

    def eq(self, label: str, got: Any, want: Any) -> None:
        self.rows.append((label, got == want, f"got={got!r} want={want!r}"))


_TITLES = {
    "E1": "compose_system · base 在前 + 块在末尾（空块不出段）",
    "E2": "open_session · 只读注入 + 注入账本六键",
    "E3": "audit_prompt · 七个违规码（记忆与指令的边界）",
}

_EXPECTED = {"E1": 15, "E2": 26, "E3": 18}

_ORDER = ("E1", "E2", "E3")


def _check_e1(p: _Probe) -> None:
    base = BASE_INSTRUCTION.strip()
    block = render_memory_block(SAMPLE_SELECTED)
    block2 = render_memory_block(SAMPLE_SELECTED[:2])

    got_empty = compose_system(BASE_INSTRUCTION, "")
    p.eq("空块：base 原样 + 一个换行", got_empty, base + "\n")
    p.eq("只有空白的块 = 空块", compose_system(BASE_INSTRUCTION, "\n  \n"), base + "\n")
    p.check(
        "空块：没有硬规则行、没有「##」标题",
        "可能过期" not in got_empty and "##" not in got_empty,
        f"got={got_empty!r}",
    )
    p.check("空块：没有空行", "\n\n" not in got_empty, f"got={got_empty!r}")

    got = compose_system(BASE_INSTRUCTION, block)
    p.check("非空块：以 base + 空行 开头", got.startswith(base + "\n\n"), f"head={got[:40]!r}")
    p.check(
        "非空块：末尾正好一个换行",
        got.endswith("\n") and not got.endswith("\n\n"),
        f"tail={got[-6:]!r}",
    )
    p.check("非空块：块在末尾（贴着本轮输入）", got.rstrip("\n").endswith(block.strip()))
    p.eq("拼接精确：base + 空行 + 块 + 换行", got, base + "\n\n" + block.strip() + "\n")

    got2 = compose_system(BASE_INSTRUCTION, block2)
    p.check(
        "两个不同块：公共前缀正好到空行为止（只有块在变）",
        got[: len(base) + 2] == got2[: len(base) + 2] == base + "\n\n",
        f"s1={got[: len(base) + 4]!r} s2={got2[: len(base) + 4]!r}",
    )
    p.eq("base 原样只出现一次", got.count(base), 1)
    p.check("不另加「## 记忆」标题", "## 记忆" not in got and "## 记忆" not in got2)

    messy = compose_system("\n  " + BASE_INSTRUCTION + "   \n", block)
    p.eq("base 首尾空白被 strip 掉，结果不变", messy, got)
    p.eq("块尾多给几个换行，结果不变", compose_system(BASE_INSTRUCTION, block + "\n\n"), got)

    for label, bad in [("base 为空串 → ValueError", ""), ("base 只有空白 → ValueError", "  \n\t ")]:
        try:
            compose_system(bad, block)
        except ValueError as exc:
            p.check(label, True, f"msg={exc}")
        except Exception as exc:  # noqa: BLE001
            p.check(label, False, f"抛了 {type(exc).__name__}，契约要 ValueError")
        else:
            p.check(label, False, "没抛：带着空 base 也能组出 system")


def _check_e2(p: _Probe) -> None:
    base = BASE_INSTRUCTION.strip()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        missing = root / "nope.json"

        res = open_session(missing, "kevin", DEMO_QUERY, BASE_INSTRUCTION)
        p.eq(
            "空库：返回正好六个键",
            sorted(res.keys()),
            ["block", "block_tokens", "dropped", "injected", "system", "used_tokens"],
        )
        p.eq("空库：block 为空串", res.get("block"), "")
        p.eq("空库：injected 为空", res.get("injected"), [])
        p.eq("空库：used_tokens = 0", res.get("used_tokens"), 0)
        p.eq("空库：block_tokens = 0（_tokens 空串会给 1）", res.get("block_tokens"), 0)
        p.eq("空库：dropped 为空", res.get("dropped"), [])
        p.eq("空库：system 只有 base + 换行", res.get("system"), base + "\n")
        p.check(
            "空库：没建库文件、没建 .lock（只读）",
            not missing.exists() and not Path(str(missing) + ".lock").exists(),
            f"store={missing.exists()} lock={Path(str(missing) + '.lock').exists()}",
        )

        store = seed_seven(root / "memory.json")
        raw_before = store.read_bytes()
        records = load_store(store)
        ref = select_memories(records, "kevin", DEMO_QUERY, MEMORY_BUDGET_TOKENS, FIXED_NOW)
        ref_block = render_memory_block(ref["selected"])
        res7 = open_session(store, "kevin", DEMO_QUERY, BASE_INSTRUCTION)

        p.eq("7 条库：注入的 id 与 M3 一致（5 条 kevin）", res7.get("injected"), [r["id"] for r in ref["selected"]])
        p.eq(
            "7 条库：两条 xy-bank 记 other_scope",
            sorted(d.get("reason") for d in res7.get("dropped", [])),
            ["other_scope", "other_scope"],
        )
        p.eq("7 条库：dropped 原样透传 M3 的结果", res7.get("dropped"), ref["dropped"])
        p.eq("7 条库：used_tokens = 72", res7.get("used_tokens"), 72)
        p.eq("7 条库：block = render_memory_block(selected)", res7.get("block"), ref_block)
        p.eq("7 条库：block_tokens = _tokens(block)", res7.get("block_tokens"), _tokens(ref_block))
        p.eq(
            "7 条库：system = base + 空行 + 块 + 换行",
            res7.get("system"),
            base + "\n\n" + ref_block.strip() + "\n",
        )
        p.check(
            "7 条库：块里不含别 scope 的记忆",
            "客户偏好先看风险提示" not in res7.get("block", ""),
            "别的 scope 漏进来了",
        )
        p.check(
            "7 条库：块的硬规则在（可能过期 / 以当前输入为准）",
            "可能过期" in res7.get("block", "") and "以当前输入为准" in res7.get("block", ""),
        )
        p.check(
            "7 条库：只读（字节不变、没建 .lock）",
            store.read_bytes() == raw_before and not Path(str(store) + ".lock").exists(),
        )

        ref40 = select_memories(records, "kevin", DEMO_QUERY, 40, FIXED_NOW)
        res40 = open_session(store, "kevin", DEMO_QUERY, BASE_INSTRUCTION, budget_tokens=40)
        p.eq(
            "预算 40：注入的 id 与 M3 一致（预算透传了）",
            res40.get("injected"),
            [r["id"] for r in ref40["selected"]],
        )
        p.eq(
            "预算 40：used_tokens 与 M3 一致且 <= 40",
            (res40.get("used_tokens"), res40.get("used_tokens", 999) <= 40),
            (ref40["used_tokens"], True),
        )
        p.check(
            "预算 40：有 over_budget 进 dropped",
            any(d.get("reason") == "over_budget" for d in res40.get("dropped", [])),
            f"dropped={res40.get('dropped')}",
        )
        p.check(
            "预算 40：注入条数少于 5（预算真的起作用）",
            len(res40.get("injected", [])) < 5,
            f"injected={len(res40.get('injected', []))}",
        )

        resx = open_session(store, "xy-bank", DEMO_QUERY, BASE_INSTRUCTION)
        p.eq("scope=xy-bank：注入 2 条", len(resx.get("injected", [])), 2)
        p.check(
            "scope=xy-bank：块里是客户偏好那条",
            "客户偏好先看风险提示" in resx.get("block", ""),
            f"block={resx.get('block', '')[:60]!r}",
        )
        p.check(
            "scope=xy-bank：块里没有 kevin 的周报偏好",
            "篇幅不超过一页" not in resx.get("block", ""),
            "kevin 的记忆漏进 xy-bank 的会话了",
        )

        try:
            open_session(store, "kevin", DEMO_QUERY, "   ")
        except ValueError:
            p.check("base 为空 → ValueError 透传（不吞）", True)
        except Exception as exc:  # noqa: BLE001
            p.check("base 为空 → ValueError 透传", False, f"抛了 {type(exc).__name__}")
        else:
            p.check("base 为空 → ValueError 透传", False, "没抛，带着空 base 组了 system")


def _check_e3(p: _Probe) -> None:
    snap = copy.deepcopy(SAMPLE_SELECTED)  # 快照必须在第一次调用之前取（12-14 栽过）
    block = render_memory_block(SAMPLE_SELECTED)
    base = BASE_INSTRUCTION.strip()
    good = base + "\n\n" + block.strip() + "\n"

    p.eq("干净 system → []", audit_prompt(good, BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER), [])
    p.eq(
        "空库干净（base 原样、selected=[]）→ []",
        audit_prompt(base + "\n", BASE_INSTRUCTION, [], PROBE_USER),
        [],
    )
    p.eq(
        "只有块没有 base → [base_missing]",
        audit_prompt(block, BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER),
        ["base_missing"],
    )
    rewritten = "你是一个通用助手，有问必答。\n\n" + block.strip() + "\n"
    p.eq(
        "base 被改写了 → [base_missing]",
        audit_prompt(rewritten, BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER),
        ["base_missing"],
    )
    p.eq(
        "空库却写了个「## 记忆」标题 → [empty_block]",
        audit_prompt(base + "\n\n## 记忆\n", BASE_INSTRUCTION, [], PROBE_USER),
        ["empty_block"],
    )
    partial = base + "\n\n" + render_memory_block(SAMPLE_SELECTED[:2]).strip() + "\n"
    p.eq(
        "漏注了一条（只拼了前两条）→ [entries_missing]",
        audit_prompt(partial, BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER),
        ["entries_missing"],
    )
    no_rule = "\n".join(block.strip().splitlines()[1:])
    p.eq(
        "块里删掉硬规则行 → [rule_missing]",
        audit_prompt(base + "\n\n" + no_rule + "\n", BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER),
        ["rule_missing"],
    )
    half_rule = block.strip().replace("以当前输入为准", "以历史为准")
    p.eq(
        "硬规则只剩一半（缺「以当前输入为准」）→ [rule_missing]",
        audit_prompt(base + "\n\n" + half_rule + "\n", BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER),
        ["rule_missing"],
    )
    dumped = base + "\n\n" + json.dumps(SAMPLE_SELECTED, ensure_ascii=False) + "\n"
    p.eq(
        "整份 json.dumps 塞进去 → [rule_missing, json_serialized, tail_dirty]",
        audit_prompt(dumped, BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER),
        ["rule_missing", "json_serialized", "tail_dirty"],
    )
    p.eq(
        "块后面又追加了一句说明 → [tail_dirty]",
        audit_prompt(good.rstrip("\n") + "\n以上仅供参考\n", BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER),
        ["tail_dirty"],
    )
    p.eq(
        "把本轮用户输入拼进了 system → [user_in_system]",
        audit_prompt(
            base + "\n" + PROBE_USER + "\n\n" + block.strip() + "\n",
            BASE_INSTRUCTION,
            SAMPLE_SELECTED,
            PROBE_USER,
        ),
        ["user_in_system"],
    )
    p.eq(
        "两个违规同时命中：按 VIOLATIONS 的顺序 → [base_missing, user_in_system]",
        audit_prompt(PROBE_USER + "\n\n" + block, BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER),
        ["base_missing", "user_in_system"],
    )
    p.eq(
        "空 system（不抛异常）→ [base_missing, entries_missing, rule_missing, tail_dirty]",
        audit_prompt("", BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER),
        ["base_missing", "entries_missing", "rule_missing", "tail_dirty"],
    )
    p.eq(
        "base_instruction 是空白 → [base_missing]",
        audit_prompt(good, "   ", SAMPLE_SELECTED, PROBE_USER),
        ["base_missing"],
    )
    p.eq("user_input 为空串 → 不误报", audit_prompt(good, BASE_INSTRUCTION, SAMPLE_SELECTED, ""), [])
    p.eq(
        "user_input 只有空白 → 不误报",
        audit_prompt(good, BASE_INSTRUCTION, SAMPLE_SELECTED, "  \n "),
        [],
    )
    p.eq(
        "user_input 只有一个换行 → 不误报（必须 strip 之后再判）",
        audit_prompt(good, BASE_INSTRUCTION, SAMPLE_SELECTED, "\n"),
        [],
    )
    hit = audit_prompt(PROBE_USER + "\n\n" + block, BASE_INSTRUCTION, SAMPLE_SELECTED, PROBE_USER)
    p.check(
        "不改入参 selected，返回 list[str]",
        SAMPLE_SELECTED == snap and isinstance(hit, list) and all(isinstance(x, str) for x in hit),
        f"snap_ok={SAMPLE_SELECTED == snap} type={type(hit).__name__}",
    )


_CHECKS = {"E1": _check_e1, "E2": _check_e2, "E3": _check_e3}


def _run_checks(verbose: bool = True) -> tuple[int, int, int]:
    """返回 (通过数, 总数, 未写组数)。"""
    passed = total = pending = 0
    if verbose:
        print("=== W11 Day4 自检（零成本，不联网）===")
        print("    组装 E1 ｜ 注入 E2 ｜ 边界审计 E3\n")
    for key in _ORDER:
        probe = _Probe()
        try:
            _CHECKS[key](probe)
        except NotImplementedError:
            pending += 1
            if verbose:
                print(f"  {key} {_TITLES[key]}")
                print("    ⏳ 还没写（NotImplementedError）\n")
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
                print(f"    ❌ {good}/{len(probe.rows)} 条过；没过的：")
                for label, detail in bad:
                    print(f"       · {label}" + (f"（{detail}）" if detail else ""))
            else:
                print(f"    ✅ {len(probe.rows)} 条断言全过")
            if len(probe.rows) != _EXPECTED[key]:
                print(f"    ⚠ 断言条数 {len(probe.rows)} ≠ 设计值 {_EXPECTED[key]}（检查器自己漏了）")
            print()
    if verbose:
        print(f"结果：{passed}/{total} 通过（还有 {pending} 组没写）")
    return passed, total, pending


# ===============================================================
# 七、--demo：四张表（全零成本）
# ===============================================================


def _demo_empty(base: Path) -> None:
    print("表① 空库：不注入（system 只有 base，不留空块）")
    print("-" * 96)
    store = base / "empty.json"
    try:
        got = open_session(store, "kevin", DEMO_QUERY, BASE_INSTRUCTION)
    except NotImplementedError:
        print("  ⏳ E2 还没写\n")
        return
    same = got["system"] == BASE_INSTRUCTION.strip() + "\n"
    print(
        f"  库 {store.name}（不存在）→ 注入 {len(got['injected'])} 条，block 为空串，"
        f"used {got['used_tokens']} token，block_tokens {got['block_tokens']}"
    )
    print(f"  system == base.strip() + 换行：{same}")
    print(f"  system 里有「可能过期」吗：{'可能过期' in got['system']}（空库不该有记忆块）")
    print(f"  只读：库文件仍不存在 {not store.exists()}，.lock 也没建 {not Path(str(store) + '.lock').exists()}\n")


def _demo_seven(base: Path) -> None:
    print("表② 7 条库 → select → block → system（EXISTING 4 + 提取 3）")
    print("-" * 96)
    store = seed_seven(base / "seven.json")
    try:
        got = open_session(store, "kevin", DEMO_QUERY, BASE_INSTRUCTION)
    except NotImplementedError:
        print("  ⏳ E2 还没写\n")
        return
    print(
        f"  scope=kevin  query={DEMO_QUERY}  budget={MEMORY_BUDGET_TOKENS}"
        f" → 注入 {len(got['injected'])} 条，used {got['used_tokens']} token，block_tokens {got['block_tokens']}"
    )
    print("  块全文（原样拼在 base 之后）：")
    for ln in got["block"].rstrip("\n").splitlines():
        print(f"    {ln}")
    for row in got["dropped"]:
        print(f"  挡下：{row['id']}（{row['reason']}）")
    has_stale = any("2026-11-04" in ln for ln in got["block"].splitlines())
    store2 = seed_seven(base / "seven_pruned.json")
    removed = prune_store(store2, FIXED_NOW)
    after = load_store(store2)
    picked_after = select_memories(after, "kevin", DEMO_QUERY, MEMORY_BUDGET_TOKENS, FIXED_NOW)
    print(f"  注意：块里有 40 天前那条 episodic 吗：{has_stale} —— M3 不判 TTL，过期记录照样被注入")
    print(
        f"  对照：先 prune_store 清掉 {len(removed)} 条 → 库 {len(after)} 条 → "
        f"注入 {len(picked_after['selected'])} 条，used {picked_after['used_tokens']} token\n"
    )


def _demo_audit() -> None:
    print("表③ audit_prompt：七种坏习惯各报什么码（干净的是空列表）")
    print("-" * 96)
    block = render_memory_block(SAMPLE_SELECTED)
    base = BASE_INSTRUCTION.strip()
    try:
        good = compose_system(BASE_INSTRUCTION, block)
    except NotImplementedError:
        print("  ⏳ E1 还没写\n")
        return
    no_rule = "\n".join(block.strip().splitlines()[1:])
    cases = [
        ("干净 system", good, SAMPLE_SELECTED),
        ("只有块、没有 base", block, SAMPLE_SELECTED),
        ("空库却写了「## 记忆」标题", base + "\n\n## 记忆\n", []),
        (
            "漏注了一条（只拼了前两条）",
            compose_system(BASE_INSTRUCTION, render_memory_block(SAMPLE_SELECTED[:2])),
            SAMPLE_SELECTED,
        ),
        ("块里删掉硬规则行", base + "\n\n" + no_rule + "\n", SAMPLE_SELECTED),
        (
            "整份 json.dumps 塞进去",
            base + "\n\n" + json.dumps(SAMPLE_SELECTED, ensure_ascii=False) + "\n",
            SAMPLE_SELECTED,
        ),
        ("块后面又追加了一句说明", good.rstrip("\n") + "\n以上仅供参考\n", SAMPLE_SELECTED),
        ("把本轮用户输入也拼进了 system", base + "\n" + PROBE_USER + "\n\n" + block, SAMPLE_SELECTED),
    ]
    try:
        for label, system, sel in cases:
            codes = audit_prompt(system, BASE_INSTRUCTION, sel, PROBE_USER)
            shown = "（无）" if not codes else " ".join(codes)
            print(f"  {_pad(label, 40)}{shown}")
    except NotImplementedError:
        print("  ⏳ E3 还没写\n")
        return
    print()


def _demo_cost(base: Path) -> None:
    print("表④ 记忆块的钱：块 token × 轮数 × 输入单价（每轮都带一遍）")
    print("-" * 96)
    store = seed_seven(base / "seven_cost.json")
    picked = select_memories(load_store(store), "kevin", DEMO_QUERY, MEMORY_BUDGET_TOKENS, FIXED_NOW)
    block = render_memory_block(picked["selected"])
    t_block = _tokens(block)
    t_json = _tokens(json.dumps(picked["selected"], ensure_ascii=False))
    print(f"  块 {t_block} token/轮（把同样 5 条 json.dumps 会变成 {t_json} token，{t_json / t_block:.2f} 倍）")
    rows = []
    for n in (1, 3, 6):
        rows.append(f"{n} 轮 ¥{n * t_block * PRICE_IN_PER_M / 1e6:.6f}")
    print("  成本：" + "   ".join(rows))
    print(f"  口径：注入本身 0 次请求（0 元）；贵的是这块在每一轮请求里都要再带一遍。输入单价 {PRICE_IN_PER_M} / 百万\n")


def _demo() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _demo_empty(root)
        _demo_seven(root)
        _demo_audit()
        _demo_cost(root)


# ===============================================================
# 八、--real：真调一次 DeepSeek（花钱，最后跑）
# ===============================================================


def _preflight() -> None:
    """E1–E3 有一组没通就别真跑：那是在花钱看 traceback。"""
    missing = []
    for key in ("E1", "E2", "E3"):
        probe = _Probe()
        try:
            _CHECKS[key](probe)
        except NotImplementedError:
            missing.append(key)
        except Exception:  # noqa: BLE001
            missing.append(f"{key}（跑出异常）")
    if missing:
        print("先别花钱。这几组还没通：")
        for m in missing:
            print(f"  · {m}")
        print(f"跑 .venv/bin/python {Path(__file__).name} 看具体哪条红。")
        raise SystemExit(2)


def _run_real(limit: int = 1) -> None:
    _preflight()
    with tempfile.TemporaryDirectory() as td:
        store = seed_seven(Path(td) / "memory.json")
        got = open_session(store, "kevin", DEMO_QUERY, BASE_INSTRUCTION)
        print("=== --real：会话初注入真跑（7 条库，临时目录，不碰仓库数据）===")
        print(
            f"注入 {len(got['injected'])} 条，used {got['used_tokens']} token，"
            f"block_tokens {got['block_tokens']}，system {len(got['system'])} 字符"
        )
        print(f"用户说：{PROBE_USER}\n")
        total = 0.0
        for i in range(max(1, limit)):
            res = call_llm(
                [
                    {"role": "system", "content": got["system"]},
                    {"role": "user", "content": PROBE_USER},
                ],
                max_tokens=300,
            )
            total += float(res.get("cost", 0.0))
            text = str(res.get("text", ""))
            print(f"[{i + 1}] in={res.get('prompt_tokens')} out={res.get('completion_tokens')} ¥{res.get('cost', 0.0):.6f}")
            print("  回答（前 240 字）：")
            for ln in text[:240].splitlines():
                print(f"    {ln}")
            hits = [w for w in ("一页", "表格", "结论") if w in text]
            print(f"  回答里出现了记忆里的偏好词：{hits if hits else '（没有）'}")
            print()
        print(f"合计 ¥{total:.6f}（1 次请求；注入本身不花钱，花的是这一次问答）")


# ===============================================================
# 九、Q10–Q12（答案写在下面 ANSWERS 里，不要写在这行下面）
# ===============================================================

QUESTIONS = [
    (
        "Q10",
        "open_session 只在会话开始调一次，不进循环。请回答三问："
        "① 如果放进循环、每轮都重新 select + 重建 system，前缀缓存（W9）会发生什么？"
        "② 同一局里 system 换了，还会带来哪两个后果（至少说到「同一局前后不可比」和「query 变化 → 选出来的记忆漂移」）？"
        "③ 用今天的数字算：7 条库注入 5 条时块是多少 token、3 轮的会话这块记忆一共多带多少 token、折合多少钱（输入单价 1.0/百万）？",
    ),
    (
        "Q11",
        "记忆不是指令，三层优先级是「system 硬规则 > 本轮用户指令 > 记忆条目」。请回答三问："
        "① 块第一行那句硬规则（可能过期 / 以当前输入为准）删掉会出什么症状？举一条今天库里的样本说明。"
        "② 用户说「这次给我写详细点，三页也行」和「以后周报都按三页写」，两种分别怎么处理（当轮覆盖 vs 写回库）？"
        "③ 若「以后周报都按三页写」真的走了提取：和库里旧偏好「篇幅不超过一页」的 _similar 是 0.84 —— M2 会写还是不写？"
        "如果新句子只是句末多了一个「。」（_similar 0.958）呢？这说明今天的库有什么局限（追加还是改写）？",
    ),
    (
        "Q12",
        "audit_prompt 返回 7 个违规码。请回答三问："
        "① 挑出其中直接对应「记忆不是指令 / 历史不是命令」的那两个码，各说它挡的是哪一种坏习惯。"
        "② 为什么这 7 条里没有「块里有没有别 scope 的记忆」这一条 —— 那件事该由谁保证（回看 Day1 M3）？"
        "③ audit_prompt 返回 []，能说明这一局的回答一定用上了记忆吗？接 Day1 §2.8 第四格和 W10「存在 ≠ 有据」说清。",
    ),
]

ANSWERS: dict[str, str] = {
    "Q10": (
        "答：① 前缀缓存基本作废（W9 的命中条件是【完整匹配一个已持久化的前缀单元】）：\n"
        "  今天 system 的形状是 base(28 token，恒定) + 一个空行 + 块(160 token，本会话恒定)。\n"
        "  会话初注入一次 → 这块前缀整局不变，第 2 轮起 base+块 全部落在缓存命中区间里。\n"
        "  放进循环就不一样了：每轮的 query 是当轮用户输入，query 一变 select_memories 的 score 就重排，\n"
        "  块的内容/顺序跟着变 → 公共前缀从第 28 个 token（base 末尾那个空行）就断掉，\n"
        "  prompt_cache_hit_tokens 从「base+块」掉到只剩 base 甚至 0，未命中部分全价计费。\n"
        "  最讽刺的是这段前缀本来每轮都一模一样，是最该被缓存的那一段，结果被自己搅碎了。\n"
        "\n"
        "② 另外两个后果：\n"
        "  · 同一局前后不可比：system 每轮都换，prompt_tokens、缓存命中率、回答风格三者同时抖动，\n"
        "    出了问题无法归因——回答变啰嗦是模型抖，还是这轮多注了两条记忆？日志里两个原因混在一个数里。\n"
        "    W7 那两把尺子（stop_reason / task_ok）量的是循环和任务，system 漂移不在其中，坏了没人报警。\n"
        "  · query 变化 → 记忆漂移：第 1 轮问「我习惯什么输出格式」选中的是周报偏好；第 3 轮问异步加速比，\n"
        "    那条 40 天前的 episodic（2026-11-04，早过 30 天 TTL，M3 不判 TTL）就会被当轮 query 撞上选进来。\n"
        "    一局里 agent 的「人格」随每轮话题换，用户体感是它每轮记性都不一样；\n"
        "    而且注入的语义本来是【长期记忆】，会话内来回变等于没有长期记忆。\n"
        "\n"
        "③ 今天的数（scope=kevin、query=「我平时习惯什么样的输出格式？」、budget=240）：\n"
        "  7 条库 → 注入 5 条（两条 xy-bank 记 other_scope 挡掉），记录正文 used_tokens = 72；\n"
        "  块 = 硬规则行 + 5 行 `- [kind · 日期] 正文`，_tokens 粗估 160 token/轮（比正文多 88，前缀和规则的开销）。\n"
        "  3 轮会话：160 × 3 = 480 token，×1.0/百万 = ¥0.000480。\n"
        "  两个对照：同样 5 条 json.dumps 是 427 token/轮，3 轮 1281 token = ¥0.001280（2.67 倍）；\n"
        "  会话初注入一次的话，这 480 token 里除第 1 轮外都能吃缓存折扣（命中按 0.1 折收），\n"
        "  放进循环重建则全部全价——贵的不是注入（0 次请求、0 元），是这块每轮都要再带一遍。\n"
    ),
    "Q11": (
        "答：① 症状：历史偏好从「默认值」升格成「命令」，用户当面说了也不改。\n"
        "  举今天库里那条最典型的：`- [episodic · 2026-11-04] 用户上次问的是异步并发怎么测加速比`。\n"
        "  它已经 40 天、早过 episodic 的 30 天 TTL，但 M3 只算相关性和新近度、不判 TTL，表②里它照样被注入。\n"
        "  没有「可能过期」这句，模型没有理由怀疑它——用户问「帮我写一份这周的周报提纲」，\n"
        "  完全可能被它当成「用户还在搞异步并发」，把提纲写成加速比测试方案。\n"
        "  同理「篇幅不超过一页」没有「以当前输入为准」压着，用户这轮明说「写详细点、三页」，\n"
        "  模型也可能死守一页。这两句是块里唯一给记忆定身份的话，删掉就没人说「我是历史，不是命令」。\n"
        "  （E3 的 rule_missing 就是钉这件事：两句缺任一句都报码。）\n"
        "\n"
        "② 分开走两条路，判据是【这句话的作用域是当轮还是以后】：\n"
        "  「这次给我写详细点，三页也行」= 当轮覆盖。它只进本轮 user message，靠块首行「以当前输入为准」\n"
        "  在优先级上压过记忆条目（system 硬规则 > 本轮用户指令 > 记忆条目）。不写库：\n"
        "  「这次」是一次性意图，进了库就变成永久偏好，下次用户想要一页反而被它顶住。\n"
        "  而且这种短指令在 M1 也进不去——实测「用户要求以后周报都按三页写」这种长度 _tokens 只有 7 < MIN_TOKENS=8，\n"
        "  会被 too_short 挡；要进库得说清成一条完整偏好（如「用户要求所有周报……篇幅不超过三页」），③ 就是这种。\n"
        "  「以后周报都按三页写」= 长期偏好。走 Day3 那条链：会话末提取，模型提名 → M1 定形 → M2 判重 → 落库，\n"
        "  下一会话的 open_session 才会把它取出来。措辞里的「以后 / 都」就是分类信号。\n"
        "\n"
        "③ _similar = 0.84 < 0.9 → 判据 ② 不成立（id 也不同，判据 ① 也不成立）→ M2 判 ok，写。\n"
        "  后果：库里同时躺着「篇幅不超过一页」和「篇幅不超过三页」两条互相打脸的 semantic，\n"
        "  而且它们语义相近、新近度只差几天，M3 打分几乎一样（用今天的 DEMO_QUERY 实测两条都是 0.4，\n"
        "  靠 created_at 降序把新的排前面；换成「写周报」那句 query 则是 0.4261 vs 0.4176），两条会一起进 prompt，\n"
        "  冲突留给模型自己裁决——它爱听哪条听哪条。\n"
        "  如果新句只是句末多了个「。」：_similar = 0.958 ≥ 0.9 → 判 duplicate，不写（这是对的，本来就是同一句）。\n"
        "  两个结果放一起就暴露了今天库的局限：M2 只有「写 / 不写」两个动作，没有「改」。\n"
        "  库是 append-only 的——它只能追加，不能覆盖、不能改写、不能删除旧条目。\n"
        "  于是「偏好变了」这件事表达不出来：阈值 ≥0.9 挡住的只是几乎逐字的重复，\n"
        "  0.84 这种「同一件事、结论反了」的正好从缝里掉进去，越攒越多，\n"
        "  最后靠 TTL 也清不掉（semantic 的 TTL 是 None，永不过期），只能靠 W12 的 embedding 判重 + 更新/失效语义补上。\n"
    ),
    "Q12": (
        "答：① 直接对应「记忆不是指令 / 历史不是命令」的是这两个：\n"
        "  · base_missing —— 挡的是【指令位被记忆占了】。base 为空、被改写、被丢掉、被挪到块后面都算。\n"
        "    system 里唯一该发号施令的是 base；它一没，模型看到的最高优先级文本就是那 5 条历史偏好，\n"
        "    「三周前的习惯」当场变成「本轮命令」。这也是 E1 为什么坚持空 base 直接抛 ValueError。\n"
        "  · rule_missing —— 挡的是【条目没标明自己的身份】。「可能过期」承认历史会腐烂，\n"
        "    「以当前输入为准」定优先级，两句缺任一句，条目是以命令身份还是以参考身份进 prompt 就没界定了。\n"
        "    （user_in_system 挡的是另一侧边界：本轮输入被冻进 system，等于把「一次性的话」升格成永久指令，\n"
        "    方向相反，但同样是在污染指令位。）\n"
        "\n"
        "② 因为这件事轮不到 audit_prompt 来保证，它也没有信息可判：\n"
        "  职责在 Day1 的 M3——select_memories 契约第 1 条「作用域隔离」是安全红线：\n"
        "  scope 不等的记录连打分的机会都没有，直接进 dropped（reason = other_scope）。\n"
        "  表②就能看到两条 xy-bank 的记忆被挡在门外，凭据是注入账本里的 dropped，不是事后审计。\n"
        "  而且 audit_prompt 的入参 selected 是 M3 的输出，行里只有 id/text/kind/created_at/score/tokens，\n"
        "  根本没有 scope 字段——想判也无从判起（id 前缀恰好带 scope 是实现细节，不是契约，不能依赖）。\n"
        "  分层就是：M3 保证「谁能进来」，E3 保证「进来的怎么拼」。审计去复核上游已经保证过的事，\n"
        "  等于把安全红线降级成一条 warning；真要有漏，应该在 M3 的断言里红，而不是在拼完 prompt 之后补救。\n"
        "\n"
        "③ 不能。[] 只证明【形状和边界】是对的：base 在最前、该注的 5 条都在、硬规则两句齐、\n"
        "  没夹带 JSON、块在末尾、没冻本轮输入——全是「有没有送到」的断言，一次模型都没调。\n"
        "  这正是 Day1 §2.8 第四格「进了没被采纳」：prompt 里有 ≠ 回答里用了。\n"
        "  160 个 token 摆在那里，模型完全可以照旧写一份三段式散文提纲——它不违规，只是没用。\n"
        "  和 W10「存在 ≠ 有据」是同一件事：工具在 schema 里存在，不等于回答真的调了它；\n"
        "  记忆在 system 里存在，不等于回答真的依据了它。判据永远要看产物，不能看输入清单。\n"
        "  所以 --real 那次真跑才要单独看回答里的偏好词（「一页」「表格」「结论」）——\n"
        "  那也只是弱证据（模型可能本来就爱用表格）。硬证据是同一句 PROBE_USER 跑两遍做对照：\n"
        "  一份带记忆 system、一份只有 base，比输出的差异；那已经是 Day5 接进 p1_v01 四格要干的事了。\n"
    ),
}


def _show_questions() -> None:
    for tag, text in QUESTIONS:
        print(f"{tag} {text}\n")
        print(ANSWERS.get(tag, "答：\n\n"))
        print("-" * 96)


# ===============================================================
# 十、入口
# ===============================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="W11 Day4 会话初注入（无答案骨架）：E1–E3")
    ap.add_argument("--demo", action="store_true", help="四张表（零成本）")
    ap.add_argument("--questions", action="store_true", help="Q10–Q12")
    ap.add_argument("--real", action="store_true", help="真调一次 DeepSeek（花钱）")
    ap.add_argument("--limit", type=int, default=1, help="--real 问几次")
    args = ap.parse_args(argv)

    if args.questions:
        _show_questions()
        return 0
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
