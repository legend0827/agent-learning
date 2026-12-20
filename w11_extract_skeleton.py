# -*- coding: utf-8 -*-
"""W11 · 跨会话记忆 Day3（无答案骨架）：会话末提取 —— 结构化输出 + 「拒绝存」

Day1（12-14）记录长什么样、写不写、取哪几条（M1–M4，45 条断言）
Day2（12-15）落盘与并发（M5–M7，49 条断言，共 94/94）
Day3（12-16，今天）会话结束之后，把「这次会话留下了什么」问模型要回来。

一句话：模型只负责【提名】，你的代码负责【批准】。

    会话原文 ──(模型 · 第 N+1 个请求)──▶ 原始文本 ──X1──▶ 候选列表
                                                          │
                                M1 定形 / M2 定去放（逐条）──▶ 该写的几条
                                                          │
                                X3 调 commit_records（锁内落库）──▶ 审计账
                                                          │
                                                 X4（加分）给日志的汇总

今天写四个（X1–X3 必修，X4 加分）：
    X1 parse_candidates(raw)                          模型原文 → 候选列表（只管形状）
    X2 extract_candidates(session_text, call_model)   组 messages → 调一次 → 解析 → 四种 status 兜底
    X3 extract_and_commit(path, session_text, model)  提取 → 过 M1/M2 → commit_records → 审计账
    X4 summarize_extraction(result)                   加分：by_reason 汇总（0 也要显式出现）

复用的（不许重写、不许改）：
    w11_memory_skeleton.py 里的 make_record / decide_write / commit_records / load_store /
    save_store / EXISTING / FIXED_NOW / DEFAULT_SCOPE / call_llm

成本：无参自检 / --demo / --questions 全程 0 元（FakeModel，不联网）。
     --real --limit 1 真调一次 DeepSeek 从示例会话里提取，约 ¥0.002–0.004，等 X1–X3 全绿再跑。

运行（无参 = 自检，本文件没有 --check）：
    cd /Users/kevin/agent-learning/agent-learning
    .venv/bin/python w11_extract_skeleton.py                    # 自检，X1–X4 共 91 条断言
    .venv/bin/python w11_extract_skeleton.py --demo              # 四张表
    .venv/bin/python w11_extract_skeleton.py --questions         # Q7–Q9，答案写在文末 ANSWERS
    .venv/bin/python w11_extract_skeleton.py --real --limit 1    # 真跑，约 ¥0.002–0.004

规矩：不许改断言去迁就实现；不许动 Day1/Day2 的函数、样本和数据。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from w11_memory_skeleton import (
    DEFAULT_SCOPE,
    EXISTING,
    FIXED_NOW,
    PRICE_IN_PER_M,
    PRICE_OUT_PER_M,
    call_llm,
    commit_records,
    decide_write,
    load_store,
    make_record,
    save_store,
)

# ===============================================================
# 一、常量与样本：先把词表和形状钉死
# ===============================================================

#: 一次提取的最终状态。四种情况必须分得开，不许压成一个 bool。
STATUSES = ("ok", "empty_session", "call_failed", "parse_failed")

#: 「拒绝存」的五个理由。前两个来自 M1（定形被拒），后三个直接沿用 M2 的词。
REJECT_REASONS = ("procedural", "invalid", "too_short", "expired", "duplicate")

#: 提取发生的那次会话的 id，写进每条记录的 source（出问题能回溯到哪次会话）。
SESSION_ID = "s-1216"

#: 一段示例会话原文（--demo / --real 用；自检里用短串，不依赖这段文本的内容）。
SAMPLE_SESSION = """\
[用户] 帮我记一下：以后我的周报都要先给结论再给过程，篇幅不超过一页。
[助手] 记下了：周报先结论后过程，控制在一页以内。
[用户] 另外写报告时先查数据再做分析，别先下结论。这条是做事规矩。
[助手] 明白，这是一条工作步骤。
[用户] 好的，收到。
[用户] 我最近在学上下文记忆，卡在会话结束之后该把什么留下来这一步。
[助手] 那可以从「模型提名、代码批准」这条分界开始。
"""

#: 模型一次提取可能回来的 8 条候选（--demo 的 FakeModel 原文用）。
#: 故意脏：有规则、有太短、有重复、有未知 kind、有别的 scope、有多余键。
MODEL_CANDIDATES: list[dict] = [
    {
        "text": "用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key",
        "kind": "semantic",
        "scope": "kevin",
        "confidence": 0.92,
    },
    {
        "text": "写报告时先查数据再做分析，不要先写结论",
        "kind": "procedural",
        "scope": "kevin",
    },
    {"text": "好的，收到", "kind": "semantic", "scope": "kevin"},
    {
        "text": "用户喜欢表格优先、编号清晰的中文输出",
        "kind": "semantic",
        "scope": "kevin",
    },
    {
        "text": "用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key",
        "kind": "semantic",
        "scope": "kevin",
    },
    {"text": "用户想做的是先拿结果再补过程", "kind": "preference", "scope": "kevin"},
    {
        "text": "用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key",
        "kind": "semantic",
        "scope": "xy-bank",
    },
    {
        "text": "用户要求所有周报先给结论再给过程，篇幅不超过一页",
        "kind": "semantic",
        "scope": "kevin",
    },
]

#: 模型原文长这样：```json 围栏 + JSON 数组。真实的模型经常这么回。
MODEL_RAW = (
    "```json\n" + json.dumps(MODEL_CANDIDATES, ensure_ascii=False, indent=1) + "\n```"
)

#: 单价（元 / 百万 token），从 Day1 带过来，别在这里另写一个数。
PRICE_IN = PRICE_IN_PER_M
PRICE_OUT = PRICE_OUT_PER_M


# ===============================================================
# 二、给好的工具（不用你写）
# ===============================================================


class FakeModel:
    """零成本的假模型。替身必须和真模型返回同一个形状：{"text": 原始输出, "cost": 元}。

    脚本项三种写法：
      "字符串"               → 模型回来的原文（{"text": 字符串, "cost": 0.0}）
      {"text": ..., "cost": ...} → 原样返回这个 dict（量 cost 透传时用）
      Exception 实例          → 调用时抛出它（模拟网络/上游失败）

    每次被调用都把收到的 messages 深拷贝记进 calls —— 断言「调了几次、发了什么」看这里。
    """

    def __init__(self, *scripted: Any) -> None:
        self._scripted = list(scripted)
        self.calls: list[list[dict]] = []

    def __call__(self, messages: list[dict]) -> dict:
        self.calls.append(copy.deepcopy(messages))
        if not self._scripted:
            raise RuntimeError("FakeModel 脚本用完：多调了一次模型")
        item = self._scripted.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict):
            return dict(item)
        return {"text": str(item), "cost": 0.0}


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格。中文算两格，否则列会错位（前几周踩过五次）。"""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(1, width - shown)


# ===============================================================
# 三、X1 · parse_candidates：模型原文 → 候选列表（只管形状）
# ===============================================================


def parse_candidates(raw: str) -> list[dict]:
    """把模型返回的原文变成候选列表。只管【形状】，不管【该不该记】。

    契约（六条）：
      1. 宽容只宽在围栏：先 strip 首尾空白；如果第一行以 ``` 开头、最后一行 strip 后
         正好是 ```（```json 或裸 ``` 都算），把这两行剥掉再解析。
         围栏之外还夹着解释性文字（「好的，以下是提取结果：…」）→ 不猜、不写正则去捞，
         按坏 JSON 抛 ValueError。宽容有边界：只剥壳，不从散文里捞 JSON。
      2. 空串 / 只有空白 → ValueError。模型一个字没回 ≠ 模型说「没有值得记的」。
         解析失败一律抛 ValueError，不许返回 []。
      3. json.loads 失败（坏 JSON / 围栏没闭合）→ ValueError，消息里带解析原因（含 JSON 字样）。
      4. 顶层必须是 list；{"candidates": [...]} 这种包了一层的 dict 也不收 → ValueError。
         空数组 "[]" 合法 → 返回 []（这是模型明确回答「这次没有值得记的」）。
      5. 每个元素必须是 dict，且 text 必须是 str（缺 text、text 是数字 / null → ValueError，
         消息里带下标 #i）；kind / scope 若出现，必须是 str（非 str → ValueError）。
         元素形状不合约 → 整批拒绝（抛 ValueError），不挑好的留下 ——
         形状错说明 prompt 契约没被守住，静默少几条会让你以为是模型没提。
      6. 只保留白名单三键：text / kind / scope；多余键（confidence / reason …）丢掉，
         不许带进记录。缺省值：kind → "semantic"，scope → DEFAULT_SCOPE。
         不在这里做业务判断：procedural、空文本、太短都原样放行（那是 M1 / M2 的事）。
         不归一化 text（M1 会做）。返回的每条正好三键。

    返回：list[dict]，每条形如 {"text": str, "kind": str, "scope": str}。
    """
    # ---- 契约 1 / 2：剥壳（只剥壳，不从散文里捞 JSON）---------------------
    # 剥完剩下的必须整体是 JSON：前面还夹着「好的，以下是…」就会 loads 失败，
    # 这正是我们要的 —— 猜着捞会把「模型没守契约」伪装成「模型提了 1 条」。
    body = raw.strip()
    if not body:
        # 空串和「模型回答 []」是两件事：前者是模型没回话，不能当成「没有值得记的」。
        raise ValueError("模型返回为空，无法解析（空响应 ≠ 没有值得记的）")

    lines = body.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```"):
        # ```json 与裸 ``` 都算开围栏；只有收尾行正好是 ``` 才剥，
        # 围栏没闭合（```json ... 后面没了）就原样交给 json.loads 去报错。
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]
    body = "\n".join(lines).strip()

    # ---- 契约 3：坏 JSON → ValueError，消息里带 JSON 字样 ------------------
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON 解析失败：{exc}") from exc

    # ---- 契约 4：顶层必须正好是数组 ---------------------------------------
    # {"candidates": [...]} 看着也能用，但那是模型自己加的一层，
    # 收下它就等于承认「形状可以商量」，下次它包两层你也得跟着猜。
    if not isinstance(data, list):
        raise ValueError(f"JSON 顶层必须是数组，收到 {type(data).__name__}")

    # ---- 契约 5：逐条查形状，一条不合约就整批拒绝 --------------------------
    out: list[dict] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"候选 #{i} 不是 JSON 对象，收到 {type(item).__name__}")
        text = item.get("text")
        if not isinstance(text, str):
            raise ValueError(f"候选 #{i} 的 text 缺失或不是字符串：{text!r}")
        # kind / scope 允许缺席（下面补默认值），但给了就必须是字符串
        for key in ("kind", "scope"):
            if key in item and not isinstance(item[key], str):
                raise ValueError(f"候选 #{i} 的 {key} 不是字符串：{item[key]!r}")

        # ---- 契约 6：白名单三键 + 缺省值，多余键（confidence/reason…）丢掉 ----
        # 这里只做形状，不做业务判断：procedural、空 text、太短一律原样放行，
        # 归一化也不做 —— 那是 M1 的活，两道门各管一段才好排障。
        out.append(
            {
                "text": text,
                "kind": item.get("kind", "semantic"),
                "scope": item.get("scope", DEFAULT_SCOPE),
            }
        )
    return out


# ===============================================================
# 四、X2 · extract_candidates：会话末的那一次请求
# ===============================================================


def extract_candidates(
    session_text: str,
    call_model: Callable[[list[dict]], dict],
) -> dict:
    """会话结束之后补的一次请求：组 messages → 调模型 → 解析 → 四种 status 兜底。

    契约（六条）：
      1. 空会话：session_text.strip() 为空 → 一个请求都不发，返回
         {"candidates": [], "status": "empty_session", "cost": 0.0}。
         会话里什么也没发生，问模型「有什么值得记的」只会花钱买到一句空话。
      2. messages 正好两条：system + user。
         system 写清任务：从会话记录里提炼「值得长期记住的」候选；
           只收 semantic（事实 / 偏好）与 episodic（发生过的事及结论）；
           规则、步骤、流程不要提（它们属于 prompt / 代码，不是记忆）；
           只输出一个 JSON 数组，每条形如 {"text": "...", "kind": "semantic|episodic", "scope": "..."}；
           没有值得记的就输出 []。
         user 放会话原文（session_text 原样，不改写）。
         session_text 不许出现在 system 里；system 对任何会话都一模一样（固定、可缓存，W9）。
      3. 调 call_model(messages) 正好一次。原文取 res.get("text", "")；
         cost 取 res.get("cost", 0.0)，缺省 0.0，不自己估算。
      4. 原文交给 parse_candidates：
         成功 → {"candidates": parsed, "status": "ok", "cost": cost}。
      5. 解析失败（ValueError）→ 吞掉，返回 {"candidates": [], "status": "parse_failed", "cost": cost}。
         cost 照样是这次请求真实花掉的钱（请求发出去了就要记账）。
      6. call_model 抛任何 Exception → 吞掉，返回
         {"candidates": [], "status": "call_failed", "cost": 0.0}。
         提取发生在会话跑完之后（第 N+1 个请求）：它的失败不能把已经完成的会话判成失败，
         所以这里不许 raise。但四种情况必须分得开，不许压成一个 ok=False 布尔。

    返回：正好三个键 {"candidates": list[dict], "status": str, "cost": float}。
    """
    # ---- 契约 1：空会话一次请求都不发 --------------------------------------
    # 这次提取本身是要花钱的额外请求（第 N+1 个）。会话里什么都没发生，
    # 问「有什么值得记的」只会买到一句「没有值得记的」—— 白花钱还污染统计。
    if not session_text.strip():
        return {"candidates": [], "status": "empty_session", "cost": 0.0}

    # ---- 契约 2：system 固定（对任何会话一模一样，可缓存），会话原文只进 user --
    system_prompt = (
        "你是记忆提取器。任务：从给定的会话记录里提炼「值得长期记住」的候选记忆。\n"
        "只收两类 kind：\n"
        "  semantic —— 关于用户的事实与偏好（身份、模型栈、输出偏好等）；\n"
        "  episodic —— 发生过的事及其结论（某次做了什么、得到了什么结果）。\n"
        "规则、步骤、流程（procedural）一律不要提：它们属于 prompt 或代码，不是记忆。\n"
        "输出格式：只输出一个 JSON 数组，不要任何解释性文字，不要数组以外的字符；\n"
        '每条形如 {"text": "一句话陈述", "kind": "semantic|episodic", "scope": "kevin"}。\n'
        "scope 必须原样填 kevin（不是 general / user / default）——\n"
        "  注入侧 open_session 用 scope=kevin 取记忆，别的作用域会被 other_scope 全丢。\n"
        "  12-19 真跑就是模型填了别的 scope，written=2 却 injected=0。\n"
        "text 用第三人称陈述句，信息要完整但不要照抄口水话。\n"
        "如果没有任何值得长期记住的内容，直接输出空数组 []。"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": session_text},  # 原样，不改写、不截断
    ]

    # ---- 契约 6：调用失败不抛。提取跑在会话跑完之后，它炸了不能把会话判失败 ----
    try:
        res = call_model(messages)
    except Exception:
        # 请求没成功 → 没有账单，cost 记 0.0（不是透传，是根本没拿到账单）。
        return {"candidates": [], "status": "call_failed", "cost": 0.0}

    # ---- 契约 3：原文与钱都从返回值取，缺省 0.0，不自己估算 ------------------
    raw = res.get("text", "")
    cost = res.get("cost", 0.0)

    # ---- 契约 4 / 5：解析失败也照记账 —— 请求发出去了，钱已经花了 -------------
    try:
        parsed = parse_candidates(raw)
    except ValueError:
        return {"candidates": [], "status": "parse_failed", "cost": cost}

    return {"candidates": parsed, "status": "ok", "cost": cost}


# ===============================================================
# 五、X3 · extract_and_commit：提取 → 过 M1/M2 → 落库 → 审计账
# ===============================================================


def extract_and_commit(
    path: str | Path,
    session_text: str,
    call_model: Callable[[list[dict]], dict],
    session_id: str = SESSION_ID,
    now: str = FIXED_NOW,
) -> dict:
    """会话末的一站式提取：模型提名 → 逐条过 M1/M2 → 一次落库 → 返回审计账。

    契约（七条）：
      1. 先调 extract_candidates(session_text, call_model)。status 不是 "ok" →
         不碰库、不调 commit_records，返回
         {"written": [], "rejected": [], "status": status, "total": len(load_store(path))}。
      2. 对每条候选按原顺序处理：补上 source=session_id（新建 dict：
         {"text", "kind", "scope", "source"}，不改候选本身），调 make_record 定形：
           · make_record 抛 ValueError → 拒收这一条，不中断整批。
             reason = "procedural"（候选 kind 是 procedural）或 "invalid"（其它：空文本 / 未知 kind）。
             一条坏候选不能毁掉整次提取：模型提了 8 条，其中 1 条是规则，其余 7 条照常走。
           · 定形成功 → 调 decide_write(rec, seen, now)。seen 初始是 load_store(path)；
             本批已接受的记录要立刻追加进 seen —— 批内同一条出现两遍，第二条要判成 duplicate。
             write=False → 拒收，reason 直接用 decide_write 给的（too_short / expired / duplicate）。
             write=True → 进待写列表，并追加进 seen。
      3. 拒收记成 {"text": ..., "reason": ...}，正好两个键，顺序 = 候选出现顺序。
         text：走 decide_write 的那条用 rec["text"]（归一化后，和记录一致）；
         make_record 就抛错的那条用候选原 text 去掉首尾空白。
      4. 待写列表为空 → 不调 commit_records、不碰磁盘。否则调一次
         commit_records(path, to_commit, now)：written / total 取它返回的，不许自己预言。
         若它返回了 skipped（锁内判重再挡下的，说明两步之间库被别人改过），
         把这几条按 {"text": 按 id 回查待写记录的 text, "reason": skip 的 reason}
         追加进 rejected（排在按顺序的拒收之后）。
      5. 返回正好四个键：{"written": list[str], "rejected": list[dict], "status": str, "total": int}。
         total = 写完后的库内条数（commit_records 给的；没调就是 len(load_store(path))）。
      6. rejected 的 reason 只在五个词里：procedural / invalid / too_short / expired / duplicate。
      7. 同一段会话（模型给同样候选）提取两次：第二次 written 为空，本来能写的那几条
         rejected 里 reason 是 duplicate。幂等靠 M1 的稳定 id + M2 的 duplicate 判据，
         今天一行新去重逻辑都不写。不许绕过 commit_records 自己写盘。

    返回：{"written": list[str], "rejected": list[dict], "status": str, "total": int}
    """
    # ---- 契约 1：提取没成功就一行都不写 ------------------------------------
    # empty_session / call_failed / parse_failed 三种情况手里没有可信候选，
    # 这时候碰库只会把「模型出问题」的后果写成脏记录；total 只读不写。
    ext = extract_candidates(session_text, call_model)
    status = ext["status"]
    if status != "ok":
        return {
            "written": [],
            "rejected": [],
            "status": status,
            "total": len(load_store(path)),
        }

    # ---- 契约 2：逐条过 M1（定形）→ M2（写不写）-----------------------------
    # seen 从盘上的库开始，本批每接受一条就立刻追加：
    # 这样「同一批里出现两遍的第 2 遍」也能被判成 duplicate，不用另写去重。
    seen = load_store(path)
    to_commit: list[dict] = []
    rejected: list[dict] = []

    for cand in ext["candidates"]:
        # 新建 dict 补 source，不改候选本身（候选是模型给的原始数据，留着排障）。
        try:
            rec = make_record(
                {
                    "text": cand["text"],
                    "kind": cand["kind"],
                    "scope": cand["scope"],
                    "source": session_id,
                },
                now,
            )
        except ValueError:
            # 一条坏候选不能毁掉整批：模型提 8 条、1 条是规则，其余 7 条照常走。
            # reason 分两种：procedural 是「这东西不该进记忆库」，invalid 是「形状不对」。
            reason = "procedural" if cand.get("kind") == "procedural" else "invalid"
            rejected.append(
                {"text": str(cand.get("text", "")).strip(), "reason": reason}
            )
            continue

        verdict = decide_write(rec, seen, now)
        if not verdict.get("write"):
            # 这里用 rec["text"]（M1 归一化后的），和真正会落库的那条文字一致。
            rejected.append({"text": rec["text"], "reason": verdict.get("reason")})
            continue

        to_commit.append(rec)
        seen.append(rec)  # 边判边追加：批内重复在下一轮就会被自己挡住

    # ---- 契约 4：一次落库；没事可做就不碰磁盘 -------------------------------
    if not to_commit:
        return {
            "written": [],
            "rejected": rejected,
            "status": "ok",
            "total": len(load_store(path)),
        }

    # written / total 一律取 commit_records 的返回，不许自己预言 ——
    # 锁内它会重新读库再判一次，两步之间库可能已经被别人改过。
    res = commit_records(path, to_commit, now)
    text_by_id = {rec["id"]: rec["text"] for rec in to_commit}
    for skip in res.get("skipped", []):
        # 锁内二次判重挡下的：按 id 回查文字，reason 用 skip 给的，排在按序拒收之后。
        rejected.append(
            {"text": text_by_id.get(skip.get("id"), ""), "reason": skip.get("reason")}
        )

    return {
        "written": res.get("written", []),
        "rejected": rejected,
        "status": "ok",
        "total": res.get("total"),
    }


# ===============================================================
# 六、X4 · summarize_extraction（加分）：给日志的一行汇总
# ===============================================================


def summarize_extraction(result: dict) -> dict:
    """一次提取的审计账 → 给日志用的汇总（加分）。

    契约（四条）：
      1. 返回正好四个键：{"status", "written", "rejected", "by_reason"}。
      2. written = len(result["written"])；rejected = len(result["rejected"])。
      3. by_reason 固定五个键：procedural / invalid / too_short / expired / duplicate，
         出现几次记几；没出现的记 0 —— 零要显式在账上，否则分不清「这周没有 duplicate」
         和「统计漏了这一类」。
      4. status 原样透传（ok / empty_session / call_failed / parse_failed）；
         非 ok 的结果（written / rejected 都为空）也照样给五个 0 的 by_reason。
         不许修改入参 result。

    返回：dict。
    """
    # 五个理由先全铺 0：账上「没有这一类」和「没统计这一类」必须是两回事。
    # 只读不写 result，也不碰它里面的 list/dict（返回的是新对象）。
    by_reason = {reason: 0 for reason in REJECT_REASONS}
    for row in result.get("rejected", []):
        reason = row.get("reason")
        if reason in by_reason:
            by_reason[reason] += 1

    return {
        "status": result.get("status"),  # 原样透传，非 ok 也照样带五个 0
        "written": len(result.get("written", [])),
        "rejected": len(result.get("rejected", [])),
        "by_reason": by_reason,
    }


# ===============================================================
# 七、检查器
# ===============================================================
#
# 两条老规矩：未写 → ⏳（NotImplementedError），写错 → ❌，两件事分开；
# 检查器不许把入参喂坏、不许把 NotImplementedError 当成 ❌ 吞掉。

assert len(MODEL_CANDIDATES) >= 6  # 样本不够，后面的用例会无力


class _Probe:
    """一组的断言收集器。"""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, label: str, ok: bool, detail: str = "") -> None:
        self.rows.append((label, bool(ok), detail))

    def eq(self, label: str, got: Any, want: Any) -> None:
        self.rows.append((label, got == want, f"got={got!r} want={want!r}"))


_TITLES = {
    "X1": "parse_candidates · 模型原文 → 候选（只管形状）",
    "X2": "extract_candidates · 一次请求 + 四种 status 兜底",
    "X3": "extract_and_commit · 提名 → 批准 → 落库 → 审计账",
    "X4": "summarize_extraction · 审计汇总（加分）",
}

_EXPECTED = {"X1": 20, "X2": 20, "X3": 43, "X4": 8}

_ORDER = ("X1", "X2", "X3", "X4")


@contextmanager
def _commit_spy():
    """把模块级 commit_records 换成计数包装：看 X3 到底调没调、调了几次。"""
    box = {"n": 0}
    orig = globals()["commit_records"]

    def wrapper(*a: Any, **kw: Any) -> Any:
        box["n"] += 1
        return orig(*a, **kw)

    globals()["commit_records"] = wrapper
    try:
        yield box
    finally:
        globals()["commit_records"] = orig


@contextmanager
def _commit_race():
    """模拟竞态：commit_records 正常写盘，但返回里把第一条 written 改成 skipped duplicate。"""
    orig = globals()["commit_records"]

    def wrapper(*a: Any, **kw: Any) -> Any:
        res = orig(*a, **kw)
        written = list(res.get("written", []))
        if written:
            res = {
                "written": written[1:],
                "skipped": list(res.get("skipped", []))
                + [{"id": written[0], "reason": "duplicate"}],
                "total": res.get("total"),
            }
        return res

    globals()["commit_records"] = wrapper
    try:
        yield
    finally:
        globals()["commit_records"] = orig


def _check_x1(p: _Probe) -> None:
    plain = (
        '[{"text": "用户偏好先给结论再给过程", "kind": "semantic", "scope": "kevin"}, '
        '{"text": "12-13 那局 3 轮就 stop 了", "kind": "episodic", "scope": "kevin"}]'
    )
    got = parse_candidates(plain)
    p.eq("纯 JSON 数组：两条 → 两条", len(got), 2)
    p.eq(
        "元素正好三键 text/kind/scope", sorted(got[0].keys()), ["kind", "scope", "text"]
    )
    p.eq(
        "内容原样",
        got[1],
        {"text": "12-13 那局 3 轮就 stop 了", "kind": "episodic", "scope": "kevin"},
    )

    p.eq(
        "```json 围栏包住 → 剥掉再解析",
        parse_candidates("```json\n" + plain + "\n```"),
        got,
    )
    p.eq(
        "无语言标签的 ``` 围栏 → 也剥", parse_candidates("```\n" + plain + "\n```"), got
    )

    minimal = parse_candidates('[{"text": "用户是金融产品经理"}]')
    p.eq(
        "缺省值：kind 缺省 semantic、scope 缺省 kevin",
        minimal,
        [{"text": "用户是金融产品经理", "kind": "semantic", "scope": "kevin"}],
    )

    extra = parse_candidates(
        '[{"text": "用户是金融产品经理", "kind": "semantic", "scope": "kevin", "confidence": 0.92, "reason": "反复提到"}]'
    )
    p.eq(
        "多余键丢掉：只留 text/kind/scope",
        sorted(extra[0].keys()),
        ["kind", "scope", "text"],
    )
    p.check(
        "多余键的值没被带进来",
        "confidence" not in extra[0] and "reason" not in extra[0],
        f"got={extra[0]!r}",
    )

    p.eq("空数组 [] → 合法，返回 []", parse_candidates("[]"), [])

    for label, raw in [
        ("空串 → ValueError", ""),
        ("只有空白 → ValueError", "  \n\t "),
    ]:
        try:
            parse_candidates(raw)
        except ValueError:
            p.check(label, True)
        except Exception as exc:  # noqa: BLE001
            p.check(label, False, f"抛了 {type(exc).__name__}，契约要 ValueError")
        else:
            p.check(label, False, "返回了 []：模型没回话被当成了「没有值得记的」")

    try:
        parse_candidates('[{"text": "坏掉的 JSON')
    except ValueError as exc:
        p.check(
            "坏 JSON → ValueError 且消息带 JSON 字样",
            "json" in str(exc).lower(),
            f"msg={exc}",
        )
    except Exception as exc:  # noqa: BLE001
        p.check("坏 JSON → ValueError", False, f"抛了 {type(exc).__name__}")
    else:
        p.check("坏 JSON → ValueError", False, "没抛")

    try:
        parse_candidates("好的，以下是提取结果：\n```json\n[]\n```")
    except ValueError:
        p.check("围栏外还有解释文字 → ValueError（不猜不捞）", True)
    except Exception as exc:  # noqa: BLE001
        p.check("围栏外还有解释文字 → ValueError", False, f"抛了 {type(exc).__name__}")
    else:
        p.check("围栏外还有解释文字 → ValueError", False, "把散文里的 JSON 捞出来了")

    try:
        parse_candidates('{"candidates": []}')
    except ValueError:
        p.check("顶层是 dict（哪怕包着 candidates）→ ValueError", True)
    except Exception as exc:  # noqa: BLE001
        p.check("顶层是 dict → ValueError", False, f"抛了 {type(exc).__name__}")
    else:
        p.check("顶层是 dict → ValueError", False, "没抛")

    try:
        parse_candidates('["用户偏好先看结论"]')
    except ValueError as exc:
        p.check("元素不是对象 → ValueError 且带下标 #0", "#0" in str(exc), f"msg={exc}")
    except Exception as exc:  # noqa: BLE001
        p.check("元素不是对象 → ValueError", False, f"抛了 {type(exc).__name__}")
    else:
        p.check("元素不是对象 → ValueError", False, "没抛")

    try:
        parse_candidates('[{"text": "第一条是好的"}, {"text": 123}]')
    except ValueError as exc:
        p.check(
            "text 不是字符串 → ValueError 且带下标 #1", "#1" in str(exc), f"msg={exc}"
        )
    except Exception as exc:  # noqa: BLE001
        p.check("text 不是字符串 → ValueError", False, f"抛了 {type(exc).__name__}")
    else:
        p.check("text 不是字符串 → ValueError", False, "没抛")

    try:
        parse_candidates('[{"text": "用户的模型栈是 DeepSeek", "kind": 7}]')
    except ValueError:
        p.check("kind 不是字符串 → ValueError", True)
    except Exception as exc:  # noqa: BLE001
        p.check("kind 不是字符串 → ValueError", False, f"抛了 {type(exc).__name__}")
    else:
        p.check("kind 不是字符串 → ValueError", False, "没抛")

    proc = parse_candidates(
        '[{"text": "写报告时先查数据再做分析", "kind": "procedural", "scope": "kevin"}]'
    )
    p.eq("业务问题不在 X1 拦：procedural 原样放行", proc[0]["kind"], "procedural")

    blank = parse_candidates('[{"text": "   ", "kind": "semantic"}]')
    p.eq("text 是空串/空白 → 也放行（M1 会拒）", blank[0]["text"], "   ")

    raw_text = parse_candidates('[{"text": "  带前后空白  "}]')
    p.eq("不归一化 text（那是 M1 的事）", raw_text[0]["text"], "  带前后空白  ")


_X2_SESSION = "用户：以后周报都先给结论再给过程。\n助手：记下了。\n用户：写报告时先查数据再做分析。"
_X2_OK_RAW = (
    '```json\n[{"text": "用户要求周报先给结论再给过程", "kind": "semantic", '
    '"scope": "kevin", "confidence": 0.9}]\n```'
)


def _check_x2(p: _Probe) -> None:
    fake = FakeModel(_X2_OK_RAW)
    got = extract_candidates(_X2_SESSION, fake)
    p.eq("返回正好三个键", sorted(got.keys()), ["candidates", "cost", "status"])
    p.eq("解析成功 status=ok", got.get("status"), "ok")
    p.eq(
        "围栏输出经 X1 剥壳后拿到 1 条候选（多余键已丢）",
        got.get("candidates"),
        [
            {
                "text": "用户要求周报先给结论再给过程",
                "kind": "semantic",
                "scope": "kevin",
            }
        ],
    )
    p.eq("只调了 1 次模型", len(fake.calls), 1)

    msgs = fake.calls[0] if fake.calls else []
    p.check(
        "messages 正好两条（system + user）",
        [m.get("role") for m in msgs] == ["system", "user"],
        f"roles={[m.get('role') for m in msgs]}",
    )
    sys_text = msgs[0].get("content", "") if len(msgs) == 2 else ""
    user_text = msgs[1].get("content", "") if len(msgs) == 2 else ""
    p.check("会话原文原样进 user", _X2_SESSION in user_text, f"user={user_text[:60]!r}")
    p.check(
        "会话原文不进 system",
        "写报告" not in sys_text and _X2_SESSION not in sys_text,
        "system 里混进了会话内容",
    )
    p.check(
        "system 写明两种 kind：semantic 与 episodic",
        "semantic" in sys_text and "episodic" in sys_text,
        f"system={sys_text[:120]!r}",
    )
    p.check(
        "system 要求只输出 JSON 数组", "json" in sys_text.lower(), "system 没提 JSON"
    )
    p.check(
        "system 交代规则/步骤不收",
        any(k in sys_text for k in ("规则", "procedural", "步骤")),
        f"system={sys_text[:120]!r}",
    )

    # 空会话：0 请求
    fake_empty = FakeModel()
    got_empty = extract_candidates("   \n ", fake_empty)
    p.eq("空会话 → status=empty_session", got_empty.get("status"), "empty_session")
    p.eq("空会话不发请求（0 次调用）", len(fake_empty.calls), 0)
    p.eq("空会话 cost=0.0", got_empty.get("cost"), 0.0)
    p.check(
        "空会话 candidates 为空",
        got_empty.get("candidates") == [],
        f"got={got_empty!r}",
    )

    # 显式空数组
    got_none = extract_candidates(_X2_SESSION, FakeModel("[]"))
    p.check(
        "模型回 [] → status=ok 且 candidates 空",
        got_none.get("status") == "ok" and got_none.get("candidates") == [],
        f"got={got_none!r}",
    )

    # 解析失败：不抛，保留 cost
    fake_bad = FakeModel({"text": "抱歉，这次没有发现值得记的事情。", "cost": 0.0009})
    try:
        got_bad = extract_candidates(_X2_SESSION, fake_bad)
    except Exception as exc:  # noqa: BLE001
        p.check(
            "解析失败不许抛，返回 parse_failed",
            False,
            f"抛了 {type(exc).__name__}: {exc}",
        )
        got_bad = {}
    p.eq(
        "解析失败 → status=parse_failed、candidates 空",
        (got_bad.get("status"), got_bad.get("candidates")),
        ("parse_failed", []),
    )
    p.eq("解析失败也保留这次的钱（cost 透传）", got_bad.get("cost"), 0.0009)

    # 调用失败：不抛
    fake_boom = FakeModel(RuntimeError("upstream 502"))
    try:
        got_boom = extract_candidates(_X2_SESSION, fake_boom)
    except Exception as exc:  # noqa: BLE001
        p.check(
            "调用失败不许抛，返回 call_failed",
            False,
            f"抛了 {type(exc).__name__}: {exc}",
        )
        got_boom = {}
    p.eq(
        "调用失败 → status=call_failed、candidates 空、cost 0.0",
        (got_boom.get("status"), got_boom.get("candidates"), got_boom.get("cost")),
        ("call_failed", [], 0.0),
    )
    p.eq("调用失败也算调了 1 次", len(fake_boom.calls), 1)

    # system 固定可缓存
    f_a, f_b = FakeModel("[]"), FakeModel("[]")
    extract_candidates("会话 A 的内容", f_a)
    extract_candidates("完全不同的会话 B", f_b)
    sa = f_a.calls[0][0]["content"] if f_a.calls else None
    sb = f_b.calls[0][0]["content"] if f_b.calls else None
    p.check(
        "system 对任何会话都相同（固定可缓存）",
        sa is not None and sa == sb,
        "system 里带了会话相关内容",
    )


def _check_x3(p: _Probe) -> None:
    raw = json.dumps(MODEL_CANDIDATES, ensure_ascii=False)
    ex_snap = copy.deepcopy(EXISTING)

    id0 = make_record({**MODEL_CANDIDATES[0], "source": "s-test"})["id"]
    id6 = make_record({**MODEL_CANDIDATES[6], "source": "s-test"})["id"]
    id7 = make_record({**MODEL_CANDIDATES[7], "source": "s-test"})["id"]

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        store = base / "memory.json"
        save_store(store, EXISTING)

        # ---- 正常路径：8 条候选 → 写 3 拒 5 -----------------------------
        fake = FakeModel(raw)
        got = extract_and_commit(
            store,
            "会话文本：一段用来驱动 FakeModel 的假会话",
            fake,
            session_id="s-test",
        )
        p.eq(
            "返回正好四个键",
            sorted(got.keys()),
            ["rejected", "status", "total", "written"],
        )
        p.eq("status=ok", got.get("status"), "ok")
        p.eq(
            "written：3 条按候选顺序（含跨 scope 的新 id）",
            got.get("written"),
            [id0, id6, id7],
        )
        p.eq(
            "rejected 的 reason 顺序：procedural → too_short → duplicate → duplicate → invalid",
            [r.get("reason") for r in got.get("rejected", [])],
            ["procedural", "too_short", "duplicate", "duplicate", "invalid"],
        )
        p.check(
            "rejected 每条正好两键 text/reason",
            all(
                sorted(r.keys()) == ["reason", "text"] for r in got.get("rejected", [])
            ),
            f"rejected={got.get('rejected', [])[:2]}",
        )
        p.eq(
            "procedural 那条的文字原样在 rejected 里",
            got["rejected"][0].get("text"),
            "写报告时先查数据再做分析，不要先写结论",
        )
        p.eq(
            "批内第二条同文被判 duplicate（seen 边判边追加）",
            got["rejected"][3].get("text"),
            MODEL_CANDIDATES[4]["text"],
        )
        p.eq("total = 4 + 3 = 7", got.get("total"), 7)
        on_disk = load_store(store)
        p.eq("磁盘上确实 7 条", len(on_disk), 7)
        p.check(
            "新写进去的三条 source 都是传入的 session_id",
            all(
                r.get("source") == "s-test"
                for r in on_disk
                if r["id"] in (id0, id6, id7)
            ),
            f"sources={[(r['id'], r.get('source')) for r in on_disk]}",
        )
        p.eq(
            "新记录是 M1 的七字段原样",
            sorted(next(r for r in on_disk if r["id"] == id0).keys()),
            ["created_at", "id", "kind", "scope", "source", "text", "tokens"],
        )
        p.check("不改入参 EXISTING", EXISTING == ex_snap, "EXISTING 被改了")

        # ---- 幂等：同一段会话再提一次 -----------------------------------
        got2 = extract_and_commit(
            store, "会话文本：同一段", FakeModel(raw), session_id="s-test"
        )
        p.eq("再提一次：written 空", got2.get("written"), [])
        p.eq(
            "再提一次：rejected 8 条按候选顺序（3 条新 duplicate + 5 条原样拒因）",
            [r.get("reason") for r in got2.get("rejected", [])],
            [
                "duplicate",
                "procedural",
                "too_short",
                "duplicate",
                "duplicate",
                "invalid",
                "duplicate",
                "duplicate",
            ],
        )
        p.eq("再提一次：total 仍是 7", got2.get("total"), 7)
        p.eq("再提一次后磁盘仍 7 条", len(load_store(store)), 7)

        # ---- 空候选 [] 与成功路径：commit_records 调用次数 -----------------
        store2 = base / "mem2.json"
        save_store(store2, EXISTING)
        with _commit_spy() as box:
            got_none = extract_and_commit(store2, "会话文本", FakeModel("[]"))
            p.eq(
                "模型说 [] → status=ok、written 空、rejected 空",
                (
                    got_none.get("status"),
                    got_none.get("written"),
                    got_none.get("rejected"),
                ),
                ("ok", [], []),
            )
            p.eq("空候选：total = 库里原有 4", got_none.get("total"), 4)
            p.eq("空候选：不调 commit_records（0 次）", box["n"], 0)

            got_ok = extract_and_commit(
                store2, "会话文本", FakeModel(raw), session_id="s-test"
            )
            p.eq("成功路径：commit_records 被调 1 次", box["n"], 1)
            p.eq("成功路径：total=7", got_ok.get("total"), 7)

        # ---- 提取失败 / 空会话：不碰库、不调 commit ------------------------
        store3 = base / "mem3.json"
        save_store(store3, EXISTING)
        before = load_store(store3)
        for label, session, script, want_status, want_calls in [
            (
                "模型输出不是 JSON → parse_failed",
                "会话文本",
                "抱歉，没有值得记的",
                "parse_failed",
                1,
            ),
            (
                "模型调用抛异常 → call_failed",
                "会话文本",
                RuntimeError("502"),
                "call_failed",
                1,
            ),
            ("空会话 → empty_session", "  \n ", "[]", "empty_session", 0),
        ]:
            fake_f = FakeModel(script)
            with _commit_spy() as box_f:
                got_f = extract_and_commit(store3, session, fake_f)
            p.eq(f"{label}：status 透传", got_f.get("status"), want_status)
            p.eq(
                f"{label}：written/rejected 都空",
                (got_f.get("written"), got_f.get("rejected")),
                ([], []),
            )
            p.eq(f"{label}：total = 库里原有 4", got_f.get("total"), 4)
            p.eq(f"{label}：不调 commit_records", box_f["n"], 0)
            p.eq(f"{label}：模型调用 {want_calls} 次", len(fake_f.calls), want_calls)
            p.eq(f"{label}：库内容没变", load_store(store3), before)

        # ---- 竞态：written / total / skipped 必须取 commit_records 的返回 ---
        race_store = base / "race.json"
        save_store(race_store, EXISTING)
        with _commit_race():
            got_race = extract_and_commit(
                race_store, "会话文本", FakeModel(raw), session_id="s-test"
            )
        p.eq(
            "竞态：written 取 commit_records 的返回（2 条，不自己预言）",
            got_race.get("written"),
            [id6, id7],
        )
        p.eq(
            "竞态：commit 的 skipped 追加进 rejected 末尾（带 text 和 duplicate）",
            got_race["rejected"][-1],
            {"text": MODEL_CANDIDATES[0]["text"], "reason": "duplicate"},
        )
        p.eq("竞态：rejected 共 6 条", len(got_race.get("rejected", [])), 6)
        p.eq("竞态：total 取 commit_records 的 total", got_race.get("total"), 7)


def _check_x4(p: _Probe) -> None:
    sample = {
        "status": "ok",
        "total": 7,
        "written": ["a", "b"],
        "rejected": [
            {"text": "写报告时先查数据再做分析", "reason": "procedural"},
            {"text": "好的，收到", "reason": "too_short"},
            {"text": "用户上次问的事", "reason": "expired"},
            {"text": "用户喜欢表格优先、编号清晰的中文输出", "reason": "duplicate"},
            {"text": "用户喜欢的偏好", "reason": "duplicate"},
        ],
    }
    snap = copy.deepcopy(sample)
    got = summarize_extraction(sample)
    p.eq(
        "返回正好四个键",
        sorted(got.keys()),
        ["by_reason", "rejected", "status", "written"],
    )
    p.eq("status 原样透传", got.get("status"), "ok")
    p.eq(
        "written / rejected 是两个计数",
        (got.get("written"), got.get("rejected")),
        (2, 5),
    )
    p.eq(
        "by_reason 五个键一个不少（0 也要显式）",
        got.get("by_reason"),
        {"procedural": 1, "invalid": 0, "too_short": 1, "expired": 1, "duplicate": 2},
    )
    p.check(
        "by_reason 的键集合正好是五个词",
        set(got.get("by_reason", {}).keys()) == set(REJECT_REASONS),
        f"keys={sorted(got.get('by_reason', {}))}",
    )
    fail = summarize_extraction(
        {"status": "parse_failed", "written": [], "rejected": []}
    )
    p.eq(
        "失败结果也照样给五个 0", fail.get("by_reason"), {k: 0 for k in REJECT_REASONS}
    )
    p.eq("失败结果 status 透传为 parse_failed", fail.get("status"), "parse_failed")
    p.check("不改入参 sample", sample == snap, "传入的 result 被改了")


_CHECKS = {"X1": _check_x1, "X2": _check_x2, "X3": _check_x3, "X4": _check_x4}


def _run_checks(verbose: bool = True) -> tuple[int, int, int]:
    """返回 (通过数, 总数, 未写组数)。"""
    passed = total = pending = 0
    if verbose:
        print("=== W11 Day3 自检（零成本，不联网）===")
        print("    解析 X1 ｜ 提取 X2 ｜ 提取+落库 X3 ｜ 审计汇总 X4（加分）\n")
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
            probe.rows.append(
                (f"整组没跑完就抛了：{type(exc).__name__}: {exc}", False, "")
            )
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
                print(
                    f"    ⚠ 断言条数 {len(probe.rows)} ≠ 设计值 {_EXPECTED[key]}（检查器自己漏了）"
                )
            print()
    if verbose:
        print(f"结果：{passed}/{total} 通过（还有 {pending} 组没写）")
    return passed, total, pending


# ===============================================================
# 八、--demo：四张表（全零成本）
# ===============================================================


def _demo_parse() -> None:
    print("表① 模型原文 → 候选（X1）：只认形状，不管该不该记")
    print("-" * 96)
    try:
        cands = parse_candidates(MODEL_RAW)
    except NotImplementedError:
        print("  ⏳ X1 还没写\n")
        return
    print(
        f"  原文 {len(MODEL_RAW)} 字符（带 ```json 围栏，中间还有多余键）→ 剥壳后解析"
    )
    for i, c in enumerate(cands):
        print(f"  #{i} {_pad(c['kind'], 11)}{_pad(c['scope'], 9)}{c['text'][:44]}")
    print(
        f"  共 {len(cands)} 条候选。形状问题在这里拦；procedural / 太短 / 重复都原样放行，等 M1/M2 判\n"
    )


def _demo_prompt() -> None:
    print("表② 提取 prompt（X2）：system 固定，会话原文只进 user")
    print("-" * 96)
    fake = FakeModel(MODEL_RAW)
    try:
        got = extract_candidates(SAMPLE_SESSION, fake)
    except NotImplementedError:
        print("  ⏳ X2 还没写\n")
        return
    msgs = fake.calls[0] if fake.calls else []
    if len(msgs) == 2:
        print("  [system]")
        for ln in msgs[0]["content"].splitlines():
            print(f"    {ln}")
        user = msgs[1]["content"]
        head = user[:56].replace("\n", " / ")
        print(f"  [user]（{len(user)} 字符，会话原文原样；前 56 字）")
        print(f"    {head}…")
    print(
        f"  → status={got['status']}，候选 {len(got['candidates'])} 条，cost ¥{got['cost']:.4f}（FakeModel 零成本）\n"
    )


def _demo_extract(base: Path) -> Path:
    print("表③ 一次完整提取（X3）：模型提 8 条 → 过 M1/M2 → 写 3 拒 5")
    print("-" * 96)
    store = base / "extract.json"
    save_store(store, EXISTING)
    try:
        got = extract_and_commit(
            store, SAMPLE_SESSION, FakeModel(MODEL_RAW), session_id="s-demo"
        )
    except NotImplementedError:
        print("  ⏳ X3 还没写\n")
        return store
    on_disk = {r["id"]: r for r in load_store(store)}
    print(f"  写进库 {len(got['written'])} 条：")
    for rec_id in got["written"]:
        rec = on_disk.get(rec_id, {})
        print(
            f"    {_pad('· kevin' if rec.get('scope') == 'kevin' else '· ' + str(rec.get('scope')), 13)}{_pad(str(rec.get('kind', '')), 10)}{str(rec.get('text', ''))[:40]}"
        )
    print(f"  拒收 {len(got['rejected'])} 条（按候选顺序）：")
    for row in got["rejected"]:
        print(
            f"    {_pad('不写', 5)}{_pad(str(row.get('reason')), 12)}{str(row.get('text', ''))[:42]}"
        )
    print(f"  库：4 条 → {got.get('total')} 条（status={got.get('status')}）\n")
    return store


def _demo_idempotent(store: Path) -> None:
    print("表④ 幂等 + 审计汇总（X3 再跑一次 / X4 加分）")
    print("-" * 96)
    try:
        again = extract_and_commit(
            store, SAMPLE_SESSION, FakeModel(MODEL_RAW), session_id="s-demo"
        )
    except NotImplementedError:
        print("  ⏳ X3 还没写\n")
        return
    print(
        f"  同一段会话再提一次：written {len(again['written'])} 条，rejected {len(again['rejected'])} 条，库仍 {again.get('total')} 条"
    )
    print(
        "  注：第二次多出来的那几条不是新信息，是 duplicate —— 幂等靠 M1 的稳定 id，没写一行新去重逻辑"
    )
    try:
        summary = summarize_extraction(again)
    except NotImplementedError:
        print("  ⏳ X4 还没写（加分项，不影响今天主线）\n")
        return
    parts = " ".join(f"{k}={v}" for k, v in summary["by_reason"].items())
    print(
        f"  X4 汇总：status={summary['status']} written={summary['written']} rejected={summary['rejected']} | {parts}\n"
    )


def _demo() -> None:
    with tempfile.TemporaryDirectory() as td:
        _demo_parse()
        _demo_prompt()
        store = _demo_extract(Path(td))
        _demo_idempotent(store)


# ===============================================================
# 九、--real：真调一次 DeepSeek（花钱，最后跑）
# ===============================================================


def _preflight() -> None:
    """X1–X3 有一组没通就别真跑：那是在花钱看 traceback。"""
    missing = []
    for key in ("X1", "X2", "X3"):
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
    box = {"cost": 0.0}

    def model(messages: list[dict]) -> dict:
        res = call_llm(messages, max_tokens=600)
        box["cost"] = float(res.get("cost", 0.0))
        return res

    with tempfile.TemporaryDirectory() as td:
        store = Path(td) / "memory.json"
        save_store(store, EXISTING)
        print("=== --real：会话末提取真跑（临时库，不碰仓库数据）===")
        print(f"起始库 {len(EXISTING)} 条；示例会话 {len(SAMPLE_SESSION)} 字符\n")
        total_cost = 0.0
        for i in range(max(1, limit)):
            box["cost"] = 0.0
            got = extract_and_commit(
                store, SAMPLE_SESSION, model, session_id=f"s-real-{i + 1}"
            )
            total_cost += box["cost"]
            print(
                f"[{i + 1}] status={got['status']} written={len(got['written'])} "
                f"rejected={len(got['rejected'])} total={got['total']} ¥{box['cost']:.6f}"
            )
            for row in got["rejected"][:10]:
                print(
                    f"    拒收 · {_pad(str(row['reason']), 12)}{str(row['text'])[:42]}"
                )
            print()
        if limit > 1:
            print(
                "注：第二次同会话，written 应为 0（duplicate）—— 幂等靠 M1 稳定 id + M2 判据。"
            )
        print(
            f"合计 ¥{total_cost:.6f}（单次一张账单，别把它混进任何一局 Agent 的成本里）"
        )


# ===============================================================
# 十、Q7–Q9（答案写在下面 ANSWERS 里，不要写在这行下面）
# ===============================================================

QUESTIONS = [
    (
        "Q7",
        "X1 和 X3 对「坏」的处理不一样：X1 遇到一个形状不合法的元素就整批 ValueError（parse_failed），"
        "X3 遇到一条 procedural / 太短 / 重复的候选只拒一条、继续处理后面的。请回答两问："
        "① 为什么形状错要整批拒、业务错要逐条宽容？各举一条今天样本或契约里的例子。"
        "② 如果把两种处理反过来（形状错跳过坏元素继续解析；procedural 直接抛异常中断整批），"
        "各会出现什么具体症状？要说到「你看到的数字会变成什么」。",
    ),
    (
        "Q8",
        "extract_candidates 在 call_failed / parse_failed 时都不许 raise。请回答三问："
        "① 为什么提取失败不能把这次会话判成失败（用它在循环里的位置 / W7 的两把尺子说）？"
        "② 四种 status 如果压成一个 ok: bool，会丢掉哪两类区分、排障时各会导致什么误判？"
        "③ 空会话为什么一个请求都不发、而是直接回 empty_session？",
    ),
    (
        "Q9",
        "同一段会话（模型给同样 8 条候选）提取两次，第二次 written=[]、rejected 里多出 3 条 duplicate。"
        "请回答三问：① 这个幂等是昨天和今天的哪几件东西合起来给的（至少说两件）？"
        "② 如果 M1 的 id 当初用 uuid（每次调用新 id），第二次提取的 written 会是几条？"
        "请分别说 M2 判据 ① 与判据 ② 还灵不灵、各给一个数字/分数；这说明 uuid 真正的代价在哪？"
        "③ 如果把 extract_and_commit 放进 W7 主循环里每轮调一次（而不是会话末一次），钱和库各变成什么形状？",
    ),
]

ANSWERS: dict[str, str] = {
    "Q7": (
        "答：① 形状错整批拒，是因为它说明【prompt 契约没被守住】，此时整份输出都不可信：\n"
        "  模型连「只输出 JSON 数组」都没做到，你捞出来的那几条到底全不全、有没有被它编过，无从判断。\n"
        "  例子：契约 1 明确「围栏外加解释文字 → 不猜不捞」——『好的，以下是提取结果：\\n```json\\n[]\\n```』必须抛；\n"
        '  再如『[{"text": "第一条是好的"}, {"text": 123}]』，#1 坏就整批拒，而不是留下 #0 报 ok。\n'
        "  业务错逐条宽容，是因为模型提名天然是散的，一条不该记不代表别的也不该记。\n"
        "  例子：MODEL_CANDIDATES 8 条里 #1 是 procedural、#2 是『好的，收到』、#5 是未知 kind preference，\n"
        "  三条各拒各的（procedural / too_short / invalid），其余 3 条照常入库——一条坏候选不能毁掉整次提取。\n"
        "  一句话：形状错是【管道坏了】，整批都脏；业务错是【货物里混了次品】，挑出来就行。\n"
        "\n"
        "② 反过来做的症状：\n"
        "  形状错改成跳过坏元素：上面那条 2 元素的坏输出会返回 1 条候选、status=ok。\n"
        "  你看到的数字：written/rejected 的条数比模型实际提的少，by_reason 五个键全 0，\n"
        "  parse_failed 这个 status 永远是 0 —— 你会以为是「模型这次没提几条」，去改提炼 prompt；\n"
        "  真相是输出格式崩了，而唯一的报警器（parse_failed 计数）已经被你亲手拆了。\n"
        "  procedural 改成抛异常中断整批：样本里 8 条有 1 条 procedural，第 2 条就把整批打断。\n"
        "  你看到的数字：written=0（本该 3）、total 停在 4、rejected 要么空要么缺后面 6 条。\n"
        "  更糟的是重试也白搭——模型下次还给同样的 procedural，同一段会话永远写不进 0 条；\n"
        "  而日志里 status 一片 parse_failed/call_failed，你根本找不到「其实有 3 条是好的」。\n"
    ),
    "Q8": (
        "答：① 提取跑在会话跑完【之后】，是第 N+1 个请求。用 W7 的两把尺子看：\n"
        "  循环那把尺子 stop_reason 早就量过了——会话正常 stop 交卷；任务那把尺子 task_ok 也量过了——产物验收通过。\n"
        "  提取的成败不改变这两把尺子的任何一把：答案已经交付给用户了。\n"
        "  如果让它 raise，等于把第三把尺子混进前两把的读数里——上层看到一个裸异常，会把已经成功的会话判成失败，\n"
        "  最可能的动作是整局重跑：会话的 N 次调用重新花一遍钱，只为给一次可选的提取陪葬。\n"
        "  所以这里吞掉异常、用 status 说话：失败是【记录在案的事实】，不是【要上抛的事故】。\n"
        "\n"
        "② 压成 ok: bool 会丢掉两组区分：\n"
        "  第一组，「没有」和「没收到」：empty_session（没会话可问，0 请求 0 元）、ok+[]（模型明确说没有值得记的）、\n"
        "  call_failed（没问到）、parse_failed（问到了但没听懂回答）——压成一个 False 后，\n"
        "  排障时 ok+[] 和 call_failed 长得一模一样：前者是提炼 prompt 该收紧（或这局会话确实没信息量），\n"
        "  后者是网络/上游问题，重试就能好。你会对着一个 502 改 prompt，或者对着一个「真没内容」的会话无限重试。\n"
        "  第二组，钱：parse_failed 的 cost 是真实花掉的（请求发出去了），call_failed 才是 0。\n"
        "  压成 bool 后账本上「失败=0 元」，钱对不上的时候你连从哪查起都不知道。\n"
        "\n"
        "③ 空会话是【输入侧的事实】，不需要问模型就知道答案：session_text.strip() 为空，\n"
        "  问「有什么值得记的」最多买到一句客套话或一个 []。发了就是白花一次 system(172 token)+请求的钱；\n"
        "  更麻烦的是它回来的 [] 会被记成 status=ok——「今天有多少次空会话」这个数被并进 ok 里，\n"
        "  统计就再也分不清「会话没内容」和「会话有内容但没值得记的」。0 请求、0 元、empty_session，三样都干净。\n"
    ),
    "Q9": (
        "答：① 至少三件东西合起来给的：\n"
        "  · M1 的稳定 id：scope+kind+text 的哈希，同一条内容任何时刻算出同一个 id——这是幂等的凭据；\n"
        "  · M2 的 duplicate 判据：① 同 id 即重复，② 同 scope+kind+相似度 ≥0.9——第二次提取靠它把 3 条挡在门外；\n"
        "  · M6 的 commit_records：锁内重新 load_store 再逐条 decide_write——第二次提取时它对着的是【含第一次写入】的真库，\n"
        "    判重判的是盘上事实，不是调用方手里的旧快照。今天 X3 里一行新去重逻辑都没写。\n"
        "\n"
        "② written 仍是 0 条——但这是判据 ② 替你兜的底，不是幂等还活着：\n"
        "  判据 ① 不灵了：uuid 下第二次提取同 id 命中数是 0（实测把判据 ① 单独关掉，8 条拒因不变，全靠 ② 接住）。\n"
        "  判据 ② 还灵：逐字重复的 _similar = 1.0 ≥ 0.9，且第二次时第一次的记录已在库里。\n"
        "  但这说明 uuid 的代价不在「这次会不会重复写」，而在 id 这个凭据本身没了：\n"
        "  判据 ② 要求 scope、kind 都精确相等，且只认字符表面（实测同义改写相似度 0.167，挡不住）；\n"
        "  判据 ① 是唯一不看表面、按身份判的腿。两条腿实测一起缺：uuid + 判据 ② 失效时，每轮 written=5，\n"
        "  跑 3 轮库从 7 条变 19 条。另外 id 还是审计的主语：commit_records 的 written/skipped 按 id 报、\n"
        "  X3 竞态时按 id 回查 text、merge_stores 靠 id 判「同一条内容不同」——uuid 之下这些全部失明。\n"
        "\n"
        "③ 钱：每轮多一个请求，输入 = 固定 system（172 token）+ 到目前为止的会话全文，越到后面越贵，\n"
        "  总输入按三角数累计。实测 6 轮会话：每轮提取输入 1369 token，会话末一次只要 269（×5.1，算上输出约 ×5.8）。\n"
        "  库：每轮都会把「中途结论」当 episodic 提名出来，而这些半成品彼此相似度低（实测前后两轮的同主题记录 0.4，\n"
        "  判据 ② 挡不住），条数随轮次线性涨——实测 6 轮每轮提 1 条，库从 4 条涨到 10 条。\n"
        "  后果在取的时候爆：M3 会把这 6 条半截结论一起选进 prompt（实测 selected 9 条 / 95 token），\n"
        "  挤掉真正有用的那条；TTL 也从写入时刻起算，一晚上的中途结论能活 30 天。\n"
        "  会话末一次提取 = 1 份钱 + 只留终态；每轮提取 = N 份钱 + 库变成草稿堆。\n"
    ),
}


def _show_questions() -> None:
    for tag, text in QUESTIONS:
        print(f"{tag} {text}\n")
        print(ANSWERS.get(tag, "答：\n\n"))
        print("-" * 96)


# ===============================================================
# 十一、入口
# ===============================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="W11 Day3 会话末提取（无答案骨架）：X1–X4")
    ap.add_argument("--demo", action="store_true", help="四张表（零成本）")
    ap.add_argument("--questions", action="store_true", help="Q7–Q9")
    ap.add_argument("--real", action="store_true", help="真调一次 DeepSeek（花钱）")
    ap.add_argument("--limit", type=int, default=1, help="--real 跑几次会话")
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
