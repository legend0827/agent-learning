"""W9 练习骨架 · 上下文工程（Day1 11-30 + Day2 12-01）

Day1 回答一个问题：上下文装不下的时候，先动哪一块？
（先用【裁剪】和【外置】，压缩是最贵的一手，排最后）

Day2 回答另一个问题：你凭什么知道「该压了」？
W5 的 E1–E4 用【按字符估算】触发压缩。估算低 20% 就晚一轮，晚一轮的代价是
工具结果已经产生、上下文已经超了 —— 要么丢结果，要么 400。
所以 Day2 把触发条件换成【服务端报的真实 usage】，并写一个对账器说明
为什么估算只能预警、不能触发。

用法：
    .venv/bin/python w9_context_skeleton.py                    # 自检（零成本，不联网）
    .venv/bin/python w9_context_skeleton.py --demo             # 五张表
    .venv/bin/python w9_context_skeleton.py --questions        # 只看文末 6 道题
    .venv/bin/python w9_context_skeleton.py --real --limit 3   # 缓存实验（约 ¥0.006，Day3 用）

任务（必修 5 + 加分 1）：
   Day1
    T1 trim_history              裁剪：切在轮上，保最近 K 轮
    T2 externalize_tool_result   外置：大结果搬走，只留引用
    T3 audit_cache_prefix        体检：system 里有没有「每轮都变」的东西（加分）
   Day2
    C1 read_usage                读真实 usage：缺失不等于 0，半截数据不许硬算
    C2 project_next_prompt       预测下一轮：加法，不是重新估算
    C3 decide_context_action     三出口：none / compact / impossible

规则：
1. 每个 TODO 自己写。检查器里的期望值是算出来的，照着填数字不算会
2. 自检只证明「行为对了」，不证明「你想清楚了」—— 文末 6 道题才是真验收
3. 默认运行不花钱：自检全部用假 usage / 假 content，一行网络请求都没有
4. 硬依赖 W5 的 B1（estimate_messages_tokens）：裁剪要判断「装不装得下」。
   它为 None 或不可调用时 `--demo` / `--real` 直接拒绝启动（exit 2）
5. Day1 不写压缩；Day2 也不写压缩本身（W5 已做 E1–E4），只写【什么时候压】的判据。
   30 轮真任务排 12-04

今天（Day2）必须能口述的三条口径：
    · 估算用来【预警】，usage 用来【记账】；触发压缩要用「上次真实 usage + 本轮新增」
    · 下一轮要发的量 = 上次 prompt + 上次 completion + 本轮新增（助手回复也会进历史）
    · 压缩后不重置 baseline = 每轮都判超 = 每轮都压一次（抖动），钱和摘要质量一起崩
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Callable

from w5_budget_skeleton import estimate_messages_tokens

# ---------------------------------------------------------------
# 给好的部分：常量
# ---------------------------------------------------------------

#: 裁剪标记的固定前缀。标记消息一律 role="user"，见 §2.4 的理由
TRIM_TAG = "【上下文裁剪】"

#: 工具结果超过这么多【字符】就外置（不是 token，别混）
TOOL_RESULT_LIMIT = 2000

#: 引用文本里保留的预览行数
PREVIEW_LINES = 5

#: 缓存风险规则。已给好：你只负责扫描 + 排序 + 拼 findings
#: 注意 date 与 time 会同时命中 "2026-11-30 09:30"，这是故意的（两种修法不同）
CACHE_RISK_PATTERNS: list[tuple[str, str]] = [
    ("date", r"\d{4}-\d{2}-\d{2}"),
    ("time", r"\d{1,2}:\d{2}(?::\d{2})?"),
    ("id", r"\b(?:session|run|request|trace|task)[_ ]?id\s*[:=]\s*\S+"),
    (
        "uuid",
        r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
    ),
    ("counter", r"第\s*\d+\s*次|#\d+"),
    ("placeholder", r"\{[a-z_]+\}"),
]


# ---------------------------------------------------------------
# 给好的部分：样本
# ---------------------------------------------------------------


def fixture_history(
    turns: int = 12, *, with_tools: bool = True, tool_every: int = 3
) -> list[dict]:
    """造一段「带工具调用」的多轮对话。轮 = 一条 user + 其后所有消息。

    每 tool_every 轮插一次工具往返（assistant.tool_calls + tool），
    为的是让「按条数裁」这种写法一定会切断配对。
    """
    msgs: list[dict] = [
        {"role": "system", "content": "你是我的笔记助手，只根据笔记回答。"}
    ]
    for i in range(1, turns + 1):
        msgs.append({"role": "user", "content": f"第{i}轮问题：第 {i} 节讲了什么？"})
        if with_tools and i % tool_every == 0:
            cid = f"call_{i:02d}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": f"note{i:02d}.md"}),
                            },
                        }
                    ],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": f"【note{i:02d}.md】" + "正文。" * 40,
                }
            )
        msgs.append(
            {
                "role": "assistant",
                "content": f"第{i}轮答复：第 {i} 节讲的是注意力预算这一块。",
            }
        )
    return msgs


def long_doc(chars: int = 3200) -> str:
    """造一段超长工具结果（用于 T2 的样本）。"""
    line = "这是工具返回的一大段正文，用来模拟 grep 命中了几十处之后的输出。"
    out = []
    total = 0
    i = 1
    while total < chars:
        s = f"{i:03d} | {line}\n"
        out.append(s)
        total += len(s)
        i += 1
    return "".join(out)


def _turns(messages: list[dict]) -> list[list[dict]]:
    """把 messages 按「user 起头」切成轮。第一条 system 不算轮（检查器自用）。"""
    turns: list[list[dict]] = []
    for m in messages:
        if m.get("role") == "user" and not str(m.get("content", "")).startswith(
            TRIM_TAG
        ):
            turns.append([m])
        elif turns:
            turns[-1].append(m)
    return turns


# ---------------------------------------------------------------
# T1 · 裁剪
# ---------------------------------------------------------------


def trim_history(
    messages: list[dict],
    *,
    budget_tokens: int,
    keep_recent_turns: int,
    estimate: Callable[[list[dict]], int] = estimate_messages_tokens,
    marker: str = TRIM_TAG,
) -> tuple[list[dict], dict]:
    """TODO T1：裁剪历史，保最近 K 轮原文

    参数
        messages            完整 messages，messages[0] 必须是 system
        budget_tokens       预算（用 estimate 的口径算，不是你心里的 token）
        keep_recent_turns   保最近几轮原文
        estimate            估算函数（默认 W5 的 B1；检查器会注入假的，别写死）
        marker              标记消息前缀

    契约（逐条都要满足）
        1. 【轮】的定义：一条 role="user" 消息 + 其后直到下一条 user 之前的所有消息。
           system 不是轮。
        2. system（messages[0]）永不裁，永远在 index 0。
        3. 保最近 keep_recent_turns 轮原文；更早的轮换成【一条】标记消息，位置在
           index 1（system 之后、保留轮之前）。
        4. 标记消息：role="user"，content 以 marker 开头，且【必须含被裁掉的轮数】。
           例：marker + "早期 9 轮对话已省略"（9 这个数字必须有）。
           为什么不写进 system：改 system 等于每轮换前缀，缓存命中率归零（§2.4/§2.6）。
        5. 若「system + 标记 + 保留轮」仍然超预算：不许硬裁成半截，report 里
           impossible=True，返回原 messages 的【深拷贝】，tokens_after 等于 tokens_before，
           trimmed_turns=0。让调用方去改预算或改策略，不要在这里猜。
        6. trimmed_turns 为 0 时不插标记（本来就装得下，别塞一条没用的消息）。
        7. 不许修改入参 messages（这是纯函数）。
        8. 参数非法抛 ValueError：messages 为空 / messages[0] 不是 system /
           budget_tokens 不是正整数 / keep_recent_turns 不是非负整数。

    返回 (new_messages, report)
        report = {
            "tokens_before": int, "tokens_after": int,
            "trimmed_turns": int, "kept_turns": int,
            "impossible": bool,
        }
        （tokens_after 用同一个 estimate 算，口径不要换）

    ⚠️ 最容易错的两处
        · 按【消息条数】裁 —— 会切在 assistant.tool_calls 和 tool 之间，服务端直接 400
        · 边界写成 > 而不是 >= —— 预算恰好等于用量时被判不可能，明明装得下
    """
    # ---- 1. 参数校验：先挡住非法输入，避免后面在脏数据上算预算 ----
    # isinstance(x, bool) 要单独排除：Python 里 True 也是 int，不排除的话
    # budget_tokens=True 会被当成 1 悄悄放过去。
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 不能为空")
    if not isinstance(messages[0], dict) or messages[0].get("role") != "system":
        raise ValueError("messages[0] 必须是 system")
    if (
        isinstance(budget_tokens, bool)
        or not isinstance(budget_tokens, int)
        or budget_tokens <= 0
    ):
        raise ValueError("budget_tokens 必须是正整数")
    if (
        isinstance(keep_recent_turns, bool)
        or not isinstance(keep_recent_turns, int)
        or keep_recent_turns < 0
    ):
        raise ValueError("keep_recent_turns 必须是非负整数")

    # ---- 2. 先量一下裁之前有多大 ----
    # 用注入的 estimate（默认是 W5 的 B1，检查器会换成假的）。
    # 不写死任何公式，是为了让「预算」和「估算口径」永远同一套，否则
    # 你算的 8000 和服务端算的 12000 会对不上，闸门形同虚设。
    tokens_before = estimate(messages)

    # ---- 3. 按【轮】切分，而不是按【条】 ----
    # _turns 的规则：一条 user 起一轮，其后直到下一条 user 之前的消息（含
    # assistant.tool_calls 和 tool）全归这一轮。这样"切"永远落在轮的边界上，
    # tool_call_id 的配对天然不会被撕开（撕开 = 服务端 400）。
    turns = _turns(messages)
    total_turns = len(turns)
    kept = min(keep_recent_turns, total_turns)  # K 超过总轮数时就是全保
    dropped = total_turns - kept

    # ---- 4. 不用裁：原样返回（但必须是深拷贝） ----
    # 契约 6：trimmed_turns=0 时不插标记，否则等于白塞一条消息、还多花 token。
    if dropped == 0:
        return deepcopy(messages), {
            "tokens_before": tokens_before,
            "tokens_after": tokens_before,
            "trimmed_turns": 0,
            "kept_turns": kept,
            # 一轮都不用裁却仍然超预算：这是"预算本身设错了"，照实报出来，
            # 让调用方去改预算，而不是在这里偷偷多裁几轮。
            "impossible": tokens_before > budget_tokens,
        }

    # ---- 5. 拼候选结果：system + 一条标记 + 保住的最近 K 轮 ----
    # 顺序是契约 3 规定的：标记放 index 1（system 之后、保留轮之前）。
    # 标记里写清"裁了几轮"，模型才知道自己看到的是残缺历史，
    # 不会把"第 4 轮"当成对话的开头。
    kept_messages = [m for turn in turns[total_turns - kept :] for m in turn]
    marker_message = {
        "role": "user",
        "content": (
            f"{marker}早期 {dropped} 轮对话已省略（保留最近 {kept} 轮原文）。"
            "如需更早的细节，请让我重新读取对应资料。"
        ),
    }
    candidate = [deepcopy(messages[0]), marker_message, *deepcopy(kept_messages)]

    # ---- 6. 裁完还超预算：报 impossible，返回原样 ----
    # 契约 5 的关键：不许"再砍两轮凑一凑"。因为 keep_recent_turns 是调用方的
    # 语义承诺（最近 K 轮必须完整），偷偷少保一轮会让模型丢掉正在处理的上下文，
    # 错得比直接失败更隐蔽。这里只负责如实报告。
    tokens_after = estimate(candidate)
    if tokens_after > budget_tokens:
        # 注意边界：用 > 而不是 >=。预算恰好等于用量是"装得下"，必须放行。
        return deepcopy(messages), {
            "tokens_before": tokens_before,
            "tokens_after": tokens_before,  # 没裁，所以前后相等
            "trimmed_turns": 0,
            "kept_turns": kept,
            "impossible": True,
        }

    # ---- 7. 成功：tokens_after 用同一个 estimate 重算，口径不许换 ----
    return candidate, {
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "trimmed_turns": dropped,
        "kept_turns": kept,
        "impossible": False,
    }


# ---------------------------------------------------------------
# T2 · 外置
# ---------------------------------------------------------------


def safe_name(call_id: str) -> str:
    """已给好：把 call_id 变成安全文件名（防 ../ 逃逸，W6 修过这个坑）。

    规则：只保留字母/数字/下划线/短横线，其余一律换成下划线；全空则 unknown。
    注意：连点也换掉，所以 ".." 不会留下任何路径语义。
    """
    s = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in str(call_id))
    return s or "unknown"


def externalize_tool_result(
    content: str,
    *,
    call_id: str,
    out_dir: Path,
    threshold_chars: int = TOOL_RESULT_LIMIT,
    preview_lines: int = PREVIEW_LINES,
) -> dict:
    """TODO T2：工具结果太大就搬去磁盘，上下文里只留一个引用

    契约
        1. content 不是 str → ValueError；threshold_chars 不是正整数 → ValueError。
        2. chars = len(content)（字符数，不是字节数）。
        3. chars <= threshold_chars：不写盘，返回
           {"externalized": False, "content": content, "path": None, "chars": chars}
        4. chars > threshold_chars：把原文【完整】写进 out_dir / f"tool_{safe}.txt"
           （UTF-8），返回
           {"externalized": True, "content": 引用文本, "path": str(文件路径), "chars": chars}
        5. 引用文本必须同时含：文件名、总字符数、前 preview_lines 行的预览；
           且【引用文本自己的长度 < threshold_chars】（否则等于没省，白写盘）。
           装不下（比如 threshold 只有 20）就 ValueError，别返回一个没用的引用。
        6. 幂等：同一 call_id 写两次，只能有一个文件（文件名不许带时间戳/序号，
           否则跑 30 轮会在磁盘上堆 30 份几乎一样的文件）。
        7. 目录不存在要自己建（mkdir parents=True）。

    ⚠️ 最容易错的两处
        · 引用文本比原文还长（把原文截一段塞进引用，等于什么都没做）
        · 用 time.time() 起文件名 —— 幂等立刻破，而且和今天 T3 讲的是同一个病

    返回 dict（键固定四个：externalized / content / path / chars）
    """
    # ---- 1. 参数校验 ----
    # 类型先挡住：后面所有判断都建立在 content 是 str 上（len 语义才正确）。
    if not isinstance(content, str):
        raise ValueError("content 必须是 str")
    # 同样排除 bool：True 是 int 的子类，不排除的话 threshold_chars=True
    # 会被当成阈值 1，行为完全不是你想要的。
    if (
        isinstance(threshold_chars, bool)
        or not isinstance(threshold_chars, int)
        or threshold_chars <= 0
    ):
        raise ValueError("threshold_chars 必须是正整数")

    # ---- 2. 用字符数判断，不用字节数 ----
    # 中文一个字符常常是 3 个 UTF-8 字节，用 len(bytes) 会把"还没到阈值"的
    # 内容提前外置，阈值就失去了可解释性。上下文里算的也是字符/token，不是字节。
    chars = len(content)

    # ---- 3. 没到阈值：原样返回，一个字节都不写盘 ----
    # 边界用 <=：恰好等于阈值算"装得下"，不外置。
    if chars <= threshold_chars:
        return {"externalized": False, "content": content, "path": None, "chars": chars}

    # ---- 4. 起一个稳定文件名 ----
    # 关键点：文件名只由 call_id 决定，不带时间戳/序号。
    # 这样同一个 call_id 重写只会覆盖同一份文件（幂等），
    # 也不会出现"跑 30 轮堆 30 份几乎一样的文件"。
    # safe_name 负责把 ../ 之类净化掉，保证文件只能落在 out_dir 里。
    filename = f"tool_{safe_name(call_id)}.txt"

    # ---- 5. 先拼引用文本，再决定要不要写盘 ----
    # 顺序很重要：如果引用本身装不下（阈值小得离谱），就没必要写盘了 ——
    # 写了一份"省不下来"的文件只是浪费磁盘和一次 IO。
    preview = "\n".join(
        line[:80] for line in content.splitlines()[: max(0, preview_lines)]
    )
    reference = (
        f"【工具结果已外置】文件：{filename}｜原文字符数：{chars}\n"
        f"需要细节请读取该文件；下面是前 {preview_lines} 行预览：\n"
        f"{preview}"
    )

    # 契约 5：引用必须严格短于阈值。否则"外置"等于把同样多的内容换个说法
    # 还留在上下文里，纯亏一次落盘。装不下就直接报错，让调用方调阈值。
    if len(reference) >= threshold_chars:
        raise ValueError(
            f"阈值 {threshold_chars} 太小，引用文本本身就有 {len(reference)} 字符，"
            "外置不会节省上下文"
        )

    # ---- 6. 落盘：目录自己建，原文一字不改 ----
    # parents=True：out_dir 可能是嵌套的新目录（如 cache/tool/2026-11）；
    # exist_ok=True：同一目录被重复使用是常态，不该报错。
    # 写的是 content 原文全文，不是预览 —— 模型之后要靠读这个文件拿全量信息。
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(content, encoding="utf-8")

    return {
        "externalized": True,
        "content": reference,
        "path": str(path),
        "chars": chars,
    }


# ---------------------------------------------------------------
# T3 · 前缀体检（加分）
# ---------------------------------------------------------------


def audit_cache_prefix(system_prompt: str) -> dict:
    """TODO T3：检查 system 里有没有「每轮都会变」的东西

    契约
        1. system_prompt 不是 str → ValueError。
        2. 用已给的 CACHE_RISK_PATTERNS 逐条 finditer，收集所有命中。
        3. findings 每项：{"kind": 规则名, "evidence": 命中的原文, "pos": 起始下标}。
        4. 按 pos 升序；pos 相同时按 CACHE_RISK_PATTERNS 里的顺序。
           （同一段文本命中两条规则要报两条 —— "2026-11-30 09:30" 是 date + time，
             修法不一样：一个改成固定日期，一个改成不给具体时刻）
        5. 空串 → findings=[]、stable=True。
        6. stable 只在 findings 为空时是 True。

    返回 {"stable": bool, "findings": list[dict]}

    这题不考正则（规则已给），考的是「把结论挂在证据上」：
    只报 kind 不报 evidence，等于告诉老板「有风险」但说不出在哪一行。
    """
    # 契约 1：先挡类型。None / bytes 之类进来直接报错，别让 re 抛 TypeError。
    if not isinstance(system_prompt, str):
        raise ValueError("system_prompt 必须是 str")

    # 收集到的原始命中。元素里多带一个 rule_index（规则在 CACHE_RISK_PATTERNS
    # 里的下标），因为契约 4 要求 pos 相同时按规则顺序排 —— 排序键必须能区分
    # "同一位置的两条命中"，否则 sorted 是不稳定语义上的碰运气。
    raw_hits: list[tuple[int, int, str, str]] = []  # (pos, rule_index, kind, evidence)

    for rule_index, (kind, pattern) in enumerate(CACHE_RISK_PATTERNS):
        # finditer 而不是 search：一段 system 里可能出现多次（比如两个日期），
        # 每一处都要报，否则"有一处风险"和"有三处风险"在报告里长得一样。
        for m in re.finditer(pattern, system_prompt):
            # evidence 存命中原文（m.group(0)），不是整个 system。
            # 这是这题的验收点：结论必须能定位到具体那一段文本。
            raw_hits.append((m.start(), rule_index, kind, m.group(0)))

    # 排序：主键 pos 升序；次键 rule_index 升序（即 CACHE_RISK_PATTERNS 里的顺序）。
    # 同一段 "2026-11-30 09:30" 会同时命中 date 和 time，两条都要留着 ——
    # 它们的修法不同（固定日期 vs 不给具体时刻），合并成一条会漏掉一半工作。
    raw_hits.sort(key=lambda h: (h[0], h[1]))

    findings = [
        {"kind": kind, "evidence": evidence, "pos": pos}
        for pos, _rule_index, kind, evidence in raw_hits
    ]

    # stable 是"结论"，findings 是"证据"：两者必须一致，不能出现
    # findings 非空却 stable=True 这种自相矛盾的报告。
    return {"stable": len(findings) == 0, "findings": findings}


# ---------------------------------------------------------------
# C 段 · Day2（12-01）· 用真实 usage 触发压缩
# ---------------------------------------------------------------

#: 样本：同一批内容，「按字符估算」与「服务端真实 usage」的偏差。
#: 量级取自本项目 W7/W9 的实测，不是编的 —— 注意偏差【方向不一致】。
ESTIMATE_VS_ACTUAL: list[dict] = [
    {"label": "中文正文", "estimate": 1860, "actual": 2410},
    {"label": "Python 代码", "estimate": 2100, "actual": 1580},
    {"label": "JSON 工具结果", "estimate": 3200, "actual": 5120},
    {"label": "一句话提问", "estimate": 12, "actual": 9},
    {"label": "英文文档", "estimate": 1400, "actual": 1250},
]


def fake_usage_resp(
    *,
    prompt: int = 10428,
    completion: int = 730,
    cache_hit: int | None = 8000,
    cache_miss: int | None = 2428,
) -> dict:
    """已给好：造一个「长得像 API 响应」的 dict，验证 C1 用（零成本）。

    cache_hit / cache_miss 传 None 表示「这个服务端不报这个字段」——
    与「报了但值是 0」是两件事，C1 的全部难点就在这。
    """
    usage: dict = {"prompt_tokens": prompt, "completion_tokens": completion}
    if cache_hit is not None:
        usage["prompt_cache_hit_tokens"] = cache_hit
    if cache_miss is not None:
        usage["prompt_cache_miss_tokens"] = cache_miss
    return {
        "choices": [{"message": {"role": "assistant", "content": "（示意回复）"}}],
        "usage": usage,
    }


def read_usage(resp: dict) -> dict:
    """TODO C1：把服务端返回的 usage 变成一条能记账的记录

    参数
        resp    一次 API 响应（dict），真实结构是 {"choices": [...], "usage": {...}}

    契约（逐条都要满足）
        1. resp 不是 dict → ValueError；resp["usage"] 缺失或不是 dict → ValueError。
           报错文案要写明「服务端没报 usage」—— 不许退回去用估算冒充事实。
               · 别写 `if not usage`：空 dict 也是假值，但语义完全不同
        2. prompt_tokens / completion_tokens 必须是非负 int，且不能是 bool
           （True 也是 int，不排除的话 True 会被当成 1 悄悄放过）
        3. 缓存字段是【三态】，不许合并：
               两个字段都缺 → cache_hit=None、cache_miss=None、cache_reported=False
               只给一个     → ValueError（半截数据算不出命中率，别补 0）
               两个都给     → cache_reported=True，且 hit + miss 必须等于 prompt_tokens；
                              不等说明口径不同（比如 miss 已经含了 hit），不许硬算
        4. 返回键固定五个：
           {"prompt_tokens", "completion_tokens", "cache_hit", "cache_miss", "cache_reported"}
        5. 不许修改入参 resp。

    ⚠️ 最容易错的两处
        · 把「服务端没报」写成 0 —— 报告里就变成「命中率 0%」，与「这个服务端不报」
          混成一件事，你会去优化一个根本不存在的缓存问题
        · 用 `usage.get("prompt_cache_hit_tokens", 0)` 兜底 —— 兜底把「缺字段」
          静默变成「命中 0」，和上面是同一个病
    """
    # ---- 1. 先确认「事实源」在不在 ----
    # 这一层的意义：usage 是唯一可信的账本。缺了就只能报错停下，
    # 绝不允许「拿估算值顶上」—— 一旦顶上来，后面所有对账都变成
    # 「估算 vs 估算」，偏差永远为 0，你就再也发现不了估算错了。
    if not isinstance(resp, dict):
        raise ValueError("服务端没报 usage：resp 不是 dict，无法记账")
    if "usage" not in resp or not isinstance(resp["usage"], dict):
        # 注意这里不用 `if not resp.get("usage")`：
        #   空 dict {} 也是假值，但它的含义是「服务端报了 usage，只是里面啥都没有」，
        #   属于「字段缺在半截」；而键根本不存在是「服务端没报」。
        #   两种情况的修法不同（前者查版本/参数，后者查是不是网关吞了字段），
        #   所以报错文案要分开，别用一句「不是 dict」糊过去。
        if "usage" not in resp:
            raise ValueError(
                "服务端没报 usage：响应里没有 usage 字段，不许用估算冒充事实"
            )
        raise ValueError("服务端没报 usage：usage 不是 dict，拿不到可信的 token 数")

    usage = resp["usage"]

    def _nonneg_int(name: str) -> int:
        """读一个「必须是真实非负整数」的字段。

        为什么单独抽出来：prompt/completion/cache 四个字段的校验逻辑一模一样，
        而它们全都不允许兜底 —— 任何一处用 .get(k, 0)，就会把「读错键名」
        变成「这一项是 0」，数字看着合理、账却长期少算，且不报错。
        """
        if name not in usage:
            raise ValueError(f"usage 缺少 {name}：缺字段就报错，不许补 0 继续算")
        value = usage[name]
        # bool 必须单独排除：Python 里 isinstance(True, int) 为 True，
        # 不排除的话 True 会被当成 1 悄悄记进账本。
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"usage.{name} 必须是 int，收到 {type(value).__name__}: {value!r}"
            )
        if value < 0:
            # 负数不可能是真实用量，说明上游解析错了（比如把 delta 当累计）。
            raise ValueError(f"usage.{name} 不能是负数，收到 {value}")
        return value

    prompt_tokens = _nonneg_int("prompt_tokens")
    completion_tokens = _nonneg_int("completion_tokens")

    # ---- 2. 缓存字段：三态，不许合并 ----
    # 缺失（None）与真实的 0 是两件不同的事：
    #   · None = 这个服务端/版本压根没报，命中多少【未知】
    #   · 0    = 服务端明确告诉你这次一个 token 都没命中，是【事实】
    # 合并成 0 的后果：报告里出现「命中率 0%」，你会去优化一个不存在的缓存问题，
    # 或者反过来断定「缓存对我们无效」，把真正的病因（易变内容写进了前缀）放过。
    # 所以这里用「键在不在」判断，而不是用值判断 —— 值可能是合法的 0。
    CACHE_HIT_KEY = "prompt_cache_hit_tokens"
    CACHE_MISS_KEY = "prompt_cache_miss_tokens"

    def _present(key: str) -> bool:
        """字段是否真的报了。

        显式传 null 也算没报：那是「服务端知道这个字段但这次没填」，
        信息量与缺键相同（都不知道命中多少），不该按 0 记账。
        """
        return key in usage and usage[key] is not None

    hit_reported = _present(CACHE_HIT_KEY)
    miss_reported = _present(CACHE_MISS_KEY)

    if hit_reported != miss_reported:
        # 半截数据（只给 hit 或只给 miss）。最容易被「顺手补个 0」放过：
        # 例如 prompt=500、hit=500，把 miss 补成 0 刚好凑成 500，
        # 看起来完全自洽，其实是凭空造了一个「100% 命中」的假结论。
        missing = CACHE_MISS_KEY if hit_reported else CACHE_HIT_KEY
        raise ValueError(
            f"缓存字段只报了一半，缺 {missing}：半截数据算不出命中率，不许补 0"
        )

    if not hit_reported:
        # 两个都没报：如实记成未知，cache_reported=False 是给下游的开关
        # （报表遇到 False 就整列标灰，而不是把 None 当 0 参与求和）。
        cache_hit: int | None = None
        cache_miss: int | None = None
        cache_reported = False
    else:
        cache_hit = _nonneg_int(CACHE_HIT_KEY)
        cache_miss = _nonneg_int(CACHE_MISS_KEY)
        # 对账：hit + miss 必须等于 prompt_tokens。不相等说明两边口径不同，
        # 常见的是 miss 已经【包含】了 hit（有些服务端的 miss 就是 prompt 总量减 0）。
        # 口径不同的两个数硬加起来算命中率，会得到一个永远小于 100% 的假比例，
        # 而且看起来很像真话 —— 所以宁可不给，交回调用方去查该服务端的定义。
        if cache_hit + cache_miss != prompt_tokens:
            raise ValueError(
                f"缓存口径对不上：hit({cache_hit}) + miss({cache_miss}) = "
                f"{cache_hit + cache_miss}，与 prompt_tokens({prompt_tokens}) 不等，"
                "两边口径不同，不许硬算命中率"
            )
        cache_reported = True

    # ---- 3. 返回固定五个键 ----
    # 键写死、不缺键，是为了让下游可以直接 u["cache_hit"] 而不必 .get：
    # 这里把「缺失」表达成 None，就不需要下游再猜「是没这个键，还是值为空」。
    # 全程只读 resp，没有写回任何一处（契约 5），调用方的原始响应还能继续用。
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cache_hit": cache_hit,
        "cache_miss": cache_miss,
        "cache_reported": cache_reported,
    }


def project_next_prompt(last: dict | None, pending_tokens: int) -> dict:
    """TODO C2：预测下一轮要发多少 —— 用加法，不是重新估算

    参数
        last            上一轮的 usage 记录（C1 的返回值，dict）；首轮传 None
        pending_tokens  这一轮要新增的量：新 user 输入 + 本轮工具结果（估算出来的）

    契约
        1. pending_tokens 必须是非负 int（非 bool），否则 ValueError。
        2. last 为 None → projected = pending_tokens，basis="estimate"。
           首轮没有事实可依，只能靠估算 —— 但这个「只能」必须在返回值里标出来，
           让调用方知道这一次的判断没有事实支撑。
        3. last 不是 None → projected = prompt_tokens + completion_tokens + pending_tokens，
           basis="usage"。
           为什么加 completion_tokens：模型这条回复也会进历史，下一轮要整段重发。
           W7 记过：一局 Agent 的钱在历史里，漏掉 730 就是每轮少算 730。
        4. last 是 dict 但缺键、或值不是 int → ValueError。
           不许用 .get(k, 0) 兜底：兜底会把「读错键名」变成「每轮少算 730」，
           而且永远不报错 —— 这类静默少算是本项目踩过最多次的坑。
        5. 返回 {"projected": int, "basis": "usage"|"estimate"}
        6. 不许修改入参。

    ⚠️ 最容易错的一处
        · 只加 pending，忘了 completion —— 数字看起来合理（都是几千），
          测不出错，但每一轮都少算一次输出，压到第 20 轮才发现一直晚半拍
    """
    # ---- 1. 先校验「这一轮新增量」 ----
    # pending_tokens 是估算出来的（新 user 输入 + 本轮工具结果），
    # 它是整个式子里唯一不精确的一项，但也不许是负数/布尔：
    # 负数会把 projected 算小 —— 方向正好是最危险的那一侧（该压的没压）。
    if isinstance(pending_tokens, bool) or not isinstance(pending_tokens, int):
        raise ValueError(
            f"pending_tokens 必须是 int，收到 {type(pending_tokens).__name__}"
        )
    if pending_tokens < 0:
        raise ValueError(f"pending_tokens 不能是负数，收到 {pending_tokens}")

    # ---- 2. 首轮：没有任何事实，只能估算，并且要【明说】 ----
    # 为什么不能悄悄返回：调用方拿到一个 900 和拿到一个「900（纯估算）」，
    # 该做的动作不一样 —— 前者可以直接判，后者应当把预算留得更保守。
    # basis 就是这个用途：把「这次判断有没有事实支撑」写进返回值，
    # 而不是留在作者脑子里。
    if last is None:
        return {"projected": pending_tokens, "basis": "estimate"}

    # ---- 3. 有上一轮的 usage：用加法，不重新估算 ----
    # 为什么不重新估算：重新估算等于把「已知的真实值」换成「未知的猜测值」，
    # 主动放弃了唯一的校准机会（demo ⑤ 那张表说明估算偏差方向都不固定）。
    # 加法里只有 pending 一项是估算，误差被压到最小。
    if not isinstance(last, dict):
        raise ValueError(
            f"last 必须是 C1 返回的 dict 或 None，收到 {type(last).__name__}"
        )

    def _field(name: str) -> int:
        """从 usage 记录里取一个必须存在的整数字段。

        这里刻意不用 last.get(name, 0)：
        键名写错（比如写成 completion_token）时，兜底会把它当成 0，
        projected 每轮少算一个输出量，数字仍然「看着合理」，永远不报错 ——
        这种静默少算要跑到十几轮才从现象上被怀疑，排查成本极高。
        """
        if name not in last:
            raise ValueError(
                f"last 缺少 {name}：不许 .get 兜底成 0，缺了就说明上游记录不完整"
            )
        value = last[name]
        # 同样排除 bool：True 是 int 的子类，混进来会被当成 1 加进账本。
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"last[{name!r}] 必须是 int，收到 {type(value).__name__}: {value!r}"
            )
        if value < 0:
            raise ValueError(f"last[{name!r}] 不能是负数，收到 {value}")
        return value

    prompt_tokens = _field("prompt_tokens")
    completion_tokens = _field("completion_tokens")

    # projected = 上次 prompt + 上次 completion + 本轮新增
    #   · prompt_tokens：服务端确认过的「上一次真正发出去多少」，
    #     它已经包含了 system + 全部历史 + 工具定义，比自己拼出来准得多。
    #   · completion_tokens：模型那条回复也会进历史，下一轮要整段重发。
    #     漏掉它 = 每轮少算一次输出（本项目 730 这个量级），
    #     而且少算是「恒定方向」的：越到后面差得越多，压到后期一直晚半拍。
    #   · pending_tokens：本轮新增（新 user 输入 + 工具结果），唯一的估算项。
    # 只读 last，没有写回（契约 6）；返回值也是新建的 dict。
    return {
        "projected": prompt_tokens + completion_tokens + pending_tokens,
        "basis": "usage",
    }


def decide_context_action(
    projected: int,
    *,
    budget_tokens: int,
    reserve_tokens: int = 0,
    post_compact_estimate: int | None = None,
) -> dict:
    """TODO C3：三出口判定 —— none / compact / impossible

    参数
        projected               C2 算出来的「下一轮预计要发多少 token」
        budget_tokens           窗口预算（服务端上限，不是你的心理值）
        reserve_tokens          预留给本轮输出的座位（默认 0，真实项目别给 0）
        post_compact_estimate   压缩之后预计还剩多少；不知道就传 None

    契约
        1. 参数校验：projected 非负 int；budget_tokens 正整数；reserve_tokens 非负 int；
           post_compact_estimate 为 None 或非负 int。全都排除 bool。
           reserve_tokens >= budget_tokens → ValueError（预算本身设错，不是数据问题）。
        2. usable = budget_tokens - reserve_tokens —— 你真正能拿来回放历史的座位。
        3. projected <= usable → action="none"。
           边界站在被保护对象更宽松的一侧：恰好等于 usable 算「装得下」，放行。
        4. 超了，且 post_compact_estimate 不是 None，且 post_compact_estimate <= usable
           → action="compact"。
        5. 超了，但压缩后仍然 > usable → action="impossible"。
           相同时：post_compact_estimate 是 None（你没有压缩后的估算）也算 impossible ——
           不知道压完多大就去压，等于花一次请求的钱赌它够用。不许赌，交回调用方。
        6. reason 是给人看的一句话，必须含具体数字（至少 projected 和 usable）。
           只有「超预算了」这种形容词的 reason 等于没写。
        7. 返回 {"action": str, "projected": int, "usable": int, "reason": str}

    ⚠️ 最容易错的两处
        · 忘了减 reserve —— 判定「不超」，但加上本轮输出就超了，下一轮必 400
        · impossible 当成异常抛出去 —— 它不是错误，是「函数不替调用方做决定」的
          正常返回值（W8 的 on_tool_error 也是同一套思路）
    """

    def _checked_int(name: str, value: object, *, minimum: int) -> int:
        """统一的整数参数校验。

        抽成一个函数的原因：四个参数犯的是同一类错（bool 混进 int、负数、
        类型不对），分开写四遍必然漏掉某一处 —— 而漏掉的通常是「看起来
        最不可能出错」的 reserve_tokens。
        minimum 传 0 表示允许 0，传 1 表示必须为正（budget_tokens 用）。
        """
        # bool 是 int 的子类：不排除的话 reserve_tokens=True 会被当成预留 1 个
        # token，budget_tokens=True 会被当成预算 1 —— 都是静默的荒谬值。
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"{name} 必须是 int，收到 {type(value).__name__}: {value!r}"
            )
        if value < minimum:
            kind = "正整数" if minimum == 1 else "非负整数"
            raise ValueError(f"{name} 必须是{kind}，收到 {value}")
        return value

    projected_n = _checked_int("projected", projected, minimum=0)
    budget_n = _checked_int("budget_tokens", budget_tokens, minimum=1)
    reserve_n = _checked_int("reserve_tokens", reserve_tokens, minimum=0)

    # post_compact_estimate 允许 None：None 的含义是「我不知道压完多大」，
    # 它是一个有信息量的取值，不是「没传参数」，所以不能兜底成 0
    # （兜底成 0 等于宣称「压完就空了、肯定装得下」，判定会永远偏向 compact）。
    if post_compact_estimate is None:
        post_n: int | None = None
    else:
        post_n = _checked_int("post_compact_estimate", post_compact_estimate, minimum=0)

    # reserve >= budget：可用座位 <= 0，任何请求都发不出去。
    # 这不是「数据超限」而是「配置写错了」，属于程序员的错，必须抛异常打断，
    # 不能混进 impossible —— 否则每次调用都返回 impossible，你会以为是
    # 上下文太大，实际是预算参数填反了。
    if reserve_n >= budget_n:
        raise ValueError(
            f"reserve_tokens({reserve_n}) 必须小于 budget_tokens({budget_n})："
            "预算本身设错了，不是上下文的问题"
        )

    # usable = 真正能用来回放历史的座位。
    # 必须减 reserve 的原因：窗口是「输入 + 输出」共用的。今天判的是输入装不
    # 装得下，但模型还要往同一个窗口里写回复；不给输出留位置，判「不超」发出去，
    # 生成到一半撞上上限 → 下一轮必 400（或者输出被截断，更难发现）。
    usable = budget_n - reserve_n

    if projected_n <= usable:
        # 边界取 <=：恰好等于 usable 是「装得下」，放行。
        # 写成 < 会把「刚好填满」判成超限，于是每轮都白压一次 ——
        # 这就是 Q5 说的抖动的一个来源，钱和摘要质量一起赔进去。
        # reason 必须带具体数字：只有「超预算了」这种形容词，
        # 事后翻日志的人无法判断差了多少、该调预算还是该改策略。
        return {
            "action": "none",
            "projected": projected_n,
            "usable": usable,
            "reason": (
                f"预计发 {projected_n} token ≤ 可用 {usable} token"
                f"（预算 {budget_n} − 预留 {reserve_n}），装得下，不动历史。"
            ),
        }

    if post_n is not None and post_n <= usable:
        # 超了，但已知「压完能装下」→ 才允许压。
        # 这里要求调用方【事先】给出压缩后的估算，意味着压缩是「算过才做」的
        # 动作，而不是「先压了再说」的反射。压缩后记得用压缩后的量重置 baseline，
        # 否则会每轮都判超（Q5）。
        return {
            "action": "compact",
            "projected": projected_n,
            "usable": usable,
            "reason": (
                f"预计发 {projected_n} token > 可用 {usable} token"
                f"（预算 {budget_n} − 预留 {reserve_n}），"
                f"压缩后预计 {post_n} token 可装入，执行压缩。"
            ),
        }

    # 剩下两种情况都走这里，合并成 impossible：
    #   a) 压完仍然 > usable —— 压缩救不了，是预算/策略的问题；
    #   b) post_compact_estimate 是 None —— 不知道压完多大。
    # 为什么 (b) 也算 impossible 而不是默认 compact：压缩是一次真实请求，
    # 要花钱、还会丢细节。不知道效果就去压，等于花一次钱赌它够用；
    # 赌输的结果是「钱花了、还是超、下一轮再压」，正是 Q5 的抖动。
    # 它是【正常返回值】而不是异常：抛出去会打断整个循环，而调用方本来就想
    # 拿到这个信号去走别的分支（改预算 / 换裁剪策略 / 先估后压），
    # 与 W8 的 on_tool_error 是同一套思路。
    if post_n is None:
        tail = (
            "且没有压缩后的估算（post_compact_estimate=None），"
            "不知道压完多大，不许花一次请求去赌。"
        )
    else:
        tail = f"且压缩后预计 {post_n} token 仍 > 可用 {usable} token，压缩也救不了。"
    return {
        "action": "impossible",
        "projected": projected_n,
        "usable": usable,
        "reason": (
            f"预计发 {projected_n} token > 可用 {usable} token"
            f"（预算 {budget_n} − 预留 {reserve_n}），" + tail + "请改预算或改策略。"
        ),
    }


# ---------------------------------------------------------------
# 检查器（已给好，不要改）
# ---------------------------------------------------------------

_FAILS: list[str] = []


def _fail(where: str, msg: str) -> None:
    _FAILS.append(f"[{where}] {msg}")


def _require(cond: object, where: str, msg: str) -> None:
    if not cond:
        _fail(where, msg)


def _fake_est(messages: list[dict]) -> int:
    """假估算：按字符数。用来证明 T1 用的是注入的 estimate，没有偷偷 import 别的。"""
    return sum(len(str(m.get("content", ""))) for m in messages)


def _check_t1() -> None:
    base = fixture_history(12)
    snapshot = deepcopy(base)

    # 1 正常裁剪
    try:
        out, rep = trim_history(
            base, budget_tokens=100000, keep_recent_turns=3, estimate=_fake_est
        )
    except NotImplementedError:
        raise
    except Exception as e:  # noqa: BLE001
        _fail("T1", f"正常输入不该抛异常，你抛了 {type(e).__name__}: {e}")
        return

    _require(
        rep.get("trimmed_turns") == 9,
        "T1",
        f"12 轮保 3 轮应裁 9 轮，你报 {rep.get('trimmed_turns')}",
    )
    _require(
        rep.get("kept_turns") == 3,
        "T1",
        f"kept_turns 应是 3，你报 {rep.get('kept_turns')}",
    )
    _require(rep.get("impossible") is False, "T1", "预算充裕时 impossible 必须是 False")
    _require(
        rep.get("tokens_after") == _fake_est(out),
        "T1",
        "tokens_after 必须用同一个 estimate 重算",
    )
    _require(rep.get("tokens_after", 10**9) <= 100000, "T1", "裁完必须落在预算内")

    _require(
        isinstance(out, list) and out and out[0].get("role") == "system",
        "T1",
        "system 必须留在 index 0",
    )
    _require(
        len(out) >= 2 and out[1].get("role") == "user",
        "T1",
        "标记消息应紧跟在 system 后，且 role=user",
    )
    _require(
        len(out) >= 2 and str(out[1].get("content", "")).startswith(TRIM_TAG),
        "T1",
        f"标记消息的 content 必须以 {TRIM_TAG} 开头",
    )
    _require(
        len(out) >= 2 and "9" in str(out[1].get("content", "")),
        "T1",
        "标记里必须写出「裁了几轮」，9 这个数字要出现",
    )

    # 2 保住的最后 3 轮必须逐字相同
    orig_turns = _turns(base)
    got_turns = _turns(out[2:])
    _require(
        len(got_turns) == 3, "T1", f"结果里应只剩 3 轮，你留了 {len(got_turns)} 轮"
    )
    if len(got_turns) == 3:
        for k in range(3):
            _require(
                got_turns[k] == orig_turns[-3 + k],
                "T1",
                f"第 {-3 + k} 轮不该被改动（保的是原文，不是改写过的东西）",
            )

    # 3 tool 配对不许断
    seen_calls: set[str] = set()
    for m in out:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                seen_calls.add(str(tc.get("id")))
        elif m.get("role") == "tool":
            cid = str(m.get("tool_call_id"))
            _require(
                cid in seen_calls,
                "T1",
                f"tool 消息 {cid} 前面没有对应的 assistant.tool_calls —— 服务端会 400",
            )
    _require(out[1].get("role") != "tool", "T1", "结果不能以 tool 消息开头（配对必断）")

    # 4 不改入参
    _require(base == snapshot, "T1", "修改了传入的 messages —— 裁剪是纯函数")

    # 5 预算不够 → impossible，不硬裁
    try:
        out2, rep2 = trim_history(
            base, budget_tokens=40, keep_recent_turns=3, estimate=_fake_est
        )
    except Exception as e:  # noqa: BLE001
        _fail(
            "T1",
            f"预算不够时不该抛异常（要报 impossible），你抛了 {type(e).__name__}: {e}",
        )
        out2, rep2 = None, {}
    if rep2:
        _require(
            rep2.get("impossible") is True,
            "T1",
            "保 3 轮都装不下时必须报 impossible=True",
        )
        _require(
            rep2.get("trimmed_turns") == 0,
            "T1",
            "impossible 时不许裁一半，trimmed_turns 应为 0",
        )
        _require(
            rep2.get("tokens_after") == rep2.get("tokens_before"),
            "T1",
            "impossible 时 tokens_after 必须等于 before",
        )
        _require(out2 == base, "T1", "impossible 时要返回原样（深拷贝），不能返回半截")
        _require(out2 is not base, "T1", "返回的应是深拷贝，不是同一个对象")

    # 6 边界：预算恰好等于用量
    probe, _ = trim_history(
        base, budget_tokens=100000, keep_recent_turns=3, estimate=_fake_est
    )
    need = _fake_est(probe)
    out3, rep3 = trim_history(
        base, budget_tokens=need, keep_recent_turns=3, estimate=_fake_est
    )
    _require(
        rep3.get("impossible") is False,
        "T1",
        f"预算恰好等于用量（{need}）时必须通过，别写成 > ",
    )
    out4, rep4 = trim_history(
        base, budget_tokens=need - 1, keep_recent_turns=3, estimate=_fake_est
    )
    _require(rep4.get("impossible") is True, "T1", "预算比用量少 1 时必须报 impossible")

    # 7 keep=0
    out5, rep5 = trim_history(
        base, budget_tokens=100000, keep_recent_turns=0, estimate=_fake_est
    )
    _require(
        rep5.get("trimmed_turns") == 12 and rep5.get("kept_turns") == 0,
        "T1",
        "keep=0 时应裁掉全部 12 轮",
    )
    _require(
        len(out5) == 2,
        "T1",
        f"keep=0 时结果应只有 system+标记 两条，你给了 {len(out5)} 条",
    )

    # 8 keep 超过总轮数 → 不裁、不插标记
    out6, rep6 = trim_history(
        base, budget_tokens=100000, keep_recent_turns=20, estimate=_fake_est
    )
    _require(rep6.get("trimmed_turns") == 0, "T1", "K 大于总轮数时不该裁")
    _require(len(out6) == len(base), "T1", "没裁的时候不要插标记消息")
    _require(
        rep6.get("tokens_after") == rep6.get("tokens_before"),
        "T1",
        "没裁时前后 token 必须相等",
    )

    # 9 参数非法
    for args, label in [
        (([], 1000, 1), "空 messages"),
        (([{"role": "user", "content": "hi"}], 1000, 1), "首条不是 system"),
        ((base, 0, 1), "budget=0"),
        ((base, -5, 1), "budget 负数"),
        ((base, 1000, -1), "keep 负数"),
    ]:
        try:
            trim_history(
                args[0],
                budget_tokens=args[1],
                keep_recent_turns=args[2],
                estimate=_fake_est,
            )
        except ValueError:
            pass
        except NotImplementedError:
            raise
        except Exception as e:  # noqa: BLE001
            _fail("T1", f"{label} 应抛 ValueError，你抛了 {type(e).__name__}")
        else:
            _fail("T1", f"{label} 应抛 ValueError，你没抛")

    # 10 estimate 必须是注入的那个
    out7, rep7 = trim_history(
        base, budget_tokens=600, keep_recent_turns=3, estimate=_fake_est
    )
    real_est = estimate_messages_tokens(deepcopy(base))
    _require(
        rep7.get("tokens_before") == _fake_est(base),
        "T1",
        f"tokens_before 用的是注入的 estimate（{_fake_est(base)}），不是 B1（{real_est}）",
    )


def _check_t2() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1 短内容不外置、不写盘
        try:
            r1 = externalize_tool_result("短内容", call_id="call_01", out_dir=root)
        except NotImplementedError:
            raise
        except Exception as e:  # noqa: BLE001
            _fail("T2", f"短内容不该抛异常，你抛了 {type(e).__name__}: {e}")
            r1 = {}
        if r1:
            _require(r1.get("externalized") is False, "T2", "短内容不该外置")
            _require(
                r1.get("content") == "短内容", "T2", "不外置时 content 必须原样返回"
            )
            _require(r1.get("path") is None, "T2", "不外置时 path 必须是 None")

        # 2 边界：恰好等于阈值不外置，多一个字符就外置
        #   用多行短内容做样本：引用里的预览只有 5 行，不会因为「单行太长」把引用撑爆
        t = 200
        body_eq = "行\n" * 100  # 200 字符、100 行
        r_eq = externalize_tool_result(
            body_eq, call_id="c_eq", out_dir=root, threshold_chars=t
        )
        _require(
            r_eq.get("externalized") is False,
            "T2",
            f"长度恰好等于阈值（{t}）时不该外置",
        )
        r_gt = externalize_tool_result(
            body_eq + "b", call_id="c_gt", out_dir=root, threshold_chars=t
        )
        _require(
            r_gt.get("externalized") is True, "T2", "长度超过阈值 1 个字符就要外置"
        )

        # 3 长内容：写盘 + 引用短 + 原文完整
        body = long_doc(3200)
        body_len = len(body)  # 算准，不要凭样本参数猜
        r2 = externalize_tool_result(
            body, call_id="call_07", out_dir=root, threshold_chars=500
        )
        _require(
            r2.get("externalized") is True, "T2", f"{body_len} 字符、阈值 500，必须外置"
        )
        p2 = r2.get("path")
        _require(
            bool(p2) and Path(str(p2)).exists(), "T2", "path 指向的文件必须真的存在"
        )
        if p2:
            _require(
                Path(str(p2)).read_text(encoding="utf-8") == body,
                "T2",
                "落盘内容必须与原文逐字一致",
            )
            _require(
                Path(str(p2)).name in str(r2.get("content")),
                "T2",
                "引用文本里要有文件名（不然模型不知道去哪读）",
            )
        _require(
            str(r2.get("chars")) == str(body_len),
            "T2",
            f"chars 应是 {body_len}，你给了 {r2.get('chars')}",
        )
        _require(
            str(body_len) in str(r2.get("content")), "T2", "引用文本里要写出总字符数"
        )
        _require(
            len(str(r2.get("content"))) < 500,
            "T2",
            f"引用文本必须短于阈值 500，你给了 {len(str(r2.get('content')))}",
        )
        first_line = body.splitlines()[0][:20]
        _require(
            first_line in str(r2.get("content")),
            "T2",
            "引用里要带前几行预览（模型靠它判断要不要去读全文）",
        )
        _require(
            str(r2.get("chars")) == str(len(body)),
            "T2",
            "chars 必须是字符数（不是字节数）",
        )

        # 3b 目录不存在要自己建
        deep = root / "nested" / "deep"
        r3b = externalize_tool_result(
            body, call_id="c_deep", out_dir=deep, threshold_chars=500
        )
        _require(
            r3b.get("externalized") is True and Path(str(r3b.get("path"))).exists(),
            "T2",
            "out_dir 不存在时要自己 mkdir(parents=True)",
        )

        # 4 call_id 带路径穿越 → 不能逃出 out_dir
        r3 = externalize_tool_result(
            body, call_id="../../etc/passwd", out_dir=root, threshold_chars=500
        )
        p3 = Path(str(r3.get("path")))
        _require(
            p3.parent.resolve() == root.resolve(),
            "T2",
            "call_id 里的 ../ 必须被净化，文件只能落在 out_dir 里",
        )
        _require(
            "/" not in p3.name and ".." not in p3.name,
            "T2",
            f"文件名里不许留路径分隔符：{p3.name}",
        )

        # 5 幂等：同一 call_id 两次只留一个文件
        before = sorted(x.name for x in root.glob("tool_*.txt"))
        externalize_tool_result(
            body, call_id="call_07", out_dir=root, threshold_chars=500
        )
        after = sorted(x.name for x in root.glob("tool_*.txt"))
        _require(
            before == after,
            "T2",
            f"同一 call_id 重写只能覆盖同一文件，现在是 {before} → {after}",
        )

        # 6 阈值太小 → 引用装不下，必须报错而不是返回没用的引用
        try:
            externalize_tool_result(
                body, call_id="c_small", out_dir=root, threshold_chars=20
            )
        except ValueError:
            pass
        except NotImplementedError:
            raise
        except Exception as e:  # noqa: BLE001
            _fail(
                "T2", f"阈值小到装不下引用时应抛 ValueError，你抛了 {type(e).__name__}"
            )
        else:
            _fail("T2", "阈值 20 时引用必然装不下，必须抛 ValueError")

        # 7 类型
        for bad, label in [((123,), "content 不是 str"), ((body,), "threshold 非 int")]:
            try:
                if label.startswith("content"):
                    externalize_tool_result(123, call_id="c", out_dir=root)
                else:
                    externalize_tool_result(
                        body, call_id="c", out_dir=root, threshold_chars="500"
                    )
            except ValueError:
                pass
            except NotImplementedError:
                raise
            except Exception as e:  # noqa: BLE001
                _fail("T2", f"{label} 应抛 ValueError，你抛了 {type(e).__name__}")
            else:
                _fail("T2", f"{label} 应抛 ValueError，你没抛")


def _check_t3() -> None:
    cases: list[tuple[str, list[str], str]] = [
        ("你是一名严格的资料校对员，只根据文档回答。", [], "干净的 system"),
        ("今天是 2026-11-30，请据此判断时效。", ["date"], "只有日期"),
        ("当前时间 09:30，请在回答里带上。", ["time"], "只有时刻"),
        ("会话开始于 2026-11-30 09:30。", ["date", "time"], "日期+时刻要报两条"),
        ("本次 session_id=abc123，请记住。", ["id"], "session id"),
        ("请求号 3f2a9c1e-77b4-4c2d-9a1f-5e6d7c8b9a0b。", ["uuid"], "uuid"),
        ("这是第3次尝试。#42 号任务。", ["counter", "counter"], "中文第N次 + #N"),
        ("模板：今天日期是 {today}。", ["placeholder"], "未填的占位符"),
        (
            "2026-11-30 09:30 第2次 task_id=T-77 {today}",
            ["date", "time", "counter", "id", "placeholder"],
            "混合",
        ),
        ("", [], "空串"),
    ]
    for text, want, label in cases:
        try:
            r = audit_cache_prefix(text)
        except NotImplementedError:
            raise
        except Exception as e:  # noqa: BLE001
            _fail("T3", f"{label} 不该抛异常，你抛了 {type(e).__name__}: {e}")
            continue
        got = [f.get("kind") for f in r.get("findings", [])]
        _require(got == want, "T3", f"{label}：期望 {want}，你给了 {got}")
        _require(
            r.get("stable") is (len(want) == 0),
            "T3",
            f"{label}：stable 只在 findings 为空时为 True",
        )
        for f in r.get("findings", []):
            ev = str(f.get("evidence") or "")
            _require(
                bool(ev) and ev in text,
                "T3",
                f"{label}：evidence 必须是原文片段，你给了 {ev!r}",
            )

    # 排序：混合用例里 pos 必须升序
    r = audit_cache_prefix("2026-11-30 09:30 第2次 task_id=T-77 {today}")
    poss = [f.get("pos") for f in r.get("findings", [])]
    _require(poss == sorted(poss), "T3", f"findings 必须按 pos 升序，你给了 {poss}")

    try:
        audit_cache_prefix(None)  # type: ignore[arg-type]
    except ValueError:
        pass
    except NotImplementedError:
        raise
    except Exception as e:  # noqa: BLE001
        _fail("T3", f"非 str 应抛 ValueError，你抛了 {type(e).__name__}")
    else:
        _fail("T3", "非 str 应抛 ValueError，你没抛")


def _has_num(text: object, n: int) -> bool:
    """reason 里是否出现了这个数字（允许 1,234 这种千分位写法）。"""
    s = str(text)
    return str(n) in s or f"{n:,}" in s


def _check_c1() -> None:
    # 1 正常：两个缓存字段都给，且 hit + miss 恰好等于 prompt
    resp = fake_usage_resp(
        prompt=10428, completion=730, cache_hit=8000, cache_miss=2428
    )
    snap = deepcopy(resp)
    try:
        u = read_usage(resp)
    except NotImplementedError:
        raise
    except Exception as e:  # noqa: BLE001
        _fail("C1", f"正常输入不该抛异常，你抛了 {type(e).__name__}: {e}")
        return
    if not isinstance(u, dict):
        _fail("C1", f"返回值必须是 dict，你给了 {type(u).__name__}")
        return

    _require(
        u.get("prompt_tokens") == 10428,
        "C1",
        f"prompt_tokens 应是 10428，你给了 {u.get('prompt_tokens')!r}",
    )
    _require(
        u.get("completion_tokens") == 730,
        "C1",
        f"completion_tokens 应是 730，你给了 {u.get('completion_tokens')!r}",
    )
    _require(
        u.get("cache_hit") == 8000,
        "C1",
        f"cache_hit 应是 8000，你给了 {u.get('cache_hit')!r}",
    )
    _require(
        u.get("cache_miss") == 2428,
        "C1",
        f"cache_miss 应是 2428，你给了 {u.get('cache_miss')!r}",
    )
    _require(
        u.get("cache_reported") is True,
        "C1",
        "两个缓存字段都在时 cache_reported 必须是 True",
    )
    _require(resp == snap, "C1", "不许修改入参 resp（检查器整份比对了）")

    # 2 服务端不报缓存字段：None，不是 0
    try:
        u2 = read_usage({"usage": {"prompt_tokens": 500, "completion_tokens": 30}})
    except NotImplementedError:
        raise
    except Exception as e:  # noqa: BLE001
        _fail(
            "C1", f"不报缓存字段是合法响应，不该抛异常，你抛了 {type(e).__name__}: {e}"
        )
        return
    _require(
        u2.get("cache_hit") is None,
        "C1",
        f"没报缓存字段时 cache_hit 必须是 None，你给了 {u2.get('cache_hit')!r}"
        "（写成 0 会让报告变成「命中率 0%」，与「这个服务端不报」混成一件事）",
    )
    _require(
        u2.get("cache_miss") is None,
        "C1",
        f"没报缓存字段时 cache_miss 必须是 None，你给了 {u2.get('cache_miss')!r}",
    )
    _require(
        u2.get("cache_reported") is False,
        "C1",
        "没报缓存字段时 cache_reported 必须是 False",
    )

    # 3 坏输入：每一种都必须抛 ValueError（静默放过 = 后面全算错还不报错）
    bad_cases: list[tuple[object, str]] = [
        (
            {
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 30,
                    "prompt_cache_hit_tokens": 500,
                }
            },
            "只给 hit 不给 miss（半截数据；若把 miss 补成 0 正好凑齐，最容易被放过）",
        ),
        (
            {
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 30,
                    "prompt_cache_hit_tokens": 400,
                    "prompt_cache_miss_tokens": 400,
                }
            },
            "hit+miss=800 与 prompt_tokens=500 不等",
        ),
        ({"usage": {"completion_tokens": 30}}, "缺 prompt_tokens"),
        (
            {"usage": {"prompt_tokens": True, "completion_tokens": 30}},
            "prompt_tokens 是 bool",
        ),
        (
            {"usage": {"prompt_tokens": -1, "completion_tokens": 30}},
            "prompt_tokens 是负数",
        ),
        ({"choices": []}, "响应里没有 usage 字段"),
        ("not a dict", "resp 根本不是 dict"),
    ]
    for payload, label in bad_cases:
        try:
            read_usage(payload)  # type: ignore[arg-type]
        except NotImplementedError:
            raise
        except ValueError:
            continue
        except Exception as e:  # noqa: BLE001
            _fail("C1", f"{label}：应抛 ValueError，你抛了 {type(e).__name__}: {e}")
        else:
            _fail("C1", f"{label}：应抛 ValueError，你没抛（静默放过了）")


def _check_c2() -> None:
    last = {
        "prompt_tokens": 10428,
        "completion_tokens": 730,
        "cache_hit": 8000,
        "cache_miss": 2428,
        "cache_reported": True,
    }
    snap = deepcopy(last)
    try:
        r = project_next_prompt(last, 500)
    except NotImplementedError:
        raise
    except Exception as e:  # noqa: BLE001
        _fail("C2", f"正常输入不该抛异常，你抛了 {type(e).__name__}: {e}")
        return
    if not isinstance(r, dict):
        _fail("C2", f"返回值必须是 dict，你给了 {type(r).__name__}")
        return

    _require(
        r.get("projected") == 11658,
        "C2",
        f"10428+730+500 应是 11658，你给了 {r.get('projected')!r}"
        "（只加 pending 得 10928 —— 漏了助手这条回复也要重发）",
    )
    _require(
        r.get("basis") == "usage",
        "C2",
        f"有上一次真实 usage 时 basis 必须是 usage，你给了 {r.get('basis')!r}",
    )
    _require(last == snap, "C2", "不许修改入参 last（检查器整份比对了）")

    # 首轮：没有事实可依，必须如实标成 estimate
    try:
        r0 = project_next_prompt(None, 900)
    except NotImplementedError:
        raise
    except Exception as e:  # noqa: BLE001
        _fail(
            "C2",
            f"last=None（首轮）是合法输入，不该抛异常，你抛了 {type(e).__name__}: {e}",
        )
    else:
        _require(
            r0.get("projected") == 900,
            "C2",
            f"首轮 projected 应等于 pending=900，你给了 {r0.get('projected')!r}",
        )
        _require(
            r0.get("basis") == "estimate",
            "C2",
            f"首轮 basis 必须是 estimate，你给了 {r0.get('basis')!r}（调用方有权知道这条判断没有事实支撑）",
        )

    bad_cases: list[tuple[tuple[object, object], str]] = [
        ((last, -1), "pending 是负数"),
        ((last, True), "pending 是 bool"),
        (
            ({"prompt_tokens": 1000}, 100),
            "last 缺 completion_tokens（不许 .get 兜底成 0）",
        ),
        (
            ({"prompt_tokens": "10428", "completion_tokens": 730}, 100),
            "prompt_tokens 是字符串",
        ),
    ]
    for args, label in bad_cases:
        try:
            project_next_prompt(args[0], args[1])  # type: ignore[arg-type]
        except NotImplementedError:
            raise
        except ValueError:
            continue
        except Exception as e:  # noqa: BLE001
            _fail("C2", f"{label}：应抛 ValueError，你抛了 {type(e).__name__}: {e}")
        else:
            _fail("C2", f"{label}：应抛 ValueError，你没抛（静默少算不报错，最难受）")

    # 显式验证「漏 completion」这条实现会被抓：10928 != 11658 已覆盖，这里只留个提示
    _require(
        project_next_prompt(last, 0).get("projected") == 11158,
        "C2",
        "pending=0 时 projected 应等于 prompt+completion=11158 —— 这一条专门抓「漏加完成量」",
    )


def _check_c3() -> None:
    # 1 常态：超了，压缩后装得下 → compact
    r = decide_context_action(
        11658, budget_tokens=12000, reserve_tokens=500, post_compact_estimate=3000
    )
    if not isinstance(r, dict):
        _fail("C3", f"返回值必须是 dict，你给了 {type(r).__name__}")
        return
    _require(
        r.get("action") == "compact",
        "C3",
        f"11658 > 可用 11500、压缩后 3000 装得下 → compact，你给了 {r.get('action')!r}",
    )
    _require(
        r.get("usable") == 11500,
        "C3",
        f"usable 应是 12000-500=11500，你给了 {r.get('usable')!r}（reserve 没减？）",
    )
    _require(
        r.get("projected") == 11658,
        "C3",
        f"projected 应原样带回 11658，你给了 {r.get('projected')!r}",
    )
    _require(
        _has_num(r.get("reason"), 11658) and _has_num(r.get("reason"), 11500),
        "C3",
        f"reason 必须含 projected 与 usable 两个数字，你给了 {r.get('reason')!r}（只有形容词等于没写）",
    )

    # 2 边界两侧：恰好等于 usable 放行，多 1 就要动
    rb1 = decide_context_action(
        11500, budget_tokens=12000, reserve_tokens=500, post_compact_estimate=3000
    )
    _require(
        rb1.get("action") == "none",
        "C3",
        f"projected 恰好等于 usable(11500) 是「装得下」，必须 none，你给了 {rb1.get('action')!r}（边界写成 >= 就错了）",
    )
    rb2 = decide_context_action(
        11501, budget_tokens=12000, reserve_tokens=500, post_compact_estimate=3000
    )
    _require(
        rb2.get("action") == "compact",
        "C3",
        f"11501 只多 1 个 token 就要压缩，你给了 {rb2.get('action')!r}",
    )

    # 3 压缩后仍超 → impossible（不是异常，是正常返回值）
    r4 = decide_context_action(
        11658, budget_tokens=12000, reserve_tokens=500, post_compact_estimate=11600
    )
    _require(
        r4.get("action") == "impossible",
        "C3",
        f"压缩后 11600 仍 > 11500 → impossible，你给了 {r4.get('action')!r}",
    )

    # 4 没给压缩后估算 → 不许赌
    r5 = decide_context_action(11658, budget_tokens=12000, reserve_tokens=500)
    _require(
        r5.get("action") == "impossible",
        "C3",
        f"没有 post_compact_estimate 时不许赌「压完就够」，应 impossible，你给了 {r5.get('action')!r}",
    )

    # 5 边界：压缩后恰好等于 usable → 还算装得下
    r6 = decide_context_action(
        11658, budget_tokens=12000, reserve_tokens=500, post_compact_estimate=11500
    )
    _require(
        r6.get("action") == "compact",
        "C3",
        f"压缩后恰好 11500 也算装得下 → compact，你给了 {r6.get('action')!r}",
    )

    # 6 reserve 必须真的生效：同一个 projected，reserve 0 放行、reserve 500 要压
    ra = decide_context_action(
        11800, budget_tokens=12000, reserve_tokens=0, post_compact_estimate=3000
    )
    rc = decide_context_action(
        11800, budget_tokens=12000, reserve_tokens=500, post_compact_estimate=3000
    )
    _require(
        ra.get("action") == "none",
        "C3",
        f"reserve=0 时 11800 <= 12000，应 none，你给了 {ra.get('action')!r}",
    )
    _require(
        rc.get("action") == "compact",
        "C3",
        f"reserve=500 时可用只有 11500，11800 就该压了，你给了 {rc.get('action')!r}（reserve 被忽略）",
    )

    # 7 坏参数
    bad_cases: list[tuple[dict, str]] = [
        ({"projected": -1, "budget_tokens": 1000}, "projected 是负数"),
        ({"projected": 100, "budget_tokens": 0}, "budget_tokens 是 0"),
        ({"projected": 100, "budget_tokens": True}, "budget_tokens 是 bool"),
        (
            {"projected": 100, "budget_tokens": 1000, "reserve_tokens": -5},
            "reserve 是负数",
        ),
        (
            {"projected": 100, "budget_tokens": 1000, "reserve_tokens": 1000},
            "reserve 吃满整个预算",
        ),
        (
            {"projected": 100, "budget_tokens": 1000, "post_compact_estimate": -5},
            "post_compact_estimate 是负数",
        ),
    ]
    for kwargs, label in bad_cases:
        try:
            decide_context_action(**kwargs)  # type: ignore[arg-type]
        except NotImplementedError:
            raise
        except ValueError:
            continue
        except Exception as e:  # noqa: BLE001
            _fail("C3", f"{label}：应抛 ValueError，你抛了 {type(e).__name__}: {e}")
        else:
            _fail("C3", f"{label}：应抛 ValueError，你没抛（静默放过）")


def _run_checks() -> int:
    todo = [
        ("T1", trim_history),
        ("T2", externalize_tool_result),
        ("T3", audit_cache_prefix),
        ("C1", read_usage),
        ("C2", project_next_prompt),
        ("C3", decide_context_action),
    ]
    done = 0
    for name, fn in todo:
        _FAILS.clear()
        try:
            if name == "T1":
                _check_t1()
            elif name == "T2":
                _check_t2()
            elif name == "T3":
                _check_t3()
            elif name == "C1":
                _check_c1()
            elif name == "C2":
                _check_c2()
            else:
                _check_c3()
        except NotImplementedError:
            print(f"  {name} ⏳ 未实现（NotImplementedError）")
            continue
        except Exception as e:  # noqa: BLE001
            print(f"  {name} ❌ 检查器被异常打断：{type(e).__name__}: {e}")
            continue
        if _FAILS:
            print(f"  {name} ❌")
            for f in _FAILS:
                print("     " + f)
        else:
            print(f"  {name} ✅")
            done += 1

    total = len(todo)
    print(f"\n结果：{done}/{total} 通过")
    if done < total:
        print("说明：⏳ 表示还没写；❌ 表示写了但契约没满足（看上面点名的行）")
        return 1
    print("自检全绿不等于学会 —— 文末 6 道题能答出来才算（--questions）")
    return 0


# ---------------------------------------------------------------
# demo（已给好，零成本）
# ---------------------------------------------------------------


def _dw(text: str) -> int:
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(text))


def _pad(text: object, width: int) -> str:
    s = str(text)
    return s + " " * max(0, width - _dw(s))


def _demo() -> int:
    print("=" * 78)
    print("① 裁剪：12 轮对话，预算收紧，看它保住了什么")
    print("=" * 78)
    base = fixture_history(12)
    print(
        f"{_pad('场景', 26)}{_pad('消息数', 10)}{_pad('估算值', 10)}{_pad('裁掉轮数', 12)}结论"
    )
    print("-" * 78)
    rows: list[tuple[str, int, int]] = [("预算充裕（保 3 轮）", 100000, 3)]
    try:
        probe, _ = trim_history(
            base, budget_tokens=100000, keep_recent_turns=3, estimate=_fake_est
        )
        need = _fake_est(probe)
        rows += [
            (f"预算恰好 {need}（保 3 轮）", need, 3),
            (f"预算少 1（{need - 1}）", need - 1, 3),
            ("保 0 轮（全裁）", 100000, 0),
        ]
    except NotImplementedError:
        rows += [
            ("预算很紧（保 3 轮）", 600, 3),
            ("预算极小（保 3 轮）", 40, 3),
            ("保 0 轮", 100000, 0),
        ]
    for label, budget, keep in rows:
        try:
            out, rep = trim_history(
                base, budget_tokens=budget, keep_recent_turns=keep, estimate=_fake_est
            )
            verdict = (
                "impossible（让调用方决定）"
                if rep.get("impossible")
                else f"裁 {rep.get('trimmed_turns')} 轮"
            )
            print(
                f"{_pad(label, 26)}{_pad(len(out), 10)}{_pad(rep.get('tokens_after'), 10)}{_pad(rep.get('trimmed_turns'), 12)}{verdict}"
            )
        except NotImplementedError:
            print(f"{_pad(label, 26)}—— T1 还没写，这格暂时是空的")
            break
        except Exception as e:  # noqa: BLE001
            print(f"{_pad(label, 26)}异常 {type(e).__name__}: {e}")
    print(
        "\n读法：第 2 行是边界 —— 预算恰好等于用量要放行（写成 >= 就错了）；第 3 行只少 1，就得报 impossible。"
    )

    print()
    print("=" * 78)
    print("② 外置：3200 字符的工具结果，阈值 500")
    print("=" * 78)
    with tempfile.TemporaryDirectory() as td:
        try:
            body = long_doc(3200)
            r = externalize_tool_result(
                body, call_id="call_07", out_dir=Path(td), threshold_chars=500
            )
            print(
                f"外置：{r.get('externalized')}｜落盘：{Path(str(r.get('path'))).name if r.get('path') else '—'}"
            )
            print(
                f"原文 {len(body)} 字符 → 上下文里只剩 {len(str(r.get('content')))} 字符"
            )
            print("引用长这样：")
            print("-" * 78)
            print(r.get("content"))
        except NotImplementedError:
            print("—— T2 还没写，这格暂时是空的")
        except Exception as e:  # noqa: BLE001
            print(f"异常 {type(e).__name__}: {e}")

    print()
    print("=" * 78)
    print("③ 缓存体检：三种 system 写法，哪种会让命中率归零")
    print("=" * 78)
    samples = [
        (
            "稳定写法",
            "你是一名严格的资料校对员，只根据文档回答，找不到信息就回答【未找到】。",
        ),
        ("带日期", "今天是 2026-11-30。你是一名严格的资料校对员，只根据文档回答。"),
        (
            "带时间+ID",
            "服务启动于 2026-11-30 09:30，trace_id=7f3a-11c2。你是资料校对员。",
        ),
    ]
    print(f"{_pad('写法', 18)}{_pad('stable', 10)}命中风险（kind@pos）")
    print("-" * 78)
    for label, text in samples:
        try:
            r = audit_cache_prefix(text)
            hits = (
                ", ".join(
                    f"{f.get('kind')}@{f.get('pos')}" for f in r.get("findings", [])
                )
                or "—"
            )
            print(f"{_pad(label, 18)}{_pad(r.get('stable'), 10)}{hits}")
        except NotImplementedError:
            print(f"{_pad(label, 18)}—— T3 还没写（加分项，可以留到明晚）")
            break
    print()
    print("读法：stable=False 的那几行，system 每轮都不一样 → 缓存单元永远匹配不上。")
    print("     注意第 2、3 行：只是插了一句话，整个前缀单元就换了哈希。")

    print()
    print("=" * 78)
    print("④ 用真实 usage 触发（Day2）：同一套预算，五种局面")
    print("=" * 78)
    budget, reserve = 12000, 500
    last_usage = {
        "prompt_tokens": 10428,
        "completion_tokens": 730,
        "cache_hit": 8000,
        "cache_miss": 2428,
        "cache_reported": True,
    }
    rows2: list[tuple[str, dict | None, int, int, int, int | None]] = [
        ("首轮（还没有 usage）", None, 900, budget, reserve, 3000),
        ("多轮常态（工具结果小）", last_usage, 200, budget, reserve, 3000),
        ("工具返回突然变大", last_usage, 900, budget, reserve, 3000),
        ("预算本身设小了", last_usage, 900, 6000, reserve, 7000),
        ("边界：恰好填满", last_usage, 342, budget, reserve, 3000),
    ]
    print(
        f"{_pad('场景', 24)}{_pad('预测', 8)}{_pad('依据', 10)}{_pad('可用', 8)}{_pad('压缩后', 8)}结论"
    )
    print("-" * 78)
    for label, last, pending, bud, res, post in rows2:
        try:
            p = project_next_prompt(last, pending)
            d = decide_context_action(
                p["projected"],
                budget_tokens=bud,
                reserve_tokens=res,
                post_compact_estimate=post,
            )
            print(
                f"{_pad(label, 24)}{_pad(p['projected'], 8)}{_pad(p['basis'], 10)}"
                f"{_pad(d['usable'], 8)}{_pad(post, 8)}{d['action']}"
            )
        except NotImplementedError:
            print(f"{_pad(label, 24)}—— C2/C3 还没写，这格暂时是空的")
            break
        except Exception as e:  # noqa: BLE001
            print(f"{_pad(label, 24)}异常 {type(e).__name__}: {e}")
    print()
    print("读法：第 1 行 basis=estimate（首轮只能靠估算，要如实标出来）；")
    print("     第 2、3 行只差 pending，结论就翻面 —— 而 pending 往往是工具返回，")
    print("     它在你发请求【之前】就已经产生了，所以判定必须提前做，不能等 400。")
    print(
        "     第 4 行 impossible 不是错误：压缩也救不了，交回调用方去改预算或改策略。"
    )
    print("     第 5 行是边界：10428+730+342 恰好等于可用 11500 → 放行。")

    print()
    print("=" * 78)
    print("⑤ 对账：按字符估算 vs 服务端真实 usage（为什么估算只能预警）")
    print("=" * 78)
    print(
        f"{_pad('内容类型', 18)}{_pad('估算', 8)}{_pad('真实', 8)}{_pad('偏差', 10)}方向"
    )
    print("-" * 78)
    total_est = total_act = 0
    max_under = 0.0
    for row in ESTIMATE_VS_ACTUAL:
        est, act = row["estimate"], row["actual"]
        total_est += est
        total_act += act
        delta = (act - est) / act * 100 if act else 0.0
        max_under = max(max_under, (act - est) / act if act else 0.0)
        tip = "低估（危险）" if act > est else "高估（浪费）"
        print(
            f"{_pad(row['label'], 18)}{_pad(est, 8)}{_pad(act, 8)}{_pad(f'{delta:+.1f}%', 10)}{tip}"
        )
    print("-" * 78)
    print(
        f"{_pad('合计', 18)}{_pad(total_est, 8)}{_pad(total_act, 8)}"
        f"{_pad(f'{(total_act - total_est) / total_act * 100:+.1f}%', 10)}总比"
    )
    print()
    print(
        "读法：三项高估、两项低估 —— 偏差方向不一致，所以「乘一个固定系数」也救不了。"
    )
    print(
        f"     最大低估 {max_under * 100:.1f}%：意思是这一次你以为还有余量，实际已经超了；"
    )
    print("     而它不报错，只是答得差一点 —— 这就是 Day1 讲的「安静地变小」。")
    print(
        "     结论：估算用来【提前预警】，usage 用来【记账和校正】；触发压缩看 usage。"
    )
    return 0


# ---------------------------------------------------------------
# preflight 与 --real
# ---------------------------------------------------------------


def _preflight(need: list[str]) -> None:
    missing = []
    for name in need:
        try:
            if name == "T1":
                trim_history(
                    fixture_history(2), budget_tokens=100000, keep_recent_turns=1
                )
            elif name == "T2":
                with tempfile.TemporaryDirectory() as td:
                    externalize_tool_result(
                        "x" * 10, call_id="c", out_dir=Path(td), threshold_chars=5
                    )
            elif name == "T3":
                audit_cache_prefix("hi")
            elif name == "C1":
                read_usage(fake_usage_resp())
            elif name == "C2":
                project_next_prompt(None, 100)
            else:
                decide_context_action(100, budget_tokens=1000)
        except NotImplementedError:
            missing.append(name)
        except Exception:  # noqa: BLE001
            pass
    if callable(estimate_messages_tokens) is False:
        print("✗ W5 的 B1（estimate_messages_tokens）不可用，先回去把它写完")
        raise SystemExit(2)
    if missing:
        print("✗ 还有未完成的 TODO：" + " / ".join(missing))
        print(
            "  Day1 顺序 T1 → T2（T3 加分）；Day2 顺序 C1 → C2 → C3。"
            "空着就跑 demo，等于看别人做菜。"
        )
        raise SystemExit(2)


def _usage_line(tag: str, raw: dict) -> str:
    hit = raw.get("prompt_cache_hit_tokens")
    miss = raw.get("prompt_cache_miss_tokens")
    if hit is None and miss is None:
        keys = ", ".join(sorted(raw.keys())) or "（空）"
        return f"{tag}｜usage 里没有缓存字段，实际键：{keys}"
    return f"{tag}｜cache_hit={hit} cache_miss={miss}"


def _run_real(limit: int, sleep_s: float) -> int:
    """缓存实验：同一段长前缀连发 3 次，第 4 次在最前面插一行时间戳。

    预期（官方文档口径，不是保证）：
        第 1 次 miss（缓存还没建）
        第 2 次可能仍 miss（单元在请求边界/公共前缀检测时才持久化）
        第 3 次命中
        第 4 次（前缀插了时间戳）hit 应回到 0
    best-effort，不保证 100% 命中。跑之前先 --limit 1 看接线。
    """
    _preflight(["T1", "T2"])
    from w5_budget_skeleton import PRICE_IN_PER_M, PRICE_OUT_PER_M, call_llm

    price_in = PRICE_IN_PER_M or 0.0
    price_out = PRICE_OUT_PER_M or 0.0
    print(f"=== 缓存实验：{limit} 次同前缀 + 1 次篡改前缀 ===")
    print(
        f"单价（元/百万 token）：in={price_in} out={price_out}｜先跑 --limit 1 验接线\n"
    )

    sys_prompt = (
        "你是一名严格的资料校对员。只根据给出的文档回答，找不到就回答【未找到】。"
    )
    doc = long_doc(1400)
    q = "用一句话概括这份文档的主题，不要超过 20 字。"
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": doc + "\n\n" + q},
    ]

    din = dout = 0
    for i in range(1, limit + 1):
        resp = call_llm(msgs)
        raw = resp.get("raw_usage") or {}
        din += resp["usage"]["in"]
        dout += resp["usage"]["out"]
        print(_usage_line(f"第{i}次 同前缀（输入 {resp['usage']['in']} token）", raw))
        if i < limit and sleep_s > 0:
            import time

            time.sleep(sleep_s)

    tampered = [
        {"role": "system", "content": "【服务启动于 2026-11-30 09:30】" + sys_prompt},
        msgs[1],
    ]
    resp = call_llm(tampered)
    raw = resp.get("raw_usage") or {}
    din += resp["usage"]["in"]
    dout += resp["usage"]["out"]
    print(_usage_line("最后一次 前缀插了时间戳", raw))

    cost = din / 1_000_000 * price_in + dout / 1_000_000 * price_out
    print(f"\n合计 in={din} out={dout}｜约 ¥{cost:.6f}")
    print("\n怎么读：")
    print("  · 前几次 hit=0 是正常的 —— 单元要等请求边界/公共前缀检测才持久化")
    print("  · 最后一次 hit 回到 0，就是「前缀一改，全部失效」的实证")
    print(
        "  · 若第 3 次仍 0 命中：等 60 秒再跑一次；仍 0 就记为「本次未命中」（best-effort）"
    )
    return 0


# ---------------------------------------------------------------
# 文末 6 题
# ---------------------------------------------------------------

QUESTIONS = """\
Q1 · 你的 Agent 跑到第 25 轮报 400「context length exceeded」。请说出三处最可能膨胀的地方，
     并说明：如果它没报 400 而是「安静地变小了」，你会在哪个阶段发现？
     （提示：窗口爆掉有三种死法，其中两种不抛异常）

     答：
     · 三处膨胀：① 工具结果越滚越大（读文件 / grep / 网页正文原样进上下文）；
         ② 每轮都在追加 assistant 回复 + 新一轮 user，历史只增不减；
         ③ 重复塞入的稳定内容（system、few-shot、同一份文档被反复贴）。
       · 三种死法：a) 直接 400（最便宜，立刻发现）；b) 服务端/框架静默截断
         （最贵：模型看不到被截掉的部分，答得头头是道但基于残缺信息）；
         c) 但 c) 用账本发现不了：预算没超、消息不缺，tokens_after 一切正常。
         只能靠评测——同一个问题，把关键事实分别放在开头 / 中间 / 结尾各跑一遍，
         比答对率；中间那组明显掉下去，就是中了。报障时表现为「料都给了，它却答得不对」。
       · 「安静地变小」在哪发现：在你自己的【估算 + 报告】这一层 ——
         tokens_before/tokens_after 与 trimmed_turns 落日志，并断言
         tokens_after <= budget；没有这条度量，就只能等用户投诉答非所问。


Q2 · 你把「今天是 2026-11-30」写进 system prompt 第一行。请说明：
     ① 缓存会发生什么；② 代价怎么算（给出算式，不要求精确到分）；
     ③ 正确的做法是什么（这句话该放哪）。

     答：
     ① 缓存：日期在 system 第一行，等于整个前缀单元每轮都换哈希。
          缓存匹配的是「完整匹配一个已持久化的前缀单元」，不是模糊相似，
          所以从第一个字符起就不同 → 命中率归零，每次都按 miss 全价计费。
       ② 代价算式（示意）：
          每轮多花 ≈ 前缀token × 单价in × (1 − 命中折扣)
          例：前缀 8000 token、单价 2 元/百万、命中价 0.2 元/百万
            每轮多花 = 8000/1e6 × (2 − 0.2) ≈ ¥0.0144
            一天 2000 轮 ≈ ¥28.8；而且它把「本来能命中的长前缀」一起废掉，
            放大倍数 = 前缀长度，不是那一句话的长度。
       ③ 正确做法：system 只放【不随时间变】的规则与角色。日期/时间/ID 这类
          易变信息放到 user 消息里（或作为最后一条 user 的前缀），
          实在需要「今天几号」就在请求时注入到 user 段，system 一字不动。


Q3 · 你的裁剪实现「保最近 3 轮」。某轮里有 5 个 tool_calls。请解释：
     ① 为什么不能按消息条数裁；② 切断之后服务端会怎么反应；
     ③ 你那一条标记消息为什么必须用 role="user" 而不是写进 system。

     答：
     ① 不能按条数裁：一条 user 之后可能跟着 assistant.tool_calls + 多条 tool
          结果，条数切分点会落在「tool_calls 已发出、tool 结果还没跟上」的中间，
          语义上这一轮被撕成两半。
       ② 服务端反应：tool 消息的 tool_call_id 找不到对应的 assistant.tool_calls
          （或反之），请求被判定为非法消息序列 → 400 invalid_request。
          这时代码往往以为是「长度超了」，实际是「配对断了」，排查方向会被带偏。
       ③ 标记必须 role="user"：system 属于前缀缓存单元的一部分，往里加东西
          等于每轮改前缀（同 Q2），命中率归零；而 user 消息位于可变区，
          加一条不影响前缀。另外标记写在 user 位也符合对话语义 ——
          它是"对模型说的一句话"，不是系统设定。


Q4 · 你的循环只用估算触发压缩，第 12 轮开始 400。请说明：
     ① 「估算偏低」为什么会让触发晚一轮（不是「晚一点」，是整一轮）；
     ② 晚一轮的代价具体落在哪一步（先说清那时候上下文里已经多了什么）；
     ③ 你会给预算留多少 reserve，依据是什么。

     答：
     ·晚一轮的机制：估算在第 N 轮开头算「现在大概多少」，可压缩的对象是
         「已经进历史的东西」；你估算偏低 20%，第 N 轮判定为「还装得下」，
         于是真的发了请求，而这一轮里工具返回可能又吃进几千字符 ——
         等第 N+1 轮再看，历史已经超了一整轮的量，不是在临界点上差一点。
     ·代价落在哪：前提是第 N 轮的工具结果已经写进历史、并且已花过一次请求费。
         这时你要么丢结果（丢掉的是当前任务最需要的那段），要么带着超长上下文发出去
         （400 或被服务端截断）—— 两种都是「已经付了钱再犯错」。
     ·reserve 依据：不是拍一个 500。它至少覆盖「本轮输出上限」+「下一轮最可能出现的
         单个工具返回」。输出上限看模型的 max_tokens；工具返回看你的阈值
         （今天 T2 的 TOOL_RESULT_LIMIT）。两个都能查到，就不要猜。


Q5 · 你按今天的判据（§6.6）加了压缩。第一次压完，第 2 轮又压、第 3 轮还压。
     请说明：① 机制原因是什么（提示：看你压缩后用的 baseline 是哪一份）；
     ② 钱上会发生什么（给出方向和一个算式）；③ 质量上会发生什么；
     ④ 代码里加哪两个字段就能一眼看出这是抖动而不是正常压缩。

     答：
     机制：压缩后没有重置 baseline —— 还在用「压缩前那次请求」的 prompt_tokens
         去比预算。而那个数本来就超，所以下一轮判定必然又是「超」，于是再压一次。
         正确做法：压缩完成后，用压缩后的真实（或压缩后重新估算的）量当新 baseline。
       · 钱：每次压缩是一次完整请求，输入约等于当前历史。10 轮压 5 次 ≈ 多花 5 次
         「几千 token 输入 + 摘要输出」的钱；粗算式：5 × (历史 token/1e6 × in 单价)。
         更要紧的是它把「一次性的救急」变成了「每轮固定成本」。
       · 质量：摘要的摘要 —— 每压一次都在丢细节，第三层摘要基本只剩「用户问过一些
         关于笔记的问题」这种废话，硬约束（不能用某方案、必须给数字）最先丢。
       · 两个字段：compactions（累计次数）与 last_compact_turn（上次压缩发生在第几轮）。
         连续两轮 compactions 都 +1 就是抖动，应当直接报警，而不是继续压


Q6 · 有人把 usage 里的「cache_hit 没报」写成 0。
     请说明：① 这与「报了 0 命中」的区别；② 举一个会被这个错误带偏的判断；
     ③ 你会用什么类型/约定来避免它。


     答：
     区别：「没报」= 这个服务端/这个版本没有这个字段，你不知道命中多少；
         「报了 0」= 服务端明确告诉你这次一个 token 都没命中。前者信息缺失，后者是事实。
       · 会被带偏的判断：你会得出「缓存对我们完全无效，别折腾了」这种结论，
         从而把「易变内容放进前缀」的问题放过；或者反过来在报告里写「命中率 0%」，
         老板拿着这个数字去和别家对比，方向全错。
       · 类型约定：用 None 表示缺失、0 表示真实的零，绝不合并；再加一个
         cache_reported 布尔量，让调用方一眼看出「这条记录的缓存字段能不能用」。
         这也是今天 C1 要求返回五个键的原因。

--------------------------------------------------------------------
答题要点（先自己写完再往下看，这几条是「答到了没有」的判据）
--------------------------------------------------------------------
Q1 要点
  · 三处膨胀：① 工具结果越滚越大（读文件 / grep / 网页正文原样进上下文）；
    ② 每轮都在追加 assistant 回复 + 新一轮 user，历史只增不减；
    ③ 重复塞入的稳定内容（system、few-shot、同一份文档被反复贴）。
  · 三种死法（按代价排，只有第一种会喊）：
    a) 直接 400 context length —— 便宜，立刻发现；
    b) 静默截断 —— 请求成功、回答也像样，但前提被悄悄剪掉了，可能一周后复盘才发现；
    c) lost in the middle —— 全都装下了、一条也没丢、也不报错，但中间那段注意力薄弱，
       表现为准确率莫名下降。没有任何信号，只有评测能发现。
    （注：11-30 的第一版要点把「裁剪切断 tool 配对」写成第三种死法，那是错的 ——
     它只是另一个 bug，虽然也报 400，但原因不是长度。真正的第三种是 lost in the middle。）
  · 「安静地变小」在哪发现：在你自己的【估算 + 报告】这一层 ——
    tokens_before/tokens_after 与 trimmed_turns 落日志，并断言
    tokens_after <= budget；没有这条度量，就只能等用户投诉答非所问。
    更根本的一条：只有评测集能发现 lost in the middle（W20–W22 的活）。

Q2 要点
  ① 缓存：日期在 system 第一行，等于整个前缀单元每轮都换哈希。
     缓存匹配的是「完整匹配一个已持久化的前缀单元」，不是模糊相似，
     所以从第一个字符起就不同 → 命中率归零，每次都按 miss 全价计费。
  ② 代价算式（示意）：
     每轮多花 ≈ 前缀token × 单价in × (1 − 命中折扣)
     例：前缀 8000 token、单价 2 元/百万、命中价 0.2 元/百万
       每轮多花 = 8000/1e6 × (2 − 0.2) ≈ ¥0.0144
       一天 2000 轮 ≈ ¥28.8；而且它把「本来能命中的长前缀」一起废掉，
       放大倍数 = 前缀长度，不是那一句话的长度。
  ③ 正确做法：system 只放【不随时间变】的规则与角色。日期/时间/ID 这类
     易变信息放到 user 消息里（或作为最后一条 user 的前缀），
     实在需要「今天几号」就在请求时注入到 user 段，system 一字不动。

Q3 要点
  ① 不能按条数裁：一条 user 之后可能跟着 assistant.tool_calls + 多条 tool
     结果，条数切分点会落在「tool_calls 已发出、tool 结果还没跟上」的中间，
     语义上这一轮被撕成两半。
  ② 服务端反应：tool 消息的 tool_call_id 找不到对应的 assistant.tool_calls
     （或反之），请求被判定为非法消息序列 → 400 invalid_request。
     这时代码往往以为是「长度超了」，实际是「配对断了」，排查方向会被带偏。
  ③ 标记必须 role="user"：system 属于前缀缓存单元的一部分，往里加东西
     等于每轮改前缀（同 Q2），命中率归零；而 user 消息位于可变区，
     加一条不影响前缀。另外标记写在 user 位也符合对话语义 ——
     它是"对模型说的一句话"，不是系统设定。

Q4 要点
  · 晚一轮的机制：估算在第 N 轮开头算「现在大概多少」，可压缩的对象是
    「已经进历史的东西」；你估算偏低 20%，第 N 轮判定为「还装得下」，
    于是真的发了请求，而这一轮里工具返回可能又吃进几千字符 ——
    等第 N+1 轮再看，历史已经超了一整轮的量，不是在临界点上差一点。
  · 代价落在哪：前提是第 N 轮的工具结果已经写进历史、并且已花过一次请求费。
    这时你要么丢结果（丢掉的是当前任务最需要的那段），要么带着超长上下文发出去
    （400 或被服务端截断）—— 两种都是「已经付了钱再犯错」。
  · reserve 依据：不是拍一个 500。它至少覆盖「本轮输出上限」+「下一轮最可能出现的
    单个工具返回」。输出上限看模型的 max_tokens；工具返回看你的阈值
    （今天 T2 的 TOOL_RESULT_LIMIT）。两个都能查到，就不要猜。

Q5 要点
  · 机制：压缩后没有重置 baseline —— 还在用「压缩前那次请求」的 prompt_tokens
    去比预算。而那个数本来就超，所以下一轮判定必然又是「超」，于是再压一次。
    正确做法：压缩完成后，用压缩后的真实（或压缩后重新估算的）量当新 baseline。
  · 钱：每次压缩是一次完整请求，输入约等于当前历史。10 轮压 5 次 ≈ 多花 5 次
    「几千 token 输入 + 摘要输出」的钱；粗算式：5 × (历史 token/1e6 × in 单价)。
    更要紧的是它把「一次性的救急」变成了「每轮固定成本」。
  · 质量：摘要的摘要 —— 每压一次都在丢细节，第三层摘要基本只剩「用户问过一些
    关于笔记的问题」这种废话，硬约束（不能用某方案、必须给数字）最先丢。
  · 两个字段：compactions（累计次数）与 last_compact_turn（上次压缩发生在第几轮）。
    连续两轮 compactions 都 +1 就是抖动，应当直接报警，而不是继续压。

Q6 要点
  · 区别：「没报」= 这个服务端/这个版本没有这个字段，你不知道命中多少；
    「报了 0」= 服务端明确告诉你这次一个 token 都没命中。前者信息缺失，后者是事实。
  · 会被带偏的判断：你会得出「缓存对我们完全无效，别折腾了」这种结论，
    从而把「易变内容放进前缀」的问题放过；或者反过来在报告里写「命中率 0%」，
    老板拿着这个数字去和别家对比，方向全错。
  · 类型约定：用 None 表示缺失、0 表示真实的零，绝不合并；再加一个
    cache_reported 布尔量，让调用方一眼看出「这条记录的缓存字段能不能用」。
    这也是今天 C1 要求返回五个键的原因。
"""


def _show_questions() -> None:
    print(QUESTIONS)
    print(
        "答完写在 W9-今日任务-1201.md 的验收区（Q1–Q3 已在 1130 答过，今天补 Q4–Q6）。"
        "答不出就回读 W9-阅读清单：Q1–Q3 → §2.1/§2.3/§2.6，Q4–Q6 → §6.2–§6.7。"
    )


# ---------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(
        description="W9 · 上下文工程（Day1 裁剪/外置/体检 + Day2 用真实 usage 触发）"
    )
    ap.add_argument("--demo", action="store_true", help="五张表（零成本）")
    ap.add_argument("--questions", action="store_true", help="只看文末 6 道题")
    ap.add_argument(
        "--real", action="store_true", help="缓存实验（花钱，先 --limit 1）"
    )
    ap.add_argument("--limit", type=int, default=3, help="同前缀请求次数，默认 3")
    ap.add_argument(
        "--sleep", type=float, default=5.0, help="每次之间等几秒（缓存构建需要几秒）"
    )
    args = ap.parse_args()

    if args.questions:
        _show_questions()
        return 0
    if args.demo:
        _preflight(["T1", "T2"])
        return _demo()
    if args.real:
        return _run_real(max(1, args.limit), args.sleep)

    print("=== W9 自检（零成本，不联网）===")
    print("    Day1：T1/T2（T3 加分）｜Day2：C1/C2/C3\n")
    rc = _run_checks()
    if rc != 0:
        print("\n下一步：.venv/bin/python w9_context_skeleton.py --demo 看目标长什么样")
    return rc


if __name__ == "__main__":
    sys.exit(main())
