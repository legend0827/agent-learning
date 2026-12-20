# -*- coding: utf-8 -*-
"""W11 · 跨会话记忆（无答案骨架）：Day1 定形状 / 写入 / 取用，Day2 落盘与并发

十周下来你手里有什么：
    W7   一个自己写的循环（四个出口 / 两把尺子）
    W8   循环加固（三闸 / 六类失败）
    W9   上下文预算（压缩 / 裁剪 / 缓存）
    W10  能力从哪来（MCP，server 是你自己写的）

这些都只活在一次 run 里。今天开的那件事，是让第二个 run 知道第一个 run 发生过什么。

一句话：Agent 本身无状态。所谓「记忆」不是模型的本事，是你代码里的两段：
    存到某处  +  需要时取出来塞回上下文。
今天不碰向量库，也不碰框架 —— 只用 JSON 文件 + 字符重合度，先把「写什么、写不写、
取哪几条、怎么塞」这四件事用断言钉死。

Day1（12-14）写四个（M1–M3 必修，M4 加分）：
    M1 make_record(cand)                 一条候选 → 一条记录（id 稳定 / 空与规则外的拒绝）
    M2 decide_write(rec, existing)       写不写 + 为什么（四类拒绝，顺序有讲究）
    M3 select_memories(recs, scope, q)   按作用域取 + 打分 + 预算内裁剪
    M4 render_memory_block(selected)     加分：拼成 system prompt 里那一段

Day2（12-15）在同一个文件上扩三个（M5–M6 必修，M7 加分）：
    M5 commit_records(path, records)     锁内「读最新库 → decide_write → 原子写回」
    M6 merge_stores(left, right)          两份库合并（id 去重 / 同 id 异文报错 / 确定排序）
    M7 prune_store(path)                  加分：锁内删过期记录，返回被删 id

为什么今天不 import 前几天的骨架：
    记忆是独立子系统，不认 HTTP、不认 MCP、不认循环。接进 p1_v01 是 Day5 的事。
    唯一的外部依赖是标准库（fcntl / threading / subprocess / tempfile），自检零依赖、零网络。

成本：无参自检 / --demo / --questions 全程 0 元（假模型，不联网）。
     --real --limit 1 会真调一次 DeepSeek，量级 ¥0.002–0.005，等 M1–M3 写完再跑。

运行（无参 = 自检，本文件没有 --check）：
    cd /Users/kevin/agent-learning/agent-learning
    .venv/bin/python w11_memory_skeleton.py                # 自检，M1–M7 共 90+ 条断言
    .venv/bin/python w11_memory_skeleton.py --demo          # 七张表（表⑤–⑦ 是 Day2）
    .venv/bin/python w11_memory_skeleton.py --questions     # Q1–Q6，答案写在文末 ANSWERS
    .venv/bin/python w11_memory_skeleton.py --real --limit 1  # 真跑一局（花钱，最后跑）

规矩：不许改断言去迁就实现。红的那条要么是代码错，要么是契约没读清，两种情况都不是改断言。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

# ===============================================================
# 一、常量：先把口径钉死，别边写边算
# ===============================================================

#: 今天所有「多久以前」都相对这个时刻。不用 datetime.now()：
#: 断言里一旦有真实时钟，同一条用例今天绿明天红，你会以为是代码坏了。
FIXED_NOW = "2026-12-14T20:00:00"

#: 一条记忆值不值得进库的最低门槛（token 数，_tokens 粗估）。
#: 8 token 大约是 16 个汉字。低于它的多半是「好的」「收到」「继续」——
#: 这类东西进库只会占预算，取出来是噪音。
MIN_TOKENS = 8

#: 各类型的保质期（天）。None = 不过期。
#: 语义记忆（事实/偏好）可以一直留着；情景记忆（某次交互）过期就是垃圾。
TTL_DAYS: dict[str, int | None] = {"semantic": None, "episodic": 30}

#: 合法类型。注意 procedural（怎么做事的规则）不在里面 —— 原因见 M1 契约第 3 条。
KINDS = ("semantic", "episodic")

#: 今天取记忆的 token 预算。真实场景这个数是 W9 那套 usable 里切出来的一块，
#: 不是整个窗口：记忆抢走的预算，就是本轮历史能用的预算。
MEMORY_BUDGET_TOKENS = 240

#: 默认作用域：谁的记忆。跨用户不隔离，就是把 A 的偏好塞进 B 的 prompt。
DEFAULT_SCOPE = "kevin"

#: 单价（元 / 百万 token），沿用 W4 那张快照，别在这里改成猜的数。
PRICE_IN_PER_M = 1.0
PRICE_OUT_PER_M = 4.0

#: DeepSeek 现役模型名。deepseek-chat / deepseek-reasoner 已经下线，别再写。
MODEL = "deepseek-flash"


# ===============================================================
# 二、给好的工具函数（这些不用你写，读懂就行）
# ===============================================================


def _tokens(text: str) -> int:
    """粗估 token 数：2 个字符 ≈ 1 token。

    真值要用 W5 那个估算器，但这里只做「预算裁不裁得下」的判断，
    粗估够了。粗估的后果是你会少数 10–20%，所以 M3 的断言用的是
    【不超过预算】，而不是【刚好塞满】。
    """
    return max(1, math.ceil(len(text) / 2))


def _bigrams(text: str) -> set[str]:
    """相邻两字一组。中文没空格，按字切比分词稳。"""
    cleaned = "".join(ch for ch in text if not ch.isspace())
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _similar(a: str, b: str) -> float:
    """字符二元组的 Jaccard 重合度，0.0–1.0。

    这是最土的相似度，够今天用。W12 会把它换成 embedding ——
    换的时候你会想留一个「分数一样的排序怎么办」的答案，今天就把这件事想清楚。
    """
    ba, bb = _bigrams(a), _bigrams(b)
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba | bb)


def _age_days(created_at: str, now: str) -> float:
    """从 created_at 到 now 过了多少天（可为负，负数按 0 处理）。"""
    try:
        a = datetime.fromisoformat(created_at)
        b = datetime.fromisoformat(now)
    except ValueError:
        return 0.0
    return max(0.0, (b - a).total_seconds() / 86400.0)


def _recency(created_at: str, now: str = FIXED_NOW) -> float:
    """新近度，0.0–1.0。14 天减半，60 天后基本归零。

    为什么要它：相关性一样的两条记忆，新的那条更可能仍然成立。
    但它只是 0.4 的权重，压不过相关性 —— 这个配比是 M3 的判据，别改。
    """
    return 1.0 / (1.0 + _age_days(created_at, now) / 14.0)


def _days_ago(days: float, now: str = FIXED_NOW) -> str:
    """造一个「days 天前」的时间串，样本数据用它，免得手算日期。"""
    return (datetime.fromisoformat(now) - timedelta(days=days)).isoformat(timespec="seconds")


def load_store(path: str | Path) -> list[dict]:
    """读记忆库。文件不存在 = 空库（第一次跑就是这种状态，不是错）。"""
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else []


def save_store(path: str | Path, records: Iterable[dict]) -> None:
    """写记忆库：先写临时文件再 os.replace。

    直接 open(path, "w") 写到一半崩了，库里就是半个 JSON ——
    下次启动 load_store 抛 JSONDecodeError，整库作废。
    这条在 W4 的批量脚本里踩过一次，这次别再踩。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(list(records), fh, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


@contextmanager
def store_lock(path: str | Path):
    """Day2 的工具：把「读库 → 判定 → 写库」整段包成一段独占区。

        with store_lock(path):
            recs = load_store(path)     # 进锁之后再读，读到的才是「最新库」
            ...
            save_store(path, recs)      # 出锁之前写完

    三个要点（读正文 §3.2 之前先看这里）：
      1. 锁的是 <store>.lock 这个单独的文件，不是库文件本身。
         库文件每写一次会被 os.replace 换掉 inode；锁挂在旧 inode 上，
         下一个会话锁的是新 inode —— 两把锁互不相识，等于没锁。
      2. fcntl.flock 是跨进程的文件锁：别的进程（别的终端、别的脚本）打开同一个
         .lock 文件再来 flock，会被挡在 LOCK_EX 那一行，直到这边退出 with。
         它不是线程锁，也挡不住「不 flock 的写者」—— 建议锁，靠大家自觉。
      3. 退出 with（正常返回或抛异常）都会 UNLOCK + close。
         所以临界区里抛异常，锁会释放、库文件也还没被碰过 —— 异常不会留下半个库。
    """
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


# ===============================================================
# 三、样本数据：一次会话结束时，模型提出来 12 条「值得记住的」
# ===============================================================
#
# 真实情况下这些是模型用结构化输出吐出来的（W4 学的那个），
# 现在直接写成常量，好让自检可重复。
# 注意它们故意脏：有太短的、有该归到规则里的、有别的用户的、有重复的。

CANDIDATES: list[dict] = [
    {"text": "好的，收到", "kind": "semantic", "scope": "kevin", "source": "s-1213"},
    {
        "text": "  用户是金融产品经理，\n带 9 人团队，目标是成都的 FDE / 技术型 AI Agent PM  ",
        "kind": "semantic",
        "scope": "kevin",
        "source": "s-1213",
    },
    {
        "text": "用户要求所有周报先给结论再给过程，篇幅不超过一页",
        "kind": "semantic",
        "scope": "kevin",
        "source": "s-1213",
    },
    {
        "text": "写报告时先查数据再做分析，不要先写结论",
        "kind": "procedural",
        "scope": "kevin",
        "source": "s-1213",
    },
    {
        "text": "12-13 那局 Agent 用 MCP 三个工具跑完 3 轮就 stop 了，成本 ¥0.0239",
        "kind": "episodic",
        "scope": "kevin",
        "source": "s-1213",
    },
    {
        "text": "用户在学上下文工程，卡在「压缩后仍然装不下」这一步",
        "kind": "episodic",
        "scope": "kevin",
        "source": "s-1213",
    },
    {
        "text": "用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key",
        "kind": "semantic",
        "scope": "kevin",
        "source": "s-1213",
    },
    {
        "text": "今天下午三点开会讨论兴业三期的验收口径",
        "kind": "episodic",
        "scope": "kevin",
        "source": "s-1213",
    },
    {
        "text": "用户喜欢表格优先、编号清晰的中文输出",
        "kind": "semantic",
        "scope": "kevin",
        "source": "s-1213",
    },
    {
        "text": "同事罗芳负责兴业三期，杨江华负责 B 类产品",
        "kind": "semantic",
        "scope": "kevin",
        "source": "s-1213",
    },
    {
        # 别的用户/别的场景的记忆。混进来会污染 prompt，M3 必须挡住。
        "text": "客户偏好先看风险提示再看收益测算，报告要留审计痕迹",
        "kind": "semantic",
        "scope": "xy-bank",
        "source": "s-1210",
    },
    {
        "text": "用户的 Python 底子薄，讲 class / 实例 / self 要多举例子",
        "kind": "semantic",
        "scope": "kevin",
        "source": "s-1213",
    },
]

#: 库里已经有的记录（M2 判重用它）。注意 contains 三种容易混的情况：
#:   ① 同一件事（重复）    ② 同一句话但在别人的作用域下（不是重复）
#:   ③ 同一句话但太久以前（过期）
EXISTING: list[dict] = [
    {
        "id": "kevin:semantic:dup-0001",
        "text": "用户是金融产品经理，带 9 人团队，目标是成都的 FDE / 技术型 AI Agent PM",
        "kind": "semantic",
        "scope": "kevin",
        "source": "s-1201",
        "created_at": _days_ago(3),
        "tokens": _tokens("用户是金融产品经理，带 9 人团队，目标是成都的 FDE / 技术型 AI Agent PM"),
    },
    {
        "id": "kevin:semantic:dup-0002",
        "text": "用户喜欢表格优先、编号清晰的中文输出",
        "kind": "semantic",
        "scope": "kevin",
        "source": "s-1201",
        "created_at": _days_ago(5),
        "tokens": _tokens("用户喜欢表格优先、编号清晰的中文输出"),
    },
    {
        "id": "kevin:episodic:old-0003",
        "text": "用户上次问的是异步并发怎么测加速比",
        "kind": "episodic",
        "scope": "kevin",
        "source": "s-1105",
        "created_at": _days_ago(40),
        "tokens": _tokens("用户上次问的是异步并发怎么测加速比"),
    },
    {
        "id": "xy-bank:semantic:oth-0004",
        "text": "客户偏好先看风险提示再看收益测算，报告要留审计痕迹",
        "kind": "semantic",
        "scope": "xy-bank",
        "source": "s-1210",
        "created_at": _days_ago(4),
        "tokens": _tokens("客户偏好先看风险提示再看收益测算，报告要留审计痕迹"),
    },
]

#: 今天要回答的问题。取记忆时的 query 就是它 ——
#: 取什么，取决于你打算拿它干什么；没有 query 的检索等于全量塞。
QUERY = "上次我们聊了什么？我最近在学什么？"


# ===============================================================
# 四、M1 · make_record：一条候选 → 一条记录
# ===============================================================


def make_record(cand: dict, now: str = FIXED_NOW) -> dict:
    """把一次会话提炼出的一条候选，变成能进库的记录。

    契约（六条，按顺序读）：
      1. text 归一化：去首尾空白 + 内部连续空白（含换行）压成一个空格。
         不归一化的话，同一句话换个缩进就是两条记录，去重永远失效。
      2. tokens = _tokens(归一化后的 text)。别自己数，用上面那个函数。
      3. kind 只收 "semantic" / "episodic"。
         收到 "procedural" 必须抛 ValueError，消息里要能看出「这条属于规则不属于记忆」。
         理由：程序记忆（怎么做事的步骤）改起来应该改 prompt 或代码，
         放在记忆库里下次会话被取出来，你会以为是模型自己学会了。
      4. 其它 kind、空文本（归一化后为空）一律 ValueError。
      5. id 必须稳定：同 scope + 同 kind + 同 text → 每次调用得到同一个 id；
         不同 scope（哪怕 text 一样）→ 不同 id。
         id 是去重的唯一凭据，也是日志里那行的主语 —— 用随机 uuid 就等于没有 id。
      6. 记录形状固定七个键，不多不少：
         {"id", "text", "kind", "scope", "source", "created_at", "tokens"}
         created_at 用 now 的 ISO 串；source 原样带过来（缺了给 "unknown"）。

    不许修改传进来的 cand。

    返回：一条记录（dict）。
    """
    # ---- 契约 1：归一化 -------------------------------------------------
    # str.split() 不带参数时按「任意连续空白」切，天然完成「去首尾 + 内部压一个空格」。
    # 这一步必须在算 tokens / 算 id 之前做完，否则同一句话换个缩进就是两条记录。
    text = " ".join(str(cand.get("text", "")).split())

    # ---- 契约 3 / 4：类型闸门（先判类型，再判空，顺序不影响断言）---------
    kind = cand.get("kind")
    if kind == "procedural":
        # 程序记忆是「怎么做事」，该进 prompt 或代码。存进记忆库会被检索回来，
        # 让你误以为模型自己学会了某条流程 —— 这类东西属于规则，不属于记忆。
        raise ValueError("procedural 属于规则（应写进 prompt/代码），不属于记忆，拒绝入库")
    if kind not in KINDS:
        raise ValueError(f"未知 kind={kind!r}，只接受 {KINDS}")
    if not text:
        # 归一化后为空 = 没有信息量，进库只会稀释预算。
        raise ValueError("text 为空（归一化后无内容），拒绝入库")

    # ---- 契约 5：稳定 id -------------------------------------------------
    # 身份 = 作用域 + 类型 + 正文。用哈希而不是 uuid/自增：同一条内容任何时刻
    # 算出来都是同一个 id，decide_write 才能靠 id 去重，日志里也能回溯。
    digest = hashlib.sha1(f"{cand.get('scope')}\x1f{kind}\x1f{text}".encode("utf-8")).hexdigest()[:12]
    rec_id = f"{cand.get('scope')}:{kind}:{digest}"

    # ---- 契约 2 / 6：固定七键，created_at 用传入的 now，source 缺省 unknown --
    return {
        "id": rec_id,
        "text": text,
        "kind": kind,
        "scope": cand.get("scope"),
        "source": cand.get("source") or "unknown",
        "created_at": now,
        "tokens": _tokens(text),
    }


# ===============================================================
# 五、M2 · decide_write：写不写，以及为什么
# ===============================================================


def decide_write(rec: dict, existing: list[dict], now: str = FIXED_NOW) -> dict:
    """一条记录该不该进库。

    契约（四条判据 + 一条顺序要求）：
      1. too_short：rec["tokens"] < MIN_TOKENS 就不写。理由：太短的进库是噪音，
         而且这类候选最多，先砍掉最省事。
      2. expired：按 kind 查 TTL_DAYS，age > TTL 就不写（None = 不过期）。
         过期的记忆不许留着，否则「上次聊了什么」会答出三个月前的事。
      3. duplicate：命中任一条件就算重复，不写 ——
         ① existing 里有 id 相同的记录；
         ② existing 里有同 scope、同 kind、且 _similar(text, other["text"]) >= 0.9 的记录。
         换句话说的同一件事，不该存两遍；但换了作用域（别人/别的场景）就不是重复。
      4. 都通过 → 写。

    顺序有讲究，从「最便宜且后面依赖它」到「最贵」：
        too_short → expired → duplicate → ok
      顺序反了会有两个后果，都是断言会抓的：
        · 空/太短的候选也会跑去比相似度，短文本之间相似度虚高，会被记成 duplicate，
          审计日志里就看不出「我们每天在扔掉多少废话」；
        · 过期且重复的那条会被记成 duplicate，你就永远不知道库里有东西在腐烂。

    返回：{"write": bool, "reason": str}，reason 只能是
          "ok" / "too_short" / "expired" / "duplicate" 之一。

    不许修改 existing（也不许往里 append —— 调用方负责落库）。
    """
    # 判定顺序：too_short → expired → duplicate → ok
    # 从「最便宜」到「最贵」。顺序反了不会让 write 判错，但会让 reason 说谎，
    # 审计日志就看不出「每天在扔多少废话」「库里有没有东西在腐烂」。

    # ---- 判据 1：太短 ---------------------------------------------------
    # tokens 已在 M1 按归一化后的 text 算好，这里只做比较，不重算。
    if rec.get("tokens", 0) < MIN_TOKENS:
        return {"write": False, "reason": "too_short"}

    # ---- 判据 2：过期 ---------------------------------------------------
    # TTL_DAYS[kind] 为 None 表示不过期（semantic 就是这样）；
    # 用 `ttl is not None` 而不是 `if ttl`，否则 ttl=0 会被当成不过期。
    kind = str(rec.get("kind", ""))
    ttl = TTL_DAYS.get(kind)
    if ttl is not None and _age_days(rec.get("created_at", now), now) > ttl:
        return {"write": False, "reason": "expired"}

    # ---- 判据 3：重复 ---------------------------------------------------
    # ① id 相同：M1 的 id 由 scope+kind+text 决定，同 id 就是同一句话；
    # ② 同 scope + 同 kind + 相似度 ≥0.9：换个说法的同一件事。
    # 加了 scope/kind 条件，才不会出现「A 的偏好把 B 的同样一句话判成重复」。
    for other in existing:
        if other.get("id") == rec.get("id"):
            return {"write": False, "reason": "duplicate"}
        if (
            other.get("scope") == rec.get("scope")
            and other.get("kind") == rec.get("kind")
            and _similar(rec.get("text", ""), other.get("text", "")) >= 0.9
        ):
            return {"write": False, "reason": "duplicate"}

    # ---- 判据 4：都通过才写。落库由调用方负责，这里不碰 existing ----------
    return {"write": True, "reason": "ok"}


# ===============================================================
# 六、M3 · select_memories：取哪几条，取多少
# ===============================================================


def select_memories(
    records: list[dict],
    scope: str,
    query: str,
    budget_tokens: int = MEMORY_BUDGET_TOKENS,
    now: str = FIXED_NOW,
) -> dict:
    """新会话开始时，把相关的记忆挑出来。

    契约（六条）：
      1. 作用域隔离：只考虑 scope 相同的记录。不匹配的进 dropped，reason = "other_scope"。
         这条是安全红线，不是优化项：别人的记忆进了这轮的 prompt，模型会拿它当事实用。
      2. 打分：score = 0.6 * _similar(query, text) + 0.4 * _recency(created_at, now)。
         相关性压过新近度 —— 这是有意的：问「我最近在学什么」，三个月前那条
         「在学上下文工程」比昨天的「下午三点开会」有用得多。
      3. 排序：score 降序；score 相同按 created_at 降序；再相同按 id 升序。
         写清楚 tie-break 是因为 dict / set 的顺序不是你能依赖的东西 ——
         同一份数据两次运行给出两个顺序，日志就不可比了。
      4. 预算：按上面的顺序遍历，装得下就收，装不下记 dropped，reason = "over_budget"，
         然后继续看下一条（后面的短记录仍可能进来）。
         注意：不许为了让预算塞满而把后面的短记录提前 —— 顺序是判据，不是装箱问题。
      5. used_tokens = 选中记录的 tokens 之和（不是 budget，也不是估算）。
      6. 不许修改入参 records（也不许原地 sort 它）。

    返回：{"selected": [{"id","text","kind","created_at","score","tokens"}, ...],
           "dropped":  [{"id","reason"}, ...],
           "used_tokens": int}
    selected 里要保持排序后的相对顺序。
    """
    selected: list[dict] = []
    dropped: list[dict] = []
    used_tokens = 0

    # ---- 契约 1：作用域隔离（安全红线，不是优化项）---------------------
    # 先把不属于自己的记录全部摘出去，后面根本不给它们打分的机会。
    # 一旦别人的记忆进了这轮 prompt，模型会把它当事实用。
    in_scope: list[dict] = []
    for rec in records:
        if rec.get("scope") == scope:
            in_scope.append(rec)
        else:
            dropped.append({"id": rec.get("id"), "reason": "other_scope"})

    # ---- 契约 2：打分 ---------------------------------------------------
    # 相关性 0.6 压过新近度 0.4：问「最近在学什么」时，
    # 三个月前那条「在学上下文工程」比昨天那条「下午三点开会」有用。
    scored: list[dict] = []
    for rec in in_scope:
        score = 0.6 * _similar(query, rec.get("text", "")) + 0.4 * _recency(rec.get("created_at", ""), now)
        # 重新构造 dict 而不是在 rec 上加字段：契约第 6 条要求不许改入参。
        scored.append(
            {
                "id": rec.get("id"),
                "text": rec.get("text", ""),
                "kind": rec.get("kind"),
                "created_at": rec.get("created_at", ""),
                "score": score,
                "tokens": rec.get("tokens", 0),
            }
        )

    # ---- 契约 3：排序（三级 tie-break，保证两次运行顺序一致）-------------
    # 利用 sorted 的稳定性，从最低优先级的键排起：id 升序 → created_at 降序 → score 降序。
    scored.sort(key=lambda row: str(row["id"]))
    scored.sort(key=lambda row: str(row["created_at"]), reverse=True)
    scored.sort(key=lambda row: row["score"], reverse=True)

    # ---- 契约 4：预算内裁剪 ---------------------------------------------
    # 按排好的顺序贪心装填：装不下只丢这一条，继续看后面的（短记录仍可能进来）。
    # 不能为了「塞满预算」把后面的提前 —— 顺序是判据，不是装箱问题。
    for row in scored:
        if used_tokens + row["tokens"] <= budget_tokens:
            selected.append(row)
            used_tokens += row["tokens"]
        else:
            dropped.append({"id": row["id"], "reason": "over_budget"})

    # ---- 契约 5：used_tokens 是选中记录 tokens 之和，不是预算 ------------
    return {"selected": selected, "dropped": dropped, "used_tokens": used_tokens}


# ===============================================================
# 七、M4 · render_memory_block（加分）
# ===============================================================


def render_memory_block(selected: list[dict]) -> str:
    """把选中的记忆拼成 system prompt 里的一段文字。

    契约（五条）：
      1. selected 为空 → 返回空串 ""。不许返回一个只有标题的空块 ——
         system prompt 里出现「## 记忆」下面什么都没有，模型会去猜你的意图。
      2. 第一行是硬规则，必须同时包含「可能过期」和「以当前输入为准」两个短语。
         这一行是今天最便宜的一条工程实践：记忆是历史，历史会过期；
         不写这句，模型会把三周前的偏好当今天的命令执行。
      3. 每条记忆一行，格式 `- [kind · 日期] 正文`（日期取 created_at 的 YYYY-MM-DD）。
      4. 不许把记录直接 json.dumps 进去：行里不能出现 `{"`。
         一条记忆 40 个 token，序列化完 90 个，预算全花在括号和引号上。
      5. 不许修改入参。

    返回：一段字符串（末尾带一个换行，方便拼接）。
    """
    # ---- 契约 1：空就不出块 ---------------------------------------------
    # 只留一个「## 记忆」标题的空块最坏：模型会去猜你要它干什么。
    if not selected:
        return ""

    # ---- 契约 2：第一行硬规则 -------------------------------------------
    # 今天最便宜的一条工程实践：记忆是历史，历史会过期。
    # 不写这句，模型会把三周前的偏好当今天的命令执行。
    lines = ["以下是关于用户的长期记忆，可能过期、可能不准；与当前输入冲突时，以当前输入为准。"]

    # ---- 契约 3 / 4：一条一行，纯文本，不做 JSON 序列化 ------------------
    # 一条记忆 40 token，json.dumps 完 90 token，预算全花在括号和引号上。
    for row in selected:
        # created_at 形如 2026-12-14T20:00:00，取前 10 位就是 YYYY-MM-DD。
        date = str(row.get("created_at", ""))[:10]
        lines.append(f"- [{row.get('kind')} · {date}] {row.get('text', '')}")

    # ---- 契约 5：只读入参，末尾补一个换行方便拼接 ------------------------
    return "\n".join(lines) + "\n"


# ===============================================================
# 八、Day2：落盘与并发（M5–M7）
# ===============================================================
#
# Day1 的 load_store / save_store 已经给了：一个负责读，一个负责「写临时文件再 os.replace」。
# 但那一份库只活在一个会话里。真实的库总有第二个写者：
#   两个会话同时写同一份 JSON → 谁的后一次 save 覆盖谁 → 丢的那条连异常都没有。
# 今天只回答三个问题：
#   M5  一次写入怎么做到「锁内读最新库 → 判重 → 原子写回」
#   M6  两份库（换机器 / 分作用域存）怎么合成一份
#   M7  过期清理怎么落成一刀（加分）


def commit_records(path: str | Path, records: list[dict], now: str = FIXED_NOW) -> dict:
    """把一批记录合并进库（并发安全）。

    契约（七条）：
      1. 整个「读库 → 判重 → 追加 → 写库」必须在同一个 `with store_lock(path):` 里。
         先 load_store 再进锁、或者只锁住 save_store 那一行，都还是丢更新 ——
         检查器里 6 个线程 + 3 个进程会同时往上写，丢一条就红。
      2. 读库必须发生在锁内，并且重新 `load_store(path)`：不许用调用方手里的旧快照，
         也不许在模块里缓存一份库（缓存和磁盘不一致的那一刻，判重就是对着空气判）。
      3. 按传入顺序逐条判：对「锁内刚读到的库 + 本批已经写进去的记录」调用
         `decide_write(rec, current, now)`。
           write=True  → 追加到库尾，把 rec["id"] 记进 written；
           write=False → 不追加，把 `{"id": rec["id"], "reason": reason}` 记进 skipped。
         （判据一条不用重写：Day1 的 M2 就是这本人，只是这次库是真的。）
      4. 落库用 `save_store(path, merged)`（原子写已经给好了，别自己 open(path, "w")）。
         一条都没新增时可以跳过写盘，也可以照写，结果都是原内容。
      5. 返回正好三个键：
         {"written": [按追加顺序的 id],
          "skipped": [按传入顺序的 {"id", "reason"}],
          "total": 写完后的库内条数}
         total 是锁里算出来的最终条数，不是 len(existing) + len(written) 拍脑袋。
      6. 锁必须在返回或抛异常之前释放（用 with 就不会漏）；
         判重中途抛异常时，库文件必须还是调用前的旧内容（别写了一半再炸）。
      7. 不许修改入参 records（也不要往其中的 dict 上加字段）。

    返回：{"written": list[str], "skipped": list[dict], "total": int}
    """
    # 契约 1：读-判-写整段都在锁里。
    # 只锁 save_store 那一行等于没锁：读发生在锁外，拿到的已经是旧快照，
    # 后面判重判的是空气，写回去还是覆盖别人（丢更新）。
    with store_lock(path):
        # 契约 2：进锁之后重新读库。不用调用方手里的旧 list，也不做模块级缓存 ——
        # 缓存和磁盘不一致的那一刻，decide_write 就是对着空气判重。
        merged = load_store(path)
        written: list[str] = []
        skipped: list[dict] = []

        # 契约 3：按传入顺序逐条判。merged 一边长一边判，
        # 于是「同一批里第 2 遍出现的同一条」也会被自己刚写进去的那条判成 duplicate。
        for rec in records:
            verdict = decide_write(rec, merged, now)
            if verdict.get("write"):
                merged.append(rec)  # 只追加引用，不往 rec 上加字段（契约 7）
                written.append(rec["id"])
            else:
                skipped.append({"id": rec["id"], "reason": verdict.get("reason")})

        # 契约 4：原子写复用 save_store。一条都没新增就不碰磁盘，
        # 少一次无意义的写盘，也少一次被并发读到的机会。
        if written:
            save_store(path, merged)

        # 契约 5：total 取锁内算出的最终条数，不是 len(旧库) + len(written) 拍脑袋。
        # 契约 6：用 with，异常照常往外抛但锁一定释放；
        #         写盘在循环之后，所以判重中途炸掉时库文件还是调用前的旧内容。
        return {"written": written, "skipped": skipped, "total": len(merged)}


def merge_stores(left: list[dict], right: list[dict]) -> list[dict]:
    """把两份记忆库合成一份（换机器 / 分开存再合库 / 备份恢复）。

    契约（六条）：
      1. 合并键只有 id：同 id 的记录合成一条，绝不按 text 或相似度去重 ——
         同一个 text 在别的 scope 下 id 不同，那是两条不同的记忆，必须都留。
      2. 同 id 时保留 created_at 更早的那条（第一次形成的时间，不是最后看见的时间）；
         created_at 完全相同就留 left 那条。被保留的那条原样返回，七个字段一个不动。
      3. 同 id 但 text 不同 → 抛 ValueError，消息里要带出那个 id，并说清「同 id 异文」。
         不许悄悄留一条：id 是 scope + kind + text 的哈希，同 id 异文说明库被手改过
         或哈希规则换了版本；静默保留一条 = 静默丢一条。
      4. 输出顺序写死：created_at 升序，再按 id 升序。
         这样合并结果和「两份库谁在左」「输入怎么排」都无关（交换、结合、幂等）。
      5. 不做过期清理、不改任何字段：合并只回答「哪些记录是同一个身份」，
         不回答「这条还该不该在」（那是 M7 的事）。
      6. 不许修改入参 left / right（也不许原地 sort）。

    返回：合并后的新 list[dict]。
    """
    # 契约 1：合并键只有 id。
    # 绝不按 text / 相似度去重 —— 同一个 text 在别的 scope 下算出的是另一个 id，
    # 那是两条不同的记忆（A 的偏好和 B 的同样一句话），按 text 合就静默丢一条。
    merged: dict[Any, dict] = {}
    for rec in list(left) + list(right):
        rec_id = rec.get("id")
        held = merged.get(rec_id)
        if held is None:
            merged[rec_id] = rec
            continue

        # 契约 3：同 id 异文 = 库被手改过，或哈希规则换了版本。
        # 悄悄留一条就是静默丢一条，只能炸出来让人看；消息要带 id，否则不知道改哪行。
        if held.get("text") != rec.get("text"):
            raise ValueError(f"同 id 异文冲突：id={rec_id} 两条正文不一致，库可能被手改过，拒绝合并")

        # 契约 2：同 id 保留 created_at 更早的那条 —— 记忆的身份是「第一次形成的时间」，
        # 不是「最后一次看见的时间」。备份恢复 / 换机器时后者一定更新，留新就把形成时间推后了。
        # created_at 相同则留先到的（left 先入表），保证结果与遍历顺序无关。
        if str(rec.get("created_at", "")) < str(held.get("created_at", "")):
            merged[rec_id] = rec

    # 契约 4：输出顺序写死 created_at 升序 → id 升序。
    # 排序定死了，merge(a,b) 才等于 merge(b,a)，再合一次也还是同一份（幂等）。
    # 契约 5 / 6：不判过期、不改字段、不碰入参（这里只新建了外层 list，元素原样引用）。
    return sorted(merged.values(), key=lambda r: (str(r.get("created_at", "")), str(r.get("id", ""))))


def prune_store(path: str | Path, now: str = FIXED_NOW) -> list[str]:
    """删掉库里过期的记录（加分）。

    契约（五条）：
      1. 在 `with store_lock(path):` 里完成「读库 → 筛 → 写回」，和 M5 共用同一把锁
         （同一个 <store>.lock 文件）。
      2. 过期判据与 M2 同源：TTL_DAYS[kind] 不为 None 且 _age_days(created_at, now) > ttl 才删。
         边界是 > 不是 >=：第 30 天当天还算有效；semantic（TTL 为 None）永远不删。
      3. 用 save_store 原子写回；返回被删 id 的列表，顺序 = 它们在库里原本的顺序
         （给审计日志看的：按库里的次序报告删了谁）。
      4. 文件不存在 → 返回 []，并且不许创建库文件也不许创建锁文件
         （先 Path(path).exists() 再进锁：第一次跑 = 空库，别把「还没建」变成「建了个空库」）。
      5. 一条都不过期 → 返回 []，库里内容不变；再跑一次还是 []（幂等）。

    返回：list[str]（被删记录的 id）。
    """
    # 契约 4：先判存在再进锁。进锁会顺手 open('a+') 造出 .lock 文件，
    # 「还没建库」和「建了个空库」是两件事 —— 第一次跑不该留下任何文件。
    if not Path(path).exists():
        return []

    # 契约 1：和 M5 共用同一个 <store>.lock，清理和写入互斥。
    # 否则 prune 刚写回，一个正在判重的会话把它基于旧快照又写回来，删掉的又活了。
    with store_lock(path):
        records = load_store(path)
        kept: list[dict] = []
        removed: list[str] = []

        for rec in records:
            # 契约 2：判据与 M2 同源。ttl 为 None（semantic）永不删；
            # 用 > 而不是 >=，第 30 天当天还算有效。
            ttl = TTL_DAYS.get(str(rec.get("kind", "")))
            if ttl is not None and _age_days(rec.get("created_at", now), now) > ttl:
                removed.append(rec["id"])
            else:
                kept.append(rec)

        # 契约 3 / 5：removed 按库里原本的顺序（审计日志要知道先删了谁）；
        # 一条都没删就不写盘，重复调用幂等。
        if removed:
            save_store(path, kept)
        return removed


# ===============================================================
# 九、检查器
# ===============================================================
#
# 这里的写法有两条讲究，都是前几周踩出来的：
#   ① 未写 → ⏳（NotImplementedError），写错 → ❌。两者必须分开，
#      否则「还没动」会被你自己读成「写错了」，改半天。
#   ② 检查器自己不许把入参喂坏。凡是「函数不许改入参」的断言，
#      都要先 deepcopy 一份快照，再拿传进去的那个对象跟快照比。

assert len(CANDIDATES) >= 10  # 样本不够，后面的用例会无力


class _Probe:
    """一组的断言收集器。"""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, label: str, ok: bool, detail: str = "") -> None:
        self.rows.append((label, bool(ok), detail))

    def eq(self, label: str, got: Any, want: Any) -> None:
        self.rows.append((label, got == want, f"got={got!r} want={want!r}"))


_TITLES = {
    "M1": "make_record · 记录的形状与 id",
    "M2": "decide_write · 写不写 + 为什么",
    "M3": "select_memories · 作用域 / 打分 / 预算",
    "M4": "render_memory_block · 拼进 prompt（加分）",
    "M5": "commit_records · 锁内读-改-写",
    "M6": "merge_stores · 两份库合并",
    "M7": "prune_store · 清理过期（加分）",
}

_EXPECTED = {"M1": 13, "M2": 11, "M3": 14, "M4": 7, "M5": 26, "M6": 12, "M7": 11}

_ORDER = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")


def _cand(**kw: Any) -> dict:
    base = {"text": "用户要求所有周报先给结论再给过程", "kind": "semantic", "scope": "kevin", "source": "s-test"}
    base.update(kw)
    return base


def _check_m1(p: _Probe) -> None:
    messy = _cand(text="  用户是金融 PM，\n 带 9 人团队  ")
    snap = copy.deepcopy(messy)
    got = make_record(messy)
    p.eq("归一化：首尾空白去掉、换行压成空格", got.get("text"), "用户是金融 PM， 带 9 人团队")
    p.eq("tokens 按归一化后的 text 算", got.get("tokens"), _tokens("用户是金融 PM， 带 9 人团队"))

    again = make_record(messy)
    p.check("id 稳定：同一条候选两次 → 同一个 id", got.get("id") == again.get("id"), f"{got.get('id')!r} vs {again.get('id')!r}")

    other = make_record(_cand(text=messy["text"], scope="xy-bank"))
    p.check("id 区分作用域：同文本不同 scope → 不同 id", got.get("id") != other.get("id"), f"{got.get('id')!r} vs {other.get('id')!r}")

    p.check("id 里不含正文（日志里要能一眼扫过去）", got["text"] not in str(got.get("id")), f"id={got.get('id')!r}")
    p.check("id 不长于 80 字符", len(str(got.get("id") or "")) <= 80, f"len={len(str(got.get('id') or ''))}")

    p.eq("记录正好六个字段", sorted(got.keys()), sorted(["id", "text", "kind", "scope", "source", "created_at", "tokens"]))
    p.eq("created_at 用 now", got.get("created_at"), FIXED_NOW)
    p.eq("source 原样带过来", got.get("source"), "s-test")

    try:
        make_record(_cand(kind="procedural", text="写报告时先查数据再做分析，不要先写结论"))
    except ValueError as exc:
        p.check("procedural 必须拒绝，且理由说得出「规则不属于记忆」", "规则" in str(exc) or "procedural" in str(exc).lower(), f"msg={exc}")
    except Exception as exc:  # noqa: BLE001
        p.check("procedural 必须拒绝", False, f"抛了 {type(exc).__name__}，契约要的是 ValueError")
    else:
        p.check("procedural 必须拒绝", False, "没抛，被当成普通记忆收下了")

    try:
        make_record(_cand(kind="episode"))
    except ValueError:
        p.check("未知 kind 必须拒绝", True)
    except Exception as exc:  # noqa: BLE001
        p.check("未知 kind 必须拒绝", False, f"抛了 {type(exc).__name__}")
    else:
        p.check("未知 kind 必须拒绝", False, "没抛")

    try:
        make_record(_cand(text="   \n  "))
    except ValueError:
        p.check("空文本必须拒绝", True)
    except Exception as exc:  # noqa: BLE001
        p.check("空文本必须拒绝", False, f"抛了 {type(exc).__name__}")
    else:
        p.check("空文本必须拒绝", False, "没抛")

    p.check("不改入参 cand", messy == snap, "传进去的那个 dict 被改了（快照在第 1 次调用之前取的）")


def _verdict(v: dict) -> tuple[Any, Any]:
    """只取这两格来比。返回里多带你自己的字段不算错（调试时谁都会多塞一个）。"""
    return (v.get("write"), v.get("reason"))


def _check_m2(p: _Probe) -> None:
    baseline = copy.deepcopy(EXISTING)
    fresh = make_record(_cand(text="用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key"))
    p.eq("新记忆 → 写", _verdict(decide_write(fresh, EXISTING)), (True, "ok"))

    tiny = make_record(_cand(text="好的，收到"))
    got_tiny = decide_write(tiny, EXISTING)
    p.check("太短 → 不写，reason=too_short", got_tiny.get("write") is False and got_tiny.get("reason") == "too_short", f"got={got_tiny!r}")

    # 过期：40 天前的 episodic。样本里正好有一条同文的在库里（EXISTING 第 3 条）。
    aged = copy.deepcopy(EXISTING[2])
    aged["created_at"] = _days_ago(40)
    got_aged = decide_write(aged, EXISTING)
    p.check(
        "过期且重复 → 报 expired（先判过期，不是先判重复）",
        got_aged.get("write") is False and got_aged.get("reason") == "expired",
        f"got={got_aged!r}",
    )
    got_aged_alone = decide_write(aged, [])
    p.eq("过期但库里没有：仍然 expired", _verdict(got_aged_alone), (False, "expired"))

    dup = copy.deepcopy(EXISTING[0])
    p.eq("同 id 已在库 → duplicate", _verdict(decide_write(dup, EXISTING)), (False, "duplicate"))

    near = make_record(_cand(text="用户喜欢表格优先、编号清晰的中文输出。"))
    p.eq("同 scope、相似度 ≥0.9（只多一个句号）→ duplicate", _verdict(decide_write(near, EXISTING)), (False, "duplicate"))

    cross = make_record(_cand(text="用户喜欢表格优先、编号清晰的中文输出", scope="xy-bank"))
    p.eq("同文本但别的 scope → 照样写（不是重复）", _verdict(decide_write(cross, EXISTING)), (True, "ok"))

    tiny_dup = make_record(_cand(text="好的，收到"))
    got_tiny_dup = decide_write(tiny_dup, [tiny_dup])
    p.check(
        "太短且已在库 → 报 too_short（先判长短，不是先判重复）",
        got_tiny_dup.get("reason") == "too_short",
        f"got={got_tiny_dup!r}",
    )

    old_semantic = make_record(_cand(text="用户是金融产品经理，带 9 人团队，正在往 FDE 方向走"), now=_days_ago(400))
    p.eq("semantic 不过期：400 天前的事实照样写", _verdict(decide_write(old_semantic, [])), (True, "ok"))

    p.check(
        "reason 只在四个词里",
        all(decide_write(make_record(_cand(text=t)), [])["reason"] in ("ok", "too_short", "expired", "duplicate") for t in ["好的，收到", "用户要求所有周报先给结论再给过程"]),
        "",
    )

    p.check("不改入参 existing（含 append；基线在第 1 次调用前取的）", EXISTING == baseline, "库里那条 list 被改了")


def _check_m3(p: _Probe) -> None:
    # 干净的库：全部 kevin 的 semantic 记录，时间都在 5 天内。
    base = [
        make_record(_cand(text="用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key")),
        make_record(_cand(text="用户在学上下文工程，卡在「压缩后仍然装不下」这一步")),
        make_record(_cand(text="同事罗芳负责兴业三期，杨江华负责 B 类产品")),
    ]
    base_snap = copy.deepcopy(base)
    got = select_memories(base, DEFAULT_SCOPE, "我在学什么")
    p.eq("返回三个键", sorted(got.keys()), ["dropped", "selected", "used_tokens"])
    p.check("有东西被选中", len(got["selected"]) >= 1, f"selected={got['selected']!r}")
    scores = [row.get("score", -1) for row in got["selected"]]
    p.check("score 非递增", all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), f"scores={scores}")
    p.eq("used_tokens = 选中之和", got["used_tokens"], sum(row["tokens"] for row in got["selected"]))
    p.check("used_tokens 不超预算", got["used_tokens"] <= MEMORY_BUDGET_TOKENS, f"used={got['used_tokens']}")

    # 作用域隔离：混入 xy-bank 的那条
    mixed = base + [make_record(_cand(text="客户偏好先看风险提示再看收益测算，报告要留审计痕迹", scope="xy-bank"))]
    got_mixed = select_memories(mixed, DEFAULT_SCOPE, "报告怎么写")
    ids_sel = {row["id"] for row in got_mixed["selected"]}
    ids_drop = {row["id"]: row["reason"] for row in got_mixed["dropped"]}
    foreign = [r for r in mixed if r["scope"] != DEFAULT_SCOPE]
    p.check(
        "别人 scope 的记录一条都不许进 selected",
        all(r["id"] not in ids_sel for r in foreign),
        f"混进来了：{ids_sel & {r['id'] for r in foreign}}",
    )
    p.check(
        "被挡的记 reason=other_scope",
        all(ids_drop.get(r["id"]) == "other_scope" for r in foreign),
        f"dropped={ids_drop}",
    )

    # 相关性压过新近度：A 和问题是一个话题但旧，B 全新但无关，预算只装得下一条。
    # 这两段文本的长度是挑过的：A 的二元组几乎被 query 盖住，B 与 query 零重合。
    a_text = "上下文工程卡在压缩装不下"
    b_text = "今天开会"
    cand_a = make_record(_cand(text=a_text), now=_days_ago(10))
    cand_b = make_record(_cand(text=b_text), now=_days_ago(0))
    budget = _tokens(a_text)
    got_pick = select_memories([cand_b, cand_a], DEFAULT_SCOPE, "上下文工程 压缩 装不下", budget_tokens=budget)
    p.eq("预算只够一条时选相关的旧那条（相关性 0.6 > 新近度 0.4）", [r["id"] for r in got_pick["selected"]], [cand_a["id"]])

    # 预算极小：一条都装不下，全部 over_budget
    got_tight = select_memories(base, DEFAULT_SCOPE, "学什么", budget_tokens=1)
    p.check("预算 1 token：一条都选不上", got_tight["selected"] == [] and got_tight["used_tokens"] == 0, f"got={got_tight!r}")
    p.check("装不下的记 over_budget", all(r["reason"] == "over_budget" for r in got_tight["dropped"]) and len(got_tight["dropped"]) == len(base), f"dropped={got_tight['dropped']}")

    p.eq("空库 → 三键空", select_memories([], DEFAULT_SCOPE, "随便问点什么"), {"selected": [], "dropped": [], "used_tokens": 0})

    empty_q = select_memories(base, DEFAULT_SCOPE, "")
    p.check("空 query 也要给结果（按新近度），不是空手", len(empty_q["selected"]) >= 1, f"got={empty_q!r}")

    twice = select_memories(base, DEFAULT_SCOPE, "我在学什么")
    p.check("同一份数据两次调用，顺序一致", [r["id"] for r in twice["selected"]] == [r["id"] for r in got["selected"]], "顺序变了 → 排序里有不稳定来源（set/dict/无 tie-break）")

    p.check("不改入参（原地 sort / 往记录上写字段都算）", base == base_snap, f"入参被改了：{[sorted(r) for r in base][:1]}")


def _check_m4(p: _Probe) -> None:
    p.eq("空 selected → 空串", render_memory_block([]), "")

    picked = select_memories(
        [
            make_record(_cand(text="用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key")),
            make_record(_cand(text="用户喜欢表格优先、编号清晰的中文输出")),
        ],
        DEFAULT_SCOPE,
        "输出格式偏好",
    )["selected"]
    picked_snap = copy.deepcopy(picked)
    block = render_memory_block(picked)
    p.check("非空时第一行有硬规则：含「可能过期」", "可能过期" in block, f"block={block!r}")
    p.check("硬规则里还含「以当前输入为准」", "以当前输入为准" in block, f"block={block!r}")
    p.check("每条记忆一行（行数 = 记录数 + 1 行规则）", len([ln for ln in block.splitlines() if ln.strip()]) == len(picked) + 1, f"lines={block.splitlines()}")
    p.check("没把 JSON 直接倒进去", '{"' not in block, f"block={block!r}")
    p.check("每行带 kind 和日期", all(row["kind"] in block and row["created_at"][:10] in block for row in picked), f"block={block!r}")

    p.check("不改入参", picked == picked_snap, "传进去的 selected 被改了")


def _check_m5(p: _Probe) -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # ---- 空库首次提交 ------------------------------------------------
        store = base / "memory.json"
        r1 = make_record(_cand(text="用户要求所有周报先给结论再给过程，篇幅不超过一页"))
        r2 = make_record(_cand(text="用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key"))
        snap_r = copy.deepcopy([r1, r2])
        got = commit_records(store, [r1, r2])
        p.eq("返回正好三个键", sorted(got.keys()), ["skipped", "total", "written"])
        p.eq("空库首次提交：written 按追加顺序", got.get("written"), [r1["id"], r2["id"]])
        p.eq("空库首次提交：skipped 为空", got.get("skipped"), [])
        p.eq("空库首次提交：total = 2", got.get("total"), 2)
        p.check("文件真的落盘了，load_store 读回 2 条", store.exists() and len(load_store(store)) == 2, f"exists={store.exists()}")
        p.check("锁文件在库旁边（<store>.lock）", Path(str(store) + ".lock").exists(), f"lock={Path(str(store) + '.lock')}")
        p.check("不改入参 records", [r1, r2] == snap_r, "传进去的 list/dict 被改了")

        # ---- 追加到已有库（EXISTING 4 条）----------------------------------
        store2 = base / "mem2.json"
        save_store(store2, EXISTING)
        f1 = make_record(_cand(text="用户正在学记忆与状态管理，卡在并发写这一步"))
        f2 = make_record(_cand(text="用户练习时偏爱先跑零成本自检，再决定要不要花钱真跑"))
        got2 = commit_records(store2, [f1, f2])
        p.eq("追加：written 两条", got2.get("written"), [f1["id"], f2["id"]])
        p.eq("追加：total = 4 + 2", got2.get("total"), 6)
        ids_after = {r["id"] for r in load_store(store2)}
        p.check("原有 4 条一条没丢", all(r["id"] in ids_after for r in EXISTING), f"ids={ids_after}")
        p.check("新写的 2 条都在库里", f1["id"] in ids_after and f2["id"] in ids_after, "")

        # ---- 库内已有同 id → 复用 Day1 M2 的 duplicate --------------------
        dup = copy.deepcopy(EXISTING[0])
        got3 = commit_records(store2, [dup])
        p.eq("库内已有同 id → written 为空", got3.get("written"), [])
        p.eq("库内已有同 id → skipped 带 id 和 duplicate", got3.get("skipped"), [{"id": dup["id"], "reason": "duplicate"}])
        p.eq("库内已有同 id → total 不变（6）", got3.get("total"), 6)

        # ---- 批内同一条写两遍：第二遍必须被判重 ---------------------------
        store3 = base / "mem3.json"
        got4 = commit_records(store3, [f1, f1])
        p.eq("批内同一条写两遍：只写一条", got4.get("written"), [f1["id"]])
        p.eq("批内第二遍 → skipped duplicate", got4.get("skipped"), [{"id": f1["id"], "reason": "duplicate"}])
        p.eq("批内去重后 total = 1", got4.get("total"), 1)

        # ---- 近似重复 / 跨 scope：判据完全复用 M2 --------------------------
        near = make_record(_cand(text="用户喜欢表格优先、编号清晰的中文输出。"))
        got5 = commit_records(store2, [near])
        p.eq("同 scope 近似重复（只多个句号）→ duplicate", [s.get("reason") for s in got5.get("skipped", [])], ["duplicate"])
        cross = make_record(_cand(text="用户喜欢表格优先、编号清晰的中文输出", scope="xy-bank"))
        got6 = commit_records(store2, [cross])
        p.eq("同文本别的 scope → 照样写", got6.get("written"), [cross["id"]])

        # ---- 并发：6 个线程各提交 2 条（写盘加 40ms 延迟拉开窗口）---------
        store4 = base / "mem4.json"
        save_store(store4, [])
        orig_save = globals()["save_store"]
        calls = {"n": 0}

        def slow_save(*a: Any, **kw: Any) -> Any:
            time.sleep(0.04)
            calls["n"] += 1
            return orig_save(*a, **kw)

        def submit(k: int) -> dict:
            recs = [make_record(_cand(text=f"会话 {k} 的第 {j} 条偏好记录，用来测并发写有没有丢")) for j in range(2)]
            return commit_records(store4, recs)

        error = ""
        globals()["save_store"] = slow_save
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                results = list(ex.map(submit, range(6)))
        except Exception as exc:  # noqa: BLE001
            # 没锁的时候几个线程抢同一个 .tmp，还会直接炸 —— 这里兜住，让后面的断言照常报
            error = f"{type(exc).__name__}: {exc}"
            results = []
        finally:
            globals()["save_store"] = orig_save
        p.check("6 线程并发写全程没有抛异常", not error, error)
        p.check("落库走的是 save_store（原子写没被绕过）", calls["n"] >= 1, f"save_store 被调 {calls['n']} 次")
        p.check(
            "每一路并发都写进了自己的 2 条",
            len(results) == 6 and all(len(r.get("written", [])) == 2 for r in results),
            f"written={[len(r.get('written', [])) for r in results]}",
        )
        p.eq("6 线程 × 2 条并发写 → 最终 12 条（没有丢更新）", len(load_store(store4)), 12)

        # ---- 跨进程：3 个进程各提交 3 条（内存锁挡不住这个）---------------
        store5 = base / "mem5.json"
        save_store(store5, [])
        worker_code = (
            "import importlib.util, sys, time\n"
            "spec = importlib.util.spec_from_file_location('w11m', sys.argv[1])\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "store, k = sys.argv[2], int(sys.argv[3])\n"
            "orig = m.save_store\n"
            "def slow(pp, recs):\n"
            "    time.sleep(0.03)\n"
            "    orig(pp, recs)\n"
            "m.save_store = slow\n"
            "for j in range(3):\n"
            "    rec = m.make_record({'text': f'进程 {k} 的第 {j} 条记录，专门用来测跨进程并发写', 'kind': 'semantic', 'scope': 'kevin', 'source': 's-proc'})\n"
            "    m.commit_records(store, [rec])\n"
        )
        me = str(Path(__file__).resolve())
        procs = [subprocess.Popen([sys.executable, "-c", worker_code, me, str(store5), str(k)]) for k in range(3)]
        try:
            rcs = [pr.wait(timeout=40) for pr in procs]
        finally:
            for pr in procs:
                if pr.poll() is None:
                    pr.kill()
        p.check(
            "跨进程并发：3 个进程各写 3 条 → 9 条全在（flock 是真文件锁）",
            all(rc == 0 for rc in rcs) and len(load_store(store5)) == 9,
            f"rcs={rcs} len={len(load_store(store5))}",
        )

        # ---- 锁内抛异常：库文件还是旧的；锁要释放 -------------------------
        store6 = base / "mem6.json"
        save_store(store6, EXISTING)
        before = load_store(store6)
        orig_dw = globals()["decide_write"]
        seen = {"n": 0}

        def boom(*a: Any, **kw: Any) -> Any:
            seen["n"] += 1
            if seen["n"] >= 2:
                raise RuntimeError("模拟第 2 条判重时崩了")
            return orig_dw(*a, **kw)

        globals()["decide_write"] = boom
        raised = False
        try:
            commit_records(store6, [f1, f2])
        except Exception:  # noqa: BLE001
            raised = True
        finally:
            globals()["decide_write"] = orig_dw
        p.check("锁内抛异常：异常照常抛出，库文件仍是旧内容（没被写坏）", raised and load_store(store6) == before, f"raised={raised}")

        done = {"ok": False}

        def after() -> None:
            try:
                commit_records(store6, [f1])
                done["ok"] = True
            except Exception:  # noqa: BLE001
                pass

        th = threading.Thread(target=after, daemon=True)
        th.start()
        th.join(3.0)
        p.check("锁内抛异常后锁已释放（下一次提交 3 秒内完成）", done["ok"], "3 秒没完成 → flock 没在 finally 里释放")


def _check_m6(p: _Probe) -> None:
    left = copy.deepcopy(EXISTING)
    r_dup = copy.deepcopy(EXISTING[0])
    r_dup["created_at"] = _days_ago(10)
    r_dup["source"] = "s-1101"
    r_new1 = make_record(_cand(text="用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key"), now=_days_ago(7))
    r_new2 = make_record(
        _cand(text="12-13 那局 Agent 用 MCP 三个工具跑完 3 轮就 stop 了，成本 ¥0.0239", kind="episodic"), now=_days_ago(1)
    )
    r_new3 = make_record(_cand(text="用户的 Python 底子薄，讲 class / 实例 / self 要多举例子"), now=_days_ago(2))
    r_other = make_record(_cand(text="客户要求周报附风险提示页，测算口径要对齐去年年报", scope="xy-bank"), now=_days_ago(0))
    # 同文本、不同 scope：id 不同，两条都必须留下（按 text 去重的实现会在这里翻车）
    r_sametext = make_record(_cand(text="客户偏好先看风险提示再看收益测算，报告要留审计痕迹", scope="kevin"), now=_days_ago(3))
    # 同一时刻写入的两条：created_at 相同，靠 id 升序决定先后（插入顺序故意反着来）
    tie_a = make_record(_cand(text="同一天写下的偏好甲：先给结论"), now=_days_ago(2))
    tie_b = make_record(_cand(text="同一天写下的偏好乙：表格优先"), now=_days_ago(2))
    ties = sorted([tie_a, tie_b], key=lambda r: r["id"], reverse=True)
    right = [r_new2, r_dup, r_other, r_sametext, r_new1, r_new3] + ties
    left_snap = copy.deepcopy(left)
    right_snap = copy.deepcopy(right)

    got = merge_stores(left, right)
    ids = [r["id"] for r in got]
    want_ids = {r["id"] for r in left} | {r["id"] for r in right}
    p.eq("合并后 11 条（左 4 + 右 9 − 1 个重复 id）", len(got), 11)
    p.eq("合并后 id 不重复", len(set(ids)), len(ids))
    p.eq("两边独有的记录一条不丢、也不多", set(ids), want_ids)
    kept_dup = next((r for r in got if r["id"] == r_dup["id"]), None)
    p.check(
        "同 id 保留 created_at 更早的那条",
        kept_dup is not None and kept_dup.get("created_at") == r_dup["created_at"] and kept_dup.get("source") == "s-1101",
        f"kept={kept_dup!r}",
    )
    p.check("保留下来的是原记录本身，七个字段不动", kept_dup == r_dup, f"kept={kept_dup!r}")
    p.check(
        "不同 scope 的同文记录不合并（两条都在）",
        EXISTING[3]["id"] in ids and r_sametext["id"] in ids,
        f"ids={ids}",
    )
    keys = [(str(r.get("created_at", "")), str(r.get("id", ""))) for r in got]
    p.eq("输出顺序：created_at 升序 → id 升序", keys, sorted(keys))

    swapped = merge_stores(copy.deepcopy(right), copy.deepcopy(left))
    p.check("合并与左右顺序无关：merge(a,b) == merge(b,a)", swapped == got, "左右互换结果不同 → 排序里少了 tie-break 或者保留规则不对称")
    p.check("幂等：merge(合并结果, 右库) 不变", merge_stores(copy.deepcopy(got), copy.deepcopy(right)) == got, "再合一次结果变了")
    only_right = merge_stores([], copy.deepcopy(right))
    p.check(
        "空库合并：只留右边的记录且同样排序",
        {r["id"] for r in only_right} == {r["id"] for r in right}
        and [(str(r["created_at"]), str(r["id"])) for r in only_right] == sorted({(str(r["created_at"]), str(r["id"])) for r in right}),
        f"got={only_right!r}",
    )

    bad = copy.deepcopy(EXISTING[0])
    bad["text"] = "用户是金融产品经理，带 9 人团队（这行被手改过）"
    try:
        merge_stores(left, [bad])
    except ValueError as exc:
        msg = str(exc)
        p.check("同 id 异文 → ValueError，消息带 id 且说清同 id 异文", bad["id"] in msg and ("异文" in msg or "同 id" in msg or "冲突" in msg), f"msg={msg}")
    except Exception as exc:  # noqa: BLE001
        p.check("同 id 异文 → ValueError，消息带 id 且说清同 id 异文", False, f"抛了 {type(exc).__name__}，契约要的是 ValueError")
    else:
        p.check("同 id 异文 → ValueError，消息带 id 且说清同 id 异文", False, "没抛，静默留了一条")

    p.check("不改入参 left / right（原地 sort 也算）", left == left_snap and right == right_snap, "入参被改了")


def _check_m7(p: _Probe) -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        missing = base / "nope.json"
        p.eq("文件不存在 → 返回 []", prune_store(missing), [])
        p.check("文件不存在时没有凭空建库文件（也不建锁文件）", not missing.exists() and not Path(str(missing) + ".lock").exists(), "凭空造了文件")

        store = base / "memory.json"
        save_store(store, EXISTING)
        removed = prune_store(store)
        p.eq("EXISTING 里 1 条 40 天 episodic 被删", removed, ["kevin:episodic:old-0003"])
        left = load_store(store)
        p.eq(
            "删完剩 3 条，顺序不变",
            [r["id"] for r in left],
            ["kevin:semantic:dup-0001", "kevin:semantic:dup-0002", "xy-bank:semantic:oth-0004"],
        )
        p.check("其余记录字段一个没动", left == [r for r in EXISTING if r["id"] != "kevin:episodic:old-0003"], "留下的记录被改过")
        p.eq("再跑一次 → []（幂等）", prune_store(store), [])

        # 边界 + 保留顺序：两条过期记录一前一后夹在中间
        rows = [
            make_record(_cand(text="这条语义记忆四百天了也永远不过期", kind="semantic"), now=_days_ago(400)),
            make_record(_cand(text="恰好三十天的情景记忆应当保留在库里", kind="episodic"), now=_days_ago(30)),
            make_record(_cand(text="三十一天的情景记忆已经过期应当删除掉", kind="episodic"), now=_days_ago(31)),
            make_record(_cand(text="九天前的情景记忆当然要保留在库里哈", kind="episodic"), now=_days_ago(9)),
            make_record(_cand(text="四十天前的另一条过期记录排在再后面一条", kind="episodic"), now=_days_ago(40)),
        ]
        store2 = base / "boundary.json"
        save_store(store2, rows)
        removed2 = prune_store(store2)
        p.check("边界：恰好 30 天不删（> 不是 >=）", rows[1]["id"] not in removed2, f"removed={removed2}")
        p.check("边界：31 天被删", rows[2]["id"] in removed2, f"removed={removed2}")
        p.check("semantic 400 天不删", rows[0]["id"] not in removed2, f"removed={removed2}")
        p.eq("两条过期记录按库内原顺序返回", removed2, [rows[2]["id"], rows[4]["id"]])
        kept2 = load_store(store2)
        p.eq("删完只剩 3 条未过期的（顺序不变）", [r["id"] for r in kept2], [rows[0]["id"], rows[1]["id"], rows[3]["id"]])


_CHECKS: dict[str, Callable[[_Probe], None]] = {
    "M1": _check_m1,
    "M2": _check_m2,
    "M3": _check_m3,
    "M4": _check_m4,
    "M5": _check_m5,
    "M6": _check_m6,
    "M7": _check_m7,
}


def _run_checks(verbose: bool = True) -> tuple[int, int, int]:
    """返回 (通过数, 总数, 未写组数)。"""
    passed = total = pending = 0
    if verbose:
        print("=== W11 自检（零成本，不联网）===")
        print("    记录 M1 ｜ 写入判据 M2 ｜ 取用 M3 ｜ 拼 prompt M4（加分）")
        print("    落盘并发 M5 ｜ 库合并 M6 ｜ 清理过期 M7（加分）\n")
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
# 十、--demo：七张表（全零成本）
# ===============================================================


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格。中文算两格，否则列会错位（这个坑踩过三次）。"""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(1, width - shown)


def _demo_records() -> list[dict]:
    print("表① 12 条候选 → 记录（M1）")
    print("-" * 96)
    rows: list[dict] = []
    for cand in CANDIDATES:
        try:
            rec = make_record(cand)
        except NotImplementedError:
            print("  ⏳ M1 还没写\n")
            return []
        except ValueError as exc:
            print(f"  {_pad('·', 36)}{_pad(cand.get('kind', '?'), 10)}{_pad('-', 6)}拒收：{exc}")
            continue
        rows.append(rec)
        print(
            f"  {_pad(rec['id'][:34], 36)}{_pad(rec['kind'], 10)}"
            f"{_pad(str(rec['tokens']), 6)}{rec['text'][:32]}"
        )
    print(f"  收下 {len(rows)} 条，拒收 {len(CANDIDATES) - len(rows)} 条\n")
    return rows


def _demo_write(records: list[dict]) -> list[dict]:
    print("表② 写入判据（M2）：库里已有 4 条，看哪些进、哪些不进、为什么")
    print("-" * 96)
    kept: list[dict] = []
    for rec in records:
        try:
            verdict = decide_write(rec, EXISTING + kept)
        except NotImplementedError:
            print("  ⏳ M2 还没写\n")
            return []
        mark = "写" if verdict.get("write") else "不写"
        print(f"  {_pad(mark, 4)}{_pad(verdict.get('reason', '?'), 12)}{rec['text'][:44]}")
        if verdict.get("write"):
            kept.append(rec)
    print(f"  进库 {len(kept)} 条 / 候选 {len(records)} 条\n")
    return kept


def _demo_select(kept: list[dict]) -> list[dict]:
    print(f"表③ 取用（M3）：query = {QUERY!r}，预算 {MEMORY_BUDGET_TOKENS} token")
    print("-" * 96)
    try:
        got = select_memories(kept, DEFAULT_SCOPE, QUERY)
    except NotImplementedError:
        print("  ⏳ M3 还没写\n")
        return []
    print(f"  {_pad('选中', 4)}{_pad('score', 8)}{_pad('token', 7)}记忆")
    for row in got["selected"]:
        print(f"  {_pad('·', 4)}{_pad(f'{row['score']:.3f}', 8)}{_pad(str(row['tokens']), 7)}{row['text'][:40]}")
    for row in got["dropped"]:
        print(f"  {_pad('×', 4)}{_pad('-', 8)}{_pad('-', 7)}{row['reason']}：{row['id'][:40]}")
    print(f"  用掉 {got['used_tokens']} / {MEMORY_BUDGET_TOKENS} token")
    print("  注 1：一堆 0.400 并列，是因为这批记忆都是今天写的 —— 新近度全为 1，只有相关性分得开。")
    print("        真实场景差 0.016 几乎无意义（字符重合度是土办法），判据是排序，不是绝对值。")
    print("  注 2：「今天下午三点开会」也被取回去了。这类一次性事件 M2 拦不住（没过 TTL），")
    print("        进 prompt 就是噪音 —— 这就是「什么都存」的下场，别指望检索替你筛。\n")
    return got["selected"]


def _demo_render(selected: list[dict]) -> None:
    print("表④ 拼进 system prompt（M4，加分）")
    print("-" * 96)
    try:
        block = render_memory_block(selected)
    except NotImplementedError:
        print("  ⏳ M4 还没写（加分项，不影响今天主线）\n")
        return
    if not block:
        print("  （空：没有选中任何记忆，这一块整段不出现在 system prompt 里）\n")
        return
    for line in block.splitlines():
        print(f"  {line}")
    print()


def _demo_concurrent(base: Path) -> None:
    print("表⑤ 并发写（M5）：6 个会话各提交 2 条，写进同一份库")
    print("-" * 96)
    store = base / "concurrent.json"
    save_store(store, EXISTING)
    probe_store = base / "probe.json"
    try:
        commit_records(probe_store, [make_record(_cand(text="探测用的一条记录，先确认 M5 有没有写"))])
    except NotImplementedError:
        print("  ⏳ M5 还没写\n")
        return
    orig = save_store

    def slow(*a: Any, **kw: Any) -> Any:
        time.sleep(0.02)
        return orig(*a, **kw)

    def one(k: int) -> dict:
        recs = [make_record(_cand(text=f"会话 {k} 的第 {j} 条偏好记录，内容够长才不算噪音")) for j in range(2)]
        return commit_records(store, recs)

    globals()["save_store"] = slow
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(one, range(6)))
    finally:
        globals()["save_store"] = orig
    final = load_store(store)
    print(f"  起始 {len(EXISTING)} 条 → 6 个线程各提交 2 条（写盘加了 20ms 延迟，把竞争窗口拉开）")
    print("  每路返回的 written 条数：" + " ".join(str(len(r.get("written", []))) for r in results))
    print(f"  最终库内 {len(final)} 条（期望 {len(EXISTING) + 12} 条）")
    print("  注：没有锁的话这里通常只剩 6–8 条 —— 少的那些不是失败，是静默丢失。\n")


def _demo_merge() -> None:
    print("表⑥ 库合并（M6）：两台机器各有一份库，合成一份")
    print("-" * 96)
    left = copy.deepcopy(EXISTING)
    r_dup = copy.deepcopy(EXISTING[0])
    r_dup["created_at"] = _days_ago(10)
    r_dup["source"] = "s-1101"
    try:
        right = [
            make_record(_cand(text="用户的模型栈是 DeepSeek，不用 Qwen，本机没有 Qwen Key"), now=_days_ago(7)),
            r_dup,
            make_record(_cand(text="用户要求所有周报先给结论再给过程，篇幅不超过一页"), now=_days_ago(2)),
            make_record(_cand(text="客户要求周报附风险提示页，测算口径要对齐去年年报", scope="xy-bank"), now=_days_ago(0)),
        ]
        merged = merge_stores(left, right)
        swapped = merge_stores(copy.deepcopy(right), copy.deepcopy(left))
    except NotImplementedError:
        print("  ⏳ M6 还没写\n")
        return
    print(f"  左库 {len(left)} 条 + 右库 {len(right)} 条 → 合并后 {len(merged)} 条（同 id 合并 {len(left) + len(right) - len(merged)} 条）")
    print("  同 id 冲突时保留 created_at 更早的那条：")
    print(f"    左：{EXISTING[0]['created_at']}（source s-1201）")
    print(f"    右：{r_dup['created_at']}（source s-1101）→ 留右边这条，首次形成时间没被推后")
    header = "  " + _pad("id", 36) + _pad("kind", 10) + _pad("scope", 10) + _pad("created_at", 12) + "正文"
    print(header)
    for row in merged:
        print(
            "  "
            + _pad(str(row["id"])[:34], 36)
            + _pad(str(row["kind"]), 10)
            + _pad(str(row["scope"]), 10)
            + _pad(str(row["created_at"])[:10], 12)
            + str(row["text"])[:26]
        )
    print(f"  左右互换再合一次，结果一致：{swapped == merged}\n")


def _demo_prune(base: Path) -> None:
    print("表⑦ 清理过期（M7，加分）：库里有些东西在腐烂")
    print("-" * 96)
    store = base / "prune.json"
    save_store(store, EXISTING)
    try:
        removed = prune_store(store)
    except NotImplementedError:
        print("  ⏳ M7 还没写（加分项，不影响今天主线）\n")
        return
    print(f"  清理前 {len(EXISTING)} 条 → 删掉 {len(removed)} 条：{removed}")
    print(f"  清理后剩 {len(load_store(store))} 条；再跑一次 → {len(prune_store(store))} 条（幂等）\n")


def _demo_day2() -> None:
    """表⑤–⑦：并发写 / 库合并 / 清理过期（全部在临时目录里，零成本）"""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        _demo_concurrent(base)
        _demo_merge()
        _demo_prune(base)


def _demo_day1() -> None:
    records = _demo_records()
    if not records:
        return
    kept = _demo_write(records)
    if not kept:
        return
    selected = _demo_select(kept)
    _demo_render(selected)


def _demo() -> None:
    _demo_day1()
    _demo_day2()


# ===============================================================
# 十一、--real：一局真的（要花钱，最后跑）
# ===============================================================
#
# 今天这一步只验一件事：存进去的记忆，真的进了 prompt 并且被用上了。
# 四格（turns / stop_reason / task_ok / 峰值）不在这里 —— 那是 Day5 接进 p1_v01 的事。


def _load_env() -> str:
    """.env 里的 DEEPSEEK_API_KEY。项目根目录那个文件。"""
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if key:
        return key
    env_path = Path(__file__).with_name(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("DEEPSEEK_API_KEY"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def call_llm(messages: list[dict], model: str = MODEL, max_tokens: int = 300) -> dict:
    """一次非流式调用。真跑才走这里；--demo 不碰。"""
    import httpx

    key = _load_env()
    if not key:
        raise SystemExit("没找到 DEEPSEEK_API_KEY（项目根目录 .env），--real 跑不了。")
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        # 记忆类问题不需要思考模式；开着会多花 token，且 temperature 不生效。
        "thinking": {"type": "disabled"},
        "temperature": 0.2,
    }
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            "https://api.deepseek.com/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
        )
    if resp.status_code != 200:
        raise SystemExit(f"HTTP {resp.status_code}: {resp.text[:400]}")
    data = resp.json()
    usage = data.get("usage") or {}
    cost = (usage.get("prompt_tokens", 0) * PRICE_IN_PER_M + usage.get("completion_tokens", 0) * PRICE_OUT_PER_M) / 1e6
    return {
        "text": data["choices"][0]["message"].get("content") or "",
        "finish_reason": data["choices"][0].get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "cost": cost,
    }


def _preflight() -> None:
    """M1–M3 有一处没写就别真跑：那是在花钱看 traceback。"""
    missing = []
    for key in ("M1", "M2", "M3"):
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
    kept: list[dict] = []
    for cand in CANDIDATES:
        try:
            rec = make_record(cand)
        except ValueError:
            continue
        if decide_write(rec, EXISTING + kept)["write"]:
            kept.append(rec)
    got = select_memories(kept, DEFAULT_SCOPE, QUERY)
    block = render_memory_block(got["selected"])
    system = "你是一个会给用户回话的助手。" + ("\n" + block if block else "")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": QUERY}]
    print("=== --real：记忆真的进 prompt 了吗 ===")
    print(f"进库记录 {len(kept)} 条，选中 {len(got['selected'])} 条，用掉 {got['used_tokens']} token")
    print(f"system 长度 {len(system)} 字符（其中记忆块 {len(block)} 字符）\n")
    total_cost = 0.0
    for i in range(max(1, limit)):
        res = call_llm(messages)
        total_cost += res["cost"]
        print(f"[{i + 1}] finish={res['finish_reason']} in={res['prompt_tokens']} out={res['completion_tokens']} ¥{res['cost']:.6f}")
        print(f"    回答：{res['text'][:300]}")
        # 这不是 task_ok，只是「模型有没有提到记忆里的内容」这一个粗信号。
        hits = [key for key in ("DeepSeek", "上下文工程", "9 人", "表格") if key in res["text"]]
        print(f"    提到记忆里的关键词：{hits or '一个都没有 → 记忆没被用上，先查 M3 选没选中'}\n")
    print(f"合计 ¥{total_cost:.6f}")


# ===============================================================
# 十二、Q1–Q6（答案写在下面 ANSWERS 里，不要写在这行下面）
# ===============================================================

QUESTIONS = [
    (
        "Q1",
        "今天 M2 的判定顺序是 too_short → expired → duplicate。假如把它改成 duplicate → expired → too_short，"
        "会多出哪两个具体的错误结论？请各举一条今天样本里的例子（说出是哪条候选、被记成了什么、为什么错）。",
    ),
    (
        "Q2",
        "M1 的 id 用「scope + kind + text 的哈希」，而不用自增序号或 uuid。请回答三问："
        "① 自增序号会在什么情况下把两条不同的记忆认成同一条？② uuid 会让哪一条断言永远红、以及那条断言在防什么？"
        "③ 换一种说法（同义改写）这件事，M1 的 id 挡得住吗？挡不住的话今天靠谁挡？",
    ),
    (
        "Q3",
        "假设 M1、M2 全绿，M3 也返回了 3 条 selected，`--real` 里模型却一条记忆都没提。"
        "列出这条链上三个可能断掉的位置，每个位置给一个能在不花钱的前提下判定它的方法。",
    ),
    (
        "Q4",
        "两个会话 A、B 同时打开同一份库（各 7 条）：A 要加 r_a，B 要加 r_b。"
        "如果流程是「各自 load 一次 → 各自 decide_write → 各自 save_store」，请按时序写出最后磁盘上有几条、"
        "丢的是哪一条、两个会话各自返回的 written 是什么。然后回答：把 flock 只加在 save_store 那一行外面能不能解决？"
        "为什么锁的范围必须覆盖「读」到「写」？",
    ),
    (
        "Q5",
        "merge_stores 遇到「同 id 但 text 不同」要求抛 ValueError，而不是保留其中一条。"
        "① 静默保留（比如留 created_at 早的）会在什么时候、以什么症状爆出来？"
        "② 如果合并输出不定死排序，直接按 dict / 集合的遍历顺序拼结果，会破坏哪两条性质？"
        "用 merge(a,b) 与 merge(b,a)、merge(merge(a,b),b) 各说一句。",
    ),
    (
        "Q6",
        "save_store 已经用「临时文件 + os.replace」做原子写了，为什么还挡不住两个会话同时往同一份库里写？"
        "请各举一个只靠其中一样救不了的场景："
        "① 只有 os.replace、没有 flock 时，什么场景会丢记录（落到条数）；"
        "② 只有 flock、没有 os.replace 时，什么场景会留下损坏的库（落到文件状态）。",
    ),
]

ANSWERS: dict[str, str] = {
    "Q1": (
        "答：先说一个容易看漏的前提：反调顺序不会让 write 判错，只会让 reason 说谎。\n"
        "把 12 条候选按 duplicate → expired → too_short 重跑一遍，reason 和正确顺序【一条都没变】\n"
        "（表①②跑过：too_short 1 条、duplicate 3 条、ok 7 条，两种顺序完全一致）。\n"
        "原因很直白：CANDIDATES 里恰好没有「又短又重复」也没有「又过期又重复」的候选。\n"
        "所以这个 bug 在日常数据里不会自己冒出来，只有断言里专门造的两条用例抓得住 —— 这就是那两条断言存在的全部意义。\n"
        "\n"
        "错误结论一：短废话被记成「重复」，于是看不见自己每天在扔多少废话。\n"
        "  例子：候选『好的，收到』（CANDIDATES 第 1 条，3 token < MIN_TOKENS=8）。\n"
        "        库里再放一条同文的（断言 tiny_dup 就是这么造的：decide_write(tiny_dup, [tiny_dup])）。\n"
        "        正确顺序 → too_short；反调顺序 → duplicate（判据 ① 同 id 先命中）。\n"
        "  为什么错：写不写都是 False，但归因错了。too_short 说的是「提炼阶段根本不该产出这种候选」，\n"
        "        duplicate 说的是「去重不够聪明」。记成 duplicate，你会去调相似度阈值，而真正该改的是上游提炼 prompt；\n"
        "        同时「今天扔了多少废话」这个数被并进了 duplicate，审计日志里那个最该看的指标永远是 0。\n"
        "        短文本还有一层坑：二元组集合小、分母小，稍微变一下就冲过 0.9（实测『今天下午三点开会讨论验收』12 字 / 6 token，\n"
        "        末尾加个『了』→ 相似度 0.917 ≥ 0.9），一条全新的废话会被判成「库里已有」而无声丢掉。\n"
        "\n"
        "错误结论二：过期被记成「重复」，于是永远不知道库里有东西在腐烂。\n"
        "  例子：EXISTING[2]『用户上次问的是异步并发怎么测加速比』，episodic，40 天前（TTL_DAYS[episodic]=30）。\n"
        "        它自己就在库里，所以同 id 命中 duplicate。断言 aged 用的正是这条：\n"
        "        正确顺序 → expired；反调顺序 → duplicate。\n"
        "  为什么错：expired 是全链路里唯一会说「库里有一条已经不能用了」的信号。\n"
        "        记成 duplicate，那条 40 天的 episodic 就永远挂在库里 —— 去重逻辑不会删它（它只是「重复」，不是「无效」），\n"
        "        也没有任何一步会触发清理。三个月后用户问「上次我们聊了什么」，答出来的是三个月前那件事，\n"
        "        而日志里干干净净，一条 expired 都没有。\n"
        "\n"
        "一句话收口：too_short / expired 是【这条该不该存在】，duplicate 是【这条是否已存在】。\n"
        "存在性问题必须排在存在性之前判完，否则后面那条会把前面两条的信号全部吃掉。"
    ),
    "Q2": (
        "答：① 自增序号在两种情况下会把两条不同的记忆认成同一条。\n"
        "  (a) 计数器不唯一。id 只跟「写入顺序」有关，跟内容无关。多进程同时写、\n"
        "      每个会话各开一份库再合并、或者进程崩在「已写入 JSON、计数器还没更新」中间，\n"
        "      都会出现两个 #7 —— 一个是「用户是金融 PM」，一个是「下午三点开会」。\n"
        "      decide_write 判据 ①（同 id 即重复）会把后写入的那条直接丢掉，而且是静默丢：日志写着 duplicate，看着像正常工作。\n"
        "  (b) 序号会漂。做过一次 TTL 清理，删掉中间那条，后面全部前移，原来的 #8 变成 #7。\n"
        "      同一个 id 前后指向两件不同的事，所有按 id 回溯的历史全部失真。\n"
        "  反过来它还有个毛病：同一句话写两次拿到两个不同 id，判据 ① 永远不命中，去重只剩相似度一条腿。\n"
        "\n"
        "② uuid 会让 M1 的「id 稳定：同一条候选两次 → 同一个 id」永远红（就是 make_record(messy) 调两次比 id 那条）。\n"
        "  它在防三件事：\n"
        "    · 去重。判据 ① 依赖「同一内容任何时刻算出同一个 id」。uuid 之下这条判据永久失效，\n"
        "      M2 只剩 _similar ≥ 0.9 一条腿，而那条要求 scope 和 kind 都相同，比 id 弱得多。\n"
        "    · 可回溯。id 是日志那行的主语。随机 id 意味着「这条记忆是哪次会话写进来的」问不出来。\n"
        "    · 可覆盖。想「更新一条记忆」得先能再次算出它的 id；uuid 只能新增，库会无限长。\n"
        "  顺带说 id 为什么不长成 kevin:semantic:用户喜欢表格…：断言「id 里不含正文」「id 不长于 80 字符」在防的\n"
        "  是同一件事 —— id 要能在日志里一眼扫过去，正文里可能有换行、URL、别人的名字。\n"
        "\n"
        "③ 挡不住。id 是 text 的哈希，改一个字就完全变。\n"
        "  今天靠 M2 判据 ②：同 scope + 同 kind + _similar ≥ 0.9。但它只挡得住微扰：\n"
        "  断言里那条 near 是原句后面多加了一个句号，相似度 0.944 ≥ 0.9，挡住了。\n"
        "  真·同义改写挡不住，实测：『用户喜欢表格优先、编号清晰的中文输出』vs『用户偏好表格形式的中文回复，编号要清楚』\n"
        "  → 相似度 0.167，id 不同，两条都会进库、都会被取出来，在 prompt 里占两行说同一件事。\n"
        "  这是字符二元组的天花板（它只看相邻两字，不懂词义），也正是 W12 换 embedding 要解决的那件事。\n"
        "  今天能做的兜底只有一条：把提炼 prompt 收紧，让模型自己少产同义候选 —— 检索端筛不掉的东西，别指望它筛。"
    ),
    "Q3": (
        "答：链是 M3 选中 → M4 成块 → 拼进 system → 发出去 → 模型用不用。四个环节三个能断的点，按顺序查。\n"
        "前提先排掉一个假信号：hits 为空不等于链断了。上面 --demo 跑出来，『9 人』那条被 M2 判成 duplicate 根本没进库，\n"
        "所以模型不可能提到它 —— 查之前先看表② 那条到底进没进库。\n"
        "\n"
        "断点一：M3 选中的三条本身就不含答案（选上了，但选错了）。\n"
        "  典型成因：该选的那条被 over_budget 挤掉了；或者一堆 score 并列 0.400（新近度全为 1，相关性没拉开），\n"
        "  排序退化成 tie-break，取回来的全是「下午三点开会」这类噪音 —— 表③ 注 2 写的就是这个。\n"
        "  不花钱的判法：跑 --demo 看表③，肉眼核对 selected 的 text 里有没有那四个关键词；\n"
        "  再断言 got['used_tokens'] 和 MEMORY_BUDGET_TOKENS 的差值（差得多 = 预算没用满，是被挤掉了还是本来就只这些）；\n"
        "  以及断言 dropped 里那条的 reason 是不是 over_budget。全离线。\n"
        "\n"
        "断点二：选中了但没进 system（M4 或拼接这一步丢了）。\n"
        "  典型成因：render_memory_block 返回了空串，_run_real 里那句 `+ (\"\\n\" + block if block else \"\")` 静默短路；\n"
        "  或者 block 拼到了 user 那条；或者 W9 的压缩/裁剪把 system 之后整段挤掉了。\n"
        "  不花钱的判法：这一层全是纯字符串，直接断言三件事 ——\n"
        "  `render_memory_block(got['selected']) != ''`（M4 契约第 1 条的反向检查）、\n"
        "  `block in system`、`messages[0]['role'] == 'system' and block in messages[0]['content']`。\n"
        "  --real 开头那三行统计（选中 N 条 / 用掉 N token / system 长度 N 字符，其中记忆块 N 字符）就是为这一步准备的：\n"
        "  记忆块字符数为 0 而 selected 非空，断点就在这儿，一眼定位。\n"
        "\n"
        "断点三：进了 system，模型没用（这才轮到怀疑模型侧）。\n"
        "  典型成因：记忆是陈述句，而 QUERY 是「上次我们聊了什么」这种需要主动回忆的开放式问法，模型没这个动机去翻；\n"
        "  或者记忆块压在 system 末尾被更硬的指令盖过；或者 thinking 关掉后 temperature 太低，直接给了句客套话。\n"
        "  不花钱的判法：把 call_llm 换成一个假模型 —— 原样回显它收到的 messages，跑完整 _run_real 流程。\n"
        "  回显里有记忆原文 = 链是通的，问题在提问方式/指令写法；回显里没有 = 还在你自己代码里，回到断点二。\n"
        "  （_preflight 已经在最前面挡了一道：M1–M3 没通就不许真跑，那是在花钱看 traceback。）\n"
        "\n"
        "顺序别乱：先确认「在库里」，再确认「被选中」，再确认「进了 prompt」，最后才怀疑模型。\n"
        "反过来做的话，你会花一次钱去验证一个 M4 返回空串的 bug。"
    ),
    "Q4": (
        "答：先按时序把这件事写出来（A、B 各 7 条，A 加 r_a，B 加 r_b）：\n"
        "  t1  A: load_store → 拿到 7 条快照 SA\n"
        "  t2  B: load_store → 拿到 7 条快照 SB          # 两个快照内容一模一样，都是「旧库」\n"
        "  t3  A: decide_write(r_a, SA) → ok             # r_a 不在 SA 里\n"
        "  t4  B: decide_write(r_b, SB) → ok             # r_b 不在 SB 里，B 根本不知道 A 要写什么\n"
        "  t5  A: save_store(SA + [r_a]) → 磁盘 8 条\n"
        "  t6  B: save_store(SB + [r_b]) → 磁盘 8 条     # B 那 8 条 = 旧 7 条 + r_b，把 A 的写入整份盖掉\n"
        "结论三条：\n"
        "  · 磁盘上 8 条，不是 9 条。丢的是 r_a —— 准确说丢的是「先写完的那一个」，"
        "谁后 save 谁赢，跟谁的内容更新毫无关系，纯粹由 t5/t6 的先后决定，所以每次跑可能丢不同的一条。\n"
        "  · A 返回 written=[r_a]，B 返回 written=[r_b]，两边都报告成功。这是最坏的一种失败："
        "返回值在撒谎，日志里两条都是 ok，异常一个没有。r_a 不是写失败，是从来没被写进最终那份文件。\n"
        "  · 顺带一个更阴的后果：如果 r_b 与 r_a 是同 scope 同 kind 的近重复，B 判重时看的是不含 r_a 的旧快照，"
        "于是判成 ok。库里之后就会出现两条 0.95 相似的记录 —— 判重逻辑没坏，它只是拿旧库判的。\n"
        "\n"
        "把 flock 只加在 save_store 那一行外面：不能解决。\n"
        "  加了之后 t5/t6 会排队，B 一定等 A 写完才写。但 B 手里拿的还是 t2 那份 7 条快照，"
        "它排到队之后照样把「旧 7 条 + r_b」整个 dump 出去 —— 写是串行了，覆盖还是覆盖，磁盘仍然 8 条、仍然丢 r_a。\n"
        "  原因：这个 bug 的根不在「两个人同时写文件」，而在「读和写之间隔了一个窗口」。"
        "决定丢不丢的是 t2 那次读，不是 t6 那次写。锁没罩住读，就等于没锁。\n"
        "\n"
        "为什么锁的范围必须覆盖「读 → 判 → 写」：\n"
        "  这是一次 check-then-act（先检查库里有没有，再决定写不写）。检查所依据的状态，"
        "必须保证到动作发生为止没有别人动过 —— 否则检查的结论在动作那一刻已经过期（TOCTOU）。"
        "锁要锁的是这个「不变量成立的区间」，不是最后那个落盘调用。\n"
        "  M5 的写法就是这个道理：进锁之后才 load_store(path)（契约 2 强制重读，不许用调用方的旧快照、"
        "不许模块级缓存），判完再 save_store，出锁。这样 B 进锁时读到的已经是「含 r_a 的 8 条」，"
        "decide_write 对着真库判，最后磁盘 9 条，两个 written 都真实。\n"
        "  代价要说清楚：读也被串行了，写库期间别人只能等。记忆库这个量级（几百条 JSON）完全值；"
        "真到了读多写少扛不住，再上 CAS（写回时校验版本号，冲突就重读重判），那是另一套机制了。\n"
        "\n"
        "一句话：原子写解决「半个文件」，锁解决「丢更新」，两件事互不替代（详见 Q6）。"
    ),
    "Q5": (
        "答：① 静默保留会在什么时候、以什么症状爆出来。\n"
        "  先说这个状态怎么来的：id = hash(scope + kind + text)。同 id 异文在正常写入路径上不可能出现，"
        "它只有两个来源 —— 有人直接编辑了 JSON 里的 text（改了正文没重算 id），或者哈希规则换了版本"
        "（改了分隔符 / 摘要长度 / 归一化方式），旧库整批 id 都对不上新算法。\n"
        "  静默留一条 = 静默丢一条，而且丢的那条没有任何痕迹。爆出来的时机比合并晚得多，症状大致三种：\n"
        "    (a) 你改过的记忆「活不回来」。把库里那条写错的事实改成『带 11 人团队』，下次合并留了 created_at 更早的旧文本"
        "（旧库时间一定更早），改动被吃掉。新会话取记忆，模型还是答『9 人』。你已经在文件里改过了，"
        "于是会去怀疑模型、怀疑检索 —— 而这一步离真正的现场（三天前那次 merge）隔了好几天，不可复现。\n"
        "    (b) 更糟：只要 id 还判重，这条错记忆就再也修不掉。库里那条的 text 已经和它的 id 不自洽了，"
        "M2 判据 ① 是同 id 即重复 —— 你重新提炼出正确的那条，算出的正是同一个 id，被永久判成 duplicate。"
        "症状是「我明明改了，它永远回到旧值」。这就是为什么必须当场炸：id 与 text 的对应关系是整套去重的地基，"
        "它一坏，后面每一步都在拿坏数据判重。\n"
        "    (c) 换版本时的批量静默缩水。哈希规则一改，两库 id 大面积错位或撞车，合并完条数对不上，"
        "没有异常、没有日志，只有库变小了 —— 等发现时原始那份已经被合并结果覆盖掉了。\n"
        "  所以契约要求抛 ValueError 且消息带 id：这不是洁癖，是把「几天后一个查不出根因的数据腐坏」"
        "换成「当场一个能指出改哪行的报错」。宁可合并失败、库保持原样，也不要「成功」但少一条。\n"
        "  补一句边界：这条只针对异文。同 id 同文（备份恢复、两台机器同步同一条）是正常情况，"
        "必须安静地合成一条并保留更早的 created_at —— 一律抛异常的话，幂等就没法成立了。\n"
        "\n"
        "② 输出不定死排序、直接按 dict / set 的遍历顺序拼，会破坏交换性和幂等。\n"
        "  · 交换性 merge(a,b) == merge(b,a)：dict 是插入序，先塞 left 再塞 right，"
        "输出就是「left 的行在前、right 的行在后」。于是 merge(a,b) 和 merge(b,a) 装的是同一批记录、"
        "条数也一样，只是行的次序不同 —— 列表比较直接红（断言 swapped == got 抓的就是这个）。"
        "实际后果：A 机器和 B 机器对同一对库做合并，得到两份内容相同但字节不同的文件，"
        "同步/git diff 每次都报「整份文件变了」，你根本看不出到底哪几条变了。\n"
        "  · 幂等 merge(merge(a,b), b) == merge(a,b)：每合一次都按当次插入顺序重排一遍，"
        "于是第二次合并会给出第三个次序。反复同步 = 每次同步都产生一次无意义的整文件重写，"
        "「合并过没有」这个状态在磁盘上不可判断（断言 merge(合并结果, 右库) == 合并结果 抓的就是它）。"
        "更现实的危害是备份：每天合并一次就每天生成一份新指纹，你没法用文件哈希判断今天要不要备份。\n"
        "  · 附带还有一条：set 的遍历顺序受 PYTHONHASHSEED 影响，同一份数据两次进程给出两个顺序，"
        "日志就不可比 —— 这也是契约第 4 条把顺序写死成 created_at 升序 → id 升序的原因，"
        "它让结果只取决于内容，不取决于「谁在左、输入怎么排、这次进程哈希种子是多少」。\n"
        "  一句话：id 升序那级 tie-break 不是给美观用的。created_at 会大量并列（同一批写进来的记忆时间常常一样），"
        "少了这一级，排序就退化成「看谁先被遍历到」，上面两条性质一起丢。"
    ),
    "Q6": (
        "答：两样东西守的是两个不同的洞。os.replace 守「文件内容的完整性」（读者永远只能看到一份完整 JSON），"
        "flock 守「状态的完整性」（不会有人基于过期快照把别人的写入盖掉）。"
        "os.replace 的原子性是「单个文件在目录项上被整体替换」，它压根不知道你想往这份文件里加什么、"
        "也不知道别人正在往里加什么 —— 它保证你写的那一份是完整的，不保证那一份是最新的。\n"
        "\n"
        "① 只有 os.replace、没有 flock：丢记录，条数直接对不上（今天实测过，两种坏法都真出现了）。\n"
        "  (a) 静默丢 —— 丢更新，就是 Q4 那个时序搬到 6 个线程上。"
        "库里 4 条，6 路各提交 2 条，期望 16 条；因为每路都在锁外先 load 到同一份 4 条快照，"
        "最后写盘的那一路把前面 5 路全盖掉，实测最终 6 条，静默丢了 10 条。"
        "每一路返回的 written 都是 2 条、都是成功，异常一个没有，日志干干净净。\n"
        "  (b) 直接炸 —— 更难看的一种。save_store 的临时文件名是固定的 <store>.json.tmp，"
        "两个写者共用同一个 tmp：甲写完后 os.replace 把 tmp 移走，乙还在往这个路径写/也要 replace，"
        "拿到的是 FileNotFoundError。6 线程实测：4 次异常，最终库里只剩 2 条（期望 12）。"
        "所以「原子写」在并发下自己就是竞争点 —— 它假设自己是这份文件唯一的写者。\n"
        "  这两个数合起来正是表⑤ 那句注的来历：没有锁，这里通常只剩 6–8 条，"
        "少的那些不是失败，是静默丢失。os.replace 一条都救不了，因为它管的粒度是「一次写」，不是「一轮读-判-写」。\n"
        "\n"
        "② 只有 flock、没有 os.replace（直接 open(path, 'w')）：库会留下半个文件，整库作废。\n"
        "  open(p, 'w') 第一步就把文件截断成 0 字节，然后 json.dump 一段段往里写。"
        "从截断到写完之间有一个窗口，三种情况都会把库钉死在这个残缺状态：\n"
        "    · 写一半进程被杀（OOM、Ctrl-C、机器重启、磁盘满抛 OSError）。"
        "锁在 finally 里会释放，但文件已经是 `[\\n  {\"id\": \"kevin:sem` 这种半截 —— 锁保证不了「写完了」。\n"
        "    · 不 flock 的读者撞上来。load_store 是不加锁的（M3 取记忆时谁也不会去抢那把锁），"
        "它可能在窗口里读到截断后的文件。跨进程同理：另一个终端里正在跑 --demo 的进程不会主动来排队。\n"
        "    · flock 是建议锁，挡不住编辑器 / 手滑的 > 重定向 / 别的没 flock 的脚本。这类写者一出现，库照样坏。\n"
        "  症状固定是下一次启动时 load_store 抛 json.decoder.JSONDecodeError，"
        "而 load_store 里「文件不存在 = 空库」这条兜底救不了它 —— 文件在，只是坏了。"
        "于是整库作废：要么删了从零开始（几周的记忆全没），要么手写脚本抢救。"
        "注意这条不是「丢一条」，是「全丢」，量级完全不同。\n"
        "  os.replace 正好补这一刀：新内容先写进 tmp，写完 fsync-level 地落定，再用一次目录项替换换掉旧文件。"
        "任何读者在任何时刻打开路径，看到的都是完整的旧版本或完整的新版本，不存在中间态；"
        "写一半崩了，原库文件被原地留着，tmp 变成垃圾文件，下次启动照常工作。\n"
        "\n"
        "收口：M5 两样都用，而且顺序不能换 —— 进 flock（拿到唯一写者的位置）→ load 最新库 → decide → "
        "save_store（原子换掉文件）→ 出锁。锁负责「只有我能动」，os.replace 负责「动到一半也不会把人淹死」。"
        "少前者丢更新，少后者一次崩溃全库报废。"
    ),
}


def _show_questions() -> None:
    for tag, text in QUESTIONS:
        print(f"{tag} {text}\n")
        print(ANSWERS.get(tag, "答：\n\n"))
        print("-" * 96)


# ===============================================================
# 十三、入口
# ===============================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="W11 跨会话记忆（无答案骨架）：Day1 M1–M4 ｜ Day2 M5–M7")
    ap.add_argument("--demo", action="store_true", help="七张表（零成本）")
    ap.add_argument("--questions", action="store_true", help="Q1–Q6")
    ap.add_argument("--real", action="store_true", help="真调一次 DeepSeek（花钱）")
    ap.add_argument("--limit", type=int, default=1, help="--real 跑几次")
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
