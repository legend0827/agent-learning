"""W9 练习骨架 · Day3（12-02）：三种手法的组合顺序与回退链

前两天的零件已经有了：
    Day1  T1 裁剪（免费）  T2 外置（免费，一次磁盘 IO）
    Day2  C1 读 usage     C2 预测下一轮     C3 三出口
    W5    E1–E4 压缩（花钱，一次请求，有损不可逆）

今天回答的问题只有一个：
    当「裁剪 + 外置 + 压缩」都在手边时，先动哪一个？某一手失败了退到哪？

三条口径（今天要能口述）：
    1. 顺序不是按「谁省得多」排，是按【代价 × 可逆性】排：
       裁剪 0 请求 0 语义损失 → 外置 0 请求但改了工具结果的形态 → 压缩 1 次请求且不可逆。
       所以哪怕压缩能省 10 倍，也必须排在最后。
    2. 免费的手可以「部分解决」，付费的手必须「一次解决」：
       裁剪省一点是一点；压缩如果压完还装不下，这钱就是白花的，不许压。
    3. 压缩不能当第一步，不只是因为贵 —— 是因为【压缩请求自己也要装得下】。
       你要缩的那段历史，正是压缩请求要发出去的内容；它先爆了，压缩这条路根本走不通。

用法：
    .venv/bin/python w9_compose_skeleton.py                # 自检（零成本，不联网，不写盘）
    .venv/bin/python w9_compose_skeleton.py --demo         # 两张表（真值表 + 组合执行）
    .venv/bin/python w9_compose_skeleton.py --questions    # 只看文末 3 道题

任务（必修 1 + 加分 1）：
    M1 choose_stage       选下一级：none / trim / externalize / compact / impossible（必修）
    M2 compose_context    执行器：逐级重量、失败回退、留证据（加分，12-03 早补）

规则：
1. 每个 TODO 自己写。检查器里的期望场景是手算过的，照着填不算会。
2. 默认运行不花钱：自检全用假 estimate / 假 compact_fn，零请求。
   今天没有 --real。真实缓存实验在 12-03（约 ¥0.006，先 --limit 1 验接线）。
3. 硬依赖 W9 Day1 的 T1 / T2（裁剪、外置，已 3/3）。它们没写时 --demo 直接 exit 2。
4. 不重写压缩。压缩函数由调用方以 compact_fn 注入 —— 今天只决定【要不要花这笔钱】。
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import unicodedata
from copy import deepcopy
from pathlib import Path
from typing import Callable

from w5_budget_skeleton import estimate_messages_tokens
from w9_context_skeleton import (
    externalize_tool_result,
    long_doc,
    trim_history,
)

# ---------------------------------------------------------------
# 给好的部分：常量
# ---------------------------------------------------------------

#: 手法的固定顺序。注意：它是【常量】，不是每次按收益排序算出来的。
#: 理由见 §10.1：顺序由「代价 × 可逆性」决定，与本次能省多少无关。
STAGE_ORDER: tuple[str, ...] = ("trim", "externalize", "compact")

#: 压缩后大致保留多少比例（经验值，用来【估】压缩能省多少）。
#: 这也是压缩排在最后的第三个理由：它的收益只能估，你不知道花完钱能不能解决。
COMPACT_KEEP_RATIO: float = 0.25

#: 压缩请求自己的额外开销：摘要指令 + 输出预算（token）
COMPACT_OVERHEAD_TOKENS: int = 600

#: 模型的窗口上限（token）。真实项目从文档查，这里给一个够用的常量
MODEL_WINDOW_TOKENS: int = 64000

#: state 必须有的五个键。缺一个就报错 —— 不许用 .get 兜底（兜底会把「忘了传」变成「省 0」）
STATE_KEYS: tuple[str, ...] = (
    "tokens",
    "trim_gain",
    "externalize_gain",
    "compact_gain",
    "compact_fits",
)


# ---------------------------------------------------------------
# 给好的部分：样本
# ---------------------------------------------------------------


def fixture_compose(
    turns: int = 8, *, tool_turn: int = 7, tool_chars: int = 3000
) -> list[dict]:
    """造一段「最后几轮里有一个超大工具结果」的对话（组合场景用）。

    设计意图：tool_turn 靠后 → 裁剪（保最近 K 轮）会把这一轮留下，
    于是「裁剪之后还超、必须靠外置」这种组合真的会出现。
    """
    msgs: list[dict] = [
        {"role": "system", "content": "你是我的笔记助手，只根据笔记回答。"}
    ]
    for i in range(1, turns + 1):
        msgs.append({"role": "user", "content": f"第{i}轮问题：第 {i} 节讲了什么？"})
        if i == tool_turn:
            cid = f"call_big_{i:02d}"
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
                                "arguments": '{"path": "big.md"}',
                            },
                        }
                    ],
                }
            )
            msgs.append(
                {"role": "tool", "tool_call_id": cid, "content": long_doc(tool_chars)}
            )
        msgs.append(
            {"role": "assistant", "content": f"第{i}轮答复：就是注意力预算那一节。"}
        )
    return msgs


def _fake_est(messages: list[dict]) -> int:
    """假估算：按字符数。检查器用它，避免依赖 tokenizer 的细节。"""
    return sum(len(str(m.get("content", ""))) for m in messages)


def make_counting_compact(target_chars: int = 30):
    """造假压缩函数：返回一条短摘要，并记录被调用了几次。

    为什么要能数次数：今天最贵的一个错误是「压完仍超也照压」——
    这种错在结果上看不出来（还是 impossible），只能靠【它到底花没花钱】抓。
    """
    calls = {"n": 0}

    def _compact(messages: list[dict]) -> list[dict]:
        calls["n"] += 1
        return [
            deepcopy(messages[0]),
            {
                "role": "user",
                "content": "【已压缩】早期对话摘要：" + "要点。" * (target_chars // 3),
            },
        ]

    _compact.calls = calls  # type: ignore[attr-defined]
    return _compact


# ---------------------------------------------------------------
# M1 · 选下一级（必修）
# ---------------------------------------------------------------


def choose_stage(
    state: dict,
    *,
    budget_tokens: int,
    reserve_tokens: int = 0,
) -> dict:
    """TODO M1：给定当前状态，选出【下一步做哪一手】

    参数
        state    五个键的 dict（都由 probe_gains 算好，你只用不填）：
                   tokens            int      现在要发出去多少（estimate 口径）
                   trim_gain         int|None 裁剪能省多少；None = 还没试，不知道
                   externalize_gain  int|None 外置能省多少；None = 不可用（没有落盘目录等）
                   compact_gain      int|None 压缩【估】能省多少；None = 没有压缩函数
                   compact_fits      bool     压缩请求自己装不装得下
        budget_tokens   窗口预算（服务端上限）
        reserve_tokens  留给本轮输出的座位（真实项目别给 0）

    契约（逐条都要满足）
        1. state 必须是 dict，且五个键【全在】。缺键 → ValueError。
           不许 `state.get(k, 0)`：兜底会把「忘了传 externalize_gain」变成
           「外置省 0」，于是白白跳过一手，还不报错。
        2. 校验：tokens 非负 int；budget_tokens 正整数；reserve_tokens 非负 int；
           两个都排除 bool（True 也是 int）。reserve_tokens >= budget_tokens → ValueError
           （预算本身设错，不是数据问题）。
        3. 三个 gain：非负 int（排除 bool）或 None。compact_fits 必须是 bool，不是 bool 就 ValueError。
        4. usable = budget_tokens - reserve_tokens
        5. tokens <= usable → stage="none"，边界站在被保护对象宽松的一侧（恰好等于算装得下）。
        6. 超了，按 STAGE_ORDER 顺序找【第一个】满足条件的一级：
             trim        : trim_gain 不是 None 且 > 0
             externalize : externalize_gain 不是 None 且 > 0
             compact     : compact_gain 不是 None 且 > 0 且 compact_fits 为 True
                           且 tokens - compact_gain <= usable
           找到就返回那一级。
        7. 一级都不满足 → stage="impossible"（不是异常，是正常返回值）。
        8. 返回 {"stage": str, "usable": int, "reason": str}，
           reason 是给人看的一句话，必须含 tokens 与 usable 两个数字（千分位可以），
           并且说清「停在哪」：装得下 / 选了哪一级 / 缺哪一级 / 压完仍超 / 压缩装不下。

    ⚠️ 三处不对称，想清楚再写
        · 裁剪和外置：【有正收益就做】，哪怕省完还是超 —— 免费的手，做一点赚一点，
          下一轮接着选下一级。不要写成「省完必须够」。
        · 压缩：【必须省完才做】。它是唯一花钱的一手，压完还超 = 这笔钱白花，
          而且摘要已经是有损的。所以它的条件比前两级多一条 `tokens - gain <= usable`。
        · order 是常量，不是 `sorted(gains, reverse=True)`。收益排序会把压缩提前，
          那正好把「先做不改语义的」这条原则推翻。
    """
    # ---- 1. 契约 1：state 必须是 dict，五个键【全在】----
    # 这里刻意不用 state.get(k, 0)：兜底会把「调用方忘了传 externalize_gain」
    # 变成「外置省 0」，于是白白跳过一手免费的优化，而且一声不响。
    # 「忘了传」是 bug，必须当场炸；「省 0」是事实，可以正常参与判断。
    if not isinstance(state, dict):
        raise ValueError("state 必须是 dict")
    missing = [k for k in STATE_KEYS if k not in state]
    if missing:
        raise ValueError("state 缺少键：" + " / ".join(missing))

    tokens = state["tokens"]
    trim_gain = state["trim_gain"]
    externalize_gain = state["externalize_gain"]
    compact_gain = state["compact_gain"]
    compact_fits = state["compact_fits"]

    # ---- 2. 契约 2：数值校验（bool 要单独排除）----
    # Python 里 bool 是 int 的子类，True == 1。不排除的话 tokens=True
    # 会被当成「1 个 token」放过去，闸门永远开得起来。
    def _is_nonneg_int(v: object) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and v >= 0

    if not _is_nonneg_int(tokens):
        raise ValueError("tokens 必须是非负 int")
    if (
        isinstance(budget_tokens, bool)
        or not isinstance(budget_tokens, int)
        or budget_tokens <= 0
    ):
        raise ValueError("budget_tokens 必须是正整数")
    if not _is_nonneg_int(reserve_tokens):
        raise ValueError("reserve_tokens 必须是非负 int")
    # reserve >= budget 说明预算本身设错了（连一个字的输出都留不下）。
    # 这是配置错误，不是「装不下」，所以抛异常而不是返回 impossible ——
    # 返回 impossible 会让人以为数据太大，实际是参数写反了。
    if reserve_tokens >= budget_tokens:
        raise ValueError("reserve_tokens 必须小于 budget_tokens（预算本身设错了）")

    # ---- 3. 契约 3：三个 gain 只能是「非负 int」或「None」----
    # None 的含义是【不知道 / 不可用】，0 的含义是【确认省不了】，两者不能合并。
    # 合并之后「还没试裁剪」和「裁了白裁」看起来一样，回退链就会走错。
    for key, value in (
        ("trim_gain", trim_gain),
        ("externalize_gain", externalize_gain),
        ("compact_gain", compact_gain),
    ):
        if value is not None and not _is_nonneg_int(value):
            raise ValueError(f"{key} 必须是非负 int 或 None")
    # compact_fits 不许用真值代替布尔：传 "yes" / 1 进来的人，
    # 多半是没算过这一条，放过去等于把「压缩请求自己会不会爆」这个判断丢掉。
    if not isinstance(compact_fits, bool):
        raise ValueError("compact_fits 必须是 bool")

    # ---- 4. 契约 4/5：可用额度，以及「装得下就什么都不做」----
    usable = budget_tokens - reserve_tokens
    # 边界用 <=（恰好等于算装得下）：判据要站在被保护对象【宽松】的一侧。
    # 写成 < 会让「明明刚好够」的请求被白白拦下，还报一个 impossible 出来误导人。
    if tokens <= usable:
        return {
            "stage": "none",
            "usable": usable,
            "reason": (f"tokens={tokens} 已装得下 usable={usable}，什么都不用做。"),
        }

    # ---- 5. 契约 6：超了，按【固定顺序】找第一个可用的一级 ----
    # 顺序是模块常量 STAGE_ORDER，不是按收益排序算出来的：
    # 排序会把「省得最多」的压缩提到最前，正好推翻「先做免费且不改语义的」这条原则。
    # gains 用「名字 → 值」的表存，是为了让循环体和 STAGE_ORDER 共用一份顺序定义。
    gains: dict[str, int | None] = {
        "trim": trim_gain,
        "externalize": externalize_gain,
        "compact": compact_gain,
    }
    for stage in STAGE_ORDER:
        gain = gains[stage]
        # None（没试/不可用）和 0（确认省不了）都跳过：只有【正的、已知的】收益才值得做。
        if gain is None or gain <= 0:
            continue
        if stage != "compact":
            # 免费的两级：只看 gain > 0，【不要求省完够用】。
            # 省一点是一点，剩下的下一轮再选下一级 —— 免费的没有「白做」这一说。
            return {
                "stage": stage,
                "usable": usable,
                "reason": (
                    f"tokens={tokens} 超出 usable={usable}，"
                    f"选 {stage}（可省约 {gain}，免费，先做这一手）。"
                ),
            }
        # ---- 压缩：比前两级多两道门槛，两道都是「钱」和「结构」的门槛 ----
        # 门槛 A：压缩请求自己要先发得出去。要缩的那段历史，正是这次请求的输入，
        #         它自己先爆窗口，这条路根本走不通（不是贵不贵的问题）。
        if not compact_fits:
            return {
                "stage": "impossible",
                "usable": usable,
                "reason": (
                    f"tokens={tokens} 超出 usable={usable}，"
                    f"压缩请求自身装不下窗口，这条路走不通。"
                ),
            }
        # 门槛 B：必须【估着能省完】才允许花这笔钱。
        # 压完仍超 = 一次请求费白花 + 摘要已经是有损的，双输。
        if tokens - gain > usable:
            return {
                "stage": "impossible",
                "usable": usable,
                "reason": (
                    f"tokens={tokens} 超出 usable={usable}，"
                    f"压缩估省 {gain} 后仍超，不许花这笔白花的钱。"
                ),
            }
        return {
            "stage": "compact",
            "usable": usable,
            "reason": (
                f"tokens={tokens} 超出 usable={usable}，"
                f"前两级已无收益，选 compact（估省 {gain} 后可装下）。"
            ),
        }

    # ---- 6. 契约 7：一级都不满足 → 正常返回 impossible ----
    # 不抛异常：「装不下」是这个决策函数的合法结论，调用方要拿它去改预算/换策略。
    # reason 要把【每一级为什么不行】分开说清：None（没试过/不可用）和
    # 0（确认省不了）是两件事，混成一句「没有收益」就没法排查了。
    blockers: list[str] = []
    for stage in STAGE_ORDER:
        gain = gains[stage]
        if gain is None:
            blockers.append(f"{stage} 不可用/未试")
        else:
            blockers.append(f"{stage} 省 0")
    return {
        "stage": "impossible",
        "usable": usable,
        "reason": (
            f"tokens={tokens} 超出 usable={usable}，"
            + "、".join(blockers)
            + "，三级都下不了手。"
        ),
    }


# ---------------------------------------------------------------
# 给好的部分：算 state（dry-run，全部本地）
# ---------------------------------------------------------------


def probe_gains(
    messages: list[dict],
    *,
    keep_recent_turns: int,
    threshold_chars: int,
    out_dir: Path | None,
    compact_fn: Callable[[list[dict]], list[dict]] | None,
    estimate: Callable[[list[dict]], int] = estimate_messages_tokens,
) -> dict:
    """已给好：算一份 state 喂给 choose_stage。

    三种 gain 的来源不一样，这是今天要理解的重点：
        trim_gain        真跑一遍裁剪（纯函数、免费）→ 拿差值
        externalize_gain 真跑一遍外置 → 拿差值。注意：外置的「试」就是「真做」，
                         文件真的写下去了 —— 所以 T2 的幂等是硬要求，不是洁癖。
        compact_gain     只能【估】：tokens × (1 - COMPACT_KEEP_RATIO)。
                         你没法不花钱就知道摘要后多大，这就是它排最后的原因之一。
    """
    tokens = estimate(messages)

    trim_gain: int | None
    try:
        _, rep = trim_history(
            messages,
            budget_tokens=10**9,  # 预算放到无穷大 → 只按 keep_recent_turns 裁
            keep_recent_turns=keep_recent_turns,
            estimate=estimate,
        )
        trim_gain = max(0, tokens - int(rep["tokens_after"]))
    except Exception:  # noqa: BLE001  试不了就说不知道，不要当成 0
        trim_gain = None

    externalize_gain: int | None
    if out_dir is None:
        externalize_gain = None
    else:
        try:
            probe = deepcopy(messages)
            for m in probe:
                if m.get("role") == "tool":
                    r = externalize_tool_result(
                        str(m.get("content", "")),
                        call_id=str(m.get("tool_call_id", "x")),
                        out_dir=Path(out_dir),
                        threshold_chars=threshold_chars,
                    )
                    if r["externalized"]:
                        m["content"] = r["content"]
            externalize_gain = max(0, tokens - estimate(probe))
        except Exception:  # noqa: BLE001
            externalize_gain = None

    if compact_fn is None:
        compact_gain: int | None = None
    else:
        compact_gain = int(tokens * (1 - COMPACT_KEEP_RATIO))

    return {
        "tokens": tokens,
        "trim_gain": trim_gain,
        "externalize_gain": externalize_gain,
        "compact_gain": compact_gain,
        # 压缩请求要发出去的内容 = 现在这段历史 + 摘要指令与输出预算
        "compact_fits": tokens + COMPACT_OVERHEAD_TOKENS <= MODEL_WINDOW_TOKENS,
    }


def apply_stage(
    stage: str,
    messages: list[dict],
    *,
    keep_recent_turns: int,
    threshold_chars: int,
    out_dir: Path | None,
    compact_fn: Callable[[list[dict]], list[dict]] | None,
    estimate: Callable[[list[dict]], int] = estimate_messages_tokens,
) -> list[dict]:
    """已给好：真正执行某一级，返回新的 messages（不改入参）。

    抛异常就让它抛 —— 怎么处理异常是 M2 的事（有的该跳过，有的该上报）。
    """
    if stage == "trim":
        out, _ = trim_history(
            messages,
            budget_tokens=10**9,
            keep_recent_turns=keep_recent_turns,
            estimate=estimate,
        )
        return out
    if stage == "externalize":
        if out_dir is None:
            raise ValueError("没有落盘目录，做不了外置")
        out = deepcopy(messages)
        for m in out:
            if m.get("role") == "tool":
                r = externalize_tool_result(
                    str(m.get("content", "")),
                    call_id=str(m.get("tool_call_id", "x")),
                    out_dir=Path(out_dir),
                    threshold_chars=threshold_chars,
                )
                if r["externalized"]:
                    m["content"] = r["content"]
        return out
    if stage == "compact":
        if compact_fn is None:
            raise ValueError("没有压缩函数，做不了压缩")
        return compact_fn(deepcopy(messages))
    raise ValueError(f"未知的 stage：{stage}")


# ---------------------------------------------------------------
# M2 · 执行器（加分，12-03 早补）
# ---------------------------------------------------------------


def compose_context(
    messages: list[dict],
    *,
    budget_tokens: int,
    reserve_tokens: int,
    keep_recent_turns: int = 3,
    threshold_chars: int = 500,
    out_dir: Path | None = None,
    compact_fn: Callable[[list[dict]], list[dict]] | None = None,
    estimate: Callable[[list[dict]], int] = estimate_messages_tokens,
) -> tuple[list[dict], dict]:
    """TODO M2（加分）：逐级执行，边做边量，失败了按规矩退

    契约
        1. 不许修改入参 messages（返回的也是新对象）。
        2. 循环：量一次 → choose_stage → 是 none/impossible 就停 → 否则做一级 → 再量。
           最多做 3 级（每级最多一次），做完仍超就 final="impossible"。
        3. 每一级做完必须【重新量】（重新调 probe_gains / estimate），
           不许用 `tokens -= gain` 推算 —— 压缩那一级的实际收益和你估的不一样，
           推算出来的数字看着合理，但它是假的。
        4. 外置抛异常（写不了盘、引用装不下）：不许崩，也不许当成成功。
           记一条 action（stage="externalize", gain=0, note=原因），然后【继续下一级】。
           理由：外置是免费的优化，失败只意味着「没省到」，任务还能往下走。
        5. 压缩抛异常：不许当成成功继续跑。记 note，final="impossible"，交回调用方。
           理由：压缩是最后的救命手，它失败就等于「真装不下」—— 必须有人知道（W8 的
           on_tool_error 同一套思路：失败了要说，别静默）。
        6. 返回 (new_messages, report)：
             report = {
               "tokens_before": int, "tokens_after": int, "usable": int,
               "actions": [{"stage", "tokens_before", "tokens_after", "gain", "note"}],
               "final": "ok" | "impossible",
             }
           tokens_after 必须是【对返回的 messages 重新估算】的结果。
        7. actions 里 stage 的顺序必须是 STAGE_ORDER 的子序列（不越级、不重复）。

    ⚠️ 最容易错的两处
        · 把 impossible 当成功：final 写死 "ok"，下一轮直接 400，而且日志里看不出原因
        · 用 `tokens -= compact_gain` 记账：压缩实际只留 30 字符，你却按估算的 25% 记账，
          账面上「装得下」，真实请求超窗口 —— 这是 W7「账平 ≠ 账对」的同一个病
    """
    # ---- 1. 契约 1：先深拷贝，之后所有操作只动副本 ----
    # 入参 messages 是调用方的对话历史（往往还要继续用于别处），
    # 就地改会让「上一轮发出去的内容」被悄悄改写，事后没法复现当时的请求。
    current = deepcopy(messages)

    # tokens_before 记的是【最初那一份】的量。
    # 检查器专门盯这一条：它必须是原始 messages 的估算值，不是某一级之后的值，
    # 否则「一共省了多少」这个结论就失去了基准。
    tokens_before = estimate(current)

    actions: list[dict] = []
    # tried 记录已经动过的手。两个用途：
    #   a) 契约 7：actions 必须是 STAGE_ORDER 的子序列 —— 不越级、不重复；
    #   b) 防原地打转：某一级做完之后，probe_gains 可能还算出「有收益」
    #      （比如裁剪后外置又算出收益、外置后裁剪又算出收益），
    #      把做过的那级 gain 强制当 0，就绝不会回头重做同一手。
    tried: set[str] = set()
    # usable 先按参数算一个兜底值，正常路径下会被 choose_stage 返回的 usable 覆盖
    # （用它的值，是为了让 report 里的 usable 和决策用的那个数永远是同一个口径）。
    usable = budget_tokens - reserve_tokens

    # ---- 2. 主循环：量 → 选 → 做 → 再量；最多 3 级，外加最后一次判定 ----
    # 迭代上限 = 级数 + 1：多出来的那一次专门用来在「三级都做完了」之后
    # 再判一次，让 none / impossible 由 choose_stage 说了算，而不是我猜。
    for _ in range(len(STAGE_ORDER) + 1):
        # 契约 3：每一轮都【重新量】。probe_gains 内部用 estimate 真跑一遍裁剪/外置，
        # 拿到的是这一份 current 的真实大小；绝不允许用「上一轮的 tokens - gain」推算。
        state = probe_gains(
            current,
            keep_recent_turns=keep_recent_turns,
            threshold_chars=threshold_chars,
            out_dir=out_dir,
            compact_fn=compact_fn,
            estimate=estimate,
        )
        for done in tried:
            # 已经做过的把手，本轮不再给它「继续做」的机会（见上面 tried 的用途 b）
            state[f"{done}_gain"] = 0

        decision = choose_stage(
            state, budget_tokens=budget_tokens, reserve_tokens=reserve_tokens
        )
        usable = int(decision["usable"])
        stage = str(decision["stage"])

        # 装得下 → 停。这是唯一「正常收工」的出口。
        if stage == "none":
            break
        # choose_stage 判定下不了手（压完仍超 / 压缩请求自己装不下 / 三级都没收益）
        # → 停，并且绝不花钱。这一条就是场景 D 的守门人。
        if stage == "impossible":
            break

        # 做这一级之前再量一次：state["tokens"] 就是【刚刚量出来】的当前值，
        # 直接复用它，既避免重复估算，也不是推算（同一份 current、同一个 estimate）。
        before = int(state["tokens"])
        try:
            new_messages = apply_stage(
                stage,
                current,
                keep_recent_turns=keep_recent_turns,
                threshold_chars=threshold_chars,
                out_dir=out_dir,
                compact_fn=compact_fn,
                estimate=estimate,
            )
        except Exception as e:  # noqa: BLE001  失败分两类处置，见下面两个分支
            if stage == "compact":
                # 契约 5：压缩失败 = 「真装不下」。不许静默继续，也不许当成功。
                # 记一条带原因的 action 后直接收工，把 impossible 交回调用方去处理
                # （W8 on_tool_error 同思路：失败了要说，别静默）。
                actions.append(
                    {
                        "stage": stage,
                        "tokens_before": before,
                        "tokens_after": before,  # 没做成，前后相等
                        "gain": 0,
                        "note": f"压缩失败，无法继续：{type(e).__name__}: {e}",
                    }
                )
                break
            # 契约 4：外置/裁剪这类免费的手失败，只意味着「这一手没省到」，
            # 记 0 收益 + 原因，然后【继续下一级】—— 不许整体放弃（场景 E 考的就是这里）。
            actions.append(
                {
                    "stage": stage,
                    "tokens_before": before,
                    "tokens_after": before,
                    "gain": 0,
                    "note": f"{stage} 失败，跳过这一手继续下一级：{type(e).__name__}: {e}",
                }
            )
            tried.add(stage)  # 记为已尝试：失败的一手不再重试，也不挡住后面的压缩
            continue

        # ---- 3. 做完必须重量：after 是对 new_messages 的真实估算 ----
        # 这里是全题最容易偷懒的地方。压缩那一级，compact_gain 是按 KEEP_RATIO
        # 【估】出来的，实际摘要写了多长只有天知道（可能更短、也可能更啰嗦）。
        # 用 before - gain 记账，账面「装得下」、真实请求 400 —— 就是 Q9 那个事故。
        current = new_messages
        after = estimate(current)
        actions.append(
            {
                "stage": stage,
                "tokens_before": before,
                "tokens_after": after,
                "gain": max(0, before - after),
                # note 留下「当初为什么选这一级」，出问题时能对上决策依据，
                # 而不是只看到一个孤零零的 stage 名。
                "note": decision["reason"],
            }
        )
        tried.add(stage)

    # ---- 4. 契约 6：tokens_after 用返回的 messages 重新估算；final 由测量决定 ----
    # final 不写死、也不看「循环是怎么停的」，只看【最终真实测量值 vs usable】。
    # 这样即便上面某处逻辑写错，也不可能把「其实没装下」谎报成 ok ——
    # 报出去的数字和真实请求用的是同一把尺子。
    tokens_after = estimate(current)
    final = "ok" if tokens_after <= usable else "impossible"

    report = {
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "usable": usable,
        "actions": actions,
        "final": final,
    }
    return current, report


# ---------------------------------------------------------------
# 检查器（已给好，不要改）
# ---------------------------------------------------------------

_FAILS: list[str] = []


def _fail(where: str, msg: str) -> None:
    _FAILS.append(f"[{where}] {msg}")


def _require(cond: object, where: str, msg: str) -> None:
    if not cond:
        _fail(where, msg)


def _num_in(text: str, value: int) -> bool:
    """reason 里有没有这个数字（允许 1,234 这种千分位写法）。"""
    t = str(text).replace(",", "").replace("，", "").replace(" ", "")
    return str(value) in t


def _raise_value_error(fn: Callable[[], object]) -> bool:
    try:
        fn()
    except ValueError:
        return True
    except Exception:  # noqa: BLE001  抛了别的类型 = 也不算符合契约
        return False
    return False


def _state(**over: object) -> dict:
    """造一个合法的 state，只覆盖传入的键。"""
    base: dict = {
        "tokens": 11000,
        "trim_gain": 0,
        "externalize_gain": 0,
        "compact_gain": None,
        "compact_fits": True,
    }
    base.update(over)
    return base


#: M1 的真值表。每行都是手算过的，检查器逐行对。
#: (说明, state, budget, reserve, 期望 stage)
M1_CASES: list[tuple[str, dict, int, int, str]] = [
    ("恰好装得下（边界）", _state(tokens=10000), 12000, 2000, "none"),
    ("超 1 个 token，无收益", _state(tokens=10001), 12000, 2000, "impossible"),
    ("裁剪够用", _state(tokens=13000, trim_gain=4000), 12000, 2000, "trim"),
    (
        "裁完仍超：仍先裁剪",
        _state(tokens=16000, trim_gain=2000, externalize_gain=8000),
        12000,
        2000,
        "trim",
    ),
    (
        "裁剪 0 收益 → 外置",
        _state(tokens=16000, externalize_gain=8000),
        12000,
        2000,
        "externalize",
    ),
    (
        "裁剪未知（None）→ 外置",
        _state(tokens=16000, trim_gain=None, externalize_gain=8000),
        12000,
        2000,
        "externalize",
    ),
    (
        "外置省更多，顺序在后",
        _state(tokens=13000, trim_gain=3500, externalize_gain=9000),
        12000,
        2000,
        "trim",
    ),
    (
        "前两级无，压缩解决",
        _state(tokens=11000, compact_gain=9500),
        12000,
        2000,
        "compact",
    ),
    (
        "压完仍超 → 不许花",
        _state(tokens=11000, compact_gain=500),
        12000,
        2000,
        "impossible",
    ),
    (
        "压缩请求装不下 → 不许压",
        _state(tokens=11000, compact_gain=9500, compact_fits=False),
        12000,
        2000,
        "impossible",
    ),
]


def _check_m1() -> None:
    # ---- 1. 真值表：10 行逐行对 ----
    for label, state, budget, reserve, want in M1_CASES:
        snap = deepcopy(state)
        try:
            out = choose_stage(state, budget_tokens=budget, reserve_tokens=reserve)
        except NotImplementedError:
            raise
        except Exception as e:  # noqa: BLE001
            _fail("M1", f"「{label}」不该抛异常，你抛了 {type(e).__name__}: {e}")
            continue
        if not isinstance(out, dict):
            _fail("M1", f"「{label}」返回值必须是 dict，你给了 {type(out).__name__}")
            continue
        _require(
            out.get("stage") == want,
            "M1",
            f"「{label}」应选 {want}，你选了 {out.get('stage')}",
        )
        _require(
            out.get("usable") == budget - reserve,
            "M1",
            f"「{label}」usable 应是 {budget - reserve}，你给了 {out.get('usable')}",
        )
        reason = out.get("reason")
        _require(
            isinstance(reason, str) and len(reason) >= 12,
            "M1",
            f"「{label}」reason 太短或不是 str",
        )
        if isinstance(reason, str):
            _require(
                _num_in(reason, state["tokens"]),
                "M1",
                f"「{label}」reason 里没有 tokens={state['tokens']}",
            )
            _require(
                _num_in(reason, budget - reserve),
                "M1",
                f"「{label}」reason 里没有 usable={budget - reserve}",
            )
        _require(state == snap, "M1", f"「{label}」不许修改入参 state")

    # ---- 2. 参数校验（每条都必须 ValueError）----
    bad_cases: list[tuple[str, Callable[[], object]]] = [
        ("state 缺键", lambda: choose_stage({"tokens": 1}, budget_tokens=100)),
        (
            "tokens 是 bool",
            lambda: choose_stage(_state(tokens=True), budget_tokens=100),
        ),
        ("tokens 是负", lambda: choose_stage(_state(tokens=-1), budget_tokens=100)),
        ("budget 是 0", lambda: choose_stage(_state(), budget_tokens=0)),
        (
            "reserve 等于 budget",
            lambda: choose_stage(_state(), budget_tokens=500, reserve_tokens=500),
        ),
        (
            "trim_gain 是负",
            lambda: choose_stage(_state(trim_gain=-5), budget_tokens=1000),
        ),
        (
            "compact_gain 是 bool",
            lambda: choose_stage(_state(compact_gain=True), budget_tokens=1000),
        ),
        (
            "compact_fits 不是 bool",
            lambda: choose_stage(
                _state(tokens=99999, compact_fits="yes"), budget_tokens=1000
            ),
        ),
    ]
    for label, fn in bad_cases:
        _require(_raise_value_error(fn), "M1", f"「{label}」应抛 ValueError")

    # ---- 3. 一处容易漏的语义：全 None 不是「省 0」，是「都不知道」----
    out = choose_stage(
        _state(tokens=5000, trim_gain=None, externalize_gain=None, compact_gain=None),
        budget_tokens=1000,
        reserve_tokens=0,
    )
    _require(
        out.get("stage") == "impossible",
        "M1",
        "三级都不可用时应 impossible，你给了 " + str(out.get("stage")),
    )


def _check_m2() -> None:
    td_ctx: list[tempfile.TemporaryDirectory] = []
    try:
        est = _fake_est

        # ---------- 场景 A：裁剪就够（大工具结果落在被裁掉的轮里）----------
        msgs = fixture_compose(8, tool_turn=3, tool_chars=3000)
        snap = deepcopy(msgs)
        after_trim, _ = trim_history(
            msgs, budget_tokens=10**9, keep_recent_turns=2, estimate=est
        )
        budget_a = est(after_trim) + 10  # 裁完刚好装得下
        td = tempfile.TemporaryDirectory()
        td_ctx.append(td)
        compact_a = make_counting_compact()
        try:
            out, rep = compose_context(
                msgs,
                budget_tokens=budget_a,
                reserve_tokens=0,
                keep_recent_turns=2,
                threshold_chars=500,
                out_dir=Path(td.name),
                compact_fn=compact_a,
                estimate=est,
            )
        except NotImplementedError:
            raise
        except Exception as e:  # noqa: BLE001
            _fail("M2", f"场景 A 不该抛异常，你抛了 {type(e).__name__}: {e}")
            return
        _require(msgs == snap, "M2", "场景 A 不许修改入参 messages")
        _require(
            rep.get("tokens_before") == est(msgs),
            "M2",
            "场景 A tokens_before 应是估算值",
        )
        _require(
            rep.get("tokens_after") == est(out),
            "M2",
            f"场景 A tokens_after 必须对返回的 messages 重新估算：应 {est(out)}，你报 {rep.get('tokens_after')}",
        )
        _require(rep.get("final") == "ok", "M2", "场景 A 装下了，final 应是 ok")
        _require(compact_a.calls["n"] == 0, "M2", "场景 A 裁剪就够，不该花钱压缩")
        stages = [a.get("stage") for a in (rep.get("actions") or [])]
        _require(
            stages[:1] == ["trim"], "M2", f"场景 A 第一步必须是 trim，你的是 {stages}"
        )
        _require(
            "externalize" not in stages,
            "M2",
            f"场景 A 裁完就够了，不该再动外置，你的是 {stages}",
        )

        # ---------- 场景 B：裁剪 + 外置 两级 ----------
        td2 = tempfile.TemporaryDirectory()
        td_ctx.append(td2)
        msgs2 = fixture_compose(8, tool_turn=7, tool_chars=3000)
        trimmed2, _ = trim_history(
            msgs2, budget_tokens=10**9, keep_recent_turns=2, estimate=est
        )
        budget_b = max(20, est(trimmed2) // 3)  # 裁完仍超，外置之后才够
        compact_b = make_counting_compact()
        try:
            out2, rep2 = compose_context(
                msgs2,
                budget_tokens=budget_b,
                reserve_tokens=0,
                keep_recent_turns=2,
                threshold_chars=500,
                out_dir=Path(td2.name),
                compact_fn=compact_b,
                estimate=est,
            )
        except Exception as e:  # noqa: BLE001
            _fail("M2", f"场景 B 不该抛异常，你抛了 {type(e).__name__}: {e}")
            return
        stages2 = [a.get("stage") for a in (rep2.get("actions") or [])]
        _require(
            stages2[:2] == ["trim", "externalize"],
            "M2",
            f"场景 B 应是 trim→externalize，你的是 {stages2}",
        )
        _require(
            rep2.get("final") == "ok",
            "M2",
            f"场景 B 应装下，final 你给了 {rep2.get('final')}",
        )
        _require(compact_b.calls["n"] == 0, "M2", "场景 B 没到压缩就该解决，不该花钱")
        _require(
            rep2.get("tokens_after") == est(out2),
            "M2",
            f"场景 B tokens_after 必须重新估算：应 {est(out2)}，你报 {rep2.get('tokens_after')}",
        )

        # ---------- 场景 C：三级全上（靠压缩收尾；实际收益远小于估算）----------
        msgs3 = fixture_compose(8, tool_turn=7, tool_chars=3000)
        td3 = tempfile.TemporaryDirectory()
        td_ctx.append(td3)
        trimmed3, _ = trim_history(
            msgs3, budget_tokens=10**9, keep_recent_turns=2, estimate=est
        )
        after_ext3 = apply_stage(
            "externalize",
            trimmed3,
            keep_recent_turns=2,
            threshold_chars=500,
            out_dir=Path(td3.name),
            compact_fn=None,
            estimate=est,
        )
        budget_c = max(20, est(after_ext3) - 20)  # 外置之后仍差 20
        compact_c = make_counting_compact(target_chars=9)  # 实际只留约 30 字符
        try:
            out3, rep3 = compose_context(
                msgs3,
                budget_tokens=budget_c,
                reserve_tokens=0,
                keep_recent_turns=2,
                threshold_chars=500,
                out_dir=Path(td3.name),
                compact_fn=compact_c,
                estimate=est,
            )
        except Exception as e:  # noqa: BLE001
            _fail("M2", f"场景 C 不该抛异常，你抛了 {type(e).__name__}: {e}")
            return
        stages3 = [a.get("stage") for a in (rep3.get("actions") or [])]
        _require(
            stages3 == ["trim", "externalize", "compact"],
            "M2",
            f"场景 C 应是三级依次，你的是 {stages3}",
        )
        _require(
            compact_c.calls["n"] == 1,
            "M2",
            f"场景 C 应压缩 1 次，你压了 {compact_c.calls['n']} 次",
        )
        _require(
            rep3.get("tokens_after") == est(out3),
            "M2",
            f"场景 C tokens_after 必须重新估算：应 {est(out3)}，你报 {rep3.get('tokens_after')}"
            "（用 tokens -= gain 推算就会错在这里：压缩实际留 30 字符，不是你估的 25%）",
        )
        _require(
            rep3.get("final") == "ok",
            "M2",
            f"场景 C 压完应装下，final 你给了 {rep3.get('final')}",
        )
        _require(
            rep3.get("tokens_before") == est(msgs3),
            "M2",
            "场景 C tokens_before 应是最初的估算值（不是中间某一级之后的）",
        )

        # ---------- 场景 D：压完仍超 → 一次都不许压 ----------
        msgs4 = fixture_compose(8, tool_turn=0, tool_chars=0)  # 没有任何工具结果
        est4 = _fake_est
        compact4 = make_counting_compact()
        # 压缩按 KEEP_RATIO 估「只剩 25%」→ 预算要卡在 25% 以下，压完才真的仍超
        budget_d = max(10, int(est4(msgs4) * COMPACT_KEEP_RATIO) - 10)
        try:
            _, rep4 = compose_context(
                msgs4,
                budget_tokens=budget_d,
                reserve_tokens=0,
                keep_recent_turns=8,  # 不裁
                threshold_chars=500,
                out_dir=None,  # 不外置
                compact_fn=compact4,
                estimate=est4,
            )
        except Exception as e:  # noqa: BLE001
            _fail("M2", f"场景 D 不该抛异常，你抛了 {type(e).__name__}: {e}")
            return
        _require(
            compact4.calls["n"] == 0,
            "M2",
            f"场景 D 压完仍超，绝不许花这笔钱（实际压了 {compact4.calls['n']} 次）",
        )
        _require(
            rep4.get("final") == "impossible",
            "M2",
            f"场景 D 应 impossible，你给了 {rep4.get('final')}",
        )

        # ---------- 场景 E：外置不可用 → 跳过它继续走，不许整体放弃 ----------
        msgs5 = fixture_compose(8, tool_turn=7, tool_chars=3000)
        est5 = _fake_est
        td5 = tempfile.TemporaryDirectory()
        td_ctx.append(td5)
        stuck = Path(td5.name) / "not_a_dir"  # 同名的【文件】，mkdir 必失败
        stuck.write_text("我是一个文件，不是目录", encoding="utf-8")
        compact5 = make_counting_compact()
        try:
            _, rep5 = compose_context(
                msgs5,
                budget_tokens=max(20, est5(msgs5) // 3),
                reserve_tokens=0,
                keep_recent_turns=8,  # 不裁，本来该走外置
                threshold_chars=500,
                out_dir=stuck,  # 外置写不进去
                compact_fn=compact5,
                estimate=est5,
            )
        except Exception as e:  # noqa: BLE001
            _fail("M2", f"场景 E 外置不可用不该让整个函数崩：{type(e).__name__}: {e}")
            return
        stages5 = [a.get("stage") for a in (rep5.get("actions") or [])]
        _require(
            "externalize" not in stages5,
            "M2",
            f"场景 E 外置根本用不了，不该记成做过：你的是 {stages5}",
        )
        _require(
            rep5.get("final") == "ok",
            "M2",
            f"场景 E 外置跳过之后压缩还能救，final 应是 ok，你给了 {rep5.get('final')}（整体放弃就是这里错了）",
        )
        _require(
            compact5.calls["n"] == 1,
            "M2",
            f"场景 E 跳过外置后应压 1 次，你压了 {compact5.calls['n']} 次",
        )

        # ---------- 场景 F：压缩失败 → 上报，不许当成功 ----------
        msgs6 = fixture_compose(8, tool_turn=0, tool_chars=0)
        est6 = _fake_est

        def boom(_msgs: list[dict]) -> list[dict]:
            raise RuntimeError("摘要服务 503")

        try:
            _, rep6 = compose_context(
                msgs6,
                budget_tokens=max(10, int(est6(msgs6) * 0.5)),
                reserve_tokens=0,
                keep_recent_turns=8,
                threshold_chars=500,
                out_dir=None,
                compact_fn=boom,
                estimate=est6,
            )
        except Exception as e:  # noqa: BLE001
            _fail("M2", f"场景 F 压缩失败不该把异常透出去：{type(e).__name__}: {e}")
            return
        _require(
            rep6.get("final") == "impossible",
            "M2",
            f"场景 F 压缩失败应 final=impossible，你给了 {rep6.get('final')}",
        )
        notes6 = " ".join(str(a.get("note", "")) for a in (rep6.get("actions") or []))
        _require(
            bool(notes6.strip()),
            "M2",
            "场景 F 必须在 actions 的 note 里留下压缩失败的原因",
        )
    finally:
        for td in td_ctx:
            try:
                td.cleanup()
            except Exception:  # noqa: BLE001
                pass


def _run_checks() -> int:
    todo = [("M1", _check_m1), ("M2", _check_m2)]
    done = 0
    for name, fn in todo:
        _FAILS.clear()
        try:
            fn()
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

    print(f"\n结果：{done}/{len(todo)} 通过")
    if done < len(todo):
        print(
            "说明：M1 必修，M2 加分（12-03 早补）。⏳ 表示还没写；❌ 表示写了但契约没满足"
        )
        return 1
    print("自检全绿不等于学会 —— 文末 3 道题能答出来才算（--questions）")
    return 0


# ---------------------------------------------------------------
# demo（已给好，零成本）
# ---------------------------------------------------------------


def _dw(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(text))


def _pad(text: object, width: int) -> str:
    s = str(text)
    return s + " " * max(0, width - _dw(s))


def _demo() -> int:
    print("=" * 86)
    print(
        "① 真值表：同样超预算，为什么选的那一级不一样（预算 12000 / reserve 2000 / usable 10000）"
    )
    print("=" * 86)
    print(
        _pad("场景", 28)
        + _pad("tokens", 8)
        + _pad("裁/外/压缩", 16)
        + _pad("应选", 12)
        + "实际"
    )
    print("-" * 86)
    for label, state, budget, reserve, want in M1_CASES:
        gains = (
            f"{state['trim_gain']}/{state['externalize_gain']}/{state['compact_gain']}"
        )
        try:
            out = choose_stage(state, budget_tokens=budget, reserve_tokens=reserve)
            got = str(out.get("stage"))
            mark = "✅" if got == want else "❌"
        except NotImplementedError:
            got, mark = "—— M1 还没写", ""
        except Exception as e:  # noqa: BLE001
            got, mark = f"异常 {type(e).__name__}", ""
        print(
            _pad(label, 28)
            + _pad(state["tokens"], 8)
            + _pad(gains, 16)
            + _pad(want, 12)
            + f"{got} {mark}"
        )
    print(
        "\n读法：第 4、7 行是今天的核心 —— 外置/压缩省得更多，仍然先选裁剪；"
        "\n      第 9、10 行是钱的门槛 —— 压完仍超、或压缩请求自己装不下，就一次都不许压。"
    )

    print()
    print("=" * 86)
    print("② 组合执行：同一段对话，预算逐级收紧，看它做几级、花几次请求")
    print("=" * 86)
    base = fixture_compose(8, tool_turn=7, tool_chars=3000)
    est = _fake_est
    print(f"样本：8 轮 + 第 7 轮一个 3000 字符的工具结果，估算 {est(base)} token")
    with tempfile.TemporaryDirectory() as td:
        after_trim, _ = trim_history(
            base, budget_tokens=10**9, keep_recent_turns=2, estimate=est
        )
        scenarios = [
            ("宽松（装得下）", est(base) * 2),
            ("只够裁剪", est(after_trim) + 50),
            ("裁剪 + 外置", est(after_trim) // 2),
            ("三级都要", max(30, est(after_trim) // 8)),
        ]
        print(
            f"\n{_pad('场景', 18)}{_pad('预算', 8)}{_pad('做了哪几级', 30)}{_pad('前后 token', 18)}{_pad('请求数', 8)}结论"
        )
        print("-" * 86)
        for label, budget in scenarios:
            compact = make_counting_compact()
            try:
                out, rep = compose_context(
                    base,
                    budget_tokens=budget,
                    reserve_tokens=0,
                    keep_recent_turns=2,
                    threshold_chars=500,
                    out_dir=Path(td),
                    compact_fn=compact,
                    estimate=est,
                )
                stages = (
                    "→".join(a.get("stage", "?") for a in (rep.get("actions") or []))
                    or "（无）"
                )
                print(
                    _pad(label, 18)
                    + _pad(budget, 8)
                    + _pad(stages, 30)
                    + _pad(f"{rep.get('tokens_before')}→{rep.get('tokens_after')}", 18)
                    + _pad(compact.calls["n"], 8)
                    + str(rep.get("final"))
                )
            except NotImplementedError:
                print(_pad(label, 18) + "—— M2 还没写（加分项，12-03 早补）")
                break
            except Exception as e:  # noqa: BLE001
                print(_pad(label, 18) + f"异常 {type(e).__name__}: {e}")
    print(
        "\n读法：第 3 行「裁剪之后还超」才是外置上场的时候 —— 单独外置省得更多也没用，顺序是常量。"
        "\n      请求数一列只在最后一行才该 >0：压缩是唯一花钱的一手（一次约 ¥0.0128）。"
    )
    return 0


# ---------------------------------------------------------------
# preflight
# ---------------------------------------------------------------


def _preflight(need: list[str]) -> None:
    missing: list[str] = []
    for name in need:
        try:
            if name == "M1":
                choose_stage(
                    {
                        "tokens": 10,
                        "trim_gain": 0,
                        "externalize_gain": 0,
                        "compact_gain": None,
                        "compact_fits": True,
                    },
                    budget_tokens=100,
                )
            else:
                compose_context(
                    fixture_compose(2, tool_turn=0, tool_chars=0),
                    budget_tokens=10**6,
                    reserve_tokens=0,
                    keep_recent_turns=1,
                )
        except NotImplementedError:
            missing.append(name)
        except Exception:  # noqa: BLE001
            pass

    # 硬依赖：Day1 的裁剪与外置
    broken: list[str] = []
    try:
        trim_history(fixture_compose(2), budget_tokens=10**6, keep_recent_turns=1)
    except Exception:  # noqa: BLE001
        broken.append("T1 trim_history")
    try:
        with tempfile.TemporaryDirectory() as td:
            externalize_tool_result(
                "x" * 400, call_id="c", out_dir=Path(td), threshold_chars=200
            )
    except Exception:  # noqa: BLE001
        broken.append("T2 externalize_tool_result")
    if broken:
        print(
            "✗ Day1 的零件不可用："
            + " / ".join(broken)
            + "（先回去把 w9_context_skeleton.py 跑到 6/6）"
        )
        raise SystemExit(2)

    if missing:
        print("✗ 还有未完成的 TODO：" + " / ".join(missing))
        print("  顺序 M1 → M2。M1 空着就看 demo，等于看别人做菜。")
        raise SystemExit(2)


# ---------------------------------------------------------------
# 文末 3 题（Q7–Q9，接 1201 的 Q4–Q6）
# ---------------------------------------------------------------

QUESTIONS = """\
Q7 · 你手上有裁剪（免费）、外置（免费）、压缩（一次请求）。某次历史 30000 token，
     裁剪能省 20000、外置能省 15000、压缩能省 22000。请回答：
     ① 按顺序会先做哪一手？为什么不是先做省得最多的那一手（给一条与钱有关的理由）；
     ② 如果先把 30000 token 拿去压缩，这一次压缩请求本身要发多少内容？
     ③ 「裁剪省完仍超预算」时，你还做不做裁剪？说出这条判据与压缩的判据为什么相反。
     （提示：§10.1 代价阶梯 / §10.2 免费手可以部分解决）

答：① 先做裁剪。
      与钱有关的理由：压缩不是「免费的整理」，它是一次完整请求 —— 输入约等于
      整段历史（30000 token），输出还要带摘要预算。先压缩等于再花一次钱把
      这 30000 token 买回来，而其中 20000 是「扔了就行」的内容 —— 花钱去省
      本来免费就能省下的部分。裁剪 0 请求、0 语义损失，先做它，这 20000 一分不花。
      更根本的一条：顺序按【代价 × 可逆性】排（裁剪 → 外置 → 压缩），不按收益排。
      按收益排序会把压缩提前，正好推翻「先做不改语义的那一手」这条原则。

   ② 这次压缩请求自己要发的内容 =
        待压缩的历史 30000（它正是这次请求的输入）
      + 摘要指令与输出预算 COMPACT_OVERHEAD_TOKENS = 600
      ≈ 30600 token，再加上 system 与工具 schema 只会更多。
      窗口 32000 时它已经贴着天花板，窗口再小就直接 400。
      结论：压缩「能省 22000」跟它自己发不发得出去是两件事 —— 它先得装得下。

   ③ 仍然做裁剪。两条判据是刻意相反的：
      · 裁剪 / 外置：gain > 0 就做，【不要求省完够用】。
        它们 0 请求、0（或极小）语义损失，做错的代价是 0：省一点是一点，
        剩下的下一轮接着选下一级 —— 免费的手允许「只解决一部分」。
      · 压缩：必须 gain 覆盖超出量才做（tokens - compact_gain <= usable）。
        它花一次请求费，而且【不可逆】（历史被有损摘要替掉）。
        压完仍超 = 钱白花 + 细节已经丢了，双输，所以宁可不压。
      一句话：免费的手可以部分解决，付费的手必须一次解决。


Q8 · 有人说「压缩最省事，一上来就压，压完再看」。请给出两条反驳，其中一条必须是
     【结构上做不到】而不是「太贵」：
     ① 为什么压缩请求自己也会 400？用 token 数说清它到底要发什么；
     ② 代码里用什么判据能提前知道「这一压根本发不出去」；
     ③ 若真的一上来就压，用户会看到什么现象（先说清是报错还是静默）。
     （提示：§10.4 压缩不是兜底）

答：① 【结构性理由，不是「太贵」而是「做不到」】
      压缩的输入，就是你想缩小的那段历史本身。
      历史 60000、窗口 64000 时，这次压缩请求要发
          60000（历史）+ 600（摘要指令）+ 摘要的输出预算 ≈ 60600 以上
      —— 要救的那段历史先把这次「救援请求」撑爆了。
      所以在真正需要压缩的场景（历史已经接近窗口）里，「先压再看」第一步就发不出去，
      与预算、与单价都无关。

   ② 提前判据就是 state 里的 compact_fits：
          compact_fits = (tokens + COMPACT_OVERHEAD_TOKENS) <= MODEL_WINDOW_TOKENS
      为 False 时 choose_stage 直接返回 impossible，一次都不许压（M1 里的门槛 A）。
      注意它比的是【模型窗口】而不是本次任务的 budget，两个量职责不同：
      budget 管「这轮想发多大」，窗口管「这条物理通道有多宽」。
      用 budget 去判 compact_fits 是常见错法 —— 那会把「本来发得出去、
      只是超出我自己设的预算」误判成「压不了」，白白放弃最后一手。

   ③ 现象是【报错】：400 context length exceeded，不是静默。
      但报错的位置特别骗人 —— 它发生在「我正在省 token」的那一步，
      排查方向会被带偏成「模型窗口太小 / 服务商限流 / 要不要换长窗口模型」，
      真正的原因是手法顺序错了：把唯一需要大窗口的操作放在了第一步。
      更糟的变体：这层异常被 try/except 吞掉，报告写着「已压缩」而实际一次都没压成，
      下一轮继续 400 —— 「会喊的错」退化成「静默的错」，这就是 W8 强调
      「失败了要说、别静默」的同一个坑。


Q9 · 你的编排器跑了三级：裁剪 → 外置 → 压缩，最后报告 tokens_after=8000，
     但真实请求还是 400。请回答：
     ① 最可能错在哪一步的记账（说清用哪个量代替了哪个量）；
     ② 为什么「压缩后的大小」特别容易被记错（它的收益是怎么来的）；
     ③ report 里加哪两个数字，能让人一眼看出这个错。
     （提示：§10.6 每级做完要重量 / W7 的「账平 ≠ 账对」）

答：① 最可能错在【压缩那一级】：用「估算出来的收益」代替了「压缩之后的真实量」，
      也就是写了
          tokens_after = tokens_before - compact_gain
      而 compact_gain 是 probe_gains 里按经验比例估的
          compact_gain = int(tokens * (1 - COMPACT_KEEP_RATIO))   # 0.25 是经验值
      正确做法：每级做完，对返回的 messages 重新 estimate。
      补一条观察：裁剪/外置是本地纯函数，用减法记账「恰好」也对得上，
      错误只在压缩那一级爆 —— 坏的那一级被前两级掩护了。所以不能靠
      「这次看起来没事」放过减法记账，规则要写成「每一级都必须重量」。

   ② 因为压缩的收益不是「我删掉了多少」，而是「摘要模型写了多少」——
      那是【另一个模型的输出】，长度由它当场决定：可能只留 30 个字符
      （比 25% 估的省得多，场景 C 就是这个），也可能啰嗦得比原文还长。
      本地没有任何信息能推出它写多长，只能事后量。
      这正是压缩必须排最后的第三个理由：它的收益是估的，
      不确定性只能靠「先把确定的免费手做完」来兜住。

   ③ 要能看到这两组数字：
      a) actions 里每条 action 各自的 tokens_before / tokens_after
         —— 逐级都有「做完之后实测多大」，差额出现在哪一级一眼可见；
      b) report 的 tokens_after，与「对最终返回的 messages 重新 estimate 出来的值」
         —— 两者必须相等。
      关键是 b：单看 a 里的两个数，减法记账时它们自己跟自己永远平
      （before 和 after 用同一把错的尺子算），必须引入一个【独立测量】才能打破平账 ——
      这就是 W7「账平 ≠ 账对」那个病。今天 M2 的写法是：final 不看循环怎么停，
      只看 estimate(current) <= usable，报出去的数字和真实请求用同一把尺子。
"""

#: 判分口径（不写进 --questions 输出，避免先看到答案形状）
_GRADING = """\
Q7 要点
  ① 先裁剪。与钱有关的理由：压缩要发一次完整请求，输入≈整段历史（30000 token），
     输出还有摘要；裁剪零请求零成本。先压 = 用一次请求的钱去省本来免费就能省的 20000。
     数字上：先压等于把 30000 token 再买一遍，而这 30000 里有 20000 是「扔了就行」的。
  ② 压缩请求要发：历史 30000 + 摘要指令 + 输出预算 ≈ 30600+，接近或超过窗口就是 400。
  ③ 仍做裁剪。判据相反：裁剪/外置是【gain > 0 就做】（免费，做一点赚一点，下一轮继续选）；
     压缩是【gain 大于超出量才做】（花钱且不可逆，压完仍超就是白花 + 摘要已损）。

Q8 要点
  ① 因为压缩的输入就是你想缩小的那段历史本身。历史 60000、窗口 64000 时，
     加摘要指令 600 + 输出预算，压缩请求就是 60000+，先爆的是它自己。
     这就是「压缩不能当第一步」的结构性理由（不是成本问题）。
  ② compact_fits = (tokens + COMPACT_OVERHEAD_TOKENS) <= MODEL_WINDOW_TOKENS，
     为 False 就不许选压缩（今天 state 里的 compact_fits）。
  ③ 现象是报错（400 context length），而且是在「以为自己在省 token」的那一步报的 ——
     排查方向会被带偏成「模型窗口太小」，实际是顺序错了。

Q9 要点
  ① 用了「估算的压缩收益」代替「压缩后的实际量」：tokens_after = tokens - compact_gain，
     而 compact_gain 是按 KEEP_RATIO 估的（比如留 25%），实际摘要可能只留了 30 字符，
     也可能反而更长（模型啰嗦）。正确做法：每级做完用 estimate 重新量返回的 messages。
  ② 因为压缩的收益不是「删掉多少」，是「摘要模型写了多少」—— 那是另一个模型的输出，
     你无法在本地推导，只能事后量。这也是它必须排最后的原因之一。
   ③ 需要两个数字：actions 里每条 action 的 tokens_before / tokens_after，
      以及 report 的 tokens_after 与「对返回 messages 重新估算的值」是否相等。
      两个数一比，差额就是记账错误的位置（W7 的账平≠账对：两边一起错就永远平）。
"""


def _show_questions() -> None:
    print(QUESTIONS)
    print(
        "答完写在 W9-今日任务-1202.md 的验收区。"
        "Q4–Q6 仍空着（1201 那三道），明天 A 段一起补。"
        "答不出就回读 W9-阅读清单：Q7 → §10.1–12.3，Q8 → §10.4，Q9 → §10.6。"
    )


# ---------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="W9 Day3 · 三手法的组合顺序与回退链")
    ap.add_argument("--demo", action="store_true", help="两张表（零成本）")
    ap.add_argument("--questions", action="store_true", help="只看文末 3 道题")
    args = ap.parse_args()

    if args.questions:
        _show_questions()
        return 0
    if args.demo:
        _preflight(["M1"])
        return _demo()

    print("=== W9 Day3 自检（零成本，不联网，不写盘）===")
    print("  M1 必修（选下一级）｜M2 加分（执行器，12-03 早补）\n")
    rc = _run_checks()
    print("\n下一步：.venv/bin/python w9_compose_skeleton.py --demo 看两张表长什么样")
    return rc


if __name__ == "__main__":
    sys.exit(main())
