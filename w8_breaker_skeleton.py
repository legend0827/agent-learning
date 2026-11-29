#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W8 Day3 骨架 · 断路器：把一个坏掉的工具从「每次都试」变成「暂时别再碰」

--------------------------------------------------------------------------
今天要回答的两个问题
--------------------------------------------------------------------------
  1. 「连续失败 N 次」里的「连续」，是按什么分桶的？
     —— 按工具分，白名单按 kind 分。not_found 连败一百次也不该禁用工具。
  2. 禁用之后，模型怎么知道该换路？
     —— 靠你写进 tool 消息的那句话。写不清楚，它会一直敲同一扇门。

--------------------------------------------------------------------------
怎么跑（无参 = 自检；本文件没有 --check）
--------------------------------------------------------------------------
  .venv/bin/python w8_breaker_skeleton.py              自检（今天先看它几行绿）
  .venv/bin/python w8_breaker_skeleton.py --demo       三张表，零成本
  .venv/bin/python w8_breaker_skeleton.py --questions  只看 Q7–Q9

  今天全程零成本：execute 是假的，sleep 是记账的，一次 API 都不调。

--------------------------------------------------------------------------
今天写三个函数（B1 / B2 主线，B3 加分）
--------------------------------------------------------------------------
  B1 update_breaker    一次调用结束 → 新的熔断状态（计数 / 开闸 / 清零）
  B2 execute_guarded   接线单元：先看闸，再执行，最后记一次账
  B3 breaker_gate      加分：冷却到点放一次「半开」探测

  依赖关系：B2 要调 B1，还要调昨天的 Y2 execute_with_retry。
  B1 不绿 → B2 必然红；Y2 没写 → preflight 直接拦你，那不是检查器坏了。

--------------------------------------------------------------------------
三条不许越的线
--------------------------------------------------------------------------
  1. B1–B3 自己写，【别抄检查器里的期望值】—— 照着填表不算会。
  2. 不许改 w8_retry_skeleton.py，也不许改 w7_loop_skeleton.py。
     接线排周六（4 小时），今天只写「移植片段」。
  3. 计数不许放进 execute_with_retry 里面。为什么，读完 §10.3 再动手。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import w8_retry_skeleton as W8R
except ImportError as exc:  # pragma: no cover
    print(f"⛔ 导入 w8_retry_skeleton 失败：{exc}")
    print("   今天的 B2 要复用它的 execute_with_retry，")
    print("   请确认它与本文件在同一目录。")
    raise SystemExit(2) from exc


# ===============================================================
# 常量（已给好，不要改）
# ===============================================================

# 今天新加的一个 next_step 词。禁用工具之后，模型唯一的出路就是这一条。
# （W7 E2 的五词枚举描述的是「这一次失败怎么办」，今天多的是「这个工具坏了怎么办」）
NEXT_STEPS: tuple[str, ...] = (
    "fix_args",
    "list_then_retry",
    "stop_and_report",
    "retry_later",
    "ask_human",
    "use_other_tool",
)

# 哪些失败算「工具坏了」的证据。只有这三类。
# 注意 time/rate_limited 都在里面：一个工具被限流到一直拿不到结果，和它挂了没有区别。
BREAKER_KINDS: tuple[str, ...] = ("timeout", "rate_limited", "transient")

# 哪些失败【既不计数，也不清零】。
# not_found  = 文件不存在，工具活着，只是这次没找到
# bad_args   = 参数写错，工具活着，是你在瞎用
# unknown    = 不认识，等一下再说
NEUTRAL_KINDS: tuple[str, ...] = ("not_found", "bad_arguments", "unknown")

# 三态。closed=正常放行；open=禁用；half_open=放一次探测。
BREAKER_MODES: tuple[str, ...] = ("closed", "open", "half_open")

DEFAULT_THRESHOLD = 3  # 连续几次算坏
DEFAULT_COOLDOWN_MS = 60000  # 开闸后冷却多久才允许半开探测


# ===============================================================
# B1 · update_breaker（主线）
# ===============================================================


def update_breaker(
    state: dict,
    name: str,
    kind: str,
    *,
    threshold: int = DEFAULT_THRESHOLD,
    now_ms: int = 0,
) -> dict:
    """一次工具调用结束后，更新熔断状态。返回【新的】state，不改入参。

    state 的形状（这是今天的契约，检查器按它取值）：

        {
          "streaks": {工具名: int},              # 当前连续失败了几次
          "opened":  {工具名: {"kind": str,      # 因为哪一类失败开的闸
                              "count": int,      # 开闸时的连败次数
                              "opened_at_ms": int}},  # 什么时候开的（B3 用）
        }

    空 state 长这样（用 _empty_state() 拿，别自己手写）：

        {"streaks": {}, "opened": {}}

    入参：
        state      上一份状态
        name       工具名
        kind       Y1 归一出来的 kind（今日只会收到 ok / BREAKER_KINDS / NEUTRAL_KINDS）
        threshold  连续几次失败算坏
        now_ms     当前时刻（只有开闸那一刻需要记）

    四条规则，按顺序判：

        1. kind == "ok"
             → 把该工具的 streak 清零（删掉键或置 0 都行，检查器两种都认）
             → 同时把该工具从 opened 里删掉【如果它在里面】
               【为什么成功要能解除禁用】否则一个工具坏一次就永久报废；
               但注意：真实系统里「解除」通常要等冷却 + 探测成功，见 B3。

        2. kind in BREAKER_KINDS
             → streak[name] = 旧值 + 1
             → 若 streak[name] >= threshold，写 opened[name] =
               {"kind": kind, "count": streak[name], "opened_at_ms": now_ms}
               【边界】正好等于 threshold 就要开闸（>= 不是 >）

        3. kind in NEUTRAL_KINDS
             → 【什么都不做】。不 +1，也不清零。

               【今天最值钱的一条】为什么不清零：
               一个工具一直在超时，中间模型手滑传错一次参数，如果参数错能清零，
               这个工具就永远熔断不了 —— 而它确实是坏的。
               只有「成功」能证明工具是活的；参数错既不证明坏，也不证明好。

        4. 其它（理论上不该出现）
             → 按第 3 条处理（什么都不做），别抛异常。熔断器自己崩了，整局就崩了。

    两条硬约束：

        A. 不许改入参 state（要改就 deepcopy 一份）。
           多个工具共用一个 state，原地改会让「上一个工具的历史」串到下一个工具的账上。
        B. 不同工具的 streak 互不影响。A 连续失败 2 次不影响 B 的第 1 次。

    【为什么不按 kind 分桶，只按工具分桶】
    真实世界里工具挂了，报出来的错是随机的 —— 一会儿 ReadTimeout，一会儿 503，
    一会儿 429。按 kind 分桶的话，这个工具永远凑不满 3 次同 kind，
    熔断器就成了摆设。所以：桶按工具，白名单按 kind。

    ⛔ 提示只给到这里。下面两行是结构提示，不是实现：

        new = copy.deepcopy(state) 之后，你要决定的是「这一个 kind 该动哪几个键」。
        想清楚「动 streaks」和「动 opened」是不是同一个时刻发生的。
    """
    # 先整份拷贝：多个工具共用一个 state，原地改会把上一个工具的账串到下一个工具头上
    new = copy.deepcopy(state)
    streaks = new.setdefault("streaks", {})
    opened = new.setdefault("opened", {})

    if kind == "ok":
        # 成功是唯一能证明「工具还活着」的证据：清零，并且解除禁用
        streaks.pop(name, None)
        opened.pop(name, None)
    elif kind in BREAKER_KINDS:
        # 只按工具分桶：真实故障报出来的 kind 是随机的，按 kind 分桶永远凑不满
        count = int(streaks.get(name, 0)) + 1
        streaks[name] = count
        if count >= threshold:
            # 边界用 >=：正好等于阈值就要开闸
            # count 记的是「开闸那一刻真实连败了几次」，不是 threshold
            opened[name] = {"kind": kind, "count": count, "opened_at_ms": now_ms}
    else:
        # NEUTRAL_KINDS（以及理论上不该出现的其它 kind）：既不 +1，也不清零
        # 参数错既不证明工具坏了，也不证明工具好了；让它清零，坏工具就永远熔断不了
        pass

    return new


# ===============================================================
# B2 · execute_guarded（主线 · 今天真正的接线单元）
# ===============================================================


def execute_guarded(
    state: dict,
    call: dict,
    execute: Callable[[dict], dict],
    *,
    deadline_ms: int,
    threshold: int = DEFAULT_THRESHOLD,
    sleep_ms: Callable[[int], None] | None = None,
    side_effect: str = "readonly",
    now_ms: int = 0,
) -> dict:
    """一条 tool_call 的完整执行：先看闸 → 再执行 → 最后记一次账。返回：

        {
          "ok":         bool,   # 这次到底有没有拿到结果
          "content":    str,    # 直接拼进 tool 消息的文本
          "attempts":   int,    # 本次真执行了几次（被禁用那次是 0）
          "final_kind": str,    # 失败时的 kind；被禁用时固定为 "tool_disabled"
          "state":      dict,   # 【新的】熔断状态，调用方必须保存它
          "breaker":    {"name": str, "count": int, "opened": bool},
        }

    入参：
        state       当前熔断状态（形状见 B1）
        call        {"id","name","arguments"}，【不许改】
        execute     execute(call) -> outcome，形状同昨天 Y1 的入参
        deadline_ms 这一条 call 能用的总预算（转交给 Y2）
        threshold   连续几次算坏（转交给 B1）
        sleep_ms    注入的睡眠函数（转交给 Y2，检查器不真睡）
        side_effect "readonly" | "write"（转交给 Y2）
        now_ms      当前时刻，只在开闸那一刻被 B1 用来记 opened_at_ms
                    （时间是【入参】不是全局调用，否则检查器没法构造冷却场景）

    五条契约：

        1. 【先看闸】若 call["name"] 已经在 state["opened"] 里：
             → 一次 execute 都不许调
             → attempts = 0
             → final_kind = "tool_disabled"
             → content 必须同时含这四样，缺一样模型就会接着敲这扇门：
                 ① 工具名
                 ② 一个「已禁用」的意思（写「禁用」或「熔断」都行）
                 ③ 连败次数（opened 里那个 count 的十进制）
                 ④ 字面量 next_step=use_other_tool
             → state 原样返回（不要重新计时，也不要继续 +1）

        2. 【没开闸】调昨天的 W8R.execute_with_retry(
               call, execute,
               deadline_ms=deadline_ms,
               sleep_ms=sleep_ms,
               side_effect=side_effect,
           )，拿它的 ok / content / attempts / final_kind。
           别在这里重写退避逻辑 —— 昨天的 Y2 已经把它写对了。

        3. 【记一次账】用 final_kind 调 B1 更新状态（now_ms 原样带过去）。
           【今天第二值钱的一条】一次 execute_guarded 只算【一个】样本，
           哪怕 Y2 内部重试了 3 次。为什么，见 §10.3。
           成功时 final_kind 是 "ok" —— 直接把它喂给 B1 就行，B1 认得。

        4. 返回的 "state" 必须是新的那一份。调用方负责保存：
                state = r["state"]
           忘了接这一句，熔断永远不会生效，而你什么报错都看不到。

        5. breaker 字段里的 count 是「更新【之后】」的连续次数：
           opened 里有它就用 opened 的 count，否则用 streaks 里的值（没有就是 0）。

    ⛔ 提示只给到这里。以下两行是结构提示，不是实现：

        两个分支的出口形状必须一样（六个键），否则调用方还得写 if。
        被禁用那条路的 content，你自己念一遍：一个只读过工具列表的模型，能照着它换路吗？
    """
    name = call["name"]
    opened = state.get("opened") or {}

    # ---------- 分支一：闸已经关了，一次都不许执行 ----------
    if name in opened:
        info = opened.get(name) or {}
        count = int(info.get("count", 0))
        # 这四样缺一样，模型就会接着敲同一扇门：
        # ① 工具名 ② 「已禁用」的意思 ③ 连败次数 ④ next_step=use_other_tool
        content = (
            f"工具 {name} 已禁用（熔断）：连续失败 {count} 次，"
            f"最后一次原因 {info.get('kind')}。"
            f"不要再调用 {name}，请改用其它工具完成这一步，"
            f"next_step=use_other_tool"
        )
        return {
            "ok": False,
            "content": content,
            "attempts": 0,
            "final_kind": "tool_disabled",
            # 原样返回：不重新计时（否则冷却永远走不完），也不继续 +1
            "state": copy.deepcopy(state),
            "breaker": {"name": name, "count": count, "opened": True},
        }

    # ---------- 分支二：没开闸，交给昨天的 Y2 去执行 + 退避重试 ----------
    # 不在这里重写退避逻辑：一个工具调用只算一个样本，重试发生在样本内部
    r = W8R.execute_with_retry(
        call,
        execute,
        deadline_ms=deadline_ms,
        sleep_ms=sleep_ms,
        side_effect=side_effect,
    )

    # ---------- 记一次账：一次 execute_guarded 只 +1，哪怕内部重试了 3 次 ----------
    new_state = update_breaker(
        state, name, r["final_kind"], threshold=threshold, now_ms=now_ms
    )

    # count 取「更新之后」的值：开闸了就用 opened 里的，否则用 streaks 里的
    opened_after = new_state.get("opened") or {}
    if name in opened_after:
        count_after = int(opened_after[name].get("count", 0))
    else:
        count_after = int((new_state.get("streaks") or {}).get(name, 0))

    return {
        "ok": r["ok"],
        "content": r["content"],
        "attempts": r["attempts"],
        "final_kind": r["final_kind"],
        "state": new_state,
        "breaker": {"name": name, "count": count_after, "opened": name in opened_after},
    }


# ===============================================================
# B3 · breaker_gate（加分，不挡主线）
# ===============================================================


def breaker_gate(
    state: dict,
    name: str,
    *,
    now_ms: int,
    cooldown_ms: int = DEFAULT_COOLDOWN_MS,
) -> dict:
    """现在能不能碰这个工具。返回：

        {"mode": "closed" | "open" | "half_open",
         "allow": bool,
         "reason": str}      # 必须含 mode 的字面值

    规则，按顺序判：

        1. opened 里没有 name                     → "closed",    allow=True
        2. now_ms - opened_at_ms <  cooldown_ms    → "open",      allow=False
        3. now_ms - opened_at_ms >= cooldown_ms    → "half_open", allow=True
           【边界】正好等于 cooldown 就放行（>= 不是 >）

    为什么要有 half_open 而不是直接删掉 opened：
        冷却到点直接当「好了」，等于假设工具自己会修好自己。
        放一次探测、成功再解除，这才是「有证据才恢复」。

    reason 要一句话说清为什么放行/不放行，必须含 mode 的字面值。

    【一个容易记混的地方，写在这里免得你以后翻笔记】
        昨天的预算判据用 `>`（「刚好够」算够，所以不拦），
        今天的冷却判据用 `>=`（「刚好到点」算到，所以放行）。
        两个方向看着相反，其实都在说同一件事：
        边界值要站在「对被保护的东西更宽松」的那一侧 —— 钱刚好够就该让它花，时间刚好到就该让它试。

    ⛔ 提示只给到这里。这一项 22:40 还没开始就别做了。
    """
    info = (state.get("opened") or {}).get(name)

    # 没开过闸：正常放行
    if not info:
        return {"mode": "closed", "allow": True, "reason": f"closed: {name} 未开闸"}

    elapsed = now_ms - int(info.get("opened_at_ms", 0))

    # 冷却还没到点：拦住
    if elapsed < cooldown_ms:
        return {
            "mode": "open",
            "allow": False,
            "reason": (
                f"open: {name} 因 {info.get('kind')} 连败 {info.get('count')} 次被熔断，"
                f"还需冷却 {cooldown_ms - elapsed}ms"
            ),
        }

    # 刚好到点（>= 不是 >）或早已过点：放一次半开探测
    # 不直接删 opened：冷却到点只说明「可以试一次」，不说明工具已经好了
    return {
        "mode": "half_open",
        "allow": True,
        "reason": (
            f"half_open: {name} 冷却已满 {elapsed}ms，放一次探测，成功才解除禁用"
        ),
    }


# ===============================================================
# 以下都是给好的：造的假、算的账、看的表
#   ⛔ 这一段往下不要改，检查器靠它取样本
# ===============================================================


def _empty_state() -> dict:
    """一份空状态。注意两个键都在 —— 少一个键，下游就得写 .get 兜底。"""
    return {"streaks": {}, "opened": {}}


def _outcome(
    *,
    ok: bool = False,
    value: Any = None,
    error_type: str | None = None,
    message: str = "",
    status_code: int | None = None,
    retry_after_s: float | None = None,
    elapsed_ms: int = 100,
    timed_out: bool = False,
) -> dict:
    """造一个 outcome，字段齐全（形状与昨天 Y1 的入参一致）。"""
    return {
        "ok": ok,
        "value": value,
        "error_type": error_type,
        "message": message,
        "status_code": status_code,
        "retry_after_s": retry_after_s,
        "elapsed_ms": elapsed_ms,
        "timed_out": timed_out,
    }


def _scripted(
    outcomes: list[dict], name: str = "read_file"
) -> tuple[Callable[[dict], dict], dict]:
    """按剧本依次返回 outcome；剧本用完就重复最后一个。返回 (execute, 计数器)。"""
    box = {"n": 0, "calls": []}

    def execute(call: dict) -> dict:
        i = min(box["n"], len(outcomes) - 1)
        box["n"] += 1
        box["calls"].append(call)
        return copy.deepcopy(outcomes[i])

    box["name"] = name
    return execute, box


def _sleep_recorder() -> tuple[Callable[[int], None], list[int]]:
    """记账式睡眠：不真睡，只把每次的毫秒数记下来。"""
    slept: list[int] = []

    def sleep_ms(ms: int) -> None:
        slept.append(int(ms))

    return sleep_ms, slept


def _mk_call(cid: str = "call_1", name: str = "read_file", **args: Any) -> dict:
    return {"id": cid, "name": name, "arguments": json.dumps(args or {"path": "a.md"})}


def _w(s: str) -> int:
    """按终端显示宽度算：中文占 2 列。"""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)


def _pad(s: Any, width: int) -> str:
    s = str(s)
    return s + " " * max(0, width - _w(s))


def _row(cells: list[Any], widths: list[int]) -> str:
    return "  ".join(_pad(c, w) for c, w in zip(cells, widths)).rstrip()


def _table(title: str, header: list[str], rows: list[list[Any]]) -> None:
    print(f"\n{title}")
    widths = [
        max(_w(str(h)), *(_w(str(r[i])) for r in rows)) if rows else _w(str(h))
        for i, h in enumerate(header)
    ]
    print(_row(header, widths))
    print("-" * (_w(_row(header, widths))))
    for r in rows:
        print(_row(r, widths))


# ===============================================================
# preflight：探昨天的口径还在不在
# ===============================================================


def _preflight() -> None:
    """探三件事：昨天的 kind 口径、昨天的 Y2 是否真写了、今天的三个函数是否还空着。"""
    ok = True

    if set(W8R.RETRYABLE_KINDS) != set(BREAKER_KINDS):
        print(
            f"⛔ 昨天的 RETRYABLE_KINDS 变了：{W8R.RETRYABLE_KINDS} != {BREAKER_KINDS}"
        )
        print("   今天的「哪三类算工具坏了」直接抄的它，这条口径不能动。")
        ok = False

    # 探 Y2 是否真写了：给它一个必然 transient 的剧本，看它会不会退避一次
    probe_slept: list[int] = []
    probe_execute, probe_box = _scripted(
        [
            _outcome(error_type="ReadTimeout", elapsed_ms=100),
            _outcome(ok=True, value="x"),
        ]
    )
    try:
        probe = W8R.execute_with_retry(
            _mk_call(),
            probe_execute,
            deadline_ms=60000,
            sleep_ms=lambda ms: probe_slept.append(int(ms)),
        )
    except NotImplementedError:
        print("⛔ 昨天的 Y2 execute_with_retry 还是空的，今天的 B2 要调它。")
        print("   先回去把 w8_retry_skeleton.py 的 Y1/Y2 写绿，再来做熔断。")
        raise SystemExit(2)
    except Exception as exc:  # noqa: BLE001
        print(f"⛔ 探 Y2 时抛了 {type(exc).__name__}: {exc}")
        raise SystemExit(2)

    if probe.get("attempts") != 2 or probe_slept != [500]:
        print(
            f"⛔ Y2 的行为和昨天记的不一样：attempts={probe.get('attempts')} "
            f"sleep={probe_slept}（应是 2 和 [500]）"
        )
        print("   今天不去追这个 —— 先确认你昨天没顺手改 Y2 的退避档位。")
        ok = False

    pending = []
    for label, fn in (
        ("B1", update_breaker),
        ("B2", execute_guarded),
        ("B3", breaker_gate),
    ):
        try:
            if label == "B1":
                fn(_empty_state(), "read_file", "ok")
            elif label == "B2":
                fn(
                    _empty_state(),
                    _mk_call(),
                    _scripted([_outcome(ok=True, value="x")])[0],
                    deadline_ms=60000,
                )
            else:
                fn(_empty_state(), "read_file", now_ms=0)
        except NotImplementedError:
            pending.append(label)
        except Exception:  # noqa: BLE001
            print(f"⛔ {label} 还没写完就先抛了别的异常，先把签名对上")
            ok = False

    if not ok:
        raise SystemExit(2)

    if pending:
        print(f"（今天的 {', '.join(pending)} 还是空的，自检会显示 ⏳）")


# ===============================================================
# demo：三张表，零成本
# ===============================================================


def _demo_b1() -> None:
    print("\n① B1：同一串失败，落在两个工具上，账不一样")

    def run(label: str, events: list[str], name: str = "read_file") -> list[Any]:
        st = _empty_state()
        for i, kind in enumerate(events):
            st = update_breaker(st, name, kind, now_ms=1000 * (i + 1))
        return [
            label,
            st["streaks"].get(name, 0),
            "是" if name in st["opened"] else "否",
            (st["opened"].get(name) or {}).get("count", "-"),
        ]

    try:
        rows = [
            run("ok×3", ["ok", "ok", "ok"]),
            run("transient×2（差一次）", ["transient", "transient"]),
            run("transient×3", ["transient", "transient", "transient"]),
            run("timeout / 429 / 503 各一次", ["timeout", "rate_limited", "transient"]),
            run("bad_arguments×5", ["bad_arguments"] * 5),
            run("not_found×5", ["not_found"] * 5),
            run(
                "transient×2 + bad_arguments + transient",
                ["transient", "transient", "bad_arguments", "transient"],
            ),
            run(
                "transient×3 后成功一次", ["transient", "transient", "transient", "ok"]
            ),
        ]
    except NotImplementedError:
        print("   ⏳ B1 还没写")
        return
    except Exception as exc:  # noqa: BLE001
        print(f"   💥 {type(exc).__name__}: {exc}")
        return
    _table(
        "表① 最后一列 = 开闸时的连败次数（没开闸就是 -）",
        ["事件序列", "streak", "已禁用", "开闸 count"],
        rows,
    )


def _demo_b2() -> None:
    print("\n② B2：同一个坏工具被调 4 次，第 4 次一次都没真执行")
    try:
        st = _empty_state()
        sleep_ms, _ = _sleep_recorder()
        rows = []
        total_exec = 0
        for i in range(1, 5):
            execute, box = _scripted(
                [_outcome(error_type="ReadTimeout", elapsed_ms=100)] * 3
            )
            r = execute_guarded(
                st,
                _mk_call(cid=f"call_{i}"),
                execute,
                deadline_ms=60000,
                sleep_ms=sleep_ms,
            )
            st = r["state"]
            total_exec += box["n"]
            rows.append(
                [
                    f"第 {i} 次",
                    box["n"],
                    r["attempts"],
                    st["streaks"].get("read_file", 0),
                    "是" if "read_file" in st["opened"] else "否",
                    r["final_kind"],
                    "是" if "use_other_tool" in str(r["content"]) else "否",
                ]
            )
    except NotImplementedError:
        print("   ⏳ B2 还没写")
        return
    except Exception as exc:  # noqa: BLE001
        print(f"   💥 {type(exc).__name__}: {exc}")
        return
    _table(
        "表② 「真执行」是 Y2 内部的次数，「streak」是工具调用的次数 —— 两者不该相等",
        ["调用", "真执行", "attempts", "streak", "已禁用", "final_kind", "换路词"],
        rows,
    )
    print(
        f"   四次调用一共真执行 {total_exec} 次，但 streak 只到 3 —— 这就是「一个样本」的意思。"
    )


def _demo_b3() -> None:
    print("\n③ B3：冷却到点，从「禁用」变成「放一次探测」")
    st = _empty_state()
    try:
        for k in ("transient", "transient", "transient"):
            st = update_breaker(st, "read_file", k, now_ms=0)
    except NotImplementedError:
        print("   ⏳ B3 还没写（加分项，今天可以不做）")
        return
    except Exception as exc:  # noqa: BLE001
        print(f"   💥 先要把 B1 写对：{type(exc).__name__}: {exc}")
        return
    rows = []
    for label, now in (
        ("刚开闸（0ms）", 0),
        ("冷却中（59.9s）", 59900),
        ("刚好到点（60s）", 60000),
        ("过了很久（5min）", 300000),
        ("另一个工具（不受影响）", 0),
    ):
        try:
            if "另一个" in label:
                r = breaker_gate(st, "grep_files", now_ms=now)
            else:
                r = breaker_gate(st, "read_file", now_ms=now)
            rows.append(
                [label, r.get("mode"), r.get("allow"), (r.get("reason") or "")[:30]]
            )
        except NotImplementedError:
            print("   ⏳ B3 还没写（加分项，今天可以不做）")
            return
        except Exception as exc:  # noqa: BLE001
            rows.append([label, f"炸了:{type(exc).__name__}", "-", "-"])
    _table(
        "表③ 边界的第三行与第四行都该放行", ["时刻", "mode", "allow", "reason"], rows
    )


def _demo() -> int:
    print("=" * 96)
    print("W8 Day3 · 断路器 · 三张表（零成本，不调用任何 API）")
    print("=" * 96)
    _preflight()
    _demo_b1()
    _demo_b2()
    _demo_b3()
    print("\n" + "-" * 96)
    print("看表的方法：表① 第 5、6 行都不开闸（参数错 / 找不到 ≠ 工具坏）；")
    print("            表② 第 4 行「真执行 0」+ streak 停在 3（禁用之后不许再碰）；")
    print("            表③ 第 3 行就该 allow=True（刚好到点算到）。")
    return 0


# ===============================================================
# 检查器
# ===============================================================


class _Fail(AssertionError):
    pass


def _fail(where: str, msg: str) -> None:
    raise _Fail(f"[{where}] {msg}")


def _require(cond: Any, where: str, msg: str) -> None:
    if not cond:
        _fail(where, msg)


def _guard(where: str, fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
    try:
        return fn(*a, **kw)
    except NotImplementedError:
        raise
    except _Fail:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _Fail(f"[{where}] 抛了 {type(exc).__name__}: {exc}") from exc


def _feed(events: list[str], name: str = "read_file", **kw: Any) -> dict:
    """把一串 kind 喂给 B1，返回最终 state。"""
    st = _empty_state()
    for i, kind in enumerate(events):
        st = _guard("B1", update_breaker, st, name, kind, now_ms=1000 * (i + 1), **kw)
    return st


def _check_b1() -> None:
    W = "B1"

    # --- 形状 ---
    st = _feed(["ok"])
    _require(isinstance(st, dict), W, "必须返回 dict")
    _require(
        {"streaks", "opened"} <= set(st),
        W,
        f"返回的 state 必须含 streaks 与 opened 两个键，你给了 {sorted(st)}",
    )
    _require(isinstance(st["streaks"], dict), W, "streaks 必须是 dict")
    _require(isinstance(st["opened"], dict), W, "opened 必须是 dict")

    # --- 规则 1：ok 清零 ---
    st = _feed(["ok", "ok"])
    _require(
        st["streaks"].get("read_file", 0) == 0,
        W,
        f"连续两次 ok，streak 应为 0，你给了 {st['streaks'].get('read_file')!r}",
    )
    _require("read_file" not in st["opened"], W, "只有 ok 时不该开闸")

    # --- 规则 2：连败到阈值 ---
    st = _feed(["transient", "transient"])
    _require(
        st["streaks"].get("read_file") == 2,
        W,
        f"两次 transient，streak 应为 2，你给了 {st['streaks'].get('read_file')!r}",
    )
    _require(
        "read_file" not in st["opened"],
        W,
        "只失败 2 次（阈值 3）不许开闸 —— 早开一次，等于把还能用的工具拿掉了",
    )

    st = _feed(["transient", "transient", "transient"])
    _require(
        "read_file" in st["opened"],
        W,
        "连续 3 次 transient 必须开闸（边界用 >= 不是 >）",
    )
    info = st["opened"]["read_file"]
    _require(isinstance(info, dict), W, "opened[name] 必须是 dict")
    _require(
        {"kind", "count", "opened_at_ms"} <= set(info),
        W,
        f"opened[name] 必须含 kind/count/opened_at_ms，你给了 {sorted(info)}",
    )
    _require(info["count"] == 3, W, f"开闸时 count 应为 3，你给了 {info['count']!r}")
    _require(
        info["kind"] == "transient",
        W,
        f"开闸时 kind 应记最后一类失败 'transient'，你给了 {info['kind']!r}",
    )
    _require(
        info["opened_at_ms"] == 3000,
        W,
        f"opened_at_ms 要记第三次失败那一刻的 now_ms=3000，你给了 {info['opened_at_ms']!r}",
    )

    # --- 规则 2 的口径：按工具分桶，不按 kind 分桶 ---
    st = _feed(["timeout", "rate_limited", "transient"])
    _require(
        "read_file" in st["opened"],
        W,
        "timeout / rate_limited / transient 各一次也要开闸：桶按工具分，"
        "真实工具挂了报的错是随机的，按 kind 分桶永远凑不满",
    )

    # --- 规则 3：中性失败不计数、不清零 ---
    for kind in ("bad_arguments", "not_found", "unknown"):
        st = _feed([kind] * 5)
        _require(
            "read_file" not in st["opened"],
            W,
            f"{kind} 连败 5 次不许开闸：参数错 / 找不到说明工具是活的，是调用方式错了",
        )
        _require(
            st["streaks"].get("read_file", 0) == 0,
            W,
            f"{kind} 不该让 streak 往上走，你给了 {st['streaks'].get('read_file')!r}",
        )

    st = _feed(["transient", "transient", "bad_arguments", "transient"])
    _require(
        "read_file" in st["opened"],
        W,
        "transient×2 + bad_arguments + transient 必须开闸："
        "如果参数错把 streak 清零，一个一直在超时的工具就永远熔断不了",
    )
    _require(
        st["opened"]["read_file"]["count"] == 3,
        W,
        f"中途夹一次参数错，第 3 次 infra 失败时 count 应为 3，"
        f"你给了 {st['opened']['read_file']['count']!r}",
    )

    # --- 规则 1 的另一半：ok 能解除 ---
    st = _feed(["transient", "transient", "transient", "ok"])
    _require(
        "read_file" not in st["opened"],
        W,
        "开闸之后成功一次，必须把 opened 里的这条删掉（否则工具坏一次就永久报废）",
    )
    _require(
        st["streaks"].get("read_file", 0) == 0,
        W,
        f"成功一次后 streak 要归零，你给了 {st['streaks'].get('read_file')!r}",
    )

    # --- 多工具互不影响 ---
    st = _feed(["transient", "transient"], name="read_file")
    st = _guard("B1", update_breaker, st, "grep_files", "transient", now_ms=9000)
    _require(
        st["streaks"].get("read_file") == 2,
        W,
        f"给另一个工具记一笔，不该动 read_file 的 streak，现在是 {st['streaks'].get('read_file')!r}",
    )
    _require(
        st["streaks"].get("grep_files") == 1,
        W,
        f"grep_files 应是新桶的第 1 次，你给了 {st['streaks'].get('grep_files')!r}",
    )
    _require(
        "grep_files" not in st["opened"],
        W,
        "另一个工具的第 1 次失败不许开闸（分桶就是为了这个）",
    )

    # --- 阈值可调 ---
    st = _feed(["transient", "transient"], threshold=2)
    _require(
        "read_file" in st["opened"],
        W,
        "threshold=2 时第 2 次失败就该开闸",
    )

    # --- count 记的是「开闸那一刻真实连败了几次」，不是 threshold ---
    # 场景：state 是从磁盘恢复的（进程重启 / 阈值被调低），streak 已经 5 了
    st = _guard(
        "B1",
        update_breaker,
        {"streaks": {"read_file": 5}, "opened": {}},
        "read_file",
        "transient",
        threshold=3,
        now_ms=99,
    )
    _require(
        st["opened"]["read_file"]["count"] == 6,
        W,
        f"streak 已经是 5，再失败一次 count 应是 6（不是 threshold=3），"
        f"你给了 {st['opened']['read_file']['count']!r}。"
        f"state 可能来自磁盘恢复，不许假设它从 0 开始",
    )

    # --- 不改入参（整份比）---
    st = _feed(["transient", "transient", "transient"])
    before = copy.deepcopy(st)
    _guard("B1", update_breaker, st, "read_file", "transient", now_ms=99999)
    _require(st == before, W, "不许改入参 state（整份比，多塞一个键也算改）")

    empty = _empty_state()
    before = copy.deepcopy(empty)
    _guard("B1", update_breaker, empty, "read_file", "ok")
    _require(empty == before, W, "入参是空 state 时也不许被改（要 deepcopy 再改）")


def _guarded(
    st: dict,
    outcomes: list[dict],
    *,
    name: str = "read_file",
    call: dict | None = None,
    **kw: Any,
) -> tuple[dict, dict]:
    """跑一次 execute_guarded，返回 (结果, 执行计数器)。

    注意第三个返回值【故意不返回 state】—— 要新状态就读 r["state"]，
    这样检查器自己不会把「入参 state」当成「更新后的 state」用。
    """
    execute, box = _scripted(outcomes, name=name)
    sleep_ms, _ = _sleep_recorder()
    r = _guard(
        "B2",
        execute_guarded,
        st,
        call or _mk_call(name=name),
        execute,
        deadline_ms=kw.pop("deadline_ms", 60000),
        sleep_ms=sleep_ms,
        **kw,
    )
    return r, box


def _check_b2() -> None:
    W = "B2"
    keys = {"ok", "content", "attempts", "final_kind", "state", "breaker"}

    # --- 形状 + 一次成功 ---
    r, box = _guarded(_empty_state(), [_outcome(ok=True, value="42")])
    _require(
        set(r) == keys,
        W,
        f"返回的键必须正好是 {'/'.join(sorted(keys))}，你给了 {sorted(r)}",
    )
    _require(r["ok"] is True, W, "成功时 ok 必须是 True")
    _require(
        r["attempts"] == 1, W, f"一次成功 attempts 应为 1，你给了 {r['attempts']!r}"
    )
    _require(
        r["final_kind"] == "ok",
        W,
        f"成功时 final_kind 应是 'ok'，你给了 {r['final_kind']!r}",
    )
    _require("42" in str(r["content"]), W, "成功时 content 要带工具返回值")
    _require(
        r["state"]["streaks"].get("read_file", 0) == 0,
        W,
        "成功之后 streak 应为 0",
    )
    _require(
        set(r["breaker"]) == {"name", "count", "opened"},
        W,
        f"breaker 必须正好含 name/count/opened，你给了 {sorted(r['breaker'])}",
    )
    _require(r["breaker"]["opened"] is False, W, "成功时 breaker.opened 应是 False")

    # --- 一次调用一个样本：Y2 内部重试 3 次，streak 只 +1 ---
    r, box = _guarded(
        _empty_state(), [_outcome(error_type="ReadTimeout", elapsed_ms=100)] * 3
    )
    _require(box["n"] == 3, W, f"Y2 应当真执行 3 次（max_calls=3），实际 {box['n']} 次")
    _require(
        r["attempts"] == 3, W, f"attempts 应透传 Y2 的 3，你给了 {r['attempts']!r}"
    )
    _require(r["ok"] is False, W, "三次都 transient，ok 应为 False")
    _require(
        r["state"]["streaks"].get("read_file") == 1,
        W,
        f"一次 execute_guarded 只算一个样本，streak 应为 1（不是 3），"
        f"你给了 {r['state']['streaks'].get('read_file')!r}",
    )
    _require(
        "read_file" not in r["state"]["opened"],
        W,
        "第一次调用（内部重试 3 次）不许开闸：计数记在重试里面，熔断就被自己的重试打穿了",
    )

    # --- 三次调用 → 开闸 ---
    st = _empty_state()
    for i in range(3):
        r, box = _guarded(
            st,
            [_outcome(error_type="ReadTimeout", elapsed_ms=100)] * 3,
            call=_mk_call(cid=f"call_{i + 1}"),
        )
        st = r["state"]
    _require(
        "read_file" in r["state"]["opened"],
        W,
        "三次工具调用都失败，必须开闸",
    )
    _require(r["breaker"]["opened"] is True, W, "开闸时 breaker.opened 必须是 True")
    _require(
        r["breaker"]["count"] == 3,
        W,
        f"开闸时 breaker.count 应为 3，你给了 {r['breaker']['count']!r}",
    )
    _require(
        r["breaker"]["name"] == "read_file",
        W,
        f"breaker.name 应是工具名，你给了 {r['breaker']['name']!r}",
    )

    # --- 开闸之后：一次都不许执行 ---
    st = r["state"]
    r2, box2 = _guarded(
        st, [_outcome(ok=True, value="不该跑到这里")], call=_mk_call(cid="call_4")
    )
    _require(
        box2["n"] == 0,
        W,
        f"已禁用的工具一次都不许真执行，实际执行了 {box2['n']} 次 —— "
        f"闸要看在 execute 之前，不是看结果",
    )
    _require(
        r2["attempts"] == 0, W, f"被拦下那次 attempts 应为 0，你给了 {r2['attempts']!r}"
    )
    _require(
        r2["final_kind"] == "tool_disabled",
        W,
        f"被拦下那次 final_kind 应为 'tool_disabled'，你给了 {r2['final_kind']!r}",
    )
    _require(r2["ok"] is False, W, "被拦下那次 ok 必须是 False")

    content = str(r2["content"])
    _require(
        "read_file" in content,
        W,
        "被拦下的 content 必须写出工具名，否则模型不知道是谁坏了",
    )
    _require(
        ("禁用" in content) or ("熔断" in content),
        W,
        "content 必须明说这个工具已被禁用/熔断（只写「失败了」模型会再试一次）",
    )
    _require(
        "3" in content,
        W,
        "content 必须带连败次数（模型靠它判断是自己用错还是工具坏了）",
    )
    _require(
        "use_other_tool" in content,
        W,
        "content 必须含字面量 next_step=use_other_tool —— "
        "只说「不能用」不给出路，模型会原地打转",
    )

    # --- 被拦下时不重新计时 ---
    _require(
        r2["state"]["opened"].get("read_file") == st["opened"].get("read_file"),
        W,
        "被拦下那次不许改 opened（重新计时会让冷却永远走不完）",
    )

    # --- 工具之间互不影响 ---
    r3, box3 = _guarded(
        r2["state"],
        [_outcome(ok=True, value="ok")],
        name="grep_files",
        call=_mk_call(cid="call_5", name="grep_files"),
    )
    _require(box3["n"] == 1, W, "read_file 被禁用不该影响 grep_files 执行")
    _require(r3["ok"] is True, W, "grep_files 应当正常成功")

    # --- 中性失败不开闸（B2 要正确把 kind 交给 B1）---
    st = _empty_state()
    for i in range(5):
        r, _ = _guarded(
            st,
            [_outcome(error_type="FileNotFoundError", elapsed_ms=5)],
            call=_mk_call(cid=f"nf_{i}"),
        )
        st = r["state"]
    _require(
        "read_file" not in r["state"]["opened"],
        W,
        "连续 5 次 not_found 不许开闸：文件不存在是目标错了，不是工具坏了",
    )
    _require(
        r["final_kind"] == "not_found",
        W,
        f"final_kind 应为 'not_found'，你给了 {r['final_kind']!r}",
    )

    # --- 不改入参 ---
    st = _feed(["transient", "transient"])
    before = copy.deepcopy(st)
    call = _mk_call()
    call_before = copy.deepcopy(call)
    _guarded(st, [_outcome(error_type="ReadTimeout")] * 3, call=call)
    _require(st == before, W, "不许改入参 state")
    _require(call == call_before, W, "不许改入参 call")


def _check_b3() -> None:
    W = "B3"
    st = _empty_state()
    for k in ("transient", "transient", "transient"):
        st = _guard("B3", update_breaker, st, "read_file", k, now_ms=1000)

    r = _guard("B3", breaker_gate, st, "grep_files", now_ms=0)
    _require(
        set(r) >= {"mode", "allow", "reason"},
        W,
        f"返回必须含 mode/allow/reason，你给了 {sorted(r)}",
    )
    _require(
        r["mode"] == "closed", W, f"没开过闸的工具应是 closed，你给了 {r['mode']!r}"
    )
    _require(r["allow"] is True, W, "closed 必须放行")
    _require("closed" in str(r["reason"]), W, "reason 必须含 mode 的字面值")

    r = _guard("B3", breaker_gate, st, "read_file", now_ms=1000)
    _require(r["mode"] == "open", W, f"刚开闸应是 open，你给了 {r['mode']!r}")
    _require(r["allow"] is False, W, "open 必须拦住（这一步不做，冷却等于没有）")

    r = _guard("B3", breaker_gate, st, "read_file", now_ms=1000 + 59999)
    _require(r["allow"] is False, W, "差 1ms 到冷却点仍是 open")

    r = _guard("B3", breaker_gate, st, "read_file", now_ms=1000 + 60000)
    _require(
        r["mode"] == "half_open",
        W,
        f"刚好到冷却点应放一次半开探测（>= 不是 >），你给了 {r['mode']!r}",
    )
    _require(r["allow"] is True, W, "half_open 必须放行一次")

    r = _guard("B3", breaker_gate, st, "read_file", now_ms=1000 + 600000)
    _require(r["mode"] == "half_open", W, "过了很久仍是 half_open（不是自动变 closed）")

    st2 = _guard("B3", update_breaker, st, "read_file", "ok", now_ms=2000)
    r = _guard("B3", breaker_gate, st2, "read_file", now_ms=10**9)
    _require(r["mode"] == "closed", W, "解除禁用后应是 closed")
    _require(r["allow"] is True, W, "解除后必须放行")


def _run_checks() -> int:
    print("=" * 96)
    print("W8 Day3 自检 · 断路器（一次 API 都不调）")
    print("=" * 96)

    results: list[tuple[str, bool, bool, str]] = []
    for label, fn, key in (
        ("B1 update_breaker（按工具计数 / 谁清零 / 何时开闸）", _check_b1, True),
        ("B2 execute_guarded（先看闸 → 执行 → 记一次账）", _check_b2, True),
        ("B3 breaker_gate（冷却与半开）", _check_b3, False),
    ):
        try:
            fn()
            results.append((label, True, key, ""))
        except NotImplementedError as exc:
            results.append((label, False, key, f"⏳ 还没写：{exc}"))
        except _Fail as exc:
            results.append((label, False, key, f"❌ {exc}"))
        except Exception as exc:  # noqa: BLE001
            results.append(
                (label, False, key, f"💥 检查器被异常打断：{type(exc).__name__}: {exc}")
            )

    passed = total = 0
    for label, ok, required, msg in results:
        if required:
            total += 1
            passed += 1 if ok else 0
        mark = "✅" if ok else ("⏳" if msg.startswith("⏳") else "❌")
        tag = "" if required else "（加分）"
        print(f"{mark} {label}{tag}")
        if msg:
            print(f"      {msg}")
    print("-" * 96)
    print(f"通过 {passed}/{total}　（B1–B2 是主线，B3 是加分项）")
    if passed == total:
        print("主线全绿 —— 现在去答 Q7–Q9，别急着接线。")
    else:
        print("红的那行先自己读一遍契约，再去 --demo 看现象。")
    return 0 if passed == total else 1


# ===============================================================
# 验收题（答在下面「答：」后面，不要新建文件）
# ===============================================================

QUESTIONS = """
Q7 · 「连续失败」按什么数
------------------------------------------------------------------
昨天你说：只有 transient/timeout 连败才算工具坏，not_found/bad_arguments
连败是参数问题。今天 B1 把这句话变成了代码。

请回答：
  ① B1 为什么「桶按工具分，白名单按 kind 分」，而不是「按 kind 分桶」？
     举一个按 kind 分桶会失效的具体场景。
  ② 一次 execute_guarded 里，Y2 实际执行了 3 次（重试 2 次），streak 应该 +1 还是 +3？
     如果按 +3 记，某个工具在第 1 次调用时就会发生什么？（写出数字）
  ③ 为什么 bad_arguments 既不加 1 也不清零，只做「什么都不做」？
     如果改成清零，会出现什么你不想看到的结果？

答：① 因为「工具坏了」这件事是工具级别的属性，不是错误类型级别的属性。
      真实故障报出来的 kind 是随机的：同一个坏掉的 read_file，一会儿 ReadTimeout、
      一会儿 503、一会儿 429。如果按 kind 分桶，每个桶各记 1 次，永远凑不满 3 次，
      熔断器就成了摆设。所以桶按工具名分（streaks[name]），白名单按 kind 分
      （只有 BREAKER_KINDS 才进桶）。
      具体场景：read_file 连续三次坏掉，报错依次是 timeout / rate_limited / transient。
      按 kind 分桶 → timeout=1、rate_limited=1、transient=1，没有任何桶到 3，闸不开，
      模型会继续对着一台已经挂了的机器敲下去；按工具分桶 → read_file=3，立刻开闸。

  ② 应该 +1。一次 execute_guarded 是一个「样本」，Y2 内部的重试是这个样本内部的事，
      不是三次独立的工具调用。
      如果按 +3 记：threshold=3 时，第 1 次工具调用（内部重试 3 次全失败）就让
      streak 直接到 3，闸立刻打开——等于「一个坏请求就把工具永久拿掉」，
      熔断器被自己的退避逻辑打穿了，重试预算和熔断阈值互相抵消。

  ③ 因为 bad_arguments 只证明「调用方式错了」，既不证明工具坏，也不证明工具好。
      只有成功（ok）能证明工具是活的，所以只有 ok 有资格清零。
      如果改成清零：一个一直在超时的工具，中间模型手滑传错一次参数，
      streak 就被抹成 0，于是它永远凑不满 3 次，永远熔断不了——而它确实是坏的。
      结果是模型会无限重试一个死工具，把整局的时间和预算都烧在这上面。


Q8 · 禁用之后怎么告诉模型
------------------------------------------------------------------
B2 有两个分支：一支真执行，一支被闸拦下。拦下那支的 content 是你写给模型看的。

请回答：
  ① 被拦下的 content 必须含哪四样东西？各说一句「缺了会怎样」。
  ② 有人主张「干脆把禁用掉的工具从 tools 列表里摘掉，模型看不见就不会调」。
     这个做法有两条代价，说出来。
  ③ 冷却到点之后，为什么不能直接把 opened 删掉当成「好了」？
     half_open 相比「直接放行」多拿到了什么？

答：① ①缺工具名 → 模型不知道是哪个坏了，会以为「刚才那次是偶发」，继续对同一个工具敲。
      ②「已禁用 / 熔断」的意思：缺了模型只会理解成「这次失败了」，按退避逻辑再试一次，
        而闸会一直拦住它，形成原地打转。
      ③连败次数：缺了模型无法判断是「自己用错了」还是「工具坏了」，
        可能把工具故障误判成参数问题，反复改参数重试。
      ④字面量 next_step=use_other_tool：缺了模型只知道「不能用」，不知道「该干什么」，
        没有出路提示它就会换个说法继续敲同一扇门。

  ② 代价一：模型失去了「这个工具存在但暂时不可用」的信息。它看到 tools 列表里没有
      read_file，会以为这个能力根本不存在，从而编造一个不存在的工具名去调，
      或者干脆放弃任务，而不是换用 grep_files 之类的替代路径。
      代价二：静态的 tools 列表是 prompt 缓存和 schema 校验的依据，运行中动态增删
      会让缓存失效、让工具调用与 schema 对不上；而且状态是每轮变的，
      你得在每一轮重建整个工具定义，token 成本反而更高。
      另外「摘掉」也没有恢复路径——模型永远看不到它回来。

  ③ 因为冷却到点只说明「时间过去了」，不说明「工具修好了」。直接删掉 opened 当成
     好了，等于假设故障会自己痊愈；万一没修好，模型会立刻再吃一串失败，
     而这次连计数都从 0 重新开始，等于把熔断器重置成了瞎子。
      half_open 多拿到的是「一次探测的证据」：只放一次请求，成功才真正解除禁用
     （B1 的 ok 分支删 opened），失败就继续留在 open 里重新计时。
     恢复必须由证据驱动，而不是由时间驱动。


Q9 · 三闸的顺序与两个相反的边界
------------------------------------------------------------------
W8 三道闸：超时（Day1）、退避（Day2）、熔断（今天）。

请回答：
  ① 三道闸各管什么（一句话一道），为什么顺序不能反？
     具体说出「没有超时，熔断会怎样」和「没有退避，熔断会怎样」。
  ② 昨天的预算判据用 `>`（刚好够算够），今天的冷却判据用 `>=`（刚好到点算到）。
     两个方向相反，共同的道理是什么？各自说清边界值站在哪一侧。
  ③ 熔断计数只有一种事件能清零。是哪种，为什么不是「任何一次不是 infra 失败」都能清零？

答：① 超时闸管「一次调用最多等多久」——它保证每一次尝试都有终点，
      不会有一次调用无限挂着把整局时间吃光。
      退避闸管「失败之后要不要再试、隔多久再试」——它保证重试是有节奏、有预算的，
      不会对着一台已经坏的机器每秒轰一次。
      熔断闸管「这个工具最近是不是一直坏」——它把连续失败升级成「暂时别再碰」，
      把重试成本从每次调用降到零。
      顺序不能反，因为每一层都在保护下一层的输入是真的：
      没有超时，熔断会怎样：熔断的计数单位是「一次调用结束」，而没有超时，
      一次调用可能永远不结束，streak 永远不 +1，闸永远不开——熔断器根本没有机会记账。
      没有退避，熔断会怎样：熔断要连续 3 次失败才开闸，而这 3 次会在几毫秒内打完，
      等于熔断器还没来得及介入，就已经对坏工具打了几十次；而且没有退避，
      第 1 次调用内部的 3 次重试就会瞬间打满，熔断的「连续」失去了「跨时间」的含义。

  ② 共同的道理是：边界值要站在「对被保护的东西更宽松」的那一侧。
      预算判据 `>`：钱刚好够，就应该让它花——卡在 `>=` 会让「刚好够」的调用
      因为 1ms 的取整误差被白白拦下，损失的是任务本身；
      边界值站在「放行」这一侧。
      冷却判据 `>=`：时间刚好到点，就应该让它试——卡在 `>` 会让冷却永远差 1ms，
      闸永远不开，工具永久报废；边界值同样站在「放行」这一侧。
      两个符号看着相反，其实都是「别让边界上的 1 个单位把整件事卡死」。

  ③ 只有 ok（成功）能清零。因为清零的含义是「有证据证明这个工具现在是好的」，
      而成功是唯一能提供这种证据的事件。
      「任何一次不是 infra 失败」不能清零，是因为 not_found / bad_arguments / unknown
      都是中性的：它们说明的是「这次请求有问题」，而不是「工具是好的」。
      尤其 bad_arguments：一个一直在超时的工具，中间夹一次参数写错，
      如果它能清零，streak 就被抹掉，这个确实是坏的工具永远凑不满 3 次，
      永远熔断不了——熔断器会被「手滑」这种偶然事件持续重置成瞎子。
"""


def _show_questions() -> None:
    print(QUESTIONS)


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--demo", action="store_true", help="跑三张表，零成本")
    ap.add_argument("--questions", action="store_true", help="只看 Q7–Q9")
    args = ap.parse_args()

    if args.questions:
        _show_questions()
        return 0
    if args.demo:
        return _demo()
    return _run_checks()


if __name__ == "__main__":
    raise SystemExit(main())
