#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W8 Day1 · 时间维度的第一道闸：超时到底保证了什么（无答案骨架）

W7 结束时你手上有五份全绿的骨架，能跑通、能报错、能记账。
但有一类失败它完全接不住 —— 工具【不报错，只是不回来】。

    客户现场那句话：「它一直在转圈。」

转圈不是异常，是等待。异常你已经在 E1 里分了五类，等待没有地方挂。
今天开始给循环加第三根轴：时间。

    W6 学会「一次往返」
    W7 学会「循环 + 四个出口 + 失败可见 + 记账」
    W8 要学「多久算太久、失败后再等多久、几次之后不再等」

今天三件事，一句话各自成立：

    超时保护的是【你的循环】，不是【那个动作】      ← 到点返回 ≠ 工具停了
    判定「是不是我掐的」要看任务状态，不看异常类型 ← 两个 TimeoutError 长得一模一样
    重试的判据是【剩余预算】，不是「失败了几次」    ← 上次跑 30s 才超时，再跑还是 30s

运行（用 .venv/bin/python，不要 activate 后直接 python）：

    .venv/bin/python w8_timeout_skeleton.py                  # 自检，零成本零网络
    .venv/bin/python w8_timeout_skeleton.py --demo           # 三张表，全本地，零成本
    .venv/bin/python w8_timeout_skeleton.py --questions      # 只看文末 Q1–Q3

规则：
1. X1 / X2 自己写，【别抄检查器里的期望值】—— 照着填表不算会。
2. 自检只证明「三道闸没破」，不证明你理解；文末 Q1–Q3 才是验收。
3. 今天【一分钱都不花】：三个函数都是纯本地的时间逻辑，没有任何 API 调用。
   真正的真调用排在周六（项目 1 v0.1 接线时一起跑，约 ¥0.01）。
4. 本文件没有 --check 参数，【无参运行就是自检】。
5. 它 import 昨天的 `w7_failure_skeleton`（E1），`_preflight()` 先探
   「ReadTimeout 是否仍判 transient」—— 这条口径要是被改了，今天的 X2 就没有前提。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import w7_failure_skeleton as W7E
except ImportError as exc:  # pragma: no cover
    print(f"⛔ 导入 w7_failure_skeleton 失败：{exc}")
    print("   本文件的 _preflight() 要探它的 E1 categorize，请确认它在同一目录。")
    raise SystemExit(2) from exc


# ===============================================================
# 常量（已给好，不要改）
# ===============================================================

# 只有这三类值得「等一会儿再来一次」。
# 注意 timeout 单列，不并入 transient —— 它的重试还要额外看「上次跑了多久」。
RETRYABLE_KINDS: tuple[str, ...] = ("transient", "timeout", "rate_limited")

# reason_code 是给程序看的，不是给人看的。
# 和 W7 的 next_step 一个道理：上游要拿它 switch，写一句话没法分支。
RETRY_REASONS: tuple[str, ...] = (
    "retry",  # 还等得起，等 wait_ms 毫秒后再来
    "not_retryable",  # 这类错等多久都没用（参数错、找不到、越界）
    "attempts_exhausted",  # 次数用完了
    "no_budget",  # 次数还有，但整局的剩余时间不够再来一次
)

DEADLINE_REASONS: tuple[str, ...] = (
    "ok",  # 还能调，per_call_ms 是这次最多能等多久
    "no_budget",  # 整局快没时间了，该收尾，不是该再试
    "too_many_calls",  # 时间够，但要等的东西太多，平均下来每次都不够
)

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_BASE_MS = 500
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_CAP_MS = 8000
DEFAULT_MIN_CALL_MS = 2000


# ===============================================================
# X1 · call_with_timeout（主线）
# ===============================================================


async def call_with_timeout(
    execute: Callable[[dict], Any],
    call: dict,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict:
    """把「一次工具调用」变成「一次最多等 timeout_s 的等待」。永远返回 dict，不许抛。

    入参：

        execute    async 可调用，签名 execute(call) -> 任意结果（工具正常跑完的返回值）
        call       {"id", "name", "arguments"} —— 原样传给 execute，【不许改】
        timeout_s  秒

    返回（六个键全都要有）：

        {
          "ok":            bool,          # 工具真的跑完了且没抛
          "result":        任意 | None,   # 只在 ok=True 时是工具返回值，其余必须 None
          "error_type":    str | None,    # 异常类名；ok=True 时必须 None
          "error_message": str,           # 异常原文；ok=True 时是空串
          "timed_out":     bool,          # 是不是【我们】掐的
          "elapsed_ms":    int,           # 从开始等到返回，实际花了多少毫秒
        }

    七条契约（检查器逐条验，都是可观察的行为）：

        1. 工具正常跑完    → ok=True / timed_out=False / error_type=None / result 与返回值一致
        2. 等不到，我们掐  → ok=False / timed_out=True / error_type="timeout"
                             error_message 必须含 timeout_s 这个数字（排障时先看它）
        3. 工具自己抛错    → ok=False / timed_out=False / error_type=异常类名 / 原文进 message
           【包括工具自己抛的 TimeoutError】 —— 这个必须落进第 3 条，不许混进第 2 条。
        4. 六种结局一个都不能抛到外面（除了 KeyboardInterrupt 这类，你管不了）
        5. elapsed_ms 必须是 int 且 >= 0；被掐的那次不得明显小于 timeout_s * 1000
        6. 掐断之后要等它【真的收尾】才返回 —— 工具的 finally 必须已经跑完
        7. 入参 call 不许被改（包括你在里面塞 debug 字段）

    ⛔ 提示只给到这里。下面「API 速查」是 asyncio 的用法，不是实现：

        task = asyncio.create_task(某个协程)
        done, pending = await asyncio.wait({task}, timeout=30)   # 自己等，不抛
        task.result()      # 已抛过异常的 task，这一行会把异常重新抛出来
        task.exception()   # 取异常对象，没有就 None（task 被 cancel 过会炸，别这么用）
        task.cancel()      # 只是「请求取消」，不是「已经停了」

    TODO: 实现它。
    """
    # 起点先记时间：elapsed_ms 要覆盖「等待 + 收尾」的全过程
    started = time.perf_counter()

    # create_task 让工具在后台跑，控制权立刻回到我们手上；
    # 不 create_task 的话 await execute(call) 会一直等到工具自己返回，闸就没意义了。
    task = asyncio.create_task(execute(call))

    # asyncio.wait 自己等，超时【不抛异常】，只把 task 留在 pending 里。
    # 这正是「谁掐的」能判准的原因：看 task 完没完成，而不是看异常类型。
    _, pending = await asyncio.wait({task}, timeout=timeout_s)

    if task in pending:
        # ---- 第 2 条：我们掐的 ----
        # cancel() 只是「请求取消」，工具可能还在跑收尾代码，所以必须 await 它。
        task.cancel()
        try:
            await task  # 等 finally 真正跑完（契约第 6 条）
        except asyncio.CancelledError:
            pass  # 正常路径：取消生效
        except Exception:  # noqa: BLE001
            # 收尾阶段自己抛的错不该盖掉「超时」这个结论
            pass

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "ok": False,
            "result": None,
            "error_type": "timeout",  # 归一成程序可判断的字符串
            "error_message": f"call timed out after {timeout_s}s（由本层掐断）",
            "timed_out": True,
            "elapsed_ms": elapsed_ms,
        }

    # ---- task 已完成：要么正常返回，要么工具自己抛了错 ----
    try:
        result = task.result()  # 已抛过异常的 task，这里会重新抛出
    except Exception as exc:  # noqa: BLE001
        # 第 3 条：工具自己的错（含它自己抛的 TimeoutError）原样记账，timed_out=False
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return {
            "ok": False,
            "result": None,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "timed_out": False,
            "elapsed_ms": elapsed_ms,
        }

    # 第 1 条：真的跑完了
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return {
        "ok": True,
        "result": result,
        "error_type": None,
        "error_message": "",
        "timed_out": False,
        "elapsed_ms": elapsed_ms,
    }


# ===============================================================
# X2 · plan_retry（主线）
# ===============================================================


def plan_retry(
    failure: dict,
    attempt: int,
    remaining_ms: int,
    base_ms: int = DEFAULT_BASE_MS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    cap_ms: int = DEFAULT_CAP_MS,
) -> dict:
    """一次失败之后，还等不等、等多久。返回：

        {
          "retry":       bool,
          "wait_ms":     int,    # 【只要 retry=False，这里必须是 0】
          "reason_code": str,    # 必须是 RETRY_REASONS 里的一个
          "reason":      str,    # 一句话，给日志看；必须含触发它的那个数字
        }

    入参：

        failure       {"kind": str, "elapsed_ms": int}
                      kind 来自 W7 的 E1（"transient" / "not_found" / ...），
                      或从 X1 的返回归一而来（timed_out=True 视作 "timeout"）
        attempt       这是第几次失败，从 1 开始（不是「已经重试过几次」）
        remaining_ms  整局 deadline 还剩多少毫秒（不是这个工具的）

    规则，按这个顺序判，第一条命中就返回：

        1. kind 不在 RETRYABLE_KINDS                     → not_retryable
           参数错、找不到、越界 —— 等一小时也不会变。
        2. attempt > max_attempts                        → attempts_exhausted
           max_attempts=3 意味着最多重试 3 次（attempt 1/2/3 都还允许）。
        3. 预算不够                                      → no_budget
           要等的时间 + 上次跑掉的时间 > remaining_ms 就别试了：
           上次跑 30 秒才超时，这次重试至少要再来 30 秒，等 0.5 秒不解决问题。
        4. 其余                                          → retry

    等待时长：wait_ms = min(base_ms * 2 ** (attempt - 1), cap_ms)
    即 500 / 1000 / 2000 / 4000 ...，封顶 cap_ms。

    为什么顺序是「能力 → 次数 → 预算」：报原因要报【最不可能变】的那一个。
    先报 no_budget，人会去加钱；其实加钱也没用（参数本来就错）。

    TODO: 实现它。
    """
    # 只读入参，不改 —— 契约要求 failure 原样不动
    kind = failure.get("kind")
    last_elapsed_ms = int(failure.get("elapsed_ms", 0) or 0)

    # 退避时长与判定无关，先算好：500 / 1000 / 2000 ...，封顶 cap_ms
    wait_ms = min(base_ms * 2 ** (attempt - 1), cap_ms)

    # ---- 第 1 步：能力。这类错等多久都不会变 ----
    if kind not in RETRYABLE_KINDS:
        return {
            "retry": False,
            "wait_ms": 0,  # 不重试就不该等
            "reason_code": "not_retryable",
            "reason": f"kind={kind} 不在可重试集合 {RETRYABLE_KINDS} 里，重试不会改变结果",
        }

    # ---- 第 2 步：次数。已发生的事实，优先于可变的余额 ----
    if attempt > max_attempts:
        return {
            "retry": False,
            "wait_ms": 0,
            "reason_code": "attempts_exhausted",
            "reason": f"第 {attempt} 次失败已超过上限 max_attempts={max_attempts}",
        }

    # ---- 第 3 步：预算。要等的时间 + 上次跑掉的时间，不能超过整局剩余 ----
    # 用 <= 作为「刚好够」的边界：29500 <= 30000 允许重试。
    if wait_ms + last_elapsed_ms > remaining_ms:
        return {
            "retry": False,
            "wait_ms": 0,
            "reason_code": "no_budget",
            "reason": (
                f"需要 wait_ms={wait_ms} + 上次耗时 elapsed_ms={last_elapsed_ms} "
                f"> 剩余 remaining_ms={remaining_ms}"
            ),
        }

    # ---- 第 4 步：可以再试一次 ----
    return {
        "retry": True,
        "wait_ms": wait_ms,
        "reason_code": "retry",
        "reason": f"第 {attempt} 次失败可重试，等待 wait_ms={wait_ms}，剩余 remaining_ms={remaining_ms}",
    }


# ===============================================================
# X3 · split_deadline（加分，不挡主线）
# ===============================================================


def split_deadline(
    total_ms: int,
    used_ms: int,
    pending_calls: int,
    min_call_ms: int = DEFAULT_MIN_CALL_MS,
) -> dict:
    """整局还剩多少时间、下一批工具调用每个最多能等多久。返回：

        {
          "remaining_ms":     int,
          "per_call_ms":      int | None,   # 不该再调工具时必须是 None，不是 0
          "allow_tool_calls": bool,
          "reason_code":      str,          # 必须是 DEADLINE_REASONS 里的一个
        }

    规则，按这个顺序判：

        1. remaining = max(0, total_ms - used_ms)
        2. remaining < min_call_ms                 → allow=False / per_call=None / "no_budget"
        3. per_call = remaining // max(1, pending_calls)
           若 per_call < min_call_ms              → allow=False / per_call=None / "too_many_calls"
        4. 其余                                     → allow=True / per_call / "ok"

    为什么 per_call 不足就【不许调】，而不是「调了再说」：
    一次注定被掐的调用，代价是「等满 timeout + 拿到一条超时错误 + 模型再想一轮」，
    比一开始就告诉模型「时间不够了，用现有信息收尾」贵得多。

    TODO: 实现它（加分项，今天不写不算欠账）。
    """
    # 1. 先算整局还剩多少；used 超过 total 时夹到 0，不许出现负数
    remaining_ms = max(0, total_ms - used_ms)

    # 2. 连一次调用的最低时限都凑不出来 —— 该收尾了
    if remaining_ms < min_call_ms:
        return {
            "remaining_ms": remaining_ms,
            "per_call_ms": None,  # 用 None 而不是 0：0 会被当成 timeout=0 传下去
            "allow_tool_calls": False,
            "reason_code": "no_budget",
        }

    # 3. 剩余时间要平均分给这一批调用，max(1, ...) 防止 pending_calls=0 时除零
    per_call_ms = remaining_ms // max(1, pending_calls)

    # 平分之后每个都不够下限 —— 调了也注定被掐，不如不调
    if per_call_ms < min_call_ms:
        return {
            "remaining_ms": remaining_ms,
            "per_call_ms": None,
            "allow_tool_calls": False,
            "reason_code": "too_many_calls",
        }

    # 4. 时间够、也分得匀，放行
    return {
        "remaining_ms": remaining_ms,
        "per_call_ms": per_call_ms,
        "allow_tool_calls": True,
        "reason_code": "ok",
    }


# ===============================================================
# 给好的部分 1：_preflight —— 昨天的口径被改了就别往下跑
# ===============================================================


def _preflight() -> None:
    """探两件事：昨天 E1 的 transient 口径还在不在、今天 X1–X2 是否还空着。

    只探行为，不看实现代码 —— 免得把你的写法绑死。
    """
    todo: list[str] = []

    # ---- 昨天：E1 必须仍把 ReadTimeout 判成 transient ----
    try:
        r = W7E.classify_tool_error("ReadTimeout", "timed out after 60s")
        if r.get("kind") != "transient":
            todo.append(
                f"昨天 E1：ReadTimeout 现在判成 {r.get('kind')!r}，"
                f"不再是 transient —— 今天的 X2 前提是这条口径"
            )
    except NotImplementedError:
        todo.append("昨天 E1：还没写")
    except Exception as exc:  # noqa: BLE001
        todo.append(f"昨天 E1：{type(exc).__name__}: {exc}")

    # ---- 今天：X1 / X2（X3 是加分，不探）----
    async def _probe_x1() -> Any:
        return await call_with_timeout(_fast_tool, _mk_call("c_probe"), 1.0)

    probes: dict[str, Callable[[], Any]] = {
        "X1 call_with_timeout": lambda: asyncio.run(_probe_x1()),
        "X2 plan_retry": lambda: plan_retry(
            {"kind": "transient", "elapsed_ms": 1000}, 1, 60000
        ),
    }
    for name, probe in probes.items():
        try:
            probe()
        except NotImplementedError:
            todo.append(f"{name}：还没写")
        except Exception as exc:  # noqa: BLE001
            todo.append(f"{name}：{type(exc).__name__}: {exc}")

    if todo:
        print("⛔ 下面这些还没到位，先补完再跑 demo：")
        for t in todo:
            print(f"   · {t}")
        raise SystemExit(2)


# ===============================================================
# 给好的部分 2：四个假工具（零成本，够你把 X1 的四种结局走完）
# ===============================================================


def _mk_call(cid: str, name: str = "read_file", **args: Any) -> dict:
    return {"id": cid, "name": name, "arguments": dict(args)}


async def _fast_tool(call: dict) -> str:
    """正常工具：10 毫秒就回来。"""
    await asyncio.sleep(0.01)
    return f"读到 {call['arguments'].get('path', '?')} 的前 3 行"


async def _hang_tool(call: dict) -> str:
    """卡死的工具：5 秒都不回来（模拟一个打不通的上游）。"""
    await asyncio.sleep(5.0)
    return "永远到不了这里"


async def _self_timeout_tool(call: dict) -> str:
    """工具自己带超时：它内部的 HTTP 客户端 3 秒就放弃了。

    注意它抛的也是 TimeoutError —— 但它不是被我们掐的。
    """
    await asyncio.sleep(0.01)
    raise TimeoutError("read timeout 3s (httpx.ReadTimeout)")


async def _missing_tool(call: dict) -> str:
    """普通业务错误：文件不存在。"""
    await asyncio.sleep(0.01)
    raise FileNotFoundError("文件不存在：附录.md")


def _fin_tool_factory(flag: list[str]) -> Callable[[dict], Any]:
    """造一个「被掐断时会留下痕迹」的工具，用来验契约第 6 条。

    flag 里出现 "finally" 说明它的收尾代码跑过了。
    """

    async def _tool(call: dict) -> str:
        try:
            await asyncio.sleep(5.0)
            return "永远到不了这里"
        finally:
            flag.append("finally")

    return _tool


# ===============================================================
# 给好的部分 3：--demo（三张表，全本地，零成本）
# ===============================================================


def _w(s: str) -> int:
    """显示宽度：中文/全角算 2。表格必须按这个算，不能按 len()。已给好。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _w(s))


async def _demo_x1_rows() -> list[tuple[str, dict]]:
    """跑四种结局，返回 [(场景名, 结果 dict), ...]。超时那两次给 0.2 秒。"""
    rows: list[tuple[str, dict]] = []
    rows.append(
        (
            "① 正常 10ms",
            await call_with_timeout(_fast_tool, _mk_call("c1", path="A.md"), 1.0),
        )
    )
    rows.append(
        (
            "② 卡死 5s / 闸 0.2s",
            await call_with_timeout(_hang_tool, _mk_call("c2", path="B.md"), 0.2),
        )
    )
    rows.append(
        (
            "③ 工具自己抛 TimeoutError",
            await call_with_timeout(
                _self_timeout_tool, _mk_call("c3", path="C.md"), 1.0
            ),
        )
    )
    rows.append(
        (
            "④ 普通业务错误",
            await call_with_timeout(_missing_tool, _mk_call("c4", path="附录.md"), 1.0),
        )
    )
    return rows


def _demo_x1() -> None:
    print("─" * 98)
    print("① X1：四次等待的四种结局（② 的闸只有 0.2 秒，所以它必须 0.2 秒就回来）")
    print("─" * 98)
    rows = asyncio.run(_demo_x1_rows())
    print(
        _pad("场景", 30)
        + _pad("ok", 7)
        + _pad("timed_out", 11)
        + _pad("error_type", 18)
        + _pad("耗时ms", 9)
        + "result 摘要"
    )
    for name, r in rows:
        res = r["result"]
        brief = "—" if res is None else str(res)[:26]
        print(
            _pad(name, 30)
            + _pad("是" if r["ok"] else "否", 7)
            + _pad("是" if r["timed_out"] else "否", 11)
            + _pad(str(r["error_type"]), 18)
            + _pad(str(r["elapsed_ms"]), 9)
            + brief
        )
    print()
    print("重点看 ② 和 ③ 的 timed_out 那一列：")
    print("  两个都是 TimeoutError，但只有 ② 是「我掐的」。")
    print("  如果只用 except TimeoutError 判，③ 会被记成「工具超时」——")
    print("  于是你会去调大整局的 timeout，而真正该改的是那个工具自己的读超时。")


def _demo_retry_rows() -> list[tuple[str, int, int, dict]]:
    base = {"kind": "transient", "elapsed_ms": 1000}
    rows = [
        ("① transient，第 1 次失败", 1, 60000, dict(base)),
        ("② 同上，第 2 次", 2, 60000, dict(base)),
        ("③ 同上，第 3 次", 3, 60000, dict(base)),
        ("④ 同上，第 4 次（超次数）", 4, 60000, dict(base)),
        ("⑤ not_found，第 1 次", 1, 60000, {"kind": "not_found", "elapsed_ms": 30}),
        (
            "⑥ transient，上次跑掉 30s，整局只剩 30s",
            1,
            30000,
            {"kind": "transient", "elapsed_ms": 30000},
        ),
        (
            "⑦ 同上，整局只剩 600s",
            1,
            600000,
            {"kind": "transient", "elapsed_ms": 30000},
        ),
        (
            "⑧ not_found + 超次数 + 没钱（三错并犯）",
            9,
            0,
            {"kind": "not_found", "elapsed_ms": 30},
        ),
    ]
    out: list[tuple[str, int, int, dict]] = []
    for name, att, rem, fail in rows:
        out.append((name, att, rem, plan_retry(fail, att, rem)))
    return out


def _demo_x2() -> None:
    print()
    print("─" * 98)
    print("② X2：同样一个 transient，什么时候该等、等多久")
    print("─" * 98)
    print(
        _pad("场景", 44)
        + _pad("attempt", 9)
        + _pad("remaining", 11)
        + _pad("retry", 7)
        + _pad("wait_ms", 9)
        + "reason_code"
    )
    for name, att, rem, r in _demo_retry_rows():
        print(
            _pad(name, 44)
            + _pad(str(att), 9)
            + _pad(str(rem), 11)
            + _pad("是" if r["retry"] else "否", 7)
            + _pad(str(r["wait_ms"]), 9)
            + r["reason_code"]
        )
    print()
    print("⑥ 和 ⑦ 是同一个错、同一个 attempt，只差整局预算 —— 结论相反。")
    print(
        "这就是今天最反直觉的一句：决定重不重试的，不是「错了几次」，是「还剩多少时间」。"
    )
    print("⑧ 三错并犯时只报 not_retryable：参数错，加钱加次数都救不回来。")


def _demo_x3() -> None:
    print()
    print("─" * 98)
    print("③ X3：整局 120 秒，还剩多少、这一批每次能等多久（加分项）")
    print("─" * 98)
    print(
        _pad("total", 9)
        + _pad("used", 9)
        + _pad("pending", 9)
        + _pad("remaining", 11)
        + _pad("allow", 8)
        + _pad("per_call", 11)
        + "reason_code"
    )
    cases = [
        (120000, 30000, 3),
        (120000, 112000, 3),
        (120000, 118000, 3),
        (120000, 118000, 1),
        (120000, 118500, 3),
        (120000, 130000, 3),
    ]
    for total, used, pend in cases:
        r = split_deadline(total, used, pend)
        print(
            _pad(str(total), 9)
            + _pad(str(used), 9)
            + _pad(str(pend), 9)
            + _pad(str(r["remaining_ms"]), 11)
            + _pad("是" if r["allow_tool_calls"] else "否", 8)
            + _pad(str(r["per_call_ms"]), 11)
            + r["reason_code"]
        )
    print()
    print(
        "看 118000 那两行：同样的剩余时间，pending=3 判 too_many_calls，pending=1 就能调。"
    )
    print("所以「还剩多少」不能直接当 timeout 用，要除以「这一批要等几个」。")


def _demo() -> int:
    _demo_x1()
    _demo_x2()
    _demo_x3()
    print()
    print("=" * 98)
    print("三张表跑完，今天一分钱没花。接着答文末 Q1–Q3。")
    print("=" * 98)
    return 0


# ===============================================================
# 检查器工具
# ===============================================================


def _fail(where: str, msg: str) -> None:
    raise AssertionError(f"[{where}] {msg}")


def _require(cond: Any, where: str, msg: str) -> None:
    if not cond:
        _fail(where, msg)


def _guard(where: str, fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
    """把穿透出来的异常翻成一条「你哪条契约破了」，而不是一串 traceback。"""
    try:
        return fn(*a, **kw)
    except NotImplementedError:
        raise
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(
            f"[{where}] {fn.__name__} 抛了 {type(exc).__name__}: {exc} —— "
            f"契约要求「永远返回 dict，不许抛」"
        ) from exc


_X1_KEYS = ("ok", "result", "error_type", "error_message", "timed_out", "elapsed_ms")


def _x1(execute: Callable[[dict], Any], call: dict, timeout_s: float) -> dict:
    return _guard("X1", asyncio.run, call_with_timeout(execute, call, timeout_s))


# ===============================================================
# X1 检查（六组场景）
# ===============================================================


def _check_x1() -> None:
    W = "X1"

    # ---------- 形状 ----------
    ok_case = _x1(_fast_tool, _mk_call("c_ok", path="A.md"), 1.0)
    _require(
        isinstance(ok_case, dict), W, f"必须返回 dict，你给了 {type(ok_case).__name__}"
    )
    for k in _X1_KEYS:
        _require(k in ok_case, W, f"返回值缺键 {k}（六个键一个都不能少）")

    # ---------- 1. 正常路径 ----------
    _require(
        ok_case["ok"] is True, W, f"工具正常跑完 ok 应为 True，你给了 {ok_case['ok']!r}"
    )
    _require(
        ok_case["timed_out"] is False,
        W,
        "正常跑完 timed_out 必须是 False（它是 bool 本身，不是 0/1）",
    )
    _require(
        ok_case["error_type"] is None,
        W,
        f"正常跑完 error_type 必须是 None，你给了 {ok_case['error_type']!r}",
    )
    _require(
        "A.md" in str(ok_case["result"]),
        W,
        f"正常跑完 result 要与工具返回值一致，你给了 {ok_case['result']!r}",
    )
    _require(
        isinstance(ok_case["elapsed_ms"], int) and ok_case["elapsed_ms"] >= 0,
        W,
        f"elapsed_ms 必须是 >=0 的 int，你给了 {ok_case['elapsed_ms']!r}"
        f"（{type(ok_case['elapsed_ms']).__name__}）",
    )

    # ---------- 2. 我们掐的 ----------
    t0 = time.perf_counter()
    cut = _x1(_hang_tool, _mk_call("c_cut", path="B.md"), 0.2)
    wall_ms = (time.perf_counter() - t0) * 1000
    _require(
        wall_ms < 2000,
        W,
        f"闸是 0.2 秒，工具要 5 秒 —— 你等了 {wall_ms:.0f}ms 才回来，"
        f"说明你等的是工具，不是闸",
    )
    _require(cut["ok"] is False, W, f"被掐断时 ok 必须是 False，你给了 {cut['ok']!r}")
    _require(
        cut["timed_out"] is True,
        W,
        f"被掐断时 timed_out 必须是 True，你给了 {cut['timed_out']!r}",
    )
    _require(
        cut["result"] is None,
        W,
        f"没跑完的调用 result 必须是 None，你给了 {cut['result']!r}（别把半截东西当结果）",
    )
    _require(
        cut["error_type"] == "timeout",
        W,
        f'被掐断时 error_type 必须是字符串 "timeout"，你给了 {cut["error_type"]!r}',
    )
    _require(
        "0.2" in cut["error_message"],
        W,
        f"error_message 必须含 timeout_s 的数字（排障先看它），你给了 {cut['error_message']!r}",
    )
    _require(
        cut["elapsed_ms"] >= 150,
        W,
        f"被掐那次的 elapsed_ms 应该接近 200ms，你给了 {cut['elapsed_ms']} —— 别把它写成 0",
    )

    # ---------- 3. 工具自己的 TimeoutError（最容易错的一条） ----------
    own = _x1(_self_timeout_tool, _mk_call("c_own", path="C.md"), 1.0)
    _require(
        own["timed_out"] is False,
        W,
        "工具自己抛的 TimeoutError 不能记成「被我们掐断」—— "
        "timed_out 是「谁掐的」，不是「异常叫什么」",
    )
    _require(
        own["error_type"] == "TimeoutError",
        W,
        f"工具自己抛错要保留异常类名，你给了 {own['error_type']!r}（别统一翻成 timeout）",
    )
    _require(
        "read timeout" in own["error_message"],
        W,
        f"工具自己抛错要把原文带出来，你给了 {own['error_message']!r}",
    )

    # ---------- 4. 普通业务错误 ----------
    miss = _x1(_missing_tool, _mk_call("c_miss", path="附录.md"), 1.0)
    _require(
        miss["ok"] is False and miss["timed_out"] is False,
        W,
        "FileNotFoundError 不该被记成超时",
    )
    _require(
        miss["error_type"] == "FileNotFoundError",
        W,
        f"error_type 要是异常类名，你给了 {miss['error_type']!r}",
    )
    _require(
        "附录.md" in miss["error_message"],
        W,
        f"error_message 必须含原文，你给了 {miss['error_message']!r}",
    )

    # ---------- 5. 掐断之后真的等它收尾 ----------
    # 快照必须在【同一个事件循环里、X1 返回之后立刻】取。
    # 出了 asyncio.run 再取是作弊：run() 退出时会替你把残留任务取消掉，
    # 这样「忘了 await」也会看到 finally 跑过 —— 那这条断言就什么都没验到。
    flag: list[str] = []

    async def _snapshot() -> list[str]:
        await call_with_timeout(
            _fin_tool_factory(flag), _mk_call("c_fin", path="D.md"), 0.2
        )
        return list(flag)

    seen = _guard(W, asyncio.run, _snapshot())
    _require(
        seen == ["finally"],
        W,
        "掐断之后必须在【返回之前】等它收尾（工具的 finally 要跑完）。"
        "只 cancel 不 await，协程被丢弃，收尾代码排到下一次循环才跑 —— "
        "而那时你可能已经在下一轮工具调用里了。"
        f"X1 返回那一刻的实测 flag={seen}",
    )

    # ---------- 6. 入参不许改（整份比，包括新塞的键） ----------
    call = _mk_call("c_keep", path="A.md")
    snapshot = copy.deepcopy(call)
    _x1(_fast_tool, call, 1.0)
    _require(
        call == snapshot,
        W,
        f"不许改入参 call（含往里塞 debug 字段）：{snapshot} → {call}",
    )


# ===============================================================
# X2 检查（八组场景）
# ===============================================================


def _x2(failure: dict, attempt: int, remaining_ms: int, **kw: Any) -> dict:
    return _guard("X2", plan_retry, failure, attempt, remaining_ms, **kw)


def _check_x2() -> None:
    W = "X2"

    first = _x2({"kind": "transient", "elapsed_ms": 1000}, 1, 60000)
    _require(
        isinstance(first, dict), W, f"必须返回 dict，你给了 {type(first).__name__}"
    )
    for k in ("retry", "wait_ms", "reason_code", "reason"):
        _require(k in first, W, f"返回值缺键 {k}（四个键一个都不能少）")
    _require(
        isinstance(first["reason_code"], str) and first["reason_code"] in RETRY_REASONS,
        W,
        f"reason_code 必须是 {RETRY_REASONS} 之一，你给了 {first['reason_code']!r}",
    )
    _require(
        isinstance(first["reason"], str) and first["reason"].strip() != "",
        W,
        "reason 不能是空串（日志里要能看出为什么）",
    )
    _require(
        first["retry"] is True and first["wait_ms"] == 500,
        W,
        f"transient / attempt=1 / 预算充足 → 应 retry=True wait_ms=500，"
        f"你给了 retry={first['retry']!r} wait_ms={first['wait_ms']!r}",
    )
    _require(
        isinstance(first["retry"], bool) and isinstance(first["wait_ms"], int),
        W,
        f"retry 是 bool、wait_ms 是 int（不是 1/0，不是 500.0），"
        f"你给了 {type(first['retry']).__name__} / {type(first['wait_ms']).__name__}",
    )

    # ---------- 指数：500 / 1000 / 2000 ----------
    for att, want in ((1, 500), (2, 1000), (3, 2000)):
        r = _x2({"kind": "transient", "elapsed_ms": 1000}, att, 60000)
        _require(
            r["retry"] is True and r["wait_ms"] == want,
            W,
            f"attempt={att} 的退避应是 {want}ms（base * 2^(n-1)），"
            f"你给了 retry={r['retry']!r} wait_ms={r['wait_ms']!r}",
        )

    # ---------- 次数上限 ----------
    over = _x2({"kind": "transient", "elapsed_ms": 1000}, 4, 60000)
    _require(
        over["retry"] is False and over["reason_code"] == "attempts_exhausted",
        W,
        f"attempt=4 且 max_attempts=3 → attempts_exhausted，"
        f"你给了 {over['reason_code']!r} retry={over['retry']!r}",
    )
    _require(
        over["wait_ms"] == 0,
        W,
        f"不重试时 wait_ms 必须是 0，你给了 {over['wait_ms']!r}",
    )

    # ---------- 不可重试 ----------
    nf = _x2({"kind": "not_found", "elapsed_ms": 30}, 1, 60000)
    _require(
        nf["retry"] is False and nf["reason_code"] == "not_retryable",
        W,
        f"not_found → not_retryable，你给了 {nf['reason_code']!r}",
    )
    _require(
        nf["wait_ms"] == 0, W, f"不重试时 wait_ms 必须是 0，你给了 {nf['wait_ms']!r}"
    )

    # ---------- 预算：同一错误、同一 attempt，只差预算 ----------
    tight = _x2({"kind": "transient", "elapsed_ms": 30000}, 1, 30000)
    _require(
        tight["retry"] is False and tight["reason_code"] == "no_budget",
        W,
        "上次跑 30 秒才超时 + 整局只剩 30 秒 → 重试必然超预算，应 no_budget。"
        f"你给了 {tight['reason_code']!r} retry={tight['retry']!r}"
        "（这一步最容易漏：只看了次数，没看「上次跑了多久」）",
    )
    rich = _x2({"kind": "transient", "elapsed_ms": 30000}, 1, 600000)
    _require(
        rich["retry"] is True and rich["wait_ms"] == 500,
        W,
        f"同一个错、同样 attempt，预算充足就该重试，你给了 {rich!r}",
    )

    # ---------- 边界：刚好够 ----------
    edge = _x2({"kind": "transient", "elapsed_ms": 29000}, 1, 30000)
    _require(
        edge["retry"] is True,
        W,
        "要等的 500 + 上次的 29000 = 29500 <= 剩余 30000，刚好够就该重试"
        f"（判据是 <=，不是 <），你给了 {edge['reason_code']!r}",
    )

    # ---------- 优先级：能力 > 次数 > 预算 ----------
    triple = _x2({"kind": "not_found", "elapsed_ms": 30}, 9, 0)
    _require(
        triple["reason_code"] == "not_retryable",
        W,
        f"三错并犯（不可重试 + 超次数 + 无预算）必须报最不可能变的那个：not_retryable，"
        f"你给了 {triple['reason_code']!r}",
    )
    both = _x2({"kind": "transient", "elapsed_ms": 30000}, 9, 0)
    _require(
        both["reason_code"] == "attempts_exhausted",
        W,
        f"次数与预算同时不足时报 attempts_exhausted（已发生的事实优先于可变的余额），"
        f"你给了 {both['reason_code']!r}",
    )

    # ---------- cap ----------
    capped = _x2({"kind": "transient", "elapsed_ms": 100}, 6, 10**7, max_attempts=10)
    _require(
        capped["wait_ms"] == 8000,
        W,
        f"base 500 * 2^5 = 16000 应被 cap_ms=8000 封顶，你给了 {capped['wait_ms']!r}",
    )

    # ---------- 入参不许改 ----------
    fail = {"kind": "transient", "elapsed_ms": 1000}
    snapshot = dict(fail)
    _x2(fail, 2, 60000)
    _require(fail == snapshot, W, f"不许改 failure 入参：{snapshot} → {fail}")


# ===============================================================
# X3 检查（加分）
# ===============================================================


def _x3(total: int, used: int, pend: int, **kw: Any) -> dict:
    return _guard("X3", split_deadline, total, used, pend, **kw)


def _check_x3() -> None:
    W = "X3"

    a = _x3(120000, 30000, 3)
    for k in ("remaining_ms", "per_call_ms", "allow_tool_calls", "reason_code"):
        _require(k in a, W, f"返回值缺键 {k}")
    _require(
        a["remaining_ms"] == 90000,
        W,
        f"120000-30000 应得 90000，你给了 {a['remaining_ms']!r}",
    )
    _require(
        a["allow_tool_calls"] is True and a["per_call_ms"] == 30000,
        W,
        f"90000 // 3 = 30000 且 allow=True，你给了 per_call={a['per_call_ms']!r} "
        f"allow={a['allow_tool_calls']!r}",
    )
    _require(
        a["reason_code"] == "ok", W, f"reason_code 应为 ok，你给了 {a['reason_code']!r}"
    )

    # 整除不出整数的情形
    b = _x3(120000, 112000, 3)
    _require(
        b["per_call_ms"] == 2666,
        W,
        f"8000 // 3 应得 2666（向下取整），你给了 {b['per_call_ms']!r}",
    )

    # 次数太多，平均下来不够
    c = _x3(120000, 118000, 3)
    _require(
        c["allow_tool_calls"] is False and c["reason_code"] == "too_many_calls",
        W,
        f"剩 2000、要调 3 个 → 每个只 666 < 2000，应 too_many_calls，"
        f"你给了 {c['reason_code']!r} allow={c['allow_tool_calls']!r}",
    )
    _require(
        c["per_call_ms"] is None,
        W,
        f"不该调的时候 per_call_ms 必须是 None（不是 0 —— 0 会被当成 timeout=0 传下去），"
        f"你给了 {c['per_call_ms']!r}",
    )

    # 同样剩余，只调一个就够
    d = _x3(120000, 118000, 1)
    _require(
        d["allow_tool_calls"] is True and d["per_call_ms"] == 2000,
        W,
        f"剩 2000、只调 1 个 → per_call=2000 恰好等于下限，应允许，"
        f"你给了 allow={d['allow_tool_calls']!r} per_call={d['per_call_ms']!r}",
    )

    # 连下限都不够
    e = _x3(120000, 118500, 3)
    _require(
        e["allow_tool_calls"] is False and e["reason_code"] == "no_budget",
        W,
        f"剩 1500 < 下限 2000 → no_budget，你给了 {e['reason_code']!r}",
    )

    # 已超时（used 比 total 还大）
    f = _x3(120000, 130000, 3)
    _require(
        f["remaining_ms"] == 0,
        W,
        f"used 超过 total 时 remaining 必须是 0，不许是负数，你给了 {f['remaining_ms']!r}",
    )
    _require(f["allow_tool_calls"] is False, W, "remaining=0 时绝不允许再调工具")

    # 自定义下限
    g = _x3(60000, 0, 4, min_call_ms=10000)
    _require(
        g["per_call_ms"] == 15000 and g["allow_tool_calls"] is True,
        W,
        f"60000 // 4 = 15000 >= 下限 10000，应允许，你给了 {g['per_call_ms']!r}",
    )


def _run_checks() -> None:
    print("=" * 90)
    print("W8 Day1 自检 · 超时的三种时间尺度（单次等待 / 失败后再等 / 整局还剩）")
    print("=" * 90)
    items: list[tuple[str, Callable[[], None], bool]] = [
        ("X1 call_with_timeout（六种结局 + 掐断收尾 + 不改入参）", _check_x1, True),
        ("X2 plan_retry（退避公式 + 预算判据 + 判定顺序）", _check_x2, True),
        ("X3 split_deadline（预算切分）（加分）", _check_x3, False),
    ]
    passed = 0
    total = 0
    for name, fn, required in items:
        total += 1
        try:
            fn()
        except NotImplementedError:
            print(f"⏳ {name} —— 还没写")
        except AssertionError as exc:
            print(f"❌ {name}\n   {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"❌ {name}\n   检查器被异常打断：{type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"✅ {name}")
    print("-" * 90)
    print(f"通过 {passed}/{total}　（X1–X2 是主线，X3 是加分项）")
    if passed < 2:
        print("主线还没立住 —— 卡在哪就回读 W8-阅读清单 §二 对应小节。")
    elif passed == 2:
        print("三道闸立住了。接着跑 --demo 三张表，再答文末 Q1–Q3。")


# ===============================================================
# 文末 Q1–Q3（答在下面 QUESTIONS 的「答：」后面）
# ===============================================================

QUESTIONS = """
====================================================================
Q1–Q3 · W8 Day1 验收（答不出时，括号里是回读位置）
====================================================================

Q1（§2.2 掐断 ≠ 停止 · 回读 W8-阅读清单 §2.2）
    你把一个同步阻塞的工具（内部是 requests.get，没有超时参数）套进 wait_for(30)。
    第 30 秒，你的 X1 返回了 timed_out=True，循环进入下一轮。
    ① 那个 HTTP 请求此刻还在不在？为什么？
    ② 假设它在第 35 秒成功了，并且这个工具的副作用是「把结果写进 out/摘要.md」。
       你在第 31 秒做的产物验收（verify_artifacts）会看到什么？十分钟后又看到什么？
    ③ 所以「超时」这个机制到底替你挡住了什么、没挡住什么？各一句。

    答：
      ① 还在。wait_for / task.cancel() 取消的是【asyncio 这一层的等待】，
         requests.get 是同步阻塞调用，跑在事件循环（或线程池）里，
         没有协作式取消点，取消信号根本传不进去 —— 它照旧跑到自己结束。
      ② 第 31 秒看不到 out/摘要.md（或只看到旧版本 / 写了一半的文件），
         十分钟后看到一份完整的结果 —— 这就是「幽灵写入」：
         循环早已判定超时并继续往下走，副作用却在你背后落地。
      ③ 挡住了：你的循环被一个不返回的调用卡死（到点必返回，能进下一轮）。
         没挡住：那个动作本身还在跑，它的副作用还会在任意时刻出现。


Q2（§2.3 两个 TimeoutError · 回读 W8-阅读清单 §2.3）
    工具 A 自己读超时 3 秒抛 TimeoutError；工具 B 被你 30 秒掐断。
    ① 两者在 except 块里长得完全一样。如果只用异常类型判断，你会把 A 记成什么？
       记错之后，你的下一步动作会错在哪（说一个具体的调参动作）？
    ② X1 用「task 完成没完成」而不是「异常类型」做判据。为什么这个判据不会错？
    ③ 这条「用状态代替类型」的判据，在 W7 的哪一处你已经用过一次？（提示：出口分类）

    答：
      ① 会把 A 记成「工具超时 / 我的闸掐的」，于是下一步动作是去调大整局的 timeout
         （比如 30s → 60s）。但真正该改的是工具自己的读超时 / 上游响应慢，
         调全局 timeout 只会让每次故障多等 30 秒，问题一点没解决。
      ② 因为「task 完成没完成」是客观状态，不依赖异常叫什么名字：
         - task 在 pending 里 → 我们没等到它 → 一定是我们掐的；
         - task 已完成 → 它是自己结束的（正常返回或自己抛错），
           我们从未 cancel 过它，所以 timed_out 必为 False。
         异常类型是可以被工具自己伪造/复用的（TimeoutError 谁都能抛），
         而「谁 cancel 的」只有我们这一层知道，无法被冒充。
      ③ 在 W7 的出口分类里用过：判断「这一轮是正常收尾还是被截断」时，
         看的是有没有拿到 finish / 结构化结果这个【状态】，
         而不是 except 到的是哪种异常 —— 同一个道理：状态比类型可靠。


Q3（§2.5 预算优先 · 回读 W8-阅读清单 §2.5）
    一次工具调用超时，返回 {"kind": "timeout", "elapsed_ms": 30000}。
    整局 deadline 还剩 30800ms，这是第 2 次失败，max_attempts=3。
    ① 该不该重试？报哪个 reason_code？把算式写出来（等待时长要用对 attempt）。
    ② 如果整局还剩 600000ms 呢？结论和 wait_ms 各是什么？
       同一道题，如果把 attempt 记错成 1，① 的结论会翻吗？这说明算式里哪一项最容易被记错？
    ③ 为什么判定顺序是「能力 → 次数 → 预算」，而不是「预算优先」（预算才是最紧急的那个）？

    答：
      ① 不该重试，报 no_budget。
         attempt=2 → wait_ms = min(500 * 2^(2-1), 8000) = 1000
         判据：wait_ms + elapsed_ms = 1000 + 30000 = 31000 > remaining 30800 → 超预算。
      ② 还剩 600000ms：31000 <= 600000 → retry=True，wait_ms = 1000。
         把 attempt 记错成 1：wait_ms = 500，500 + 30000 = 30500 <= 30800 → 结论会翻成 retry。
         说明算式里最容易被记错的是 attempt（它决定指数退避的倍数，差一次就差一倍等待）。
      ③ 因为报原因要报【最不可能变】的那一个：能力（参数错）加钱加次数都没用，
         次数（已发生的事实）也不会因为余额变多而回退，预算才是唯一能靠加钱改的。
         若预算优先，一个参数写错的调用会一直被报成 no_budget，
         人会去加预算、加时间，反复重试同一个永远不会成功的请求。
"""


def _show_questions() -> None:
    print(QUESTIONS)


# ===============================================================
# main
# ===============================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="W8 Day1 · 超时 / 退避 / 预算")
    parser.add_argument("--demo", action="store_true", help="三张表，全本地，零成本")
    parser.add_argument("--questions", action="store_true", help="只看文末 Q1–Q3")
    args = parser.parse_args()

    if args.questions:
        _show_questions()
        return 0
    if args.demo:
        _preflight()
        return _demo()
    _run_checks()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
