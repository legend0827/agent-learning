#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W8 Day2 骨架 · 退避与接线：把「再试一次」变成一个能算账的决定

--------------------------------------------------------------------------
今天要回答的两个问题
--------------------------------------------------------------------------
  1. W7 那句 retry_same_args=True 直接拿来重发，安全吗？
  2. 退避到底接在 L2 的哪一行？—— 答案是：接不进去，因为签名的类型不够。

--------------------------------------------------------------------------
怎么跑（无参 = 自检；本文件没有 --check）
--------------------------------------------------------------------------
  .venv/bin/python w8_retry_skeleton.py              自检（今天先看它几行绿）
  .venv/bin/python w8_retry_skeleton.py --demo       三张表，零成本
  .venv/bin/python w8_retry_skeleton.py --questions  只看 Q4–Q6

  今天全程零成本：execute 是假的，sleep 是记账的，一次 API 都不调。

--------------------------------------------------------------------------
今天写三个函数（Y1 / Y2 主线，Y3 加分）
--------------------------------------------------------------------------
  Y1 normalize_failure   把「一次工具结果」归一成 W7 的 kind（补 429）
  Y2 execute_with_retry  一条 tool_call 的执行：超时 + 退避 + 预算 + 副作用
  Y3 retry_safety        加分：这次重试会不会把数据写坏

  依赖关系：Y2 要调 Y1。Y1 不绿，Y2 必然红 —— 这不是检查器坏了。

--------------------------------------------------------------------------
三条不许越的线
--------------------------------------------------------------------------
  1. Y1 / Y2 自己写，【别抄检查器里的期望值】—— 照着填表不算会。
  2. 不许改 w7_loop_skeleton.py。今天只做「移植片段」，周六才接线。
     理由：五份 w7 骨架的 323 条断言会一起红，今晚 2 小时回不来。
  3. 不许用 time.sleep 真睡。sleep_ms 是注入进来的，检查器要断言精确值。
"""

from __future__ import annotations

import argparse
import copy
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import w8_timeout_skeleton as W8T
except ImportError as exc:  # pragma: no cover
    print(f"⛔ 导入 w8_timeout_skeleton 失败：{exc}")
    print("   本文件的 _preflight() 要探它的 RETRYABLE_KINDS 与 plan_retry，")
    print("   请确认它与本文件在同一目录。")
    raise SystemExit(2) from exc


# ===============================================================
# 常量（已给好，不要改）
# ===============================================================

# 与 W8 Day1 一致：只有这三类值得等一会儿再来一次。
# 注意 unknown 不在里面 —— 不认识的错，等多久都还是不认识。
RETRYABLE_KINDS: tuple[str, ...] = ("transient", "timeout", "rate_limited")

# 六种归一后的结局。ok 也是一种 kind，这样下游 switch 只有一张表。
KINDS: tuple[str, ...] = (
    "ok",
    "timeout",
    "rate_limited",
    "transient",
    "not_found",
    "bad_arguments",
    "unknown",
)

# W7 E2 定的五词枚举，今天复用。终态失败要把它写进 content。
NEXT_STEPS: tuple[str, ...] = (
    "fix_args",
    "list_then_retry",
    "stop_and_report",
    "retry_later",
    "ask_human",
)

# reason_code 闭集：前四个来自 W8 Day1，今天多一个「副作用不安全」。
REASON_CODES: tuple[str, ...] = (
    "ok",
    "retry",
    "not_retryable",
    "attempts_exhausted",
    "no_budget",
    "unsafe_side_effect",
)

# 把异常类名映射到 kind。左边是真实会被抛出来的类名。
TRANSIENT_ERRORS: tuple[str, ...] = (
    "ReadTimeout",
    "ConnectTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "ConnectError",
    "ConnectionError",
    "ConnectionResetError",
    "RemoteDisconnected",
    "BrokenPipeError",
)

NOT_FOUND_ERRORS: tuple[str, ...] = (
    "FileNotFoundError",
    "IsADirectoryError",
    "NotADirectoryError",
)

BAD_ARGS_ERRORS: tuple[str, ...] = (
    "ValueError",
    "TypeError",
    "KeyError",
    "JSONDecodeError",
)

SERVER_TRANSIENT_STATUS: tuple[int, ...] = (500, 502, 503, 504)

DEFAULT_MAX_CALLS = 3
DEFAULT_BASE_MS = 500
DEFAULT_CAP_MS = 8000


# ===============================================================
# Y1 · normalize_failure（主线）
# ===============================================================


def normalize_failure(outcome: dict) -> dict:
    """把一次工具结果归一成 kind。返回：

        {
          "kind":          str,        # 必须是 KINDS 里的一个
          "elapsed_ms":    int,        # 原样透传，不许自己编
          "retry_after_ms": int | None, # 服务端说「等多久」，没说不许猜
          "reason":        str,        # 一句话，必须含 kind 的字面值
        }

    入参 outcome（X1 的返回 + 两个 HTTP 字段拼起来的，字段【全可能缺】）：

        {
          "ok":            bool,
          "value":         任意      | 缺省,
          "error_type":    str | None,    # 异常类名，如 "ReadTimeout"
          "message":       str | None,    # 异常原文
          "status_code":   int | None,    # HTTP 状态码
          "retry_after_s": float | None,  # Retry-After 响应头，单位秒
          "elapsed_ms":    int,
          "timed_out":     bool,          # 这一条来自 X1：是不是【我们】掐的
        }

    判定顺序（【顺序就是答案的一半】，按这个顺序，第一条命中就返回）：

        1. ok=True                              → "ok"
        2. timed_out=True                       → "timeout"
           【最高优先】我们没等到结果，这是唯一确定的事实；
           哪怕 status_code 也回来了，也不许记成别的。
        3. status_code == 429                   → "rate_limited"
        4. status_code in (500,502,503,504)     → "transient"
        5. error_type 在 TRANSIENT_ERRORS       → "transient"
        6. error_type 在 NOT_FOUND_ERRORS       → "not_found"
        7. error_type 在 BAD_ARGS_ERRORS        → "bad_arguments"
        8. 其余                                 → "unknown"

    retry_after_ms 的算法（只在这两种情况下有值）：

        status_code 在 (429, 503) 且 retry_after_s 不是 None
            → max(0, int(round(retry_after_s * 1000)))
        其余情况一律 None

    【为什么 None 而不是 0】0 会被下游当成「立刻重试」，也就是最凶的那次轰炸。
    没给建议就是没给建议，这个区别必须在类型上活着。（和 X3 的 per_call_ms 同源）

    ⛔ 提示只给到这里。下面这行是字段读法，不是实现：

        outcome.get("status_code") 可能返回 None，`None in (429,)` 是 False，不会炸。
    """
    elapsed_ms = outcome.get("elapsed_ms")
    status_code = outcome.get("status_code")
    error_type = outcome.get("error_type")
    retry_after_s = outcome.get("retry_after_s")

    retry_after_ms: int | None = None
    if status_code in (429, 503) and retry_after_s is not None:
        retry_after_ms = max(0, int(round(float(retry_after_s) * 1000)))

    if outcome.get("ok"):
        kind = "ok"
    elif outcome.get("timed_out"):
        kind = "timeout"
    elif status_code == 429:
        kind = "rate_limited"
    elif status_code in SERVER_TRANSIENT_STATUS:
        kind = "transient"
    elif error_type in TRANSIENT_ERRORS:
        kind = "transient"
    elif error_type in NOT_FOUND_ERRORS:
        kind = "not_found"
    elif error_type in BAD_ARGS_ERRORS:
        kind = "bad_arguments"
    else:
        kind = "unknown"

    return {
        "kind": kind,
        "elapsed_ms": elapsed_ms,
        "retry_after_ms": retry_after_ms,
        "reason": f"{kind}: status={status_code} error={error_type}",
    }


# ===============================================================
# Y2 · execute_with_retry（主线 · 今天真正的接线单元）
# ===============================================================


def execute_with_retry(
    call: dict,
    execute: Callable[[dict], dict],
    *,
    deadline_ms: int,
    max_calls: int = DEFAULT_MAX_CALLS,
    base_ms: int = DEFAULT_BASE_MS,
    cap_ms: int = DEFAULT_CAP_MS,
    sleep_ms: Callable[[int], None] | None = None,
    side_effect: str = "readonly",
) -> dict:
    """执行一条 tool_call，失败就按预算退避重试。返回：

        {
          "ok":         bool,        # 最终有没有成功
          "content":    str,         # 要拼进 tool 消息的文本
          "attempts":   int,         # 实际执行了几次（成功那次也算）
          "waited_ms":  int,         # 累计等待毫秒
          "final_kind": str,         # 最后一次的 kind（成功就是 "ok"）
          "trace":      list[dict],  # 每次一行，见下
        }

    trace 的每一行，六个键一个都不能少：

        {"attempt": 1, "kind": "transient", "elapsed_ms": 100,
         "wait_ms": 500, "retry": True, "reason_code": "retry"}

        最后一行的 retry 必须是 False，reason_code 必须是 REASON_CODES 里的一个。

    入参：

        call        {"id", "name", "arguments"}，【不许改】
        execute     execute(call) -> outcome（形状同 Y1 的入参）。它不抛，异常由它自己包好
        deadline_ms 这一条 call 能用的总预算（整局剩余，不是这个工具的）
        max_calls   最多执行几次，含第一次。【口径与 X2 的 max_attempts 不同，见下】
        sleep_ms    注入的睡眠函数，缺省 None 表示不睡（检查器就是这么用的）
        side_effect "readonly" | "write"

    九条契约：

        1. 第 1 次执行不判预算、不问副作用，直接跑（不跑你怎么知道会失败）。
        2. 成功即返回：kind=="ok" → ok=True / content=str(value) / trace 一行 reason_code="ok"。
        3. 失败之后，按这个顺序判，第一条命中就停：
             ① kind 不在 RETRYABLE_KINDS          → "not_retryable"
             ② 副作用不安全（见第 8 条）           → "unsafe_side_effect"
             ③ attempts >= max_calls              → "attempts_exhausted"
             ④ wait_ms + 该次 elapsed_ms
                > deadline_ms - waited_ms          → "no_budget"
             ⑤ 其余                               → "retry"，然后 sleep_ms(wait_ms)
           【顺序 = 风险顺序，第七次】副作用排在次数之前：
           「再试一次会写坏数据」比「再试也没名额」严重得多，宁可先报前者。
        4. wait_ms 的算法：
             该次 kind 是 "rate_limited" 且 retry_after_ms 不是 None
                 → wait_ms = retry_after_ms      【不许被 cap 压】
             否则 → wait_ms = min(base_ms * 2 ** (attempts - 1), cap_ms)
           为什么 cap 不压 Retry-After：cap 是给你自己的公式兜底的；
           上游明说「12 秒后再来」，你压到 8 秒，等于提前敲门，只会再吃一个 429。
        5. waited_ms 是累计值，每次 sleep 都要加进去；
           下一轮的预算【必须扣掉已等的时间】（deadline_ms - waited_ms）。
           【最容易漏的一条】等待也是成本，它吃掉的是整局的时间。
        6. 预算判据用 `>`，不是 `>=`：刚好够（相等）算够。
        7. max_calls 的口径：max_calls=3 表示最多执行 3 次 = 首次 + 2 次重试。
           X2 的 max_attempts 是「最多容忍几次失败」，两个数在边界上差一次 ——
           所以今天换了个名字，就是为了不让你把两个数混着用。
        8. 副作用规则（只三条，别自己加）：
             side_effect == "readonly"                    → 安全
             kind == "rate_limited"                        → 安全（请求在门口被拒，没执行）
             side_effect == "write" 且 kind == "timeout"   → 【不安全】
           第三条是今天的重点：超时的写工具，你不知道它写没写。
           W8 Day1 那个 50ms / 252ms 的探针就是证据 —— 闸响了你返回了，文件 200ms 后才落地。
        9. 终态失败（ok=False）时 content 必须同时含这三样，缺一样模型就没法自救：
             ① call 里的工具名（call["name"]）
             ② final_kind 的字面值
             ③ 一个 next_step 词，按这个映射：
                  bad_arguments → "fix_args"
                  not_found     → "list_then_retry"
                  其余          → "stop_and_report"

    ⛔ 提示只给到这里。以下两行是结构提示，不是实现：

        while 循环的条件由「attempts」和「trace 最后一行 retry」共同决定。
        每一次调用 execute 之前，先想清楚「这次失败了我打算怎么办」。
    """
    attempts = 0
    waited_ms = 0
    trace: list[dict] = []

    while True:
        attempts += 1
        outcome = execute(call)
        norm = normalize_failure(outcome)
        kind = norm["kind"]
        elapsed_ms = norm["elapsed_ms"]
        retry_after_ms = norm["retry_after_ms"]

        if kind == "ok":
            trace.append(
                {
                    "attempt": attempts,
                    "kind": kind,
                    "elapsed_ms": elapsed_ms,
                    "wait_ms": 0,
                    "retry": False,
                    "reason_code": "ok",
                }
            )
            return {
                "ok": True,
                "content": str(outcome.get("value")),
                "attempts": attempts,
                "waited_ms": waited_ms,
                "final_kind": "ok",
                "trace": trace,
            }

        wait_ms = 0
        reason_code = "not_retryable"
        if kind not in RETRYABLE_KINDS:
            reason_code = "not_retryable"
        elif side_effect == "write" and kind == "timeout":
            reason_code = "unsafe_side_effect"
        elif attempts >= max_calls:
            reason_code = "attempts_exhausted"
        else:
            if kind == "rate_limited" and retry_after_ms is not None:
                wait_ms = retry_after_ms
            else:
                wait_ms = min(base_ms * 2 ** (attempts - 1), cap_ms)
            if wait_ms + elapsed_ms > deadline_ms - waited_ms:
                reason_code = "no_budget"
            else:
                reason_code = "retry"

        retry = reason_code == "retry"
        trace.append(
            {
                "attempt": attempts,
                "kind": kind,
                "elapsed_ms": elapsed_ms,
                "wait_ms": wait_ms,
                "retry": retry,
                "reason_code": reason_code,
            }
        )

        if retry:
            waited_ms += wait_ms
            if sleep_ms is not None:
                sleep_ms(wait_ms)
            continue

        next_step = {
            "bad_arguments": "fix_args",
            "not_found": "list_then_retry",
        }.get(kind, "stop_and_report")
        return {
            "ok": False,
            "content": (
                f"{call['name']} 失败：final_kind={kind}，"
                f"next_step={next_step}，reason_code={reason_code}"
            ),
            "attempts": attempts,
            "waited_ms": waited_ms,
            "final_kind": kind,
            "trace": trace,
        }


# ===============================================================
# Y3 · retry_safety（加分，不挡主线）
# ===============================================================


def retry_safety(tool: dict, kind: str) -> dict:
    """这次重试会不会把数据写坏。返回：

        {"safe": bool, "reason": str}

    入参：

        tool  {"name": str,
               "side_effect": "readonly" | "write" | "idempotent",
               "has_idempotency_key": bool}
        kind  Y1 归一出来的 kind

    规则，按顺序判：

        1. kind == "ok"                              → True
        2. kind 不在 RETRYABLE_KINDS                 → False（本来就不该重试）
        3. side_effect in ("readonly", "idempotent") → True
        4. kind == "rate_limited"                    → True
           【今天最值钱的一条】429 是请求在门口被拒，服务端根本没执行。
           所以哪怕是个写工具，重试也不会写两遍。
        5. has_idempotency_key 为 True               → True
        6. 其余（write + timeout/transient）         → False

    ⚠️ 今天存在一处【已知不一致】，写在这里免得你以为是自己的 bug：
        Y2 的第 8 条只把「write + timeout」判不安全，「write + transient」仍会重试；
        而本函数第 6 条按严格口径把 write + transient 也判 False。
        两个都按各自契约写，都对 —— 因为 Y2 那条依据的是 §6.3 的已知粗糙处：
        transient 里混着 ConnectError（确定没执行）和 RemoteDisconnected（发出去一半被断，
        等于「不知道」），今天分不清，所以一律当能重试。
        什么时候收：引入幂等键那天（项目 1），届时 write + transient 也按 unsafe 处理。

    第 4 条和第 6 条看起来矛盾，其实是同一个问题的两面：
    判据不是「这工具是不是写」，而是【这次失败之前它到底执行了没有】。
    429 → 没有；超时 → 不知道。不知道就不能重试。

    reason 要能一句话说清判据，必须含 kind 的字面值。
    """
    if kind == "ok":
        return {"safe": True, "reason": f"{kind}：已经成功，无需重试"}
    if kind not in RETRYABLE_KINDS:
        return {"safe": False, "reason": f"{kind}：不可重试的失败，本来就不该再试"}
    if tool.get("side_effect") in ("readonly", "idempotent"):
        return {
            "safe": True,
            "reason": f"{kind}：{tool.get('side_effect')} 工具，重试不会写坏数据",
        }
    if kind == "rate_limited":
        return {"safe": True, "reason": f"{kind}：请求在门口被拒，服务端没执行"}
    if tool.get("has_idempotency_key"):
        return {"safe": True, "reason": f"{kind}：有幂等键，重复执行等价于一次"}
    return {
        "safe": False,
        "reason": f"{kind}：写工具且不知道执行了没有，重试可能写两遍",
    }


# ===============================================================
# 以下都是给好的：造的假、算的账、看的表
#   ⛔ 这一段往下不要改，检查器靠它取样本
# ===============================================================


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
    """造一个 outcome，字段齐全，方便单点改。"""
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
    import json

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
        max(_w(str(h)), *(_w(str(r[i])) for r in rows)) if rows else _w(str(header[i]))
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
    """探两件事：昨天的 kind 口径还在不在、今天的三个函数是否还空着。"""
    ok = True

    if tuple(W8T.RETRYABLE_KINDS) != RETRYABLE_KINDS:
        print(
            f"⛔ 昨天 RETRYABLE_KINDS 变了：{W8T.RETRYABLE_KINDS} != {RETRYABLE_KINDS}"
        )
        print("   今天的 Y2 直接建立在「哪三类可重试」上，这条口径不能动。")
        ok = False

    probe = W8T.plan_retry({"kind": "bad_arguments", "elapsed_ms": 10}, 1, 60000)
    if probe.get("reason_code") != "not_retryable":
        print(
            f"⛔ X2 plan_retry 对 bad_arguments 给了 {probe.get('reason_code')!r}，应为 'not_retryable'"
        )
        ok = False

    pending = []
    for label, fn in (
        ("Y1", normalize_failure),
        ("Y2", execute_with_retry),
        ("Y3", retry_safety),
    ):
        try:
            if label == "Y1":
                fn(_outcome(ok=True, value="x"))
            elif label == "Y2":
                fn(
                    _mk_call(),
                    _scripted([_outcome(ok=True, value="x")])[0],
                    deadline_ms=60000,
                )
            else:
                fn(
                    {
                        "name": "t",
                        "side_effect": "readonly",
                        "has_idempotency_key": False,
                    },
                    "transient",
                )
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


def _demo_y1() -> None:
    print("\n① Y1：一次工具结果 → 一个 kind")
    rows_in = [
        ("跑完了", _outcome(ok=True, value="42")),
        (
            "我们掐的（30s）",
            _outcome(
                timed_out=True,
                error_type="timeout",
                message="timed out after 30s",
                elapsed_ms=30000,
            ),
        ),
        (
            "429 + Retry-After: 12",
            _outcome(status_code=429, retry_after_s=12.0, message="Too Many Requests"),
        ),
        ("429（无头）", _outcome(status_code=429, message="Too Many Requests")),
        ("503", _outcome(status_code=503, message="Service Unavailable")),
        ("ReadTimeout", _outcome(error_type="ReadTimeout", message="read timed out")),
        (
            "FileNotFoundError",
            _outcome(error_type="FileNotFoundError", message="no such file"),
        ),
        ("ValueError", _outcome(error_type="ValueError", message="bad path")),
        ("怪错误", _outcome(error_type="WeirdThing", message="??")),
    ]
    rows = []
    for label, oc in rows_in:
        try:
            r = normalize_failure(oc)
            rows.append(
                [label, r.get("kind"), r.get("elapsed_ms"), r.get("retry_after_ms")]
            )
        except NotImplementedError:
            print("   ⏳ Y1 还没写")
            return
        except Exception as exc:  # noqa: BLE001
            rows.append([label, f"炸了:{type(exc).__name__}", "-", "-"])
    _table(
        "表① 归一结果（最后一列 None = 服务端没给建议）",
        ["输入", "kind", "elapsed_ms", "retry_after_ms"],
        rows,
    )


def _demo_y2() -> None:
    print("\n② Y2：同一句「再试一次」，三个不同结局")

    def run(label: str, outcomes: list[dict], **kw: Any) -> list[Any]:
        execute, box = _scripted(outcomes)
        sleep_ms, slept = _sleep_recorder()
        r = execute_with_retry(
            _mk_call(),
            execute,
            deadline_ms=kw.pop("deadline_ms", 60000),
            sleep_ms=sleep_ms,
            **kw,
        )
        return [
            label,
            r.get("attempts"),
            box["n"],
            r.get("waited_ms"),
            r.get("final_kind"),
            (r.get("trace") or [{}])[-1].get("reason_code"),
        ]

    try:
        rows = []
        rows.append(
            run(
                "transient ×1 后成功",
                [
                    _outcome(error_type="ReadTimeout", elapsed_ms=100),
                    _outcome(ok=True, value="ok"),
                ],
            )
        )
        rows.append(
            run(
                "transient 到底（3 次）",
                [_outcome(error_type="ReadTimeout", elapsed_ms=100)] * 4,
            )
        )
        rows.append(
            run(
                "429 + 等 12s",
                [
                    _outcome(status_code=429, retry_after_s=12.0, elapsed_ms=50),
                    _outcome(ok=True, value="ok"),
                ],
            )
        )
        rows.append(
            run(
                "上次跑了 30s，只剩 30s",
                [_outcome(timed_out=True, elapsed_ms=30000)] * 2,
                deadline_ms=30000,
            )
        )
        rows.append(
            run(
                "写工具 + 超时",
                [_outcome(timed_out=True, elapsed_ms=30000)] * 2,
                side_effect="write",
            )
        )
        rows.append(
            run(
                "写工具 + 429",
                [
                    _outcome(status_code=429, elapsed_ms=50),
                    _outcome(ok=True, value="ok"),
                ],
                side_effect="write",
            )
        )
    except NotImplementedError:
        print("   ⏳ Y2 还没写")
        return
    except Exception as exc:  # noqa: BLE001
        print(f"   💥 {type(exc).__name__}: {exc}")
        return
    _table(
        "表② 「执行次数」与「真的调了几次」必须相等（第 2 列 vs 第 3 列）",
        ["场景", "attempts", "真调用", "waited_ms", "final_kind", "末行 reason"],
        rows,
    )


def _demo_y3() -> None:
    print("\n③ Y3：同样是「写工具 + 失败」，为什么 429 能重试、超时不能")
    tool_w = {
        "name": "write_file",
        "side_effect": "write",
        "has_idempotency_key": False,
    }
    tool_r = {
        "name": "read_file",
        "side_effect": "readonly",
        "has_idempotency_key": False,
    }
    rows = []
    for label, tool, kind in (
        ("只读 + 超时", tool_r, "timeout"),
        ("写 + 超时", tool_w, "timeout"),
        ("写 + transient", tool_w, "transient"),
        ("写 + 429", tool_w, "rate_limited"),
        (
            "写 + 429（有幂等键）",
            {**tool_w, "has_idempotency_key": True},
            "rate_limited",
        ),
        ("写 + bad_arguments", tool_w, "bad_arguments"),
    ):
        try:
            r = retry_safety(tool, kind)
            rows.append([label, r.get("safe"), (r.get("reason") or "")[:34]])
        except NotImplementedError:
            print("   ⏳ Y3 还没写（加分项，今天可以不做）")
            return
        except Exception as exc:  # noqa: BLE001
            rows.append([label, f"炸了:{type(exc).__name__}", "-"])
    _table(
        "表③ 判据不是「是不是写工具」，而是「失败前它执行了没有」",
        ["场景", "safe", "reason"],
        rows,
    )


def _demo() -> int:
    print("=" * 90)
    print("W8 Day2 · 退避与接线 · 三张表（零成本，不调用任何 API）")
    print("=" * 90)
    _preflight()
    _demo_y1()
    _demo_y2()
    _demo_y3()
    print("\n" + "-" * 90)
    print("看表的方法：表① 第 3、4 行结论不同（同样 429，一个有建议一个没有）；")
    print("            表② 第 5、6 行结论相反（都是写工具，只差失败的 kind）；")
    print("            表③ 第 2、4 行相反（都是写工具，只差服务端执行没执行）。")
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


def _call_y1(oc: dict) -> dict:
    return _guard("Y1", normalize_failure, oc)


def _check_y1() -> None:
    W = "Y1"

    # --- 形状 ---
    r = _call_y1(_outcome(ok=True, value="42", elapsed_ms=7))
    _require(isinstance(r, dict), W, "必须返回 dict")
    _require(
        set(r) == {"kind", "elapsed_ms", "retry_after_ms", "reason"},
        W,
        f"返回的键必须正好是 kind/elapsed_ms/retry_after_ms/reason，你给了 {sorted(r)}",
    )
    _require(r["kind"] == "ok", W, f"ok=True 应给 'ok'，你给了 {r['kind']!r}")
    _require(
        r["elapsed_ms"] == 7, W, f"elapsed_ms 要原样透传 7，你给了 {r['elapsed_ms']!r}"
    )
    _require(r["retry_after_ms"] is None, W, "ok 的时候 retry_after_ms 必须是 None")
    _require("ok" in str(r["reason"]), W, "reason 必须含 kind 的字面值 'ok'")

    # --- 第 2 条：timed_out 最高优先 ---
    r = _call_y1(
        _outcome(
            timed_out=True,
            error_type="timeout",
            message="timed out after 30s",
            elapsed_ms=30000,
        )
    )
    _require(
        r["kind"] == "timeout",
        W,
        f"timed_out=True 必须给 'timeout'，你给了 {r['kind']!r}",
    )
    r = _call_y1(
        _outcome(
            timed_out=True,
            status_code=429,
            error_type="ReadTimeout",
            message="x",
            elapsed_ms=30000,
        )
    )
    _require(
        r["kind"] == "timeout",
        W,
        f"timed_out=True 时哪怕带着 429 也是 'timeout'（我们没等到结果是唯一铁的事实），你给了 {r['kind']!r}",
    )

    # --- 第 3 条：429，且 Retry-After 要换算成毫秒 ---
    r = _call_y1(
        _outcome(status_code=429, retry_after_s=12.0, message="Too Many Requests")
    )
    _require(
        r["kind"] == "rate_limited", W, f"429 应给 'rate_limited'，你给了 {r['kind']!r}"
    )
    _require(
        r["retry_after_ms"] == 12000,
        W,
        f"Retry-After 12 秒应换算成 12000，你给了 {r['retry_after_ms']!r}",
    )
    r = _call_y1(_outcome(status_code=429, retry_after_s=0.25, message="x"))
    _require(
        r["retry_after_ms"] == 250,
        W,
        f"0.25 秒应换算成 250，你给了 {r['retry_after_ms']!r}",
    )
    r = _call_y1(_outcome(status_code=429, retry_after_s=None, message="x"))
    _require(
        r["kind"] == "rate_limited",
        W,
        "429 没有 Retry-After 时 kind 仍是 'rate_limited'",
    )
    _require(
        r["retry_after_ms"] is None,
        W,
        f"没有 Retry-After 时必须给 None 而不是 0（0 会被当成立刻重试），你给了 {r['retry_after_ms']!r}",
    )
    _require("rate_limited" in str(r["reason"]), W, "reason 必须含 'rate_limited'")

    # --- 第 4 条：5xx ---
    for code in (500, 502, 503, 504):
        r = _call_y1(_outcome(status_code=code, message="boom"))
        _require(
            r["kind"] == "transient",
            W,
            f"{code} 应给 'transient'，你给了 {r['kind']!r}",
        )
    r = _call_y1(_outcome(status_code=503, retry_after_s=5.0, message="x"))
    _require(
        r["retry_after_ms"] == 5000,
        W,
        f"503 也可能带 Retry-After，应换算出 5000，你给了 {r['retry_after_ms']!r}",
    )
    r = _call_y1(_outcome(status_code=503, retry_after_s=None, message="x"))
    _require(r["retry_after_ms"] is None, W, "503 无 Retry-After 时应给 None")

    # --- 第 5–7 条：异常类名映射 ---
    for et in (
        "ReadTimeout",
        "ConnectTimeout",
        "RemoteDisconnected",
        "ConnectionResetError",
    ):
        r = _call_y1(_outcome(error_type=et, message="x"))
        _require(
            r["kind"] == "transient", W, f"{et} 应给 'transient'，你给了 {r['kind']!r}"
        )
    r = _call_y1(_outcome(error_type="FileNotFoundError", message="x"))
    _require(
        r["kind"] == "not_found",
        W,
        f"FileNotFoundError 应给 'not_found'，你给了 {r['kind']!r}",
    )
    for et in ("ValueError", "TypeError", "KeyError", "JSONDecodeError"):
        r = _call_y1(_outcome(error_type=et, message="x"))
        _require(
            r["kind"] == "bad_arguments",
            W,
            f"{et} 应给 'bad_arguments'，你给了 {r['kind']!r}",
        )

    # --- 第 8 条：兜底 ---
    r = _call_y1(_outcome(error_type="WeirdThing", message="??"))
    _require(
        r["kind"] == "unknown", W, f"不认识的异常应给 'unknown'，你给了 {r['kind']!r}"
    )
    r = _call_y1(_outcome(message="什么字段都没有"))
    _require(
        r["kind"] == "unknown", W, f"空 outcome 应给 'unknown'，你给了 {r['kind']!r}"
    )
    _require(r["elapsed_ms"] == 100, W, "elapsed_ms 缺省时也该从入参读到 100")

    # --- 不改入参（整份比，不是挑几个键比）---
    oc = _outcome(status_code=429, retry_after_s=3.0, message="x")
    before = copy.deepcopy(oc)
    _call_y1(oc)
    _require(oc == before, W, "不许改入参 outcome（整份比，多塞一个键也算改）")


def _y2(
    outcomes: list[dict], *, call: dict | None = None, **kw: Any
) -> tuple[dict, dict, list[int]]:
    execute, box = _scripted(outcomes)
    sleep_ms, slept = _sleep_recorder()
    r = _guard(
        "Y2", execute_with_retry, call or _mk_call(), execute, sleep_ms=sleep_ms, **kw
    )
    return r, box, slept


def _check_y2() -> None:
    W = "Y2"
    trace_keys = {"attempt", "kind", "elapsed_ms", "wait_ms", "retry", "reason_code"}

    # --- 契约 1/2：一次成功 ---
    r, box, slept = _y2([_outcome(ok=True, value="42")], deadline_ms=60000)
    _require(
        set(r) == {"ok", "content", "attempts", "waited_ms", "final_kind", "trace"},
        W,
        f"返回的键必须正好是 ok/content/attempts/waited_ms/final_kind/trace，你给了 {sorted(r)}",
    )
    _require(r["ok"] is True, W, "成功时 ok 必须是 True")
    _require(
        r["attempts"] == 1, W, f"一次就成功，attempts 应为 1，你给了 {r['attempts']!r}"
    )
    _require(box["n"] == 1, W, f"真调用次数应为 1，实际 {box['n']}")
    _require(r["waited_ms"] == 0, W, f"没重试就不该等，你给了 {r['waited_ms']!r}")
    _require(slept == [], W, f"不该 sleep，你记了 {slept}")
    _require(
        r["content"] == "42",
        W,
        f"成功时 content 应是 str(结果) '42'，你给了 {r['content']!r}",
    )
    _require(
        r["final_kind"] == "ok", W, f"final_kind 应为 'ok'，你给了 {r['final_kind']!r}"
    )
    _require(
        r["trace"][-1]["reason_code"] == "ok", W, "成功那行的 reason_code 必须是 'ok'"
    )

    # --- 契约 4：退避序列 500 / 1000 ---
    r, box, slept = _y2(
        [
            _outcome(error_type="ReadTimeout", elapsed_ms=100),
            _outcome(error_type="ReadTimeout", elapsed_ms=100),
            _outcome(ok=True, value="ok"),
        ],
        deadline_ms=60000,
    )
    _require(
        r["attempts"] == 3,
        W,
        f"两次失败后成功，attempts 应为 3，你给了 {r['attempts']!r}",
    )
    _require(box["n"] == 3, W, f"真调用次数应为 3，实际 {box['n']}")
    _require(slept == [500, 1000], W, f"两次等待必须是 [500, 1000]，你记了 {slept}")
    _require(
        r["waited_ms"] == 1500, W, f"waited_ms 应为 1500，你给了 {r['waited_ms']!r}"
    )
    _require(r["ok"] is True, W, "最终应成功")

    # --- 契约 3③：次数用尽 ---
    r, box, slept = _y2(
        [_outcome(error_type="ReadTimeout", elapsed_ms=100)] * 5, deadline_ms=60000
    )
    _require(
        r["attempts"] == 3, W, f"max_calls=3 时最多执行 3 次，你给了 {r['attempts']!r}"
    )
    _require(
        box["n"] == 3,
        W,
        f"真调用次数必须也是 3（别只记不调，也别只调不记），实际 {box['n']}",
    )
    _require(r["ok"] is False, W, "全都失败时 ok 必须是 False")
    _require(
        r["trace"][-1]["reason_code"] == "attempts_exhausted",
        W,
        f"末行 reason 应为 'attempts_exhausted'，你给了 {r['trace'][-1]['reason_code']!r}",
    )
    _require(r["trace"][-1]["retry"] is False, W, "末行的 retry 必须是 False")

    # --- 契约 4：cap 生效 ---
    r, box, slept = _y2(
        [_outcome(error_type="ReadTimeout", elapsed_ms=10)] * 5,
        deadline_ms=600000,
        max_calls=3,
        base_ms=5000,
        cap_ms=8000,
    )
    _require(
        slept == [5000, 8000],
        W,
        f"cap=8000 时两次等待应为 [5000, 8000]，你记了 {slept}",
    )

    # --- 契约 3①：不可重试的两类，一次就停 ---
    for label, oc in (
        ("not_found", _outcome(error_type="FileNotFoundError", elapsed_ms=20)),
        ("bad_arguments", _outcome(error_type="ValueError", elapsed_ms=20)),
        ("unknown", _outcome(error_type="WeirdThing", elapsed_ms=20)),
    ):
        r, box, slept = _y2([oc, _outcome(ok=True, value="x")], deadline_ms=60000)
        _require(
            r["attempts"] == 1,
            W,
            f"{label} 不该重试，attempts 应为 1，你给了 {r['attempts']!r}",
        )
        _require(box["n"] == 1, W, f"{label} 时真调用次数应为 1，实际 {box['n']}")
        _require(slept == [], W, f"{label} 时不该 sleep，你记了 {slept}")
        _require(
            r["trace"][-1]["reason_code"] == "not_retryable",
            W,
            f"{label} 的 reason 应为 'not_retryable'，你给了 {r['trace'][-1]['reason_code']!r}",
        )

    # --- 契约 3④：预算不够（含 == 边界）---
    r, box, slept = _y2(
        [_outcome(timed_out=True, elapsed_ms=30000)] * 3, deadline_ms=30000
    )
    _require(
        r["attempts"] == 1,
        W,
        f"500+30000 > 30000，不该重试，attempts 应为 1，你给了 {r['attempts']!r}",
    )
    _require(
        r["trace"][-1]["reason_code"] == "no_budget",
        W,
        f"应为 'no_budget'，你给了 {r['trace'][-1]['reason_code']!r}",
    )
    _require(slept == [], W, f"判了 no_budget 就不许 sleep，你记了 {slept}")

    r, box, slept = _y2(
        [_outcome(timed_out=True, elapsed_ms=30000), _outcome(ok=True, value="ok")],
        deadline_ms=30500,
    )
    _require(
        r["attempts"] == 2,
        W,
        f"500+30000 == 30500 是【刚好够】，用 > 判断应当重试，attempts 应为 2，你给了 {r['attempts']!r}",
    )

    # --- 契约 5：等待也吃预算（最容易漏的一条）---
    # deadline=31200：第一次等完 500，剩余 30700；第二次要 1000+30000=31000 > 30700 → 停。
    # 如果忘了扣掉已等的 500，就会算成 31000 <= 31200 而错误地再试一次。
    r, box, slept = _y2(
        [_outcome(error_type="ReadTimeout", elapsed_ms=30000)] * 3,
        deadline_ms=31200,
    )
    _require(
        slept == [500],
        W,
        f"第二次应判 no_budget 不再等，sleep 只该有 [500]，你记了 {slept}",
    )
    _require(
        r["attempts"] == 2,
        W,
        f"第一次等完 500 后剩余 30700，1000+30000 > 30700 → 停，attempts 应为 2，你给了 {r['attempts']!r}",
    )
    _require(
        r["trace"][-1]["reason_code"] == "no_budget",
        W,
        f"末行理由应为 'no_budget'，你给了 {r['trace'][-1]['reason_code']!r}",
    )
    _require(r["waited_ms"] == 500, W, f"waited_ms 应为 500，你给了 {r['waited_ms']!r}")

    # --- 契约 4 下半：Retry-After 优先，且不被 cap 压 ---
    r, box, slept = _y2(
        [
            _outcome(status_code=429, retry_after_s=12.0, elapsed_ms=50),
            _outcome(ok=True, value="ok"),
        ],
        deadline_ms=60000,
    )
    _require(
        slept == [12000],
        W,
        f"429 带 Retry-After: 12 时应等 12000（不是 500），你记了 {slept}",
    )
    _require(
        r["waited_ms"] == 12000, W, f"waited_ms 应为 12000，你给了 {r['waited_ms']!r}"
    )

    r, box, slept = _y2(
        [
            _outcome(status_code=429, retry_after_s=12.0, elapsed_ms=50),
            _outcome(ok=True, value="ok"),
        ],
        deadline_ms=60000,
        cap_ms=8000,
    )
    _require(
        slept == [12000],
        W,
        f"cap=8000 不许压 Retry-After，仍应等 12000（上游建议比你的公式准），你记了 {slept}",
    )

    r, box, slept = _y2(
        [_outcome(status_code=429, retry_after_s=12.0, elapsed_ms=50)],
        deadline_ms=11000,
    )
    _require(
        r["attempts"] == 1,
        W,
        f"12000+50 > 11000 等不起，attempts 应为 1，你给了 {r['attempts']!r}",
    )
    _require(
        r["trace"][-1]["reason_code"] == "no_budget",
        W,
        f"应为 'no_budget'，你给了 {r['trace'][-1]['reason_code']!r}",
    )

    # --- 契约 8：副作用 ---
    r, box, slept = _y2(
        [_outcome(timed_out=True, elapsed_ms=30000)] * 2,
        deadline_ms=600000,
        side_effect="write",
    )
    _require(
        r["attempts"] == 1,
        W,
        f"写工具超时（不知道写没写）不许重试，attempts 应为 1，你给了 {r['attempts']!r}",
    )
    _require(
        r["trace"][-1]["reason_code"] == "unsafe_side_effect",
        W,
        f"应为 'unsafe_side_effect'，你给了 {r['trace'][-1]['reason_code']!r}",
    )
    _require(slept == [], W, f"副作用不安全时不该 sleep，你记了 {slept}")

    r, box, slept = _y2(
        [_outcome(status_code=429, elapsed_ms=50), _outcome(ok=True, value="ok")],
        deadline_ms=600000,
        side_effect="write",
    )
    _require(
        r["attempts"] == 2,
        W,
        f"写工具 + 429（门口被拒没执行）应当重试，attempts 应为 2，你给了 {r['attempts']!r}",
    )
    _require(box["n"] == 2, W, f"真调用次数应为 2，实际 {box['n']}")

    r, box, slept = _y2(
        [
            _outcome(status_code=429, retry_after_s=2.0, elapsed_ms=50),
            _outcome(ok=True, value="ok"),
        ],
        deadline_ms=600000,
        side_effect="write",
    )
    _require(
        slept == [2000],
        W,
        f"写工具 + 429 带 Retry-After: 2 时应等 2000，你记了 {slept}",
    )

    r, box, slept = _y2(
        [
            _outcome(error_type="ReadTimeout", elapsed_ms=100),
            _outcome(ok=True, value="ok"),
        ],
        deadline_ms=600000,
        side_effect="write",
    )
    _require(
        r["attempts"] == 2,
        W,
        f"写工具 + transient（连接都没建起来，肯定没执行）应当重试，attempts 应为 2，你给了 {r['attempts']!r}",
    )

    # --- 契约 9：终态 content 三样齐 ---
    r, box, slept = _y2(
        [_outcome(error_type="ReadTimeout", elapsed_ms=100)] * 3, deadline_ms=60000
    )
    c = r["content"]
    _require(isinstance(c, str) and c, W, "失败的 content 必须是非空字符串")
    _require(
        "read_file" in c, W, f"content 必须含工具名 'read_file'，你给的是 {c[:80]!r}"
    )
    _require(
        "transient" in c,
        W,
        f"content 必须含 final_kind 'transient'，你给的是 {c[:80]!r}",
    )
    _require(
        "stop_and_report" in c,
        W,
        f"transient 耗尽后 next_step 应为 'stop_and_report'，你给的是 {c[:80]!r}",
    )

    r, _, _ = _y2(
        [_outcome(error_type="FileNotFoundError", elapsed_ms=20)],
        deadline_ms=60000,
        call=_mk_call(name="read_file"),
    )
    _require(
        "not_found" in r["content"],
        W,
        f"content 必须含 'not_found'，你给的是 {r['content'][:80]!r}",
    )
    _require(
        "list_then_retry" in r["content"],
        W,
        f"not_found 的 next_step 应为 'list_then_retry'，你给的是 {r['content'][:80]!r}",
    )

    r, _, _ = _y2([_outcome(error_type="ValueError", elapsed_ms=20)], deadline_ms=60000)
    _require(
        "bad_arguments" in r["content"],
        W,
        f"content 必须含 'bad_arguments'，你给的是 {r['content'][:80]!r}",
    )
    _require(
        "fix_args" in r["content"],
        W,
        f"bad_arguments 的 next_step 应为 'fix_args'，你给的是 {r['content'][:80]!r}",
    )

    # --- trace 的形状 ---
    r, box, slept = _y2(
        [_outcome(error_type="ReadTimeout", elapsed_ms=100)] * 3, deadline_ms=60000
    )
    tr = r["trace"]
    _require(
        isinstance(tr, list) and len(tr) == r["attempts"],
        W,
        f"trace 行数必须等于 attempts（{r['attempts']}），你给了 {len(tr) if isinstance(tr, list) else tr!r}",
    )
    for i, row in enumerate(tr, 1):
        _require(
            isinstance(row, dict) and set(row) == trace_keys,
            W,
            f"trace 第 {i} 行的键必须正好是 {sorted(trace_keys)}，你给了 {sorted(row) if isinstance(row, dict) else row}",
        )
        _require(
            row["attempt"] == i,
            W,
            f"trace 第 {i} 行的 attempt 应为 {i}，你给了 {row['attempt']!r}",
        )
        _require(
            row["reason_code"] in REASON_CODES,
            W,
            f"trace 第 {i} 行 reason_code={row['reason_code']!r} 不在闭集 {REASON_CODES} 里",
        )
        if i < len(tr):
            _require(
                row["retry"] is True, W, f"trace 第 {i} 行后面还有行，retry 必须是 True"
            )
        else:
            _require(row["retry"] is False, W, "trace 末行 retry 必须是 False")

    # --- 不改入参（整份比）---
    call = _mk_call(name="write_file")
    before = copy.deepcopy(call)
    _y2(
        [_outcome(timed_out=True, elapsed_ms=100)] * 2,
        call=call,
        deadline_ms=60000,
        side_effect="write",
    )
    _require(call == before, W, "不许改入参 call（整份比，多塞一个键也算改）")

    # --- sleep_ms 缺省不能炸 ---
    execute, box = _scripted(
        [
            _outcome(error_type="ReadTimeout", elapsed_ms=10),
            _outcome(ok=True, value="ok"),
        ]
    )
    rr = _guard(W, execute_with_retry, _mk_call(), execute, deadline_ms=60000)
    _require(rr["attempts"] == 2, W, "sleep_ms 缺省时也要能跑通（缺省=不睡）")


def _check_y3() -> None:
    W = "Y3"
    ro = {"name": "read_file", "side_effect": "readonly", "has_idempotency_key": False}
    wr = {"name": "write_file", "side_effect": "write", "has_idempotency_key": False}
    wrk = {"name": "write_file", "side_effect": "write", "has_idempotency_key": True}
    idem = {
        "name": "put_row",
        "side_effect": "idempotent",
        "has_idempotency_key": False,
    }

    cases = [
        ("只读 + 超时", ro, "timeout", True),
        ("写 + 超时", wr, "timeout", False),
        ("写 + transient", wr, "transient", False),
        ("写 + 429", wr, "rate_limited", True),
        ("写 + 429 + 幂等键", wrk, "rate_limited", True),
        ("写 + 超时 + 幂等键", wrk, "timeout", True),
        ("幂等工具 + 超时", idem, "timeout", True),
        ("写 + bad_arguments", wr, "bad_arguments", False),
        ("写 + not_found", wr, "not_found", False),
    ]
    for label, tool, kind, expect in cases:
        r = _guard(W, retry_safety, tool, kind)
        _require(
            isinstance(r, dict) and set(r) == {"safe", "reason"},
            W,
            f"{label}：返回的键必须正好是 safe/reason，你给了 {sorted(r) if isinstance(r, dict) else r}",
        )
        _require(
            r["safe"] is expect, W, f"{label}：safe 应为 {expect}，你给了 {r['safe']!r}"
        )
        _require(
            kind in str(r["reason"]),
            W,
            f"{label}：reason 必须含 kind 字面值 {kind!r}，你给的是 {r['reason']!r}",
        )

    tool = copy.deepcopy(wr)
    before = copy.deepcopy(tool)
    _guard(W, retry_safety, tool, "timeout")
    _require(tool == before, W, "不许改入参 tool")


def _run_checks() -> int:
    print("=" * 90)
    print("W8 Day2 自检 · 退避与接线（一次 API 都不调）")
    print("=" * 90)

    results: list[tuple[str, bool, bool, str]] = []
    for label, fn, key in (
        ("Y1 normalize_failure（六类归一 + Retry-After 换算）", _check_y1, True),
        ("Y2 execute_with_retry（退避 + 预算 + 副作用）", _check_y2, True),
        ("Y3 retry_safety（副作用判据）", _check_y3, False),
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
    print("-" * 90)
    print(f"通过 {passed}/{total}　（Y1–Y2 是主线，Y3 是加分项）")
    if passed == total:
        print("主线全绿 —— 现在去答 Q4–Q6，别急着接线。")
    else:
        print("红的那行先自己读一遍契约，再去 --demo 看现象。")
    return 0 if passed == total else 1


# ===============================================================
# 验收题（答在下面「答：」后面，不要新建文件）
# ===============================================================

QUESTIONS = """
Q4 · on_tool_error 装不下重试，是签名的问题还是实现的问题？
------------------------------------------------------------------
W7 的 L2 里，工具失败只走一条路：
      on_tool_error: Callable[[dict, str, str], str]
三个入参是 (call, 异常类名, 原文)，返回一个 str 塞进 tool 消息。

请回答：
  ① 要在这里做「等 500ms 再试一次」，这个签名缺哪三样东西？（每一条都要说清缺的是
     一个具体的值，不是一个笼统的「能力」）
  ② 如果硬要把它塞进 on_tool_error，会写出什么样的代码？给一句伪代码，并指出
     它为什么必然失败（提示：想想 sleep 和「重新调 execute」分别需要什么）。
  ③ 结论一句话：今天新加的 execute_with_retry，它相对 L2 是什么关系？
     （是「替换 L2」还是「套在 L2 调 execute 的那一处外面」？）

答：① 缺三样具体的值：
  1）attempts（这是第几次失败）—— 没有它就算不出退避档位 base_ms * 2 ** (attempts - 1)，
     也判不了 attempts >= max_calls；
  2）deadline_ms / 已等毫秒（整局还剩多少预算）—— 没有它判不了「等 500ms 还等不等得起」；
  3）一个能重新执行动作的出口 execute(call)（以及注入的 sleep_ms）—— 签名里只有
     call 和两个字符串，返回一个 str，函数体里没有任何东西能真的把工具再调一次。
     顺带还缺 side_effect，没有它判不了「写工具超时不能重试」。

  ② 硬塞进去只能写成这样：
       def on_tool_error(call, exc_type, message):
           time.sleep(0.5)                 # ① 真睡，阻塞整个循环，且不可注入、测不了
           return execute(call)            # ② NameError：execute 根本不在作用域里
     必然失败的原因：sleep 需要一个「可注入的等待函数 + 预算账本」（否则它吃掉整局时间却
     没人记账），重新调 execute 需要「execute 本身、call 的原始对象、以及重试的边界
     （次数上限 / 副作用安全性）」。这两样都不在三个入参里，所以只能靠闭包偷全局变量 ——
     那就等于把重试逻辑藏进 L2 内部，签名上完全看不见，也没法单测。

  ③ 结论：execute_with_retry 是「套在 L2 调 execute 的那一处外面」的一层包装，
     不替换 L2。L2 仍然是循环 / 消息拼装 / 错误归一，只是它原来直接调 execute(call) 的位置，
     改调 execute_with_retry(call, execute, deadline_ms=..., side_effect=...)，
     拿回 content 与 ok 再继续。重试是「一次 execute」内部的事，不是 L2 的事。


Q5 · 429 和超时，同样是「没拿到结果」，处置为什么相反？
------------------------------------------------------------------
场景：write_file 这个工具，第一次调用失败了。
  情况 A：服务端返回 429，带 Retry-After: 2
  情况 B：你的 30 秒闸响了，timed_out=True

请回答：
  ① 两种情况，重试分别会不会把文件写两遍？各说一句为什么。
  ② 情况 A 的等待时长该用 2000 还是该用 500（你的退避公式第一档）？
     为什么 cap_ms=8000 也不该把它压成 8000？（这里有两个独立的理由）
  ③ 如果情况 B 里那个工具其实是幂等的（写同一个内容），结论会变吗？
     变的话，判据从「是不是写工具」换成了什么？

答：① 情况 A（429）：不会写两遍。429 是请求在网关/限流层就被拒了，服务端根本没执行
      write_file，文件一个字节都没动，重试只是把这次没发生的写入补上。
      情况 B（超时）：可能会写两遍。闸是我们自己掐的，我们只知道「我们不等了」，
      不知道服务端写没写完 —— 可能还没开始，也可能 200ms 后落地。
      这时重发就是「在不知道第一次是否生效的前提下再写一次」，结果可能是两份。

  ② 该用 2000。理由一：Retry-After 是上游给的实测建议，它比你的公式更知道限流窗口
      什么时候结束；公式 500 只是「第一次失败」的默认档，纯属盲猜。
      不该被 cap_ms=8000 压，也是两个独立理由：
      理由一（语义）：cap 是给自己那条指数公式兜底的，防止 base*2**n 无限膨胀；
         Retry-After 不是公式算出来的，它不在 cap 的管辖范围内。
      理由二（后果）：12000 > 8000，压到 8000 等于比上游要求早 4 秒敲门，
         必然再吃一个 429，等于把一次确定的等待换成了两次失败 + 更长的总耗时。

  ③ 会变。幂等工具（写同一个内容，重复执行结果等价）超时后可以安全重试。
      判据从「这工具是不是写工具」换成「这次失败之前它到底执行了没有 / 重复执行是否等价」：
      readonly → 没写；idempotent 或有幂等键 → 写两遍等于写一遍；429 → 服务端没执行；
      write + timeout/transient 且无幂等键 → 不知道执行了没有，不能重试。
      也就是 retry_safety 里那六条：safe 与否取决于「执行了没有」，不取决于「是不是写」。


Q6 · 谁在数次数：max_calls 与 max_attempts 差在哪
------------------------------------------------------------------
X2 的 plan_retry 收 max_attempts=3，今天 Y2 收 max_calls=3。

请回答：
  ① 两个 3，各自允许「最多执行几次」？写出算式。
  ② 为什么要换名字，而不是复用 max_attempts？（提示：这两个数在边界上差一次，
     混用的后果是什么）
  ③ 一次调用已经等了 500ms、又失败了一次，此时 deadline_ms=30500、
     该次 elapsed_ms=30000。下一轮还剩多少预算？wait_ms 是多少？
     判 retry 还是 no_budget？把算式写出来。

答：① 两个 3 数的是不同的东西：
      max_calls=3（Y2）：最多【执行】3 次 = 首次 1 次 + 重试 2 次。
        算式：attempts（已执行次数）1、2、3 都允许；attempts >= max_calls 才停。
      max_attempts=3（X2 plan_retry）：最多容忍 3 次【失败】，也就是 attempt 1/2/3
        都还允许重试，第 4 次失败才判 attempts_exhausted（代码里是 attempt > max_attempts）。
        算式：允许的执行次数 = max_attempts + 1 = 4 次。
      所以同样是 3，Y2 最多跑 3 次，X2 最多跑 4 次，边界上正好差一次。

  ② 换名字就是不让这两个数混着用。如果复用 max_attempts 这个名字，
      调用方会按 X2 的语义传 3，以为「最多失败 3 次」，结果 Y2 只跑了 3 次就停，
      少了一次重试机会；反过来把 max_calls 的值喂给 plan_retry，就会多跑一次。
      这类差一错误不会抛异常，只会在预算和次数的账上悄悄少算/多算一次，
      而次数正是「退避成本」的乘数，错了整局的时间账就全错。名字不同 = 口径写在签名上。

  ③ 已知：waited_ms=500，deadline_ms=30500，该次 elapsed_ms=30000。
      下一轮剩余预算 = deadline_ms - waited_ms = 30500 - 500 = 30000。
      wait_ms：这是第 2 次失败，非 429，走公式
        min(base_ms * 2 ** (attempts - 1), cap_ms) = min(500 * 2 ** 1, 8000) = 1000。
      判据（用 `>`，相等算够）：
        wait_ms + elapsed_ms = 1000 + 30000 = 31000
        31000 > 30000 → 判 no_budget，不重试、不 sleep。
      对照：如果忘了扣掉已等的 500，就会拿 31000 去比 30500 之外的原始 deadline，
      或者错算成 31000 <= 30500 之外的某个数而多试一次 —— 这就是第 5 条契约要防的漏账。
      remaining 30000 / wait 1000 / no_budget。
"""


def _show_questions() -> None:
    print(QUESTIONS)


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--demo", action="store_true", help="跑三张表，零成本")
    ap.add_argument("--questions", action="store_true", help="只看 Q4–Q6")
    args = ap.parse_args()

    if args.questions:
        _show_questions()
        return 0
    if args.demo:
        return _demo()
    return _run_checks()


if __name__ == "__main__":
    raise SystemExit(main())
