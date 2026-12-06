"""W9 Day5（12-04）· 30 轮长任务跑台：把「不崩」变成一条曲线

这份文件【没有 TODO】。它不是练习骨架，是跑台（管道）——
就像 W7 的注入器、W5 的 --stress：它负责把昨天的零件串起来跑 30 轮，
把「会不会崩、第几轮崩、花多少钱」变成三张表。判断留给你。

它调用的全是你自己写的函数：
    Day1  T1 trim_history            裁剪（免费）
    Day1  T2 externalize_tool_result 外置（免费，一次磁盘 IO）
    Day3  M2 compose_context         执行器：逐级重量 + 失败回退
    Day2  C2/C3 的判据在 M2 里面已经用上了

三种跑法：
    .venv/bin/python w9_longrun.py                 # 自检：跑台自己先证明它没撒谎（零成本）
    .venv/bin/python w9_longrun.py --run           # 30 轮仿真 + 三张表（零成本，不联网）
    .venv/bin/python w9_longrun.py --run           # 三档预算一起算（loose / mid / tight）
    .venv/bin/python w9_longrun.py --run --keep 6  # 齿距改成 6 轮，看峰值往哪走
    .venv/bin/python w9_longrun.py --real --limit 5  # 5 轮真调（约 ¥0.004，验接线用）
    .venv/bin/python w9_longrun.py --questions     # 只看文末 3 道题

为什么默认不花钱：
    30 轮真调一次约 ¥0.05–0.15（含缓存折扣）。跑台要你反复调参数看曲线，
    每次都花钱就没人敢试。所以仿真用「脚本化的一局」，token 用你自己的
    estimate_messages_tokens 算 —— 偏差方向和真实一致，只是不带缓存折扣。
    真实数字在 12-05 的项目 1 v0.1 里补。

三条口径（读表前先记住）：
    1. 单次调用的钱在输出，一局 Agent 的钱在【历史】—— 输入是 N 倍关系，不是 1 倍。
    2. 不管理的曲线是【扇形】，管理之后是【锯齿】。锯齿的齿距 = keep_recent_turns。
    3. 曲线只看得见第一种崩（400）。静默截断和 lost in the middle 的曲线一样漂亮，
       所以「曲线好看」不等于「这局没坏」。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import unicodedata
from copy import deepcopy
from pathlib import Path

from w5_budget_skeleton import (
    PRICE_IN_PER_M,
    PRICE_OUT_PER_M,
    call_llm,
    estimate_messages_tokens,
)
from w9_compose_skeleton import compose_context
from w9_context_skeleton import TRIM_TAG

# ---------------------------------------------------------------
# 给好的部分：这一局的剧本
# ---------------------------------------------------------------

TOTAL_TURNS = 30

#: 两档预算（budget, reserve）。usable = budget - reserve。
#: loose 是「128k 窗口 + 每轮几千 token」的正常项目；tight 是「小窗口压测」。
SCENARIOS: dict[str, tuple[int, int]] = {
    "loose": (8000, 800),  # 免费两手（裁 + 置）就够，压缩一次都不用
    "mid": (6000, 600),  # 免费两手不够，压缩登场
    "tight": (4000, 600),  # 预算比「保留 3 轮」的体积还紧：装不下，impossible
}

KEEP_RECENT = 3  # 保最近几轮原文（锯齿的齿距）
TOOL_THRESHOLD = 4000  # 工具结果超过多少字符就外置
SPIKE_EVERY = 6  # 每几轮来一次「超长工具结果」（外置的对象）
PASTE_EVERY = 8  # 每几轮用户贴一段长文（只能靠压缩）
PASTE_CHARS = 4000

SYSTEM_PROMPT = (
    "你是一个只根据本地笔记回答问题的助手。规则："
    "1) 只引用笔记里出现过的事实，不许补充外部知识；"
    "2) 每次回答不超过 3 句；"
    "3) 找不到依据就说「笔记里没有」。"
) * 3  # 故意放大：system 是每轮固定成本，放大后更容易看清 fixed 的占比


def _filler(n: int, tag: str) -> str:
    """造一段长度可控、内容无意义的中文文本（模拟工具返回）。"""
    unit = f"{tag}：这一节的结论是先把预算算清楚，再决定要不要压缩。"
    return (unit * (n // len(unit) + 1))[:n]


def make_turn(turn: int) -> list[dict]:
    """造第 turn 轮产生的新消息（user + assistant + 可能的工具往返）。

    规模刻意做成「平时稳定、每 6 轮一个尖」：
        user      ~80 字符（≈46 token）
        assistant ~220 字符（≈126 token）
        tool      每轮 1600 字符（≈917 token）—— 外置管它
        尖        第 6/12/18/24/30 轮工具结果 6000 字符（≈3400 token）
        贴        第 8/16/24 轮用户直接粘一段长笔记 7000 字符（≈4200 token）
    合计每轮增量约 1100 token —— 这就是曲线的「斜率」。

    为什么要分「贴」这一种：用户贴进来的长文在【最近轮】里，裁剪删不掉；
    它又不是工具结果，外置也不管它 —— 只有压缩能救。这是三手各自的分工。
    """
    cid = f"call_{turn:02d}"
    is_spike = turn % SPIKE_EVERY == 0
    is_paste = turn % PASTE_EVERY == 0
    user_text = f"第 {turn} 轮：把第 {turn} 节的要点讲给我，别超过三句。"
    if is_paste:
        user_text += "【我贴一段原文】" + _filler(PASTE_CHARS, f"第{turn}节原文")
    msgs: list[dict] = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": _filler(220, f"第{turn}轮回答")},
    ]
    if True:
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": "read_note",
                            "arguments": f'{{"path": "notes/{turn:02d}.md"}}',
                        },
                    }
                ],
            }
        )
        size = 6000 if is_spike else 1600
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": _filler(size, f"第{turn}节原文"),
            }
        )
    return msgs


def fake_compact(messages: list[dict]) -> list[dict]:
    """假的压缩函数：把早期轮次换成一封摘要，保留最近 2 轮。

    真实压缩是一次 LLM 请求（W5 的 E1–E4）。跑台只关心【形状】：
    压完剩多少 token、花了多少次。所以这里用规则化的假摘要，
    并把摘要长度固定成原文的 25% —— 和正文算例同一个假设，
    这样表里的「压完多少」你可以手算复核。
    """
    head = messages[0]
    rest = messages[1:]
    if len(rest) <= 4:
        return list(messages)
    keep = rest[-4:]
    dropped = rest[:-4]
    keep_chars = sum(len(str(m.get("content", ""))) for m in dropped)
    summary = f"{TRIM_TAG}早期 {len(dropped)} 条消息已压缩为摘要：" + _filler(
        max(40, int(keep_chars * 0.25)), "摘要"
    )
    return [deepcopy(head), {"role": "user", "content": summary}] + deepcopy(keep)


# ---------------------------------------------------------------
# 给好的部分：仿真
# ---------------------------------------------------------------


def simulate(
    *,
    budget: int,
    reserve: int,
    manage: bool,
    turns: int = TOTAL_TURNS,
    keep_recent: int = KEEP_RECENT,
    threshold: int = TOOL_THRESHOLD,
    out_dir: Path | None = None,
) -> dict:
    """跑一局 turns 轮，返回逐轮账本。

    manage=False 时是「什么都不做」的对照组：历史只增不减。
    manage=True  时每轮开头调一次 M2 的 compose_context。

    记账口径（每一步都要能对上）：
        input_tokens  = 这一轮【实际发出去】的 messages 的估算值
        output_tokens = 这一轮 assistant 文本的估算值（工具调用那次算 40）
        cost          = input × 单价in + output × 单价out
    """
    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    rows: list[dict] = []
    actions_count = {"trim": 0, "externalize": 0, "compact": 0}
    impossible = 0
    total_in = 0
    total_out = 0

    for turn in range(1, turns + 1):
        # ---- 1. 这一轮到底发什么出去 ----
        if manage:
            sent, report = compose_context(
                history,
                budget_tokens=budget,
                reserve_tokens=reserve,
                keep_recent_turns=keep_recent,
                threshold_chars=threshold,
                out_dir=out_dir,
                compact_fn=fake_compact,
                estimate=estimate_messages_tokens,
            )
            for act in report.get("actions", []):
                stage = act.get("stage")
                if stage in actions_count:
                    actions_count[stage] += 1
            if report.get("final") == "impossible":
                impossible += 1
            sent_tokens = report["tokens_after"]
            acts = [a.get("stage", "?") for a in report.get("actions", [])]
        else:
            sent = history
            sent_tokens = estimate_messages_tokens(sent)
            acts = []

        # ---- 2. 这一轮的输出量（用于记钱）----
        new = make_turn(turn)
        out_tokens = (
            sum(
                estimate_messages_tokens([m])
                for m in new
                if m.get("role") == "assistant" and m.get("content")
            )
            or 40
        )

        total_in += sent_tokens
        total_out += out_tokens

        # ---- 3. 历史推进：发出去的那份 + 本轮新增 ----
        history = deepcopy(sent) + new

        rows.append(
            {
                "turn": turn,
                "sent": sent_tokens,
                "kept": estimate_messages_tokens(history),
                "msg_count": len(sent),
                "spike": turn % SPIKE_EVERY == 0,
                "paste": turn % PASTE_EVERY == 0,
                "acts": acts,
                "over": sent_tokens > (budget - reserve),
            }
        )

    usable = budget - reserve
    first_over = next((r["turn"] for r in rows if r["over"]), None)
    peak = max(r["sent"] for r in rows)
    return {
        "rows": rows,
        "manage": manage,
        "budget": budget,
        "reserve": reserve,
        "usable": usable,
        "first_over": first_over,
        "peak": peak,
        "impossible": impossible,
        "actions": actions_count,
        "total_in": total_in,
        "total_out": total_out,
        "cost": total_in * (PRICE_IN_PER_M or 0) / 1e6
        + total_out * (PRICE_OUT_PER_M or 0) / 1e6,
    }


def _money(x: float) -> str:
    return f"¥{x:.4f}" if x >= 0.001 else f"¥{x:.5f}"


def _pad(text: str, width: int, align: str = "left") -> str:
    """按显示宽度补空格（中文双宽）。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    fill = max(0, width - w)
    return (" " * fill + text) if align == "right" else (text + " " * fill)


def _hr(cols: list[int]) -> str:
    return "+".join("-" * c for c in cols)


def print_curve(raw: dict, managed: dict) -> None:
    """表① 曲线：每 2 轮一行。"""
    print("\n表① 30 轮 token 曲线（loose 预算，单位 token）")
    print("   两列并排看：不管 与 管。不管列末尾的 ! = 这一轮已经发不出去（400）。")
    print("   管列：裁=裁剪 置=外置 压=压缩。尖=大工具结果，贴=用户贴长文。")
    cols = [4, 11, 11, 10, 4]
    header = ["轮", "不管:发出", "管:发出", "管:做了什么", "尖"]
    print("  " + " ".join(_pad(h, c) for h, c in zip(header, cols)))
    print("  " + _hr(cols))

    rrows, mrows = raw["rows"], managed["rows"]
    for i in range(len(rrows)):
        r, m = rrows[i], mrows[i]
        mark = "+".join(
            {"trim": "裁", "externalize": "置", "compact": "压"}.get(a, a)
            for a in m["acts"]
        )
        raw_cell = str(r["sent"]) + ("!" if r["over"] else "")
        flag = ("尖" if r["spike"] else "") + ("贴" if r["paste"] else "")
        print(
            "  "
            + " ".join(
                [
                    _pad(str(r["turn"]), cols[0], "right"),
                    _pad(raw_cell, cols[1], "right"),
                    _pad(str(m["sent"]), cols[2], "right"),
                    _pad(mark, cols[3]),
                    _pad(flag, cols[4]),
                ]
            )
        )
    print("  " + _hr(cols))
    print(f"  预算 {raw['budget']} / 留 {raw['reserve']} / 可用 {raw['usable']}")


def print_events(
    loose_raw: dict, loose_mgd: dict, mid_mgd: dict, tight_mgd: dict
) -> None:
    """表② 事件对照：同一个剧本，四种跑法。"""
    print("\n表② 事件对照（同一份 30 轮剧本，四种跑法）")
    cols = [16, 12, 12, 12, 12]
    header = ["项", "loose不管", "loose管", "mid管", "tight管"]
    print("  " + " ".join(_pad(h, c) for h, c in zip(header, cols)))
    print("  " + _hr(cols))

    def line(name: str, values: list[str]) -> None:
        cells = [_pad(name, cols[0])]
        for v, c in zip(values, cols[1:]):
            cells.append(_pad(v, c, "right"))
        print("  " + " ".join(cells))

    def fmt_turn(x):
        return f"第 {x} 轮" if x else "没超"

    order = (loose_raw, loose_mgd, mid_mgd, tight_mgd)
    line("可用预算", [str(d["usable"]) for d in order])
    line("首次发不出", [fmt_turn(d["first_over"]) for d in order])
    line("峰值 token", [str(d["peak"]) for d in order])
    line("impossible", [str(d["impossible"]) for d in order])
    line("累计输入", [str(d["total_in"]) for d in order])
    line("累计成本", [_money(d["cost"]) for d in order])
    print("  " + _hr(cols))
    for d in (loose_mgd, mid_mgd, tight_mgd):
        a = d["actions"]
        print(
            f"  触发次数（可用 {d['usable']}）：裁 {a['trim']} / 置 {a['externalize']} / 压 {a['compact']}"
        )


def print_conclusion(
    loose_raw: dict, loose_mgd: dict, mid_mgd: dict, tight_mgd: dict
) -> None:
    """表③ 三条结论：能不能活、贵多少、钱花在哪。"""
    print("\n表③ 三条结论")
    cols = [22, 46]
    print("  " + " ".join(_pad(h, c) for h, c in zip(["结论", "数字"], cols)))
    print("  " + _hr(cols))

    def line(k: str, v: str) -> None:
        print("  " + _pad(k, cols[0]) + " " + _pad(v, cols[1]))

    crash = loose_raw["first_over"]
    line(
        "不管会在哪一轮死",
        f"第 {crash} 轮（可用 {loose_raw['usable']}，峰值 {loose_raw['peak']}）",
    )
    line(
        "管了以后峰值",
        f"{loose_mgd['peak']} / {loose_mgd['usable']}（占 {loose_mgd['peak'] / loose_mgd['usable']:.0%}）",
    )
    saved = loose_raw["cost"] - loose_mgd["cost"]
    line(
        "30 轮省下的钱",
        f"{_money(loose_raw['cost'])} − {_money(loose_mgd['cost'])} = {_money(saved)}（{saved / loose_raw['cost']:.0%}）",
    )
    line(
        "钱花在哪",
        f"输入 {loose_mgd['total_in']} / 输出 {loose_mgd['total_out']}（输入占 {loose_mgd['total_in'] / (loose_mgd['total_in'] + loose_mgd['total_out']):.0%}）",
    )
    line(
        "压缩什么时候登场",
        f"mid 档 {mid_mgd['actions']['compact']} 次（loose 档 0 次：免费两手就够）",
    )
    line(
        "预算配错的样子",
        f"tight 档峰值 {tight_mgd['peak']} > 可用 {tight_mgd['usable']}，impossible {tight_mgd['impossible']} 次",
    )
    print("  " + _hr(cols))
    print("  提醒：以上成本没算前缀缓存折扣。真实一局缓存命中部分约打 1 折，")
    print("        所以绝对金额会小很多，但【峰值的判断和轮次一分都不会变】。")


# ---------------------------------------------------------------
# 给好的部分：真跑（可选，花钱）
# ---------------------------------------------------------------


def run_real(limit: int) -> int:
    """真调 limit 轮，看真实 usage 与估算差多少、缓存字段长什么样。"""
    if PRICE_IN_PER_M is None:
        print("单价没填，先回 w5_budget_skeleton.py 抄当期价格")
        return 2
    print(f"=== 真跑 {limit} 轮（deepseek-flash，约 ¥0.004）===")
    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    total_in = total_out = 0
    est_err: list[float] = []
    for turn in range(1, limit + 1):
        msgs = history + [
            {
                "role": "user",
                "content": f"第 {turn} 轮：用一句话说清上下文预算为什么会超。",
            }
        ]
        est = estimate_messages_tokens(msgs)
        resp = call_llm(msgs, max_tokens=160)
        usage = resp["usage"]
        raw = resp.get("raw_usage") or {}
        hit = raw.get("prompt_cache_hit_tokens")
        miss = raw.get("prompt_cache_miss_tokens")
        total_in += usage["in"]
        total_out += usage["out"]
        err = (est - usage["in"]) / usage["in"] if usage["in"] else 0.0
        est_err.append(err)
        print(
            f"  轮 {turn}: 估算 {est:>6} / 实测 in {usage['in']:>6} out {usage['out']:>4}"
            f" / 偏差 {err:+.1%} / hit={hit} miss={miss}"
        )
        history = msgs + [{"role": "assistant", "content": resp["content"]}]
    cost = total_in * PRICE_IN_PER_M / 1e6 + total_out * (PRICE_OUT_PER_M or 0) / 1e6
    print(f"\n  总计：输入 {total_in} / 输出 {total_out} / {_money(cost)}")
    print(f"  估算偏差：{min(est_err):+.1%} ~ {max(est_err):+.1%}")
    print("  看三件事：① 偏差是不是同一个方向（不是就说明估算公式缺项）")
    print("             ② hit 是不是第 2 轮就出现（追加链）")
    print("             ③ 累计输入是不是明显大于 轮数×首轮（是，就说明钱在历史）")
    return 0


# ---------------------------------------------------------------
# 给好的部分：自检（跑台先证明自己没撒谎）
# ---------------------------------------------------------------


def _fail(msg: str) -> None:
    raise AssertionError(msg)


def run_checks() -> int:
    print("=== 跑台自检（零成本，五条硬断言）===\n")
    tmp = Path(tempfile.mkdtemp(prefix="w9_longrun_"))
    ok = 0
    total = 5
    try:
        loose_raw = simulate(
            budget=SCENARIOS["loose"][0], reserve=SCENARIOS["loose"][1], manage=False
        )
        loose_mgd = simulate(
            budget=SCENARIOS["loose"][0],
            reserve=SCENARIOS["loose"][1],
            manage=True,
            out_dir=tmp,
        )
        tight_raw = simulate(
            budget=SCENARIOS["tight"][0], reserve=SCENARIOS["tight"][1], manage=False
        )
        tight_mgd = simulate(
            budget=SCENARIOS["tight"][0],
            reserve=SCENARIOS["tight"][1],
            manage=True,
            out_dir=tmp,
        )

        checks = [
            (
                "对照组必须真的崩（否则这份剧本没有区分力）",
                lambda: (
                    loose_raw["first_over"] is not None
                    and loose_raw["peak"] > loose_raw["usable"]
                ),
            ),
            (
                "管了以后 30 轮全程不超（每一轮 sent <= usable）",
                lambda: all(
                    r["sent"] <= loose_mgd["usable"] for r in loose_mgd["rows"]
                ),
            ),
            (
                "管了以后峰值必须显著低于不管的终值（不然等于没管）",
                lambda: loose_mgd["peak"] * 2 < loose_raw["peak"],
            ),
            (
                "记账对得上（累计成本 == 逐轮和）",
                lambda: (
                    abs(
                        loose_mgd["cost"]
                        - sum(
                            r["sent"] * (PRICE_IN_PER_M or 0) / 1e6
                            for r in loose_mgd["rows"]
                        )
                        - loose_mgd["total_out"] * (PRICE_OUT_PER_M or 0) / 1e6
                    )
                    < 1e-9
                ),
            ),
            (
                "紧预算下压缩必须登场（否则 tight 档白设）",
                lambda: (
                    tight_mgd["actions"]["compact"] > 0 or tight_mgd["impossible"] > 0
                ),
            ),
        ]

        for i, (name, fn) in enumerate(checks, 1):
            try:
                passed = bool(fn())
            except Exception as exc:  # 检查器不许被异常带崩
                print(f"  {i}. ❌ {name}")
                print(f"     原因：{type(exc).__name__}: {exc}")
                continue
            if passed:
                ok += 1
                print(f"  {i}. ✅ {name}")
            else:
                print(f"  {i}. ❌ {name}")
                print("     后果：跑台给出的表会误导人 —— 先修跑台，别急着读表")

        # 顺带证明一件事：外置真的写了盘
        files = list(tmp.glob("tool_*.txt"))
        print(f"\n  外置落盘：{len(files)} 个文件（tight 档的大工具结果应被搬走）")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n结果：{ok}/{total} 通过")
    if ok == total:
        print("跑台可信 → 下一步：.venv/bin/python w9_longrun.py --run")
    return 0 if ok == total else 1


# ---------------------------------------------------------------
# 文末 3 道题
# ---------------------------------------------------------------

QUESTIONS = """\
Q13 · 表① 里「不管」那一列是扇形，「管」那一列是锯齿。请说明：
     ① 扇形的开口由什么决定（给出式子，用 S 和每轮增量 g 表示）；
     ② 锯齿的齿距由哪个参数决定；把它从 3 改成 6，峰值会往哪走、为什么；
     ③ 为什么「锯齿最高点」才是这局的生死线，而不是平均值。

    答：
    ① 扇形是「历史只增不减」的累积：sent(t) = S + Σ_{i<t} g_i ≈ S + g·(t−1)，
       实测 S = 127（第 1 轮发出量，只有 system）、g ≈ 1036 token/轮，
       尖轮额外 +2521（6000→1600 字符之差）、贴轮额外 +2218（PASTE_CHARS=4000 字符）。
       127 + 1036·(t−1) > usable=7200 解出 t≈6.8 → 第 7 轮，和表②「首次发不出 第 7 轮」对上；
       到第 30 轮累积成 46015。开口大小 = g·t，所以决定扇形的是 g（每轮增量）而不是 S。
    ② 齿距 = keep_recent_turns（命令行 --keep）。3 → 6：峰值 6736 → 7096，
       占 usable=7200 从 94% 涨到 99%，峰值【向上走】—— 因为锯齿谷底 ≈ S + keep·g，
       多保 3 轮原文就把整条曲线的地板抬高约 3×1036 ≈ 3100 token；
       代价表现在触发次数上：裁 10→1 次、压 0→6 次（免费两手被换成了花钱的压缩）。
    ③ 400 是逐轮的硬约束 sent ≤ budget−reserve，一轮超就整局死，平均值不参与判定。
       loose 管后平均只有 142049/30 ≈ 4735（占 66%），看着很安全，
       但第 8 轮峰值 6736 已经占 94% —— 生死线只看 max(sent)，不看 mean(sent)。

Q14 · 表③ 说「30 轮省了约八成」，但没算缓存折扣。请说明：
     ① 加上 90% 的命中折扣后，省下的绝对金额是变大还是变小，为什么；
     ② 那「管理上下文」这件事的意义是不是就没了？用表② 的哪两个数字回答；
     ③ 如果老板只让你报一个数字，你报哪个，为什么不是「省了百分之多少」。

    答：
    ① 变小，甚至可能反过来。折扣打的是【命中那部分输入】的单价，两列都要打折，
       而且「不管」那一列更占便宜：它是纯追加链，前缀每轮完整复用，
       miss ≈ 每轮新增（末轮累计 ≈ 46015），hit ≈ 687784 − 46015 ≈ 641769；
       按命中 1 折算，它的输入从 ¥0.6878 掉到约 ¥0.110。
       「管」这一列每轮被 trim/compact 改写前缀，命中断链（142049 基本全价）。
       省下从 ¥0.5457 缩到 ¥0.05 量级；若假设管理后完全不命中，两者几乎持平 —— 78% 站不住。
    ② 没有。用表② 的「首次发不出」和「峰值 token」回答：不管第 7 轮就 400（peak 46015
       远超 usable 7200），管了「没超」（peak 6736）。管理买的是【能不能跑完 30 轮】，
       钱只是副产品；tight 档 impossible 2 次同理 —— 那是可用性，缓存折扣一分钱都改不了它。
    ③ 报 peak / usable = 6736 / 7200 = 94%（或等价的「首次发不出：没超」）。
       因为缓存折扣改的是【单价】，不改 token 数，比值与 PRICE_IN_PER_M 无关、与命中率无关，
       是结构性数字；而「省 78%」是单价假设的函数，换个模型或命中率就变，经不起追问。

Q15 · 有人看图说「压缩一次都没触发，说明我的实现有 bug」。请说明：
     ① 这个结论在什么条件下是错的（用 loose / tight 两档对比说）；
     ② 压缩没触发时，你还要去确认哪一件和「质量」有关的事；
     ③ 曲线好看能不能证明这一局没坏？举一种曲线漂亮但已经坏了的情形。

    答：
    ① 错在「没触发 ≠ 没实现」，要看 choose_stage 有没有资格走到 compact 这一级。
       loose（usable=7200）裁 10 / 置 3 / 压 0：前两级免费手已把 sent 压到 6736 ≤ 7200，
       第 4 级根本没被调用；tight（usable=3400）同一份剧本压 9 次。
       同一份 compact_fn、同一个 compose_context，只差 budget_tokens —— 说明 0 次是【预算够用】
       的正确结果，自检第 5 条也正是拿 tight 档 compact>0 来证明「压缩这条链是通的」。
       真要判 bug，去看 report["actions"] 里有没有 stage="compact" 的记录，而不是看 loose 表。
    ② 要去确认【免费两手删掉的事实，后面还查不查得回来】：外置只留了 tool_call_id 和路径，
       裁剪把早期轮次换成 TRIM_TAG（"【上下文裁剪】"）一行。抽查方式是拿第 25 轮去问
       第 3 节的具体数字，看模型是照答还是回「笔记里没有」—— 答「笔记里没有」就是
       外置没被回读 / 摘要丢了关键事实，这是质量问题，token 曲线上一点痕迹都没有。
    ③ 不能。曲线只测 sent ≤ usable，测的是【发得出去】，不测【发出去的内容对不对】。
       例：把 keep_recent_turns 从 3 调到 1，表① 的锯齿更低更好看（谷底更小、峰值往下走），
       但模型只剩最近 1 轮上下文，第 20 轮问第 2 轮的结论必然答「笔记里没有」——
       曲线更漂亮，这一局其实早就坏了（静默截断 / lost in the middle 同属这一类）。

--------------------------------------------------------------------
答题位置：就写在上面的「答：」下面（每题 4–6 行，必须带数字）。
判分口径：每题至少一个数字 + 一个字段名/参数名；只有形容词算没答。
（12-06 起按「当天有骨架就答在骨架里」的约定 —— 原稿写的「写在 1204」已作废，
 因为 1204 那份反过来指向这里，两边互相指路，结果两处都没写。）
"""


def _show_questions() -> None:
    print(QUESTIONS)
    print("答不出 → 回读 W9-阅读清单 §十八（正文 18.0–18.6）。")


# ---------------------------------------------------------------


def _preflight() -> None:
    """硬依赖：T1 / T2 / M2 没写就 exit 2（别让跑台拿空函数算曲线）。"""
    missing: list[str] = []
    try:
        from w9_context_skeleton import trim_history

        msgs = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d"},
        ]
        trim_history(msgs, budget_tokens=1, keep_recent_turns=1)
    except NotImplementedError:
        missing.append("T1 trim_history")
    except Exception:
        pass  # 抛别的错说明写了，只是参数不合适

    try:
        from w9_context_skeleton import externalize_tool_result

        externalize_tool_result(
            "x" * 50, call_id="p", out_dir=Path(tempfile.gettempdir())
        )
    except NotImplementedError:
        missing.append("T2 externalize_tool_result")
    except Exception:
        pass

    try:
        compose_context(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * 40}],
            budget_tokens=10,
            reserve_tokens=1,
            out_dir=Path(tempfile.gettempdir()),
            compact_fn=fake_compact,
        )
    except NotImplementedError:
        missing.append("M2 compose_context")
    except Exception:
        pass

    if missing:
        print("未完成，先补这些（跑台要拿它们算曲线，缺一个表就是假的）：")
        for m in missing:
            print(f"  - {m}")
        raise SystemExit(2)


def main() -> int:
    ap = argparse.ArgumentParser(description="W9 Day5：30 轮长任务跑台")
    ap.add_argument("--run", action="store_true", help="30 轮仿真 + 三张表（零成本）")
    ap.add_argument("--real", action="store_true", help="真调 DeepSeek（花钱）")
    ap.add_argument("--limit", type=int, default=5, help="--real 的轮数，默认 5")
    ap.add_argument(
        "--keep", type=int, default=KEEP_RECENT, help="保最近几轮原文，默认 3"
    )
    ap.add_argument("--questions", action="store_true", help="只看文末 3 道题")
    args = ap.parse_args()

    if args.questions:
        _show_questions()
        return 0
    if args.real:
        return run_real(max(1, args.limit))
    if args.run:
        _preflight()
        tmp = Path(tempfile.mkdtemp(prefix="w9_longrun_"))
        try:

            def run(name: str, manage: bool) -> dict:
                b, r = SCENARIOS[name]
                return simulate(
                    budget=b,
                    reserve=r,
                    manage=manage,
                    keep_recent=args.keep,
                    out_dir=tmp,
                )

            loose_raw = run("loose", False)
            loose_mgd = run("loose", True)
            mid_mgd = run("mid", True)
            tight_mgd = run("tight", True)
            print_curve(loose_raw, loose_mgd)
            print_events(loose_raw, loose_mgd, mid_mgd, tight_mgd)
            print_conclusion(loose_raw, loose_mgd, mid_mgd, tight_mgd)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        print(
            "\n下一步：--real --limit 5 验接线（约 ¥0.004；时间不够就跳过，12-05 真跑时补）"
        )
        print("读完表去答 3 道题：--questions")
        return 0

    return run_checks()


if __name__ == "__main__":
    sys.exit(main())
