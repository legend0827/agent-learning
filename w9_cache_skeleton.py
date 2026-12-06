#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W9 Day4 · 12-03 · 缓存实证：把 3 次请求的 hit/miss 变成一张表

昨天（`w9_context_skeleton.py --real`）只把 usage 打印成三行日志。
行看完就没了：看不到趋势、对不上账、也贴不进复盘。
今天要把它变成【一张表】，并且先写下预测、再看实测 —— 顺序反了就是事后解释。

默认零成本：两套脚本化的假 usage（理想走势 / 延迟走势），不联网、不写盘。
真实调用：--real --limit 1（约 ¥0.001，先验接线）→ --real（约 ¥0.003）

今天的三个 TODO
    K1  predict_hits   事前预测每一次会不会命中（考的是【单元模型】，不是【前缀相似】）
    K2  build_table    把原始 usage 变成能贴进复盘的表（含命中率 + 省了多少钱）
    K3  explain_gap    预测与实测不一致时，说清差在哪一格、差多少钱、下一步做什么（加分）

运行
    .venv/bin/python w9_cache_skeleton.py              # 自检（必做）
    .venv/bin/python w9_cache_skeleton.py --demo       # 打印两套表
    .venv/bin/python w9_cache_skeleton.py --real --limit 1
    .venv/bin/python w9_cache_skeleton.py --questions

⛔ 自检全绿不等于学会，文末 Q10–Q12 能答出来才算。
"""

from __future__ import annotations

import argparse
import copy
import sys
from unicodedata import east_asian_width

# ---------------------------------------------------------------
# 单价快照：唯一来源是 W5 的 B4（那里是全项目第一次记价目的地方）
# ---------------------------------------------------------------

try:
    from w5_budget_skeleton import PRICE_IN_PER_M, PRICE_OUT_PER_M
except Exception:  # noqa: BLE001
    PRICE_IN_PER_M = None
    PRICE_OUT_PER_M = None

# 命中部分的计价系数：命中 token 约按输入价的 1/10 计（2026-11 官网价目快照）
# 这个数字会变，所以钱要算出来、不要背结论。
KEEP_RATIO = 0.1

MODEL = "deepseek-flash"


# ---------------------------------------------------------------
# 给好的部分：8 个请求的设计
# ---------------------------------------------------------------

# note 只描述【这条请求长什么样】，不写结论。结论在 K1 里由你判。
PROBES: list[dict] = [
    {"id": "r1", "kind": "append", "note": "system + 长文档 + 问题 1"},
    {"id": "r2", "kind": "append", "note": "在 r1 之后追加「模型答复 + 问题 2」"},
    {"id": "r3", "kind": "append", "note": "在 r2 之后追加「模型答复 + 问题 3」"},
    {"id": "r4", "kind": "reask", "note": "同一份文档，换成问题 A（不复用 r1–r3）"},
    {"id": "r5", "kind": "reask", "note": "同一份文档，换成问题 B"},
    {"id": "r6", "kind": "reask", "note": "同一份文档，换成问题 C"},
    {
        "id": "r7",
        "kind": "tamper",
        "note": "system 第一行插了「服务启动于 2026-12-03 09:30」",
    },
    {
        "id": "r8",
        "kind": "resystem",
        "note": "追加链第 2 轮，但 system 被换成另一段（多了「本次重点」）",
    },
]

KIND_LABEL = {
    "append": "追加链",
    "reask": "换问法",
    "tamper": "前缀被改",
    "resystem": "system 换了",
}

# 两套「服务端行为」，都是手写死的原始 usage：(prompt_tokens, hit_tokens)
# miss = prompt - hit，由 _records() 补齐。
#
# IDEAL  = 官方文档描述的典型走势（第 2 次追加就命中；换问法第 3 次才吃到公共前缀）
# SLOW   = 现实里的 best-effort 走势（多等了一次：追加第 2 次还没持久化）
SCRIPT_IDEAL: dict[str, tuple[int, int]] = {
    "r1": (3100, 0),
    "r2": (3300, 3100),
    "r3": (3500, 3300),
    "r4": (3100, 0),
    "r5": (3100, 0),
    "r6": (3100, 3060),
    "r7": (3120, 0),
    "r8": (3300, 0),
}

SCRIPT_SLOW: dict[str, tuple[int, int]] = {
    "r1": (3100, 0),
    "r2": (3300, 0),
    "r3": (3500, 3300),
    "r4": (3100, 0),
    "r5": (3100, 0),
    "r6": (3100, 3060),
    "r7": (3120, 0),
    "r8": (3300, 0),
}

SCRIPT_ALLMISS: dict[str, tuple[int, int]] = {
    k: (v[0], 0) for k, v in SCRIPT_IDEAL.items()
}


def _records(script: dict[str, tuple[int, int]]) -> list[dict]:
    """已给好：把脚本变成 build_table 的输入形状。

    每条形如
        {"id": "r2", "prompt_tokens": 3300,
         "raw_usage": {"prompt_cache_hit_tokens": 3100,
                       "prompt_cache_miss_tokens": 200}}
    """
    out = []
    for probe in PROBES:
        prompt, hit = script[probe["id"]]
        out.append(
            {
                "id": probe["id"],
                "prompt_tokens": prompt,
                "raw_usage": {
                    "prompt_cache_hit_tokens": hit,
                    "prompt_cache_miss_tokens": prompt - hit,
                },
            }
        )
    return out


def money(hit_tokens: int | None) -> float | None:
    """已给好：命中 token 省下多少钱（相对全价）。

    算式：hit × 单价 × (1 − KEEP_RATIO)
    比例会变，这个算式不会。写报告时写这个，不要写「省了 90%」。
    """
    if hit_tokens is None:
        return None
    if PRICE_IN_PER_M is None:
        raise ValueError("PRICE_IN_PER_M 没填，先回 W5 记价目快照")
    return hit_tokens / 1_000_000 * PRICE_IN_PER_M * (1 - KEEP_RATIO)


# ---------------------------------------------------------------
# K1 · 事前预测（必修）
# ---------------------------------------------------------------


def predict_hits(probes: list[dict]) -> dict[str, str]:
    """TODO K1：对这 8 条请求，事前预测每一条的缓存是 hit 还是 miss

    参数
        probes  PROBES 的副本。每条有 id / kind / note，note 说的是这条请求长什么样。

    返回
        {"r1": "miss", "r2": "hit", ...}  —— 必须覆盖全部 8 个 id，值只能是小写 hit / miss

    契约
        1. 不许修改入参 probes（原地写 verdict 也算改）。
        2. id 不多不少：多一个、少一个都算错（少一个 = 这条你没判）。
        3. 值只能是 "hit" / "miss"。

    怎么想（提示只给拆问题的方向，不给答案）
        · 命中条件是【完整匹配一个已经持久化的 cache prefix unit】。所以先问：
          这一次的完整输入里，有没有哪一段【以前完整出现过】？
          「相似」不算，必须整段相等。
        · 单元什么时候被持久化，有三个时机（§2.6 那张表）。追加链和换问法
          差的就是这一步：一个是「上一轮的整条输入」，一个是「公共前缀」。
        · note 里凡是【改了前缀里靠前的东西】的，问自己：后面就算完全相同，
          前缀从第一个字符起就不同，还匹配得上吗？
        · 猜之前先把 8 条按 kind 分三堆：追加链 / 换问法 / 前缀被改。

    ⚠️ 两个最容易错的地方
        · 有一格是「才第 2 次请求」，多数人会想「缓存应该还没建好」就判 miss ——
          但第 1 次的完整输入本身就是一个单元，问的是「以前出现过没有」，不是「出现几次了」。
        · 有一格「看起来和上一格几乎一样」，多数人会跟着上一格判 ——
          但命中要的是整段相等，差一个字段（哪怕只是 system 多了半句）就是另一个单元。
        判完把犹豫过的那几格挑出来单独复核，别整列一个走势判到底。
    """
    verdicts: dict[str, str] = {}
    append_n = 0  # 追加链已经发出去几条
    reask_n = 0  # 换问法已经发出去几条

    for probe in probes:
        kind = probe["kind"]
        if kind in ("tamper", "resystem"):
            # 前缀里靠前的东西被改 → 从第一个字符起就不是同一个单元，后面再相同也没用
            verdict = "miss"
        elif kind == "append":
            # 第 n 轮追加的输入 = 第 n-1 轮的完整输入 + 新答复 + 新问题
            # 第 1 轮之前没有任何单元；从第 2 轮起能完整匹配上一轮那条输入
            append_n += 1
            verdict = "hit" if append_n >= 2 else "miss"
        elif kind == "reask":
            # 完整输入每次都是新的；公共前缀（system + 文档）要等第 2 次之后
            # 被单独检测出来并持久化，所以第 3 次才吃得到
            reask_n += 1
            verdict = "hit" if reask_n >= 3 else "miss"
        else:
            verdict = "miss"
        verdicts[probe["id"]] = verdict

    return verdicts


# ---------------------------------------------------------------
# K2 · 建表（必修）
# ---------------------------------------------------------------


def build_table(records: list[dict], predictions: dict[str, str]) -> list[dict]:
    """TODO K2：把原始 usage 变成一张表（每条形如一行）

    参数
        records      每条形如 {"id", "prompt_tokens", "raw_usage"}
                     raw_usage 是 API 原样的 usage，可能【整块没有缓存字段】。
        predictions  K1 的结果（id → "hit"/"miss"）。表里要留一列放它，事后才知道预测准不准。

    返回
        与 records 【同序】的 list[dict]，每行恰好这 8 个键：
            id          str
            prompt      int      这次发出去的输入 token（分母）
            hit         int|None 命中 token；没报 → None
            miss        int|None 未命中 token；没报 → None
            rate        float|None  命中率，四舍五入到 4 位小数
            saved_cny   float|None  省了多少钱，四舍五入到 6 位小数
            pred        str      来自 predictions
            verdict     str      见下

    契约（逐条都要满足）
        1. 两个缓存键【都在】→ 正常算。
           两个都【不在】→ hit / miss / rate / saved_cny 全给 None，verdict = "未报"。
           只给一个 → ValueError（半截数据不能算，宁可停下）。
        2. 两个都在时校验 hit + miss == prompt_tokens，不等 → ValueError。
           对不上账的表比没有表更危险：它会让你以为自己在观测。
        3. rate = hit / prompt 四舍五入 4 位 —— 分母是【这次发出去的输入】，不是 miss，
           也不是 hit+miss（现在两者同值，但口径不同，将来 miss 的统计方式一变就错）。
        4. saved_cny 用已给好的 money()，再四舍五入 6 位。
        5. verdict 四态（判据只看 pred 与 hit 的关系）：
               pred="hit"  hit > 0  → "一致"
               pred="hit"  hit == 0 → "预测乐观"
               pred="miss" hit > 0  → "预测保守"
               pred="miss" hit == 0 → "一致"
               hit is None          → "未报"（优先于以上四条）
        6. 不许修改 records（原地 pop / 写键都不行）；输出顺序必须与 records 一致。
        7. 缺 id 的 record → KeyError 也行，但不能静默跳过（跳过 = 表少一行还没人知道）。

    ⚠️ 一个容易忽略的点
        "未报" 不是 "0 命中"。前者是「这一次不知道」，后者是「确定了没命中」。
        表格里必须看得出区别，因为它们导致的下一步动作完全不同。
    """
    rows: list[dict] = []
    for record in records:
        pid = record["id"]
        prompt = record["prompt_tokens"]
        raw = record.get("raw_usage") or {}
        has_hit = "prompt_cache_hit_tokens" in raw
        has_miss = "prompt_cache_miss_tokens" in raw

        if has_hit != has_miss:
            raise ValueError(
                f"{pid}：usage 只给了一个缓存键（hit={has_hit} miss={has_miss}），"
                "半截数据算不出命中率"
            )

        if not has_hit:
            rows.append(
                {
                    "id": pid,
                    "prompt": prompt,
                    "hit": None,
                    "miss": None,
                    "rate": None,
                    "saved_cny": None,
                    "pred": predictions[pid],
                    "verdict": "未报",
                }
            )
            continue

        hit = raw["prompt_cache_hit_tokens"]
        miss = raw["prompt_cache_miss_tokens"]
        if hit + miss != prompt:
            raise ValueError(
                f"{pid}：hit({hit}) + miss({miss}) = {hit + miss} ≠ prompt({prompt})，"
                "对不上账的表不要出"
            )

        pred = predictions[pid]
        if hit > 0:
            verdict = "一致" if pred == "hit" else "预测保守"
        else:
            verdict = "预测乐观" if pred == "hit" else "一致"

        saved = money(hit)
        rows.append(
            {
                "id": pid,
                "prompt": prompt,
                "hit": hit,
                "miss": miss,
                "rate": round(hit / prompt, 4) if prompt else 0.0,
                "saved_cny": None if saved is None else round(saved, 6),
                "pred": pred,
                "verdict": verdict,
            }
        )

    return rows


# ---------------------------------------------------------------
# K3 · 归因（加分）
# ---------------------------------------------------------------


def explain_gap(predictions: dict[str, str], rows: list[dict]) -> dict:
    """TODO K3（加分）：预测与实测不一致时，说清差在哪、差多少钱、下一步做什么

    参数
        predictions  K1 的结果
        rows         build_table 的输出

    返回恰好这 5 个键：
        first_hit    str|None   第一次真命中的行 id（按 rows 顺序）；一次都没命中 → None
        mismatches   list[str]  verdict 为 "预测乐观" / "预测保守" 的行 id（按 rows 顺序）
        lost_hit     int        不一致造成的命中 token 净额：
                                   对每个 mismatch 行，算 hit − 期望 hit
                                   期望 hit = prompt（pred="hit"）或 0（pred="miss"）
                               少命中为负、多命中为正；"未报" 行跳过不参与
        lost_cny     float      上面那笔钱，用 money(lost_hit)，保留 6 位小数
        action       str        下一步动作，按此优先级判：
                                   lost_hit < 0            → "再跑一次"
                                   总命中 token == 0       → "记为未命中"
                                   lost_hit > 0            → "无需动作"
                                   其它（pred 全对且吃到过）→ "无需动作"

    契约
        1. 不许修改 predictions / rows。
        2. hit 为 None 的行（"未报"）不许算进 mismatches，也不许参与 lost_hit 求和。
           它们既不是「预测错」，也不是「预测对」—— 是「不知道」。
        3. lost_hit 必须是 int（不是 float、不是 bool）。
        4. rows 为空 → first_hit=None, mismatches=[], lost_hit=0, lost_cny=0.0, action="无需动作"。

    ⚠️ 这一项考的是「差一格」和「差一整套」的区别
        · 追加链里第 2 次没命中，是【单元还没持久化】，属于 best-effort 的正常抖动，
          动作是「再跑一次」，不是「改代码」。
        · 但如果你连 r1 都没命中，说明这次缓存整个没生效，动作是「记为未命中」。
        这两件事在表上只差 hit 是 0 还是「有一部分」，动作却相反。
    """
    if not rows:
        return {
            "first_hit": None,
            "mismatches": [],
            "lost_hit": 0,
            "lost_cny": 0.0,
            "action": "无需动作",
        }

    first_hit: str | None = None
    mismatches: list[str] = []
    lost_hit = 0
    total_hit = 0

    for row in rows:
        hit = row["hit"]
        if hit is None:
            continue
        if first_hit is None and hit > 0:
            first_hit = row["id"]
        total_hit += hit

        expected = row["prompt"] if row["pred"] == "hit" else 0
        if row["verdict"] in ("预测乐观", "预测保守"):
            mismatches.append(row["id"])
            lost_hit += hit - expected

    if lost_hit < 0:
        action = "再跑一次"
    elif total_hit == 0:
        action = "记为未命中"
    else:
        action = "无需动作"

    saved = money(lost_hit)
    lost_cny = 0.0 if saved is None else round(saved, 6)

    return {
        "first_hit": first_hit,
        "mismatches": mismatches,
        "lost_hit": int(lost_hit),
        "lost_cny": lost_cny,
        "action": action,
    }


# ---------------------------------------------------------------
# 检查器（已给好）
# ---------------------------------------------------------------


def _fail(where: str, msg: str) -> None:
    raise AssertionError(f"{where}｜{msg}")


def _require(cond: object, where: str, msg: str) -> None:
    if not cond:
        _fail(where, msg)


def _almost(got: object, exp: float, where: str, msg: str, tol: float = 1e-12) -> None:
    if got is None:
        _fail(where, f"{msg}｜应该是 {exp}，拿到 None")
    if not isinstance(got, (int, float)) or isinstance(got, bool):
        _fail(where, f"{msg}｜应该是数字 {exp}，拿到 {type(got).__name__}")
    if abs(float(got) - exp) > tol:
        _fail(where, f"{msg}｜应该是 {exp}，拿到 {got}")


# K1 的真值表（手算的，不来自任何实现）
K1_EXPECT: dict[str, str] = {
    "r1": "miss",
    "r2": "hit",
    "r3": "hit",
    "r4": "miss",
    "r5": "miss",
    "r6": "hit",
    "r7": "miss",
    "r8": "miss",
}

K1_HINT: dict[str, str] = {
    "r1": "第一次请求，缓存里还什么都没有 —— 这格必须是 miss。判 hit 说明你把「这轮会产生单元」当成了「单元已经在了」",
    "r2": "追加一轮后，第 1 次的完整输入本身就是一个已持久化单元 —— 完整匹配它。判 miss 说明你在按相似度判，不是按单元判",
    "r3": "和 r2 同理：连续追加的每一轮都完整匹配上一轮那条输入",
    "r4": "换问法：这条的完整输入是新的，缓存里没有它，必须 miss",
    "r5": "第 2 次换问法仍 miss —— 公共前缀要先被单独检测并持久化，那发生在第 2 次之后",
    "r6": "第 3 次才吃到公共前缀（system + 文档那一段），miss 的部分只剩问题那几十 token",
    "r7": "system 第一行插了时间戳 → 前缀从第一个字符起就不同 → 整个单元换哈希 → miss",
    "r8": "system 换成另一段文本 → 不是同一个前缀单元，后面再追加也救不回来 → miss",
}

# K2 的真值表：(id, prompt, hit, miss, rate, saved_cny, pred, verdict)
K2_EXPECT_IDEAL: list[tuple] = [
    ("r1", 3100, 0, 3100, 0.0, 0.0, "miss", "一致"),
    ("r2", 3300, 3100, 200, 0.9394, 0.00279, "hit", "一致"),
    ("r3", 3500, 3300, 200, 0.9429, 0.00297, "hit", "一致"),
    ("r4", 3100, 0, 3100, 0.0, 0.0, "miss", "一致"),
    ("r5", 3100, 0, 3100, 0.0, 0.0, "miss", "一致"),
    ("r6", 3100, 3060, 40, 0.9871, 0.002754, "hit", "一致"),
    ("r7", 3120, 0, 3120, 0.0, 0.0, "miss", "一致"),
    ("r8", 3300, 0, 3300, 0.0, 0.0, "miss", "一致"),
]

ROW_KEYS = {"id", "prompt", "hit", "miss", "rate", "saved_cny", "pred", "verdict"}


def _check_k1() -> None:
    arg = copy.deepcopy(PROBES)
    arg_snap = copy.deepcopy(arg)
    try:
        got = predict_hits(arg)
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(
            f"K1 抛了 {type(exc).__name__}: {exc}"
            "（正常输入下不该抛；异常穿透会把检查器一起带崩）"
        ) from exc

    _require(
        isinstance(got, dict),
        "K1",
        f"返回值必须是 dict（id → hit/miss），拿到 {type(got).__name__}",
    )
    _require(arg == arg_snap, "K1", "不许修改入参 probes（在原地写结论也算改）")

    ids = [p["id"] for p in PROBES]
    missing = [i for i in ids if i not in got]
    extra = [k for k in got if k not in ids]
    _require(
        not missing, "K1", "少判了这几条：" + ", ".join(missing) + "（8 条都要有结论）"
    )
    _require(not extra, "K1", "多出了不存在的 id：" + ", ".join(map(str, extra)))

    for pid in ids:
        val = got[pid]
        _require(
            isinstance(val, str) and val.lower() in ("hit", "miss"),
            "K1",
            f'{pid} 的值必须是 "hit" 或 "miss"，拿到 {val!r}',
        )

    wrong = [pid for pid in ids if got[pid].lower() != K1_EXPECT[pid]]
    if wrong:
        lines = [
            f"{pid} 你判 {got[pid].lower()}，应为 {K1_EXPECT[pid]} —— {K1_HINT[pid]}"
            for pid in wrong
        ]
        raise AssertionError("预测错 " + str(len(wrong)) + " 格：" + "；".join(lines))

    # 两条「形状」断言：全 miss 或全 hit 都说明没在按单元判
    vals = [got[pid].lower() for pid in ids]
    _require(
        any(v == "hit" for v in vals),
        "K1",
        "8 条全判 miss —— 缓存一次都没用上，说明没有「单元」这个概念",
    )
    _require(
        any(v == "miss" for v in vals),
        "K1",
        "8 条全判 hit —— 你把「前缀相似」当成了「单元匹配」",
    )


def _check_k2() -> None:
    preds = dict(K1_EXPECT)

    # --- 第一组：IDEAL 走势，逐行对真值 ---
    recs = _records(SCRIPT_IDEAL)
    arg = copy.deepcopy(recs)
    arg_snap = copy.deepcopy(arg)
    try:
        rows = build_table(arg, dict(preds))
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(
            f"K2 抛了 {type(exc).__name__}: {exc}（正常数据下不该抛）"
        ) from exc

    _require(arg == arg_snap, "K2", "不许修改入参 records（原地 pop / 写键都算改）")
    _require(
        isinstance(rows, list), "K2", f"返回值必须是 list，拿到 {type(rows).__name__}"
    )
    _require(
        len(rows) == len(recs),
        "K2",
        f"行数应为 {len(recs)}，拿到 {len(rows)}（少一行 = 有条请求没进表）",
    )

    for row, exp in zip(rows, K2_EXPECT_IDEAL):
        pid, prompt, hit, miss, rate, saved, pred, verdict = exp
        _require(isinstance(row, dict), "K2", f"{pid} 行必须是 dict")
        got_keys = set(row)
        _require(
            got_keys == ROW_KEYS,
            "K2",
            f"{pid} 行的键应恰好是 8 个 {sorted(ROW_KEYS)}，实际 {sorted(got_keys)}（多一个少一个都不行）",
        )
        _require(
            row["id"] == pid,
            "K2",
            f"行顺序应与 records 一致：第 {rows.index(row) + 1} 行应为 {pid}，拿到 {row['id']}",
        )
        _require(
            row["prompt"] == prompt,
            "K2",
            f"{pid} prompt 应为 {prompt}，拿到 {row['prompt']}",
        )
        _require(row["hit"] == hit, "K2", f"{pid} hit 应为 {hit}，拿到 {row['hit']}")
        _require(
            row["miss"] == miss, "K2", f"{pid} miss 应为 {miss}，拿到 {row['miss']}"
        )
        _almost(row["rate"], rate, "K2", f"{pid} rate（hit/prompt，4 位小数）")
        _almost(
            row["saved_cny"],
            saved,
            "K2",
            f"{pid} saved_cny（money() 后 6 位小数）",
            tol=1e-12,
        )
        _require(
            row["pred"] == pred,
            "K2",
            f"{pid} pred 应来自 predictions，应为 {pred}，拿到 {row['pred']}",
        )
        _require(
            row["verdict"] == verdict,
            "K2",
            f"{pid} verdict 应为 {verdict}，拿到 {row['verdict']}（判据只看 pred 与 hit>0 的关系）",
        )

    # --- 第二组：SLOW 走势，只差 r2 一格，verdict 必须变成「预测乐观」 ---
    rows_slow = build_table(_records(SCRIPT_SLOW), dict(preds))
    r2 = rows_slow[1]
    _require(
        r2["hit"] == 0 and r2["miss"] == 3300, "K2", "SLOW 的 r2 应是 hit=0 miss=3300"
    )
    _require(
        r2["verdict"] == "预测乐观",
        "K2",
        f"SLOW 的 r2：pred=hit 但实际 hit=0 → 应为「预测乐观」，拿到 {r2['verdict']}",
    )
    _require(r2["rate"] == 0.0, "K2", f"SLOW 的 r2 rate 应为 0.0，拿到 {r2['rate']}")
    _require(
        r2["saved_cny"] == 0.0,
        "K2",
        "SLOW 的 r2 没命中，saved_cny 应为 0.0（不是 None）",
    )

    # --- 第三组：缺字段 ≠ 0 命中 ---
    recs_missing = [{"id": "r1", "prompt_tokens": 3100, "raw_usage": {}}]
    rows_missing = build_table(recs_missing, {"r1": "miss"})
    _require(
        len(rows_missing) == 1, "K2", "缺字段的请求也必须进表（一行，不许静默丢掉）"
    )
    row = rows_missing[0]
    for key in ("hit", "miss", "rate", "saved_cny"):
        _require(
            row[key] is None,
            "K2",
            f"usage 里两个缓存键都没有时，{key} 必须是 None，拿到 {row[key]!r}（写成 0 就是「不知道」伪装成「零命中」）",
        )
    _require(
        row["verdict"] == "未报",
        "K2",
        f"缺字段时 verdict 应为「未报」，拿到 {row['verdict']}",
    )

    # --- 第四组：只给一半 → 必须抛 ValueError ---
    half = [
        {
            "id": "r1",
            "prompt_tokens": 3100,
            "raw_usage": {"prompt_cache_hit_tokens": 100},
        }
    ]
    try:
        build_table(half, {"r1": "miss"})
    except ValueError:
        pass
    except Exception as exc:  # noqa: BLE001
        _fail("K2", f"只给一个缓存键时应抛 ValueError，实际抛了 {type(exc).__name__}")
    else:
        _fail(
            "K2",
            "只给 hit 没给 miss 时没抛错 —— 半截数据被当成凑齐了，算出来的命中率是假的",
        )

    # --- 第五组：hit + miss ≠ prompt → 必须抛 ValueError ---
    bad = [
        {
            "id": "r1",
            "prompt_tokens": 3100,
            "raw_usage": {
                "prompt_cache_hit_tokens": 100,
                "prompt_cache_miss_tokens": 2000,
            },
        }
    ]
    try:
        build_table(bad, {"r1": "miss"})
    except ValueError:
        pass
    except Exception as exc:  # noqa: BLE001
        _fail("K2", f"hit+miss≠prompt 时应抛 ValueError，实际抛了 {type(exc).__name__}")
    else:
        _fail(
            "K2", "hit+miss=2100 而 prompt=3100 却没抛错 —— 对不上账的表比没有表更危险"
        )

    # --- 第六组：「预测保守」这一态 ---
    rows_lucky = build_table(
        [
            {
                "id": "x1",
                "prompt_tokens": 3100,
                "raw_usage": {
                    "prompt_cache_hit_tokens": 500,
                    "prompt_cache_miss_tokens": 2600,
                },
            }
        ],
        {"x1": "miss"},
    )
    row = rows_lucky[0]
    _require(
        row["verdict"] == "预测保守",
        "K2",
        f"pred=miss 但 hit=500 → 应为「预测保守」，拿到 {row['verdict']}",
    )
    _almost(row["rate"], 0.1613, "K2", "500/3100 的 rate")
    _almost(row["saved_cny"], 0.00045, "K2", "500 hit 的 saved_cny")

    # --- 第七组：乱序 records 也要保序 ---
    shuffled = list(reversed(_records(SCRIPT_IDEAL)))
    rows_s = build_table(shuffled, dict(preds))
    _require(
        [r["id"] for r in rows_s] == [r["id"] for r in shuffled],
        "K2",
        "输出顺序必须与 records 一致（按 id 排序或按 PROBES 顺序输出都是错）",
    )


def _check_k3() -> None:
    preds = dict(K1_EXPECT)

    # --- IDEAL：预测全对，没有差异 ---
    rows = build_table(_records(SCRIPT_IDEAL), dict(preds))
    rows_arg = copy.deepcopy(rows)
    rows_snap = copy.deepcopy(rows_arg)
    try:
        rep = explain_gap(dict(preds), rows_arg)
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"K3 抛了 {type(exc).__name__}: {exc}") from exc

    _require(rows_arg == rows_snap, "K3", "不许修改入参 rows")
    _require(
        isinstance(rep, dict), "K3", f"返回值必须是 dict，拿到 {type(rep).__name__}"
    )
    _require(
        set(rep) == {"first_hit", "mismatches", "lost_hit", "lost_cny", "action"},
        "K3",
        f"返回的键应恰好是 5 个，实际 {sorted(rep)}",
    )
    _require(
        rep["first_hit"] == "r2",
        "K3",
        f"IDEAL 第一次命中是 r2，拿到 {rep['first_hit']!r}",
    )
    _require(
        rep["mismatches"] == [],
        "K3",
        f"IDEAL 预测全对，mismatches 应为空，拿到 {rep['mismatches']}",
    )
    _require(
        rep["lost_hit"] == 0 and not isinstance(rep["lost_hit"], bool),
        "K3",
        f"lost_hit 应为 int 0，拿到 {rep['lost_hit']!r}",
    )
    _almost(rep["lost_cny"], 0.0, "K3", "IDEAL lost_cny")
    _require(
        rep["action"] == "无需动作",
        "K3",
        f"IDEAL action 应为「无需动作」，拿到 {rep['action']}",
    )

    # --- SLOW：r2 少命中 3300 ---
    rows_s = build_table(_records(SCRIPT_SLOW), dict(preds))
    rep_s = explain_gap(dict(preds), rows_s)
    _require(
        rep_s["first_hit"] == "r3",
        "K3",
        f"SLOW 第一次命中推到 r3，拿到 {rep_s['first_hit']!r}",
    )
    _require(
        rep_s["mismatches"] == ["r2"],
        "K3",
        f"SLOW 只有 r2 不一致，拿到 {rep_s['mismatches']}",
    )
    _require(
        rep_s["lost_hit"] == -3300,
        "K3",
        f"SLOW 的 r2 期望 hit=3300、实际 0 → lost_hit 应为 -3300，拿到 {rep_s['lost_hit']}",
    )
    _almost(rep_s["lost_cny"], -0.00297, "K3", "SLOW 少省的钱（3300 × 1.0/百万 × 0.9）")
    _require(
        rep_s["action"] == "再跑一次",
        "K3",
        f"SLOW 是「单元还没持久化」，动作应为「再跑一次」（不是改代码），拿到 {rep_s['action']}",
    )

    # --- 「未报」行既不算对也不算错 ---
    rows_mix = build_table(
        [
            {
                "id": "r1",
                "prompt_tokens": 3100,
                "raw_usage": {
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 3100,
                },
            },
            {"id": "r2", "prompt_tokens": 3300, "raw_usage": {}},
        ],
        {"r1": "miss", "r2": "hit"},
    )
    rep_mix = explain_gap({"r1": "miss", "r2": "hit"}, rows_mix)
    _require(
        rep_mix["mismatches"] == [],
        "K3",
        f'"未报" 行不是预测错（是不知道），mismatches 应为空，拿到 {rep_mix["mismatches"]}',
    )
    _require(
        rep_mix["first_hit"] is None,
        "K3",
        "两条都没真命中（一条 0、一条未报），first_hit 应为 None",
    )
    _require(
        rep_mix["lost_hit"] == 0,
        "K3",
        f'"未报" 行不许参与求和，lost_hit 应为 0，拿到 {rep_mix["lost_hit"]}',
    )

    # --- 全 0 命中 + 预测全队 → 「记为未命中」 ---
    rows_zero = build_table(_records(SCRIPT_ALLMISS), {k: "miss" for k in K1_EXPECT})
    rep_zero = explain_gap({k: "miss" for k in K1_EXPECT}, rows_zero)
    _require(rep_zero["first_hit"] is None, "K3", "一次都没命中，first_hit 应为 None")
    _require(
        rep_zero["action"] == "记为未命中",
        "K3",
        f"整场 0 命中且没有预测偏差 → 动作应为「记为未命中」（缓存这次没生效），拿到 {rep_zero['action']}",
    )

    # --- 空表不崩 ---
    rep_empty = explain_gap({}, [])
    _require(
        rep_empty
        == {
            "first_hit": None,
            "mismatches": [],
            "lost_hit": 0,
            "lost_cny": 0.0,
            "action": "无需动作",
        },
        "K3",
        f"空表的返回不对：{rep_empty}",
    )


def _run_checks() -> int:
    print("=== W9 Day4 自检（零成本，不联网，不写盘）===")
    print("    K1 事前预测 / K2 建表（必修）｜K3 归因（加分）\n")
    ok = 0
    items = [
        ("K1", _check_k1, False),
        ("K2", _check_k2, False),
        ("K3", _check_k3, True),
    ]
    for name, fn, bonus in items:
        tag = "（加分）" if bonus else ""
        try:
            fn()
            ok += 1
            print(f"  {name}{tag} ✅")
        except NotImplementedError:
            print(f"  {name}{tag} ⏳ 未实现（NotImplementedError）")
        except AssertionError as exc:
            print(f"  {name}{tag} ❌ {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {name}{tag} ❌ 抛了 {type(exc).__name__}: {exc}")
    total = len(items)
    print(f"\n结果：{ok}/{total} 通过")
    if ok < 2:
        print(
            "说明：K1 必修 → K2 必修 → K3 加分。顺序别换，K2 的 verdict 要用 K1 的结果。"
        )
        print(
            "下一步：先把 K1 的 8 格判完（--demo 能看到表长什么样，但表里的 pred 列会是空的）"
        )
    else:
        print("自检全绿不等于学会 —— 文末 Q10–Q12 能答出来才算（--questions）")
    return 0 if ok == total else 1


# ---------------------------------------------------------------
# demo（已给好）：两张表
# ---------------------------------------------------------------


def _dw(text: str) -> int:
    return sum(2 if east_asian_width(ch) in "WF" else 1 for ch in str(text))


def _pad(text: object, width: int) -> str:
    text = str(text)
    return text + " " * max(0, width - _dw(text))


def _print_table(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    head = [
        ("请求", 6),
        ("类型", 12),
        ("输入", 7),
        ("命中", 7),
        ("未命中", 7),
        ("命中率", 8),
        ("省下(¥)", 11),
        ("预测", 6),
        ("判定", 10),
    ]
    print("  " + "".join(_pad(h, w) for h, w in head))
    print("  " + "-" * sum(w for _, w in head))
    for row in rows:
        kind = next(p["kind"] for p in PROBES if p["id"] == row["id"])
        rate = "—" if row["rate"] is None else f"{row['rate'] * 100:.2f}%"
        saved = "—" if row["saved_cny"] is None else f"{row['saved_cny']:.6f}"
        print(
            "  "
            + _pad(row["id"], 6)
            + _pad(KIND_LABEL.get(kind, kind), 12)
            + _pad(row["prompt"], 7)
            + _pad("—" if row["hit"] is None else row["hit"], 7)
            + _pad("—" if row["miss"] is None else row["miss"], 7)
            + _pad(rate, 8)
            + _pad(saved, 11)
            + _pad(row["pred"], 6)
            + _pad(row["verdict"], 10)
        )


def _totals(rows: list[dict]) -> tuple[int, int, float]:
    hit = sum(r["hit"] for r in rows if r["hit"] is not None)
    prompt = sum(r["prompt"] for r in rows)
    money_sum = sum(r["saved_cny"] for r in rows if r["saved_cny"] is not None)
    return hit, prompt, money_sum


def _demo() -> int:
    _preflight(["K1", "K2"])
    preds = predict_hits(copy.deepcopy(PROBES))

    print("=== 同一套请求设计，两种服务端走势 ===")
    print(
        "IDEAL = 官方文档描述的典型走势｜SLOW = best-effort 多等了一次（第 2 次仍 miss）"
    )

    for title, script in (
        ("① 理想走势（IDEAL）", SCRIPT_IDEAL),
        ("② 延迟走势（SLOW）", SCRIPT_SLOW),
    ):
        rows = build_table(_records(script), dict(preds))
        _print_table(title, rows)
        hit, prompt, saved = _totals(rows)
        rate = hit / prompt if prompt else 0.0
        bad = [
            r["id"] for r in rows if r["verdict"] in ("预测乐观", "预测保守", "未报")
        ]
        print(
            f"  总账：输入 {prompt} / 命中 {hit} / 加权命中率 {rate * 100:.2f}% / 省下 ¥{saved:.6f}"
        )
        print(f"  与预测不一致：{'无' if not bad else ', '.join(bad)}")

    print("\n怎么读这张表（5 句）")
    print("  1. 命中率的分母是【这次发出去的输入】，不是命中数也不是未命中数。")
    print(
        "  2. 第 2 次仍 miss 不代表写错：单元要等请求边界 / 公共前缀检测才持久化 → 动作是再跑一次。"
    )
    print("  3. 追加链与换问法是两条不同的曲线：前者第 2 次就中，后者要等到第 3 次。")
    print("  4. 前缀里插时间戳（r7）或换 system（r8）→ 命中直接归零，省的钱也归零。")
    print(
        "  5. 命中率高 ≠ 省钱多：换问法那条线只中一次，省的钱远比追加链少（自己算一遍）。"
    )
    print(
        "\n注：两张表都是本地假 usage，零成本。真跑加 --real --limit 1（约 ¥0.001）。"
    )
    return 0


# ---------------------------------------------------------------
# preflight 与 --real
# ---------------------------------------------------------------


def _preflight(need: list[str]) -> None:
    missing = []
    for name in need:
        try:
            if name == "K1":
                predict_hits(copy.deepcopy(PROBES))
            elif name == "K2":
                build_table(_records(SCRIPT_IDEAL), dict(K1_EXPECT))
            else:
                explain_gap(
                    dict(K1_EXPECT),
                    build_table(_records(SCRIPT_IDEAL), dict(K1_EXPECT)),
                )
        except NotImplementedError:
            missing.append(name)
        except Exception:  # noqa: BLE001
            pass
    if PRICE_IN_PER_M is None:
        print("✗ W5 的 PRICE_IN_PER_M 是 None —— 单价没记快照，钱算不出来")
        raise SystemExit(2)
    if missing:
        print("✗ 还有未完成的 TODO：" + " / ".join(missing))
        print("  顺序 K1 → K2 → K3（加分）。K1 没判完，K2 的 pred 列就是空的。")
        raise SystemExit(2)


def _run_real(limit: int) -> int:
    """真跑：同一段文档 + 逐轮追加，看 hit 在第几次起来。

    成本：1 次约 ¥0.001（文档 900 字 ≈ 600–900 token，输出限 32 token）
          3 次约 ¥0.003。先 --limit 1 验接线，再跑全量。
    """
    _preflight(["K1", "K2"])
    from w5_budget_skeleton import call_llm
    from w9_context_skeleton import long_doc

    print(f"=== 真跑追加链：{limit} 次请求 ===")
    print(
        f"单价（元/百万 token）：in={PRICE_IN_PER_M} out={PRICE_OUT_PER_M}｜预计 ¥{0.001 * limit:.3f} 左右\n"
    )

    sys_prompt = (
        "你是一名严格的资料校对员。只根据给出的文档回答，找不到就回答【未找到】。"
    )
    doc = long_doc(900)
    questions = [
        "用一句话概括这份文档的主题，不超过 20 字。",
        "这份文档里有没有出现数字？有的话举一个。",
        "这份文档适合谁读？一句话。",
    ]
    docs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": doc + "\n\n" + questions[0]},
    ]

    preds = predict_hits(copy.deepcopy(PROBES))
    records: list[dict] = []
    din = dout = 0
    for i in range(limit):
        resp = call_llm(docs, max_tokens=32)
        pid = f"r{i + 1}"
        din += resp["usage"]["in"]
        dout += resp["usage"]["out"]
        records.append(
            {
                "id": pid,
                "prompt_tokens": resp["usage"]["in"],
                "raw_usage": resp.get("raw_usage") or {},
            }
        )
        print(
            f"  第 {i + 1} 次：in={resp['usage']['in']} out={resp['usage']['out']} "
            f"usage 键={sorted((resp.get('raw_usage') or {}).keys())}"
        )
        if i + 1 < limit:
            docs = docs + [
                {"role": "assistant", "content": resp["content"] or "（略）"},
                {"role": "user", "content": questions[(i + 1) % len(questions)]},
            ]

    sub = {k: v for k, v in preds.items() if k in {r["id"] for r in records}}
    rows = build_table(records, sub)
    _print_table("实测", rows)
    hit, prompt, saved = _totals(rows)
    rate = hit / prompt if prompt else 0.0
    cost = din / 1_000_000 * PRICE_IN_PER_M + dout / 1_000_000 * (
        PRICE_OUT_PER_M or 0.0
    )
    print(
        f"\n  总账：输入 {prompt} / 命中 {hit} / 命中率 {rate * 100:.2f}% / 省下 ¥{saved:.6f}"
    )
    print(f"  本次花费：in={din} out={dout}｜约 ¥{cost:.6f}")
    print("\n怎么读：")
    print(
        "  · 第 1 次不可能命中（缓存里还没有任何单元）—— 若显示「未报」，是 usage 没带字段，不是没命中"
    )
    print(
        "  · 第 2 次若仍 0：等 60 秒再跑一次；仍 0 就记为「本次未命中」—— best-effort，不保证 100%"
    )
    print("  · 若整列都是「未报」：说明这次响应里没带缓存字段，先别改代码，先看键名")
    return 0


# ---------------------------------------------------------------
# 文末 3 题
# ---------------------------------------------------------------

QUESTIONS = """\
Q10 · 你连发 3 次同一份长文档，但每次的问题都不一样：第 1、2 次 hit=0，第 3 次 hit=3000。
      ① 为什么第 2 次还是 0？（必须用「单元」这个词说清，不许说「缓存还没建好」这种含糊话）
      ② 如果第 3 次仍然是 0，你的下一步是什么？为什么不是「回去改代码」？
      ③ 这三次总共发出去多少输入 token、命中省了多少钱？（给算式，不要求精确到分）

    答：① 命中要的是【完整匹配一个已经持久化的单元】。第 1 次产生的单元是「system + 文档 + 问题1」这一整段；
      第 2 次的完整输入是「system + 文档 + 问题2」，问题不一样，整段就不相等，所以匹配不上 → hit=0。
      「文档相同」只是前缀相似，相似不算。公共前缀（system + 文档）要作为另一个单元被单独检测出来并持久化，
      这个检测发生在第 2 次请求之后，所以第 3 次才吃得到它，命中 3000 就是这段前缀。
      ② 下一步是【再跑一次】（或等 60 秒再跑），仍然是 0 就记为「本次未命中」。
      因为缓存是 best-effort，不保证 100% 命中，第 3 次为 0 属于持久化时机/淘汰的正常抖动，不是我的调用写错了。
      只有连 r1 之外的一条都没命中、整场 0 命中，结论才是「这次缓存没生效」，动作也只是「记为未命中」——
      改代码要有证据（比如前缀里带了时间戳），没有证据的改动是猜。
      ③ 输入 = 3100 × 3 = 9300 token；命中 3000。
      省的钱 = 3000 / 1_000_000 × PRICE_IN_PER_M × (1 − 0.1) = 3000 / 1e6 × 1.0 × 0.9 ≈ ¥0.0027。

Q11 · 你的表里有一行：hit=0、miss=0、prompt=3100。
      ① 这一行说明发生了什么？
      ② 你在代码里怎么表示它（哪个字段、什么值），为什么不能用 0？
      ③ 如果把它写成 hit_rate=0.0，会带偏哪一个判断？

    答：① 说明这一次响应的 usage 里【根本没有缓存字段】（prompt_cache_hit_tokens / prompt_cache_miss_tokens 都没带）。
      它既不能证明命中，也不能证明没命中 —— 是「不知道」，不是「零命中」。
      而且 hit=0、miss=0 与 prompt=3100 对不上账（0+0≠3100），这种半截数据本来就不该拿来算命中率。
      ② 用 None 表示：hit=None、miss=None、rate=None、saved_cny=None，verdict="未报"。
      不能用 0，因为 0 是一个确定值，表示「测到了、确实没命中」；把「不知道」写成 0，就是把未知伪装成结论。
      ③ 会带偏两处：
      一是下一步动作 —— 看到 0.0 会去查前缀、改 system、去掉时间戳，而真正的问题在响应字段（键名/是否回传）上；
      二是加权命中率 —— 分母把这 3100 算进去了、分子被压成 0，整场命中率被一个假数据拉低，
      于是「省了多少钱」也跟着算少。

Q12 · 有人看表说「命中率 94%，所以省了 94% 的钱」。
      ① 用今天表里的一条线给一个反例（点名哪几行）；
      ② 正确的算法是什么（写出算式）；
      ③ 你会在报告里放哪两个数字，让人一眼不会误读？

    答：① 看换问法那条线 r4–r6：只有 r6 命中，单行命中率 3060/3100 = 98.71%（比 94% 还高），
      但整条线总输入 3100×3 = 9300，命中只有 3060，省 ¥0.002754；
      追加链 r1–r3 单行命中率才 93.94% / 94.29%，命中却有 3100+3300 = 6400，省 ¥0.00279+¥0.00297 = ¥0.00576。
      命中率更高的那条线，省的钱反而只有对方的一半 —— 命中率高低说明不了省了多少。
      ② 省的钱 = hit × 输入单价 / 1_000_000 × (1 − 0.1)（命中部分按 1/10 计价，省的是那 9/10）；
      命中率 = hit / prompt，分母是【这次发出去的输入】，不是 hit+miss 也不是 miss。
      两个是不同口径的量，不能互相换算：省的钱只跟 hit 的绝对数量有关。
      ③ 放「总输入 token」和「省下的绝对金额 ¥」这两个数（例如 IDEAL 全场：输入 25620、省 ¥0.008514）。
      比例只当辅助，且必须带分母写清楚（如「加权命中率 36.92% = 9460 / 25620」），不写「省了 94%」这种没有分母的百分比。
"""

QUESTIONS_HINT = """\
判分口径：每题至少一个数字 + 一个具体字段名或名词。只有形容词算没答。

Q10 要点
  · ① 第 1、2 次是「同一份文档、不同问题」，第 2 次的完整输入在缓存里【没有】——
    候选单元是 r1 的完整输入（文档 + 问题1），r2 是文档 + 问题2，整段不等 → miss。
    公共前缀（system + 文档）本身要等第 2 次之后被检测出来单独持久化，第 3 次才吃得到。
  · ② 再跑一次（或等 60 秒）。best-effort，不保证 100%；连 r1 都 miss 才叫「整场没生效」，
    动作是记为未命中，也不是改代码。
  · ③ 输入 3100 × 3 = 9300；命中 3000 → 省 3000 / 1000000 × 1.0 × 0.9 = ¥0.0027。
Q11 要点
  · ① 响应里没有缓存字段（usage 缺键），既不能证明命中，也不能证明没命中。
  · ② hit=None、miss=None、rate=None、saved_cny=None、verdict="未报"。
  · ③ 会把「不知道」当成「零命中」，于是去查前缀、去改代码 —— 而问题可能在响应字段上；
    也会让加权命中率被一个假的 0 拉低（分母算进去了，分子被压成 0）。
Q12 要点
  · ① 换问法那条线（r4–r6）：只有 r6 命中 3060，总输入 9300，省 ¥0.002754；
    追加链 r1–r3：命中 6400，总输入 9900，省 ¥0.00576。前者命中率 98.7% 的单行，
    整条线省的钱反而比追加链少一半。【命中率高 ≠ 省钱多】。
  · ② 省的钱 = hit × 单价 × (1 − 0.1)；命中率 = hit / prompt（分母是输入，不是 hit+miss）。
  · ③ 放「总输入 token」与「省下的绝对金额（¥）」两个数；比例只做辅助，且必须带分母。
"""


def _show_questions() -> None:
    print(QUESTIONS)
    print("-" * 68)
    print(QUESTIONS_HINT)


# ---------------------------------------------------------------
# main
# ---------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="W9 Day4 · 缓存实证（默认零成本）")
    ap.add_argument("--demo", action="store_true", help="打印两套表（本地假数据）")
    ap.add_argument(
        "--real", action="store_true", help="真实调用（花钱，先 --limit 1）"
    )
    ap.add_argument(
        "--limit", type=int, default=3, help="--real 时发几次请求（默认 3）"
    )
    ap.add_argument("--questions", action="store_true", help="打印文末 3 题与判分要点")
    args = ap.parse_args()

    if args.questions:
        _show_questions()
        return 0
    if args.real:
        if args.limit < 1:
            print("--limit 至少 1")
            return 2
        return _run_real(args.limit)
    if args.demo:
        return _demo()
    return _run_checks()


if __name__ == "__main__":
    sys.exit(main())
