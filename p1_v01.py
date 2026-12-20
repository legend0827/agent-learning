"""W9 Day6（12-05 周六）· 项目 1 v0.1：把 42 篇 md 变成能对话的知识库

v0.1 的范围（写死，别扩）：
    能读你自己的 md，问一句话，它自己去查、回来给一个【带文件路径引用】的答案。
    不做 embedding、不做向量库、不做切分 —— 那些是 v0.5（W12）的事。
    今天要证明的只有一件事：这一局在 64000 的窗口里跑得住，而且装不下时会说话。

为什么 v0.1 的难点是「md 塞不进窗口」：
    /Users/kevin/WorkBuddy/AI学习 下 40 多篇 md，全量约 30 万 token。
    一次性塞进去 = 第一轮就 400。所以 v0.1 的形状只能是：
        索引进窗口（40 多行，约 2 千 token）＋ 全文留在磁盘上，模型用工具按需取。
    这不是「优化」，这是唯一能跑起来的形状 —— 和 W9 Day5 的结论同源。

它调用的全是你自己写过的零件（硬依赖，缺一个就不许跑）：
    W9 Day1  T1 trim_history / T2 externalize_tool_result  —— 免费的裁剪与外置
    W9 Day3  M2 compose_context                            —— 逐级重量 + 失败回退
    W7       FakeModel / make_reply / tc / classify_turn / safe_parse_args
    W8       extract_calls / detect_all                    —— 六类失败判定器
    W5       estimate_* / cost_of / 单价常量

三种跑法：
    .venv/bin/python p1_v01.py                  # 自检（零成本、不联网）
    .venv/bin/python p1_v01.py --demo           # 三张表：索引 / 一局 trace / 30 轮预测（零成本）
    .venv/bin/python p1_v01.py --real --limit 1  # 真跑一局（约 ¥0.01）
    .venv/bin/python p1_v01.py --real --limit 5  # 同一会话连问 5 轮（约 ¥0.03）—— 先跑这个
    .venv/bin/python p1_v01.py --real --limit 30 # 30 轮（约 ¥0.15–0.30，见文末成本表）
    .venv/bin/python p1_v01.py --questions       # 只看文末 3 道验收题

三个 TODO（P1 / P2 / P3 必修，P4 加分）：
    P1 scan_notes     建索引：40 篇 md 各多少字符、多少 token、哪几篇大到不许进窗口
    P2 plan_session   排座位：索引进窗口、全文留磁盘；装不下要说，不许悄悄超
    P3 run_session    跑一局：循环 + 每轮过守卫 + 记账 + 工具结果外置 + 两把尺子
    P4 attach_judges  把真实一局接上 W8 判定器（补形状，不改判定规则）

一条纪律：不许把答案写在注释里。卡住了看 --demo 的输出，别去翻昨天的骨架抄。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import unicodedata
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import httpx
from dotenv import load_dotenv

from w5_budget_skeleton import (
    API_URL,
    MODEL,
    PRICE_IN_PER_M,
    PRICE_OUT_PER_M,
    cost_of,
    estimate_messages_tokens,
    estimate_text_tokens,
)
from w7_loop_skeleton import (
    FakeModel,
    classify_turn,
    make_reply,
    safe_parse_args,
    tc,
)
from w8_failmodes_skeleton import detect_all, extract_calls
from w9_compose_skeleton import compose_context
from w9_context_skeleton import TOOL_RESULT_LIMIT, externalize_tool_result

load_dotenv()

# ===============================================================
# 常量：全部写死，方便断言
# ===============================================================

#: demo 语料（自检与 --demo 用；build_demo_corpus() 会在运行时建）
DEMO_CORPUS = Path("data/p1_notes")

#: 真实语料（你的资料目录）。只读，不会写任何东西进去。
REAL_CORPUS = Path("/Users/kevin/WorkBuddy/AI学习")

#: 窗口预算与给输出留的座位。usable = 64000 - 2000 = 62000
BUDGET_TOKENS = 64_000
RESERVE_TOKENS = 2_000

#: 单篇超过这么多字符就标 too_big（不许全文进窗口，只能靠工具取）
MAX_FILE_CHARS = 20_000

#: 工具结果超过这么多字符就外置（走 T2）
#: W10 调过：server 的 search 现在会给 read_hint（start_line + max_lines=30），
#: 模型常顺着 hint 读 60–80 行（约 3700 字符）。原来 2000 的阈值会把表格切在
#: 预览之外 —— 它读到了答案所在段，却只看见标题和表头。8000 约等于 200 行，
#: 正好覆盖 read_note 的默认范围，小文件可以整篇读完不外置。
TOOL_RESULT_CHARS = 8_000

#: 一局最多几次请求（数请求，不数工具）
MAX_TURNS = 12

#: 保最近几轮原文（喂给 compose_context）
KEEP_RECENT = 3

#: 外置文件写到这里（相对运行目录，幂等；gitignore 已覆盖）
EXTERNAL_DIR = Path("data/p1_spill")

#: 索引块里一行的形状。断言会用到这个格式的三个部分
INDEX_LINE = "{rel} | {chars} 字符 | {title}"

#: 长文档里那句「只在正文里出现」的哨兵。
#: P2 的断言靠它：索引进窗口了，句子不许跟着进来。
LONG_SENTINEL = "eligible = usable − reserve 是这一节唯一的分母"

#: P2 的 system：五段式（角色 / 任务 / 工具 / 边界 / 输出格式）。
#: 边界写成「引用不存在的路径就算错」这种【外部可观察】的形式 ——
#: 「不要瞎编」没法验收，而 citations 是否都在索引里可以用代码逐条比对（P3 第 9 条）。
SYSTEM_P1 = (
    "# 角色\n"
    "你是这个本地 md 知识库的检索问答助手，只服务于这一个目录里的内容。\n\n"
    "# 任务\n"
    "回答用户的问题，并且只依据知识库笔记里的内容作答。\n\n"
    "# 工具\n"
    "窗口里只有索引（相对路径 / 字符数 / 标题），正文一律不在窗口内。"
    "需要内容时：先用 search_notes 按正则定位，再用 read_note 读那一一篇；"
    "不确定有哪些文件时才用 list_notes。不要凭索引里的标题推断正文写了什么。\n\n"
    "# 边界\n"
    "1. 只依据笔记正文作答；笔记里没有就明确回答「笔记里没有这个问题的答案」，不许补常识。\n"
    "2. 每个结论后面必须给出来源的相对路径（与索引里一字不差）；"
    "引用了索引里不存在的路径，本局直接判错。\n"
    "3. 没读过正文就不许给结论；只搜不读同样算没依据。\n\n"
    "# 输出格式\n"
    "三段，顺序固定：\n"
    "① 结论：直接回答问题，不超过 3 句。\n"
    "② 引用：逐条列出依据的相对路径，每条后面写它支撑了哪一句。\n"
    "③ 置信：一句话说明依据强度（原文直接写明 / 由多处拼出 / 只找到间接说法）。\n"
)


# ===============================================================
# 给好的部分 1：真实调用（带 tools）
# ===============================================================


def call_model(
    messages: list[dict],
    tools: list[dict] | None = None,
    max_tokens: int = 512,
) -> dict:
    """真实调用，返回形状与 W7 的 make_reply 完全一致。已给好，别改。

    与 W5 的 call_llm 有两处差别，都是 v0.1 必须的：
        1. 要带上 tools（否则模型永远不知道有工具）
        2. 要把 finish_reason 带回来（truncated / max_turns 的判定靠它）

    thinking 关掉：开了之后 temperature 不生效，而且带 tools 时
    reasoning_content 必须完整回传，v0.1 还没做这件事。
    """
    payload: dict = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "thinking": {"type": "disabled"},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    with httpx.Client(timeout=90) as client:
        resp = client.post(
            API_URL,
            headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
    choice = data["choices"][0]
    message = choice.get("message") or {}
    usage = data.get("usage") or {}
    return {
        "message": {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": message.get("tool_calls") or None,
        },
        "finish_reason": choice.get("finish_reason"),
        "usage": {
            "in": usage.get("prompt_tokens", 0),
            "out": usage.get("completion_tokens", 0),
        },
        "raw_usage": usage,
    }


def money(prompt_tokens: int, out_tokens: int, cache_hit_tokens: int = 0) -> dict:
    """一次请求的钱（元）。单价快照在 W5 里，改动权不在你手里。已给好。"""
    if PRICE_IN_PER_M is None or PRICE_OUT_PER_M is None:
        raise RuntimeError("单价常量是 None —— 去 W5 抄一次当期价格再跑")
    return cost_of(
        prompt_tokens,
        out_tokens,
        PRICE_IN_PER_M,
        PRICE_OUT_PER_M,
        cache_hit_tokens,
    )


_CITE_RE = re.compile(
    r"[0-9A-Za-z\u4e00-\u9fff][0-9A-Za-z\u4e00-\u9fff_.\-/]*\.md", re.I
)


def find_citations(answer: str, known: list[str]) -> list[str]:
    """从答复里抓 .md 路径，去重保序。已给好，别改。

    两步：
        1. 抓「不含空格」的路径（覆盖绝大多数）
        2. 库里那几个文件名带空格的，按字面再兜一次
    已知限制：库里没有、又带空格的路径抓不到。v0.1 接受这个限制 ——
    真实项目里文件名带空格本身就该在入库时挡掉。
    """
    found = _CITE_RE.findall(answer or "")
    for rel in known:
        if " " in rel and rel in (answer or ""):
            found.append(rel)
    out: list[str] = []
    for item in found:
        if item not in out:
            out.append(item)
    return out


# ===============================================================
# 给好的部分 2：三个工具的真实实现
# ===============================================================

#: 知识库根目录（--real 或 --demo 会覆盖它）
_CORPUS_ROOT = DEMO_CORPUS


def _is_hidden(rel: Path) -> bool:
    """路径里任何一段以 . 开头，或者落在 __pycache__ 里 —— 都不算笔记。"""
    for part in rel.parts:
        if part.startswith(".") or part == "__pycache__":
            return True
    return False


def walk_md(root: Path) -> list[str]:
    """列出 root 下所有 .md 的相对路径（POSIX 风格），升序。已给好。"""
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"语料目录不存在或不是目录：{root}")
    found: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".md":
            continue
        rel = path.relative_to(root)
        if _is_hidden(rel):
            continue
        found.append(rel.as_posix())
    return sorted(found)


def _resolve_inside(root: Path, rel: str) -> Path:
    """把相对路径落到 root 里面。越界就 ValueError（不是 return None）。已给好。

    用 is_relative_to 判段边界，不用 str.startswith：
    /tmp/ws-evil 的字符串前缀是 /tmp/ws，但它不是 /tmp/ws 的子目录。
    """
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("rel 必须是非空字符串")
    root_abs = Path(root).resolve()
    target = (root_abs / rel.strip().replace("\\", "/")).resolve()
    if target == root_abs or not target.is_relative_to(root_abs):
        raise ValueError(f"路径越界：{rel!r} 不在 {root_abs} 里面")
    return target


def tool_list_notes(root: Path) -> str:
    """工具 list_notes 的实现。已给好。"""
    try:
        rels = walk_md(root)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
    if not rels:
        return json.dumps({"ok": True, "count": 0, "notes": []}, ensure_ascii=False)
    return json.dumps(
        {"ok": True, "count": len(rels), "notes": rels}, ensure_ascii=False
    )


def tool_read_note(
    root: Path,
    rel: str,
    start_line: int = 1,
    max_lines: int = 400,
) -> str:
    """按行范围读一篇笔记。

    为什么要行范围：52215 字符的文件只给前 20000，目标在 1096 行之后，
    模型永远读不到；而 search_notes 已经给了行号，它应该能直接跳过去。
    """
    path = Path(root) / rel
    if not path.is_file():
        if rel.startswith("tool_call_"):
            return json.dumps(
                {
                    "ok": False,
                    "error": f"{rel} 是外置的工具结果，不是笔记。要它请用 read_spill（如有）或重新 search_notes 定位原文。",
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {"ok": False, "error": f"没有这个文件：{rel}"}, ensure_ascii=False
        )
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return json.dumps({"ok": False, "error": f"读失败：{exc}"}, ensure_ascii=False)

    total = len(lines)
    start = max(1, min(int(start_line), total))
    end = min(total, start + int(max_lines) - 1)
    body = "\n".join(f"{i:>5} | {lines[i - 1]}" for i in range(start, end + 1))
    return json.dumps(
        {
            "ok": True,
            "rel": rel,
            "total_lines": total,
            "range": [start, end],
            "body": body,
        },
        ensure_ascii=False,
    )


CONTEXT_HITS = 5  # 只对前 5 条命中附带原文
CONTEXT_LINES = 3  # 附几行


def _is_structural(line: str) -> bool:
    """这一行是不是「结构行」——标题或表格行。

    为什么只给这两类补原文：它们是「指路牌」，本身不含答案。
    普通正文行命中了就直接能用，不必再附 3 行把结果撑大。
    """
    s = line.lstrip()
    return s.startswith("#") or s.startswith("|")


def _split_terms(pattern: str) -> list[str]:
    """把一个长 pattern 拆成 2 字以上的关键词。中文问句整串基本不会出现在正文里。"""
    parts = re.split(r"""[\s，。；：、！？,.;:!?（）()「」【】"'“”]+""", pattern)
    return [p for p in parts if len(p) >= 2]


def tool_search_notes(root: Path, pattern: str, max_hits: int = 20) -> str:
    """工具 search_notes 的实现。

    两条比「逐行 re.search」多出来的事：
      1. 结构行（标题 / 表格行）命中时附带其后 3 行原文 → 模型看得到正文长什么样
      2. 0 命中时按关键词拆开重搜，并把用什么词搜到的写进 matched_by
    """
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        return json.dumps(
            {"ok": False, "error": f"正则写错了：{exc}"}, ensure_ascii=False
        )

    def scan(rx: re.Pattern) -> list[dict]:
        found: list[dict] = []
        for rel in walk_md(root):
            path = Path(root) / rel
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            lines = text.splitlines()
            for offset, line in enumerate(lines):
                if not rx.search(line):
                    continue
                lineno = offset + 1
                hit = {"rel": rel, "line": lineno, "text": line.strip()[:120]}
                hit["read_hint"] = (
                    f"read_note(rel={rel}, start_line={max(1, lineno - 2)})"
                )
                if len(found) < CONTEXT_HITS and _is_structural(line):
                    after = [
                        l.strip()[:120]
                        for l in lines[offset + 1 : offset + 1 + CONTEXT_LINES]
                        if l.strip()
                    ]
                    if after:
                        hit["after"] = after
                found.append(hit)
                if len(found) >= max_hits:
                    return found
        return found

    hits = scan(regex)
    if hits:
        return json.dumps(
            {
                "ok": True,
                "hits": hits,
                "truncated": False,
                "next": (
                    "命中行前面是文件路径和行号。不要 read_note 整篇——"
                    "大文件（5 万字符以上）会被截断到前 20000，目标段常常读不到。"
                    "下一步用命中条里的 read_hint（read_note + start_line）只读那一段。"
                ),
            },
            ensure_ascii=False,
        )

    # ---- 0 命中：按关键词重搜 ----
    terms = _split_terms(pattern)
    merged: list[dict] = []
    used: list[str] = []
    for term in terms:
        try:
            rx = re.compile(term, re.IGNORECASE)
        except re.error:
            continue
        got = scan(rx)
        if not got:
            continue
        used.append(term)
        for hit in got:
            merged.append({**hit, "matched_by": term})
            if len(merged) >= max_hits:
                break
        if len(merged) >= max_hits:
            break

    if merged:
        return json.dumps(
            {
                "ok": True,
                "hits": merged,
                "truncated": False,
                "fallback": "整串 0 命中，已按关键词重搜",
                "terms": used,
                "next": (
                    "这几条是按关键词重搜到的。下一步用命中条的 read_hint "
                    "读那一段（不要读整篇），再答题。"
                ),
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "ok": True,
            "hits": [],
            "truncated": False,
            "next": (
                "整串和拆词都没有命中。下一步不要继续换说法搜："
                "先 list_notes 看 68 个文件名，按标题挑 1 篇 read_note；"
                "或换 2–3 个字的同义词（比如「膨胀」而不是「膨胀源」）。"
            ),
        },
        ensure_ascii=False,
    )


def execute_note_tool(name: str, args: dict, root: Path) -> str:
    """按名字分发工具。已给好：未知工具、参数缺失都给一个【结果】，不抛。"""
    if name == "list_notes":
        return tool_list_notes(root)
    if name == "read_note":
        rel = args.get("rel")
        if not isinstance(rel, str) or not rel.strip():
            return json.dumps(
                {"ok": False, "error": "read_note 需要 rel（相对路径字符串）"},
                ensure_ascii=False,
            )
        # start_line / max_lines 必须接下去：模型要的是「第 1139 行那一段」，
        # 这里漏传，工具就永远从第 1 行开始给 —— 看起来读了 4 次，其实每次都读错地方。
        try:
            start = int(args.get("start_line") or 1)
            span = int(args.get("max_lines") or 400)
        except (TypeError, ValueError):
            start, span = 1, 400
        return tool_read_note(root, rel, start_line=start, max_lines=span)
    if name == "search_notes":
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            return json.dumps(
                {"ok": False, "error": "search_notes 需要 pattern（正则字符串）"},
                ensure_ascii=False,
            )
        return tool_search_notes(root, pattern)
    return json.dumps(
        {
            "ok": False,
            "error": f"没有这个工具：{name}（只有 list_notes / read_note / search_notes）",
        },
        ensure_ascii=False,
    )


# ===============================================================
# 给好的部分 3：tools schema（描述是判据，不是简介 —— W6 那一课）
# ===============================================================

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_notes",
            "description": (
                "列出知识库里所有笔记的相对路径。"
                "当你不知道有哪些笔记、或用户的问题没有指明文件时，必须先调它。"
                "不要用它回答内容问题 —— 它只给路径，不给正文。"
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": (
                "在全部笔记里按正则搜索，返回命中的文件、行号、该行前 120 字符。"
                "当你不确定某个说法在哪篇、或需要精确数字/字段名时，先用它定位。"
                "不要用 read_note 逐个文件盲读 —— 先搜再读，是对预算负责。"
                "另外：命中标题或表格行时，会附带其后 3 行原文（字段 after），"
                "看到 after 就不用再搜同一处了 —— 直接 read_note 读该文件。"
                "命中条里的 read_hint 就是下一步该发的调用（read_note + start_line），"
                "直接照抄即可；不要 read_note 整篇——大文件会被截断。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Python 正则，忽略大小写。中文直接写中文即可。",
                    }
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_note",
            "description": (
                "读一篇笔记的正文（超过 20000 字符会被截断并注明）。"
                "只在你已经通过 search_notes 或 list_notes 确定要读哪一篇之后调用。"
                "不要用它一次读很多篇 —— 每一篇都会永久留在历史里。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rel": {
                        "type": "string",
                        "description": "笔记的相对路径，必须与 list_notes 返回的一字不差。",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "从第几行开始读（1-based）。search_notes 返回的 line 直接填这里，减 2 留点上下文。",
                    },
                    "max_lines": {
                        "type": "integer",
                        "description": "最多读多少行，默认 400。够看一个表格或一节正文。",
                    },
                },
                "required": ["rel"],
            },
        },
    },
]

#: v0.1 声称「答内容问题必须搜过」。判定器拿它抓 lucky_pass（产物对但方法不可复制）
REQUIRED_TOOLS = ["search_notes"]


# ===============================================================
# 给好的部分 4：demo 语料（运行时建，幂等；路径必须在运行目录里真实存在）
# ===============================================================


def build_demo_corpus(root: Path = DEMO_CORPUS) -> Path:
    """造一份小语料，覆盖 v0.1 必须处理的五种情况。已给好，别改。

    01-索引.md            正常短文，有 # 标题
    02-向量检索.md        正常中等文，无标题（用文件名当标题）
    03-长文档-窗口实验.md  45000+ 字符 —— 塞不进窗口的那篇，正文里有 LONG_SENTINEL
    04-空笔记.md          0 字符（边界：chars=0 不能崩）
    05-文件名 含空格.md    路径里有空格（边界：引用要能对上）
    07-坏编码.md          非 UTF-8 字节（边界：读失败要说，不许悄悄丢）
    .workbuddy/缓存.md    隐藏目录（不许进知识库）
    __pycache__/x.md      工具目录（不许进知识库）
    notes.txt             非 md（不许进知识库）
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    (root / "01-索引.md").write_text(
        "# 索引\n\n这是知识库的目录页。共 5 篇笔记。\n\n"
        "- 向量检索：见 02\n- 窗口实验：见 03\n",
        encoding="utf-8",
    )
    (root / "02-向量检索.md").write_text(
        "向量检索把每段文本压成一个高维向量，用余弦相似度找最近的邻居。\n"
        "它解决的是「意思相近但用词不同」的问题；代价是要先把全库切分并建索引。\n"
        "v0.1 不做它 —— v0.1 只证明「带得动上下文」，检索是 v0.5 的事。\n" * 12,
        encoding="utf-8",
    )

    para = (
        "第 {n} 段：窗口预算这件事，先算分母再谈压缩。\n"
        "分母 = budget − reserve；reserve 至少要覆盖本轮输出上限与一次最大工具返回。\n"
        "如果分母算错，压多少次都是同一个 impossible，看起来像压缩函数坏了。\n"
        "{sentinel}\n"
    )
    body = ["# 长文档：窗口实验\n"]
    for i in range(1, 401):
        body.append(
            para.format(
                n=i,
                sentinel=LONG_SENTINEL
                if i == 200
                else "这一段只是填充，用来把文件撑大。",
            )
        )
    (root / "03-长文档-窗口实验.md").write_text("".join(body), encoding="utf-8")

    (root / "04-空笔记.md").write_text("", encoding="utf-8")
    (root / "05-文件名 含空格.md").write_text(
        "# 带空格的文件名\n\n引用这种文件时，路径里的空格必须原样保留。\n",
        encoding="utf-8",
    )
    (root / "07-坏编码.md").write_bytes(
        b"# \xff\xfe \x80\x81 \xe4\xbd\xa0\xe5\xa5\xbd not utf8\n"
    )

    hidden = root / ".workbuddy"
    hidden.mkdir(exist_ok=True)
    (hidden / "缓存.md").write_text("这是工具缓存，不该进知识库。\n", encoding="utf-8")
    cache = root / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "x.md").write_text("这也是工具目录。\n", encoding="utf-8")
    (root / "notes.txt").write_text("不是 md，不该进知识库。\n", encoding="utf-8")
    return root


# ===============================================================
# P1 · scan_notes —— 建索引
# ===============================================================


def scan_notes(root: Path) -> dict:
    """TODO P1：把语料目录扫成一份索引。

    返回 {"notes": [...], "skipped": [...]}，两个键都要有，哪怕一个是空列表。

    notes 里每篇固定【五个键】，多一个少一个都算没按契约写：
        {"rel": str,      # 相对 root 的 POSIX 路径，如 "02-向量检索.md"
         "title": str,    # 第一行 `# xxx` 的标题；没有就用文件名（不含 .md）
         "chars": int,    # len(正文)，不是字节数
         "tokens": int,   # estimate_text_tokens(正文)
         "too_big": bool} # chars > MAX_FILE_CHARS

    skipped 里每条：{"rel": str, "reason": str}

    九条契约：
        1. 只收 .md（后缀大小写不敏感）；遍历用 walk_md，它已经处理了隐藏目录
        2. notes 按 rel 升序 —— 顺序稳定是缓存前缀能命中的前提（W9 §2.6）
        3. title 取第一行形如 `# 标题` 的；全篇没有就退回 path.stem
        4. chars / tokens 都按【正文全文】算，不许按截断后的算
        5. too_big 只在 chars > MAX_FILE_CHARS 时为 True
        6. 读失败（UnicodeDecodeError / OSError）→ 进 skipped，reason 写清是哪一种；
           不许崩，也不许悄悄消失 —— 「失败要说」是 W8 那条线的延续
        7. root 不存在或不是目录 → ValueError（walk_md 已经替你抛了，别用 except 吞掉）
        8. 空目录 → {"notes": [], "skipped": []}，不许返回 None
        9. 纯函数：不改任何入参；同一份语料跑两次结果逐字段相同

    提示（不是答案）：读文件时 errors 参数怎么给，决定了「坏编码」是进 skipped 还是被替换成乱码。
    如果你用 errors="replace"，07 号文件会伪装成正常文件进 notes —— 那就是静默失败。
    """
    notes: list[dict] = []
    skipped: list[dict] = []

    # walk_md 已经做了三件事：只收 .md、跳过隐藏目录与 __pycache__、按 rel 升序。
    # 这里直接沿用它的顺序，不重排 —— 契约 2 要的是「稳定顺序」，
    # 索引块一旦每轮顺序变一下，前缀就变了，缓存永远命不中（W9 Day4 那条结论）。
    for rel in walk_md(root):
        path = Path(root) / rel
        try:
            # 故意不写 errors="replace"：那样坏编码会被替换成 U+FFFD 混进 notes，
            # 模型会当真引用它 —— 索引里多一条假内容，比少一条真内容更贵。
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            # 分开记两类失败：坏编码是「这份语料的问题」，OSError 是「这台机器的问题」，
            # 事后看 skipped 就知道该去修文件还是修权限。
            skipped.append({"rel": rel, "reason": f"不是合法 UTF-8，读失败：{exc}"})
            continue
        except OSError as exc:
            skipped.append(
                {"rel": rel, "reason": f"读文件失败（{type(exc).__name__}）：{exc}"}
            )
            continue

        # 标题：取全篇第一条形如 `# xxx` 的行；一条都没有才退回文件名（不含 .md）。
        # 用 startswith("# ") 而不是 lstrip("#")：后者会把 "### 三级标题" 的空格也吃掉，
        # 还会把 "##" 这种没有正文的行当成合法标题。
        title = Path(rel).stem
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                break

        chars = len(text)  # 字符数，不是字节数：中文 UTF-8 一字三字节，按字节算虚高三倍
        notes.append(
            {
                "rel": rel,
                "title": title,
                "chars": chars,
                # tokens 按【全文】估，不能按截断后的正文估：
                # too_big 那篇全文 4.5 万字符，按 2 万估会以为「还能塞进窗口」，判断就错了
                "tokens": estimate_text_tokens(text),
                "too_big": chars > MAX_FILE_CHARS,
            }
        )

    # 两个键恒在：空目录也要返回 {"notes": [], "skipped": []}，
    # 让调用方永远不必写 got.get("notes") or []（契约 8）。
    return {"notes": notes, "skipped": skipped}


# ===============================================================
# P2 · plan_session —— 排座位（索引进窗口，全文留磁盘）
# ===============================================================


def plan_session(
    question: str,
    notes: list[dict],
    *,
    budget_tokens: int = BUDGET_TOKENS,
    reserve_tokens: int = RESERVE_TOKENS,
) -> dict:
    """TODO P2：决定这一局的初始 messages，以及哪些笔记的索引进得来。

    返回固定六个键：
        {"system": str,
         "messages": list[dict],   # [system, user]，长度恒为 2
         "packed": list[str],      # 进索引的 rel，顺序与 messages 里的行序一致
         "dropped": list[str],     # 没进索引的 rel
         "est_tokens": int,        # estimate_messages_tokens(messages)
         "usable": int}            # budget_tokens - reserve_tokens

    七条契约：
        1. usable = budget − reserve（先算出来再用，别在 if 里现算两次）
        2. system 用五段式写，至少要含四件事：
             角色 / 任务 / 边界（只依据笔记、找不到就说没有、必须给 rel 引用）/
             输出格式（结论 + 引用路径 + 一句置信说明）
           边界必须【可被外部观察】——「不要瞎编」不可观察，「引用不存在的路径就算错」可以
        3. user 消息 = 用户问题 + 一段索引块。索引块每篇一行，格式用 INDEX_LINE
           （rel | chars 字符 | title）。
           ⚠️ 正文一个字都不许进来 —— 这是 v0.1 的核心判断，也是检查器第一条断言
        4. 若 est_tokens > usable：按 chars 【从大到小】逐篇移出索引（先丢最大的），
           每移一篇重新估算，直到装得下；移出去的进 dropped
        5. 全丢光（索引块为空）仍 > usable → ValueError，message 里必须有 usable 与 est 两个数
        6. 记账完整：len(packed) + len(dropped) == len(notes)，两边不相交，合起来等于全集
        7. 纯函数：不许改入参 notes 里任何一个 dict

    为什么按 chars 从大到小丢，而不是按相关性：
        v0.1 没有检索，算不出相关性。丢掉最大的那篇是唯一「有依据且可复现」的规则；
        等 v0.5 有了检索，这条才让位给「相关性排序」。现在不做，是为了不假装自己有判断力。
    """
    # 契约 1：先算出 usable 再用。写两遍 budget − reserve 的话，将来改一处漏一处，
    # 「决策用的分母」和「报出去的分母」就不是同一个数了（W9 Day5 分母算错那个病）。
    usable = budget_tokens - reserve_tokens

    # 只读入参建两张表，绝不改 notes 里的任何 dict（契约 7）。
    by_rel = {n["rel"]: n for n in notes}
    packed = [n["rel"] for n in notes]  # 进索引的顺序 = notes 顺序，稳定 → 前缀稳定
    dropped: list[str] = []

    # 出局顺序单独排：chars 从大到小，同字符数按 rel 兜底（保证可复现，不依赖 dict 顺序）
    drop_order = [
        n["rel"] for n in sorted(notes, key=lambda n: (-int(n["chars"]), str(n["rel"])))
    ]

    def build(rels: list[str]) -> list[dict]:
        """拼 [system, user]。索引块只有 rel/chars/title，正文一个字都不取（契约 3）。"""
        if rels:
            lines = [
                INDEX_LINE.format(
                    rel=rel, chars=by_rel[rel]["chars"], title=by_rel[rel]["title"]
                )
                for rel in rels
            ]
            index_block = "\n".join(f"- {line}" for line in lines)
        else:
            # 全丢光也要留一行说明：否则 user 变成「问题 + 空标题」，
            # 模型会以为库里没东西，直接答「笔记里没有」——那是个假阴性。
            index_block = "- （索引为空：本轮没有任何笔记可用）"

        user_content = (
            f"问题：{question}\n\n"
            "【知识库索引】以下只有相对路径、字符数与标题，正文一个字都没进窗口。\n"
            "要内容请先用 search_notes 定位，再用 read_note 读那一篇。\n"
            f"{index_block}\n"
        )
        return [
            {"role": "system", "content": SYSTEM_P1},
            {"role": "user", "content": user_content},
        ]

    while True:
        messages = build(packed)
        est_tokens = estimate_messages_tokens(messages)
        if est_tokens <= usable:
            break
        if not packed:
            # 契约 5：连 system + 问题都装不下，这不是「丢几篇」能解决的。
            # 报出 usable 与 est 两个数，让调用方知道自己把预算设成了什么。
            raise ValueError(
                f"索引全部移出后仍装不下：usable={usable}（budget {budget_tokens} − "
                f"reserve {reserve_tokens}），而 system + 问题本身就要 {est_tokens} token"
            )
        victim = drop_order.pop(0)
        packed.remove(victim)  # remove 而不是重建：packed 顺序仍跟随 notes 顺序
        dropped.append(victim)

    return {
        "system": SYSTEM_P1,
        "messages": messages,
        "packed": packed,
        "dropped": dropped,
        "est_tokens": est_tokens,
        "usable": usable,
    }


# ===============================================================
# P3 · run_session —— 跑一局
# ===============================================================


def run_session(
    question: str,
    *,
    model: Callable[[list[dict]], dict],
    notes: list[dict],
    history: list[dict] | None = None,
    system: str | None = None,
    corpus_root: Path | None = None,
    budget_tokens: int = BUDGET_TOKENS,
    reserve_tokens: int = RESERVE_TOKENS,
    max_turns: int = MAX_TURNS,
    threshold_chars: int = TOOL_RESULT_CHARS,
    out_dir: Path = EXTERNAL_DIR,
    keep_recent: int = KEEP_RECENT,
    executor: Callable[[str, dict], str] | None = None,
) -> dict:
    """TODO P3：跑一局，返回固定九个键。

        {"answer": str,                 # 模型的最终答复（没答完就是 ""）
         "citations": list[str],        # 从 answer 里抓到的 .md 相对路径，去重保序
         "messages": list[dict],        # 完整 messages（含 system、含被裁剪后的历史）
         "turns": int,                  # 发了几次请求（数请求，不数工具）
         "tool_calls": int,             # 执行了几条工具调用
         "ledger": {"requests": int, "in": int, "out": int},
         "context_events": list[dict],  # 每次守卫的动作，来自 compose_context 的 report
         "stop_reason": str,            # 见下面第 6 条，只许这六个值
         "task_ok": bool}               # 见第 7 条

    十条契约（每条都有断言；写的时候对着查）：

    一、开局
        1. 先调 plan_session 拿 planned；若给了 history（上一局的 messages），
           拼成：[planned.system] + [history 里所有非 system 消息] + [planned.user]
           —— 顺序错会让裁剪标记跑到 system 前面，模型看到的第一条就不是规则了

    二、每轮请求前先过守卫
        2. 调 compose_context(messages, budget_tokens=..., reserve_tokens=...,
           keep_recent_turns=keep_recent, threshold_chars=threshold_chars,
           out_dir=out_dir, compact_fn=None)
           ① 拿【返回的 messages】继续往下跑（它是新对象，不接着用等于那一级的收益丢了）
           ② 把返回的 report 记进 context_events（每条加一个 "turn" 字段）
           v0.1 明确不做压缩（compact_fn=None）：装不下就停，别偷偷压一个残的
        3. report["final"] == "impossible" → stop_reason = "context_overflow"，
           【立刻返回，不许发这次请求】。这条是最容易写反的：
           先发再判，请求已经花了钱，而且 400 已经在路上

    三、请求与工具
        4. turns 每发一次请求 +1；用 classify_turn（W7 的）判这一轮是什么：
           truncated → stop_reason="truncated" 并结束；tool_calls → 继续；stop → 收尾
        5. 每条 tool_call 必须【原样】追加一条 tool 消息：id 一致、顺序一致、一条都不能少。
           以下四种都要给结果，不许跳过、不许让异常穿透：
               · arguments 不是合法 JSON / 不是对象 → content 写 {"ok": false, "error": ...}
               · 工具名不存在 → 同上（用 execute_note_tool，它已经处理）
               · 工具执行抛异常 → 同上，error 里带异常类型
               · 工具结果超过 threshold_chars → 先过 externalize_tool_result，
                 messages 里放引用文本，path 记进 context_events（stage="externalize"）
        6. stop_reason 只许这六个值：
           "stop" / "max_turns" / "truncated" / "context_overflow" / "model_error" / "no_answer"
           · 模型调用抛异常（网络、429、鉴权）→ "model_error"，异常不许穿透
           · 跑满 max_turns 还没 stop → "max_turns"
           · stop 但 content 是空 / 只有空白 → "no_answer"（stop 不等于答出来了）

    四、记账与判分
        7. ledger 只加 usage 里真实的 in / out（不许用估算代替）；
           ledger["requests"] == turns
        8. citations：用已给好的 find_citations(answer, [n["rel"] for n in notes])，别手写 split
        9. task_ok = answer 非空 且 citations 非空 且【每一个 citation 都真实存在于 notes】
           且【每一个 citation 都真的读过】（audit_grounding 的 ungrounded 为空）
           —— 少第二项，模型编一个不存在的路径也会被判成功，那正是 v0.1 最该拦的失败；
              少第四项，模型「搜到过名字、没打开正文」也会被判成功。
              「存在」≠「有据」（W9 Q21）：索引里确有这篇，不等于这一局读过它。
              前三项 v0.1 第一天就写了；第四项是接 audit_grounding 时补的
              （`text_results_ok=True` 让它认得出 MCP 回的是纯文本，不是坏 JSON）。
       10. 纯函数：不许改入参 notes / history（compose_context 里面已经深拷贝，但你的拼接也得拷）

    成本提醒：一局（8 轮上限）约 ¥0.008–0.02；`--limit 5` 约 ¥0.03；30 轮约 ¥0.15–0.30。
    """
    root = _CORPUS_ROOT if corpus_root is None else corpus_root
    known = [n["rel"] for n in notes]

    # ---- 一、开局（契约 1）----
    planned = plan_session(
        question,
        notes,
        budget_tokens=budget_tokens,
        reserve_tokens=reserve_tokens,
    )
    if system is not None:
        # 换在拼 history 之前：history 分支复制的是 planned["messages"][0]，
        # 拼完再换的话换不到那份副本，旧 SYSTEM_P1 还顶在第一位。
        planned["messages"][0]["content"] = system
    if history:
        # 丢掉历史里的 system：规则只能有一套，旧 system 顶在前面等于两套规则打架。
        # 顺序写死 system → 旧轮次 → 本轮 user：裁剪的标记是插在 messages[1] 的，
        # 本轮问题排最后，模型看到的顺序才是「规则 → 历史 → 新问题」。
        prior = [deepcopy(m) for m in history if m.get("role") != "system"]
        messages = (
            [deepcopy(planned["messages"][0])]
            + prior
            + [deepcopy(planned["messages"][1])]
        )
    else:
        messages = deepcopy(planned["messages"])

    answer = ""
    turns = 0
    n_tool_calls = 0
    ledger = {"requests": 0, "in": 0, "out": 0}
    context_events: list[dict] = []
    stop_reason = "no_answer"  # 循环一次没跑完时的兜底，绝不落到六个值以外

    for turn in range(1, max_turns + 1):
        # ---- 二、每轮请求前先过守卫（契约 2）----
        guarded, report = compose_context(
            messages,
            budget_tokens=budget_tokens,
            reserve_tokens=reserve_tokens,
            keep_recent_turns=keep_recent,
            threshold_chars=threshold_chars,
            out_dir=out_dir,
            compact_fn=None,  # v0.1 明确不压缩：装不下就停，不用一个残版本糊过去
        )
        # 必须用返回的那一份继续跑：它是新对象，接着用旧的等于这一级的收益全丢
        messages = guarded
        for action in report.get("actions") or []:
            event = dict(action)
            event["turn"] = turn  # 不带轮号就看不出「第几轮开始裁」
            context_events.append(event)

        if report.get("final") == "impossible":
            # 契约 3：先判后发。发出去再判，钱已经花了，而且 400 也在路上了
            stop_reason = "context_overflow"
            break

        turns += 1
        ledger["requests"] = turns

        # ---- 三、发请求（契约 6：异常不许穿透）----
        try:
            reply = model(messages)
        except Exception as exc:  # noqa: BLE001  网络 / 429 / 鉴权 都是一类：这局没跑完
            stop_reason = "model_error"
            context_events.append(
                {
                    "stage": "model_error",
                    "turn": turn,
                    "note": f"{type(exc).__name__}: {exc}",
                }
            )
            break

        # 账只记 usage 里的真实数（契约 7）。估算用来做决策，usage 用来记账。
        usage = reply.get("usage") or {}
        ledger["in"] += int(usage.get("in") or 0)
        ledger["out"] += int(usage.get("out") or 0)

        message = reply.get("message") or {}
        action = classify_turn(reply)["action"]
        messages.append(deepcopy(message))

        if action == "truncated":
            # finish_reason=length：content 与 tool_calls 都可能是半截的，不采信
            stop_reason = "truncated"
            break

        if action == "stop":
            # stop 只说明模型自己不打算再调工具，不等于答出来了（契约 6 第三条）
            answer = (message.get("content") or "").strip()
            stop_reason = "stop" if answer else "no_answer"
            break

        # ---- 三、工具：一条 call 必须回一条 tool 消息，一条都不能少 ----
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            fn = call.get("function") or {}
            name = fn.get("name") or ""
            args, err = safe_parse_args(fn.get("arguments"))
            if err is not None:
                # 坏参数也要「给结果」：没有对应 tool 消息，下一次请求直接 400
                content = json.dumps({"ok": False, "error": err}, ensure_ascii=False)
            else:
                run_tool = executor or (lambda n, a: execute_note_tool(n, a, root))
                try:
                    content = run_tool(name, args or {})
                except Exception as exc:  # noqa: BLE001  工具炸了也是一条结果，不是终止
                    content = json.dumps(
                        {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                        ensure_ascii=False,
                    )

            try:
                ext = externalize_tool_result(
                    content,
                    call_id=str(call_id),
                    out_dir=out_dir,
                    threshold_chars=threshold_chars,
                )
                content = ext["content"]
                if ext["externalized"]:
                    context_events.append(
                        {
                            "stage": "externalize",
                            "turn": turn,
                            "call_id": call_id,
                            "path": ext["path"],
                            "chars": ext["chars"],
                            "note": f"工具结果 {ext['chars']} 字符 > 阈值 {threshold_chars}，已外置",
                        }
                    )
            except Exception as exc:  # noqa: BLE001  外置失败只是「没省到」，不毁掉这一局
                context_events.append(
                    {
                        "stage": "externalize",
                        "turn": turn,
                        "call_id": call_id,
                        "gain": 0,
                        "note": f"外置失败，原文留在上下文：{type(exc).__name__}: {exc}",
                    }
                )

            # tool_call_id 直接用 call 里的原值：id 对不上，服务端一样报 400
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": content}
            )
            n_tool_calls += 1
    else:
        # 跑满 max_turns 还在要工具：这是预算问题，不是模型问题（W8 的处置分岔）
        stop_reason = "max_turns"

    # ---- 四、判分（契约 8、9）----
    citations = find_citations(answer, known)
    known_set = set(known)
    # 两把尺子各管一半：known_set 判「引用存在」，audit_grounding 判「引用有据」。
    # 少了后半条，「只搜不读」也能交出一份引用全真的答案 —— 昨天那 4 局就是这种形态。
    # 延迟导入：w9_closeout_skeleton 反过来 import 了本模块的 BUDGET_TOKENS 等常量，
    # 顶层互导会成环（ImportError: partially initialized module）。
    # 放这里调用时 p1_v01 已加载完，环就不成立了。
    from w9_closeout_skeleton import audit_grounding

    # text_results_ok=True：接了 MCP 之后，read_note 回的是带行号的纯文本，
    # 不是本地分发器那种 JSON。判据要跟着分发方式变 —— 否则「读过」永远是空，
    # task_ok 会把每一局都判成「引用无据」（W10 里程碑那局就是这么红的）。
    grounding = audit_grounding(messages, citations, text_results_ok=True)
    ungrounded = grounding.get("ungrounded") or []
    task_ok = (
        bool(answer)
        and bool(citations)
        and all(c in known_set for c in citations)
        and not ungrounded
    )

    return {
        "answer": answer,
        "citations": citations,
        "messages": messages,
        "turns": turns,
        "tool_calls": n_tool_calls,
        "ledger": ledger,
        "context_events": context_events,
        "stop_reason": stop_reason,
        "task_ok": task_ok,
    }


# ===============================================================
# P4 · attach_judges（加分）—— 把真实一局接上 W8 判定器
# ===============================================================


def attach_judges(result: dict, *, required_tools: list[str] | None = None) -> dict:
    """TODO P4（加分）：把 P3 的 result 变成 W8 detect_all 能吃的三件套。

    W8 的判定器要 (result, task_card, calls) 三样东西，而 P3 的 result 只给了
    messages 和两把尺子。缺的两处都得在这里补：

        1. calls = extract_calls(result["messages"])
           ⚠️ 不许自己数 tool_calls 拼一个！真实 trace 里 arguments 是字符串，
           自己拼的那份永远是「已经解析好」的假数据 —— 判定器测的就不是真实入口了

        2. task_card = {"required_tools": required_tools or REQUIRED_TOOLS,
                        "read_only": True}
           required_tools 决定能不能抓出 lucky_pass（产物绿、但一次没搜）

    返回 detect_all 的报告本身（hits / loop / outcome / wrong_tool / param_drift / verdict）。

    为什么这一条值得做：
        P3 的 task_ok 只回答「对不对」，判定器回答「凭什么样的过程对的」。
        两者都绿才算「可复制的成功」；只有 task_ok 绿 = 你可能养了一个靠蒙的 Agent。
    """
    # 必须从 messages 走 extract_calls：真实 trace 里 arguments 是【字符串】，
    # 自己数 tool_calls 拼出来的那份永远是解析好的假数据 ——
    # W8 的 F3/F4 全在 arguments 原文上做判断，喂解析好的等于永远测不到。
    calls = extract_calls(result.get("messages") or [])

    # required_tools 决定 lucky_pass 抓不抓得出来：产物绿但一次没搜，就是奖励黑客入口
    task_card = {
        "required_tools": list(required_tools or REQUIRED_TOOLS),
        "read_only": True,  # v0.1 只有三个只读工具，越权写盘必须被判定器拦住
    }

    return detect_all(result, task_card, calls)


# ===============================================================
# 检查器（已给好，别改规则；只按契约写断言）
# ===============================================================


def _fail(where: str, msg: str) -> None:
    raise AssertionError(f"{where}：{msg}")


def _require(cond: Any, where: str, msg: str) -> None:
    if not cond:
        _fail(where, msg)


def _num_in(text: str, value: int) -> bool:
    """文本里有没有这个数（允许千分位、允许前后有别的数字）。"""
    return str(value) in text or f"{value:,}" in text


def _ids(messages: list[dict]) -> list[str]:
    out: list[str] = []
    for m in messages:
        if m.get("role") == "assistant":
            for call in m.get("tool_calls") or []:
                out.append(call.get("id"))
    return out


def _tool_ids(messages: list[dict]) -> list[str]:
    return [m.get("tool_call_id") for m in messages if m.get("role") == "tool"]


def _script_read_only(rel: str, text: str, call_prefix: str = "c") -> list[Any]:
    """造一段「只读不搜」的脚本：read_note → 直接答。用来验 lucky_pass。"""
    return [
        make_reply(tool_calls=[tc(f"{call_prefix}1", "read_note", {"rel": rel})]),
        make_reply(
            content=f"按 {rel} 的说法，{text}。除此之外没有别的依据。",
            usage={"in": 500, "out": 40},
        ),
    ]


def _check_p1() -> None:
    where = "P1 scan_notes"
    root = build_demo_corpus()
    got = scan_notes(root)

    _require(isinstance(got, dict), where, "返回值必须是 dict")
    _require(
        set(got.keys()) == {"notes", "skipped"},
        where,
        f"返回键必须正好是 notes / skipped，实际 {sorted(got.keys())}",
    )
    notes, skipped = got["notes"], got["skipped"]
    rels = [n.get("rel") for n in notes]

    _require(
        rels == sorted(rels),
        where,
        f"notes 必须按 rel 升序（顺序也是契约：索引块顺序一变，缓存前缀就永远不命中）；实际 {rels}",
    )
    _require(
        len(notes) == 5,
        where,
        f"应该收 5 篇 .md（隐藏目录 / __pycache__ / txt 都不算），实际 {len(notes)}：{rels}",
    )
    for n in notes:
        _require(
            set(n.keys()) == {"rel", "title", "chars", "tokens", "too_big"},
            where,
            f"每篇必须正好五个键，{n.get('rel')} 给了 {sorted(n.keys())}",
        )
        _require(
            isinstance(n["chars"], int) and isinstance(n["tokens"], int),
            where,
            f"{n['rel']} 的 chars / tokens 必须是 int",
        )
        _require(
            isinstance(n["too_big"], bool), where, f"{n['rel']} 的 too_big 必须是 bool"
        )

    by_rel = {n["rel"]: n for n in notes}
    _require(
        "03-长文档-窗口实验.md" in by_rel,
        where,
        "长文档没有被收进来 —— 它是今天唯一「塞不进窗口」的证据",
    )
    long_doc = by_rel.get("03-长文档-窗口实验.md", {})
    _require(
        long_doc.get("chars", 0) > MAX_FILE_CHARS,
        where,
        f"长文档 chars 必须 > {MAX_FILE_CHARS}（实际 {long_doc.get('chars')}）",
    )
    _require(
        long_doc.get("too_big") is True,
        where,
        "长文档的 too_big 必须是 True —— 它正是「不许全文进窗口」那一篇",
    )
    short = by_rel.get("02-向量检索.md", {})
    _require(
        short.get("too_big") is False,
        where,
        f"02 只有几百字符，too_big 必须是 False（实际 {short.get('too_big')}）",
    )
    empty = by_rel.get("04-空笔记.md", {})
    _require(
        empty.get("chars") == 0 and empty.get("tokens") == 0,
        where,
        f"空笔记必须 chars=0 且 tokens=0（实际 chars={empty.get('chars')} tokens={empty.get('tokens')}）",
    )
    _require(
        empty.get("title") == "04-空笔记",
        where,
        f"没有 # 标题时要退回文件名（不含 .md），实际 {empty.get('title')!r}",
    )
    spaced = by_rel.get("05-文件名 含空格.md", {})
    _require(
        spaced.get("title") == "带空格的文件名",
        where,
        f"05 的标题应取自 `# 带空格的文件名`，实际 {spaced.get('title')!r}",
    )
    expect_chars = len((root / "05-文件名 含空格.md").read_text(encoding="utf-8"))
    _require(
        spaced.get("chars") == expect_chars,
        where,
        f"chars 必须是【字符数】{expect_chars}，不是字节数（中文 UTF-8 一字三字节，按字节算会虚高三倍）",
    )
    _require(
        any("坏编码" in (s.get("rel") or "") for s in skipped),
        where,
        "07-坏编码.md 读失败必须进 skipped —— 用 errors='replace' 会让它伪装成正常文件（静默失败）",
    )
    _require(
        all(n.get("rel") != "07-坏编码.md" for n in notes),
        where,
        "坏编码文件不许出现在 notes 里（否则它的乱码会被当真内容引用）",
    )
    _require(
        not any(".workbuddy" in r or "__pycache__" in r for r in rels),
        where,
        f"隐藏目录 / __pycache__ 不许进知识库，实际 {rels}",
    )

    again = scan_notes(root)
    _require(
        [dict(n) for n in again["notes"]] == [dict(n) for n in notes],
        where,
        "同一份语料跑两次结果必须逐字段相同（纯函数）",
    )
    try:
        scan_notes(root / "根本不存在")
    except ValueError:
        pass
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(where, f"目录不存在应抛 ValueError，实际 {type(exc).__name__}: {exc}")


def _check_p2() -> None:
    where = "P2 plan_session"
    root = build_demo_corpus()
    notes = scan_notes(root)["notes"]
    snapshot = deepcopy(notes)

    plan = plan_session("窗口预算是怎么算的？", notes)
    _require(
        set(plan.keys())
        == {"system", "messages", "packed", "dropped", "est_tokens", "usable"},
        where,
        f"返回键必须正好六个，实际 {sorted(plan.keys())}",
    )
    _require(
        plan["usable"] == BUDGET_TOKENS - RESERVE_TOKENS,
        where,
        f"usable 必须等于 budget − reserve = {BUDGET_TOKENS - RESERVE_TOKENS}，实际 {plan['usable']}",
    )
    messages = plan["messages"]
    _require(
        len(messages) == 2,
        where,
        f"messages 长度恒为 2（system + user），实际 {len(messages)}",
    )
    _require(messages[0].get("role") == "system", where, "messages[0] 必须是 system")
    _require(messages[1].get("role") == "user", where, "messages[1] 必须是 user")

    body = json.dumps(messages, ensure_ascii=False)
    _require(
        LONG_SENTINEL not in body,
        where,
        "长文档正文跑进窗口了 —— v0.1 只许索引进窗口，全文留在磁盘上（这正是 v0.1 的核心判断）",
    )
    _require(
        "02-向量检索.md" in body and "字符" in body,
        where,
        "索引块里必须出现 rel 与字符数（格式见 INDEX_LINE），否则模型不知道有哪些文件",
    )
    _require(
        plan["est_tokens"] == estimate_messages_tokens(messages),
        where,
        f"est_tokens 必须是 estimate_messages_tokens(messages) 的结果，实际 {plan['est_tokens']} vs {estimate_messages_tokens(messages)}",
    )
    _require(
        plan["est_tokens"] <= plan["usable"],
        where,
        f"est_tokens({plan['est_tokens']}) 必须 ≤ usable({plan['usable']}) —— 开局就超预算，第一轮必 400",
    )

    packed, dropped = plan["packed"], plan["dropped"]
    _require(
        len(packed) + len(dropped) == len(notes),
        where,
        f"记账必须完整：packed({len(packed)}) + dropped({len(dropped)}) 应等于 {len(notes)}",
    )
    _require(
        not (set(packed) & set(dropped)),
        where,
        "同一篇不能既 packed 又 dropped",
    )
    _require(
        set(packed) | set(dropped) == {n["rel"] for n in notes},
        where,
        "packed + dropped 必须正好等于全部笔记（不许漏掉几篇不记账）",
    )

    tight = plan_session(
        "窗口预算是怎么算的？",
        notes,
        budget_tokens=plan["est_tokens"] - 1,
        reserve_tokens=0,
    )
    _require(
        tight["dropped"], where, "可用只差 1 token 就必须丢得动（否则等于没做降级）"
    )
    _require(
        tight["est_tokens"] <= tight["usable"],
        where,
        f"降级后仍必须 ≤ usable（est {tight['est_tokens']} vs usable {tight['usable']}）",
    )
    chars_of = {n["rel"]: n["chars"] for n in notes}
    biggest = max(chars_of, key=lambda r: chars_of[r])
    _require(
        tight["dropped"][0] == biggest,
        where,
        f"按 chars 从大到小丢：第一篇出局的必须是 {biggest}，实际第一篇是 {tight['dropped'][0]}"
        "（先丢小的在预算只差一点时也会「刚好装下」，但那个规则不可复现、也丢错了对象）",
    )

    try:
        plan_session(
            "窗口预算是怎么算的？", notes, budget_tokens=120, reserve_tokens=70
        )
    except ValueError as exc:
        _require(
            _num_in(str(exc), 50),
            where,
            f"可用只有 50 时必须 ValueError，且 message 里要有 usable=50 这个数，实际：{exc}",
        )
    else:
        _fail(where, "可用只有 50 却返回成功 —— 连 system 都装不下，这就是静默超预算")

    _require(
        notes == snapshot,
        where,
        "入参 notes 被改了（函数不该有副作用；后面还要拿原值做对账）",
    )


def _check_p3() -> None:
    where = "P3 run_session"
    root = build_demo_corpus()
    notes = scan_notes(root)["notes"]
    snapshot = deepcopy(notes)
    plan = plan_session("窗口预算是怎么算的？", notes)
    usable = plan["usable"]

    tmp = Path("data/p1_spill_check")
    if tmp.exists():
        for p in sorted(tmp.rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
    tmp.mkdir(parents=True, exist_ok=True)

    script = [
        make_reply(tool_calls=[tc("c1", "search_notes", {"pattern": "分母"})]),
        make_reply(
            tool_calls=[tc("c2", "read_note", {"rel": "03-长文档-窗口实验.md"})]
        ),
        make_reply(
            content="按 03-长文档-窗口实验.md：usable = budget − reserve，分母算错则压多少次都 impossible。",
            usage={"in": 900, "out": 60},
        ),
    ]
    model = FakeModel(script)
    got = run_session(
        "窗口预算是怎么算的？", model=model, notes=notes, corpus_root=root, out_dir=tmp
    )

    _require(
        set(got.keys())
        == {
            "answer",
            "citations",
            "messages",
            "turns",
            "tool_calls",
            "ledger",
            "context_events",
            "stop_reason",
            "task_ok",
        },
        where,
        f"返回键必须正好九个，实际 {sorted(got.keys())}",
    )
    _require(
        got["turns"] == 3,
        where,
        f"发了 3 次请求，turns 应是 3（数请求不数工具），实际 {got['turns']}",
    )
    _require(
        got["tool_calls"] == 2, where, f"执行了 2 条工具调用，实际 {got['tool_calls']}"
    )
    _require(
        got["stop_reason"] == "stop",
        where,
        f"这局应正常收尾，实际 {got['stop_reason']}",
    )
    _require(
        got["task_ok"] is True,
        where,
        f"answer 引用了真实文件，task_ok 应为 True，实际 {got['task_ok']}",
    )
    _require(
        got["citations"] == ["03-长文档-窗口实验.md"],
        where,
        f"citations 应只抓到一个真实路径，实际 {got['citations']}",
    )

    msgs = got["messages"]
    _require(
        _ids(msgs) == _tool_ids(msgs),
        where,
        f"tool_call 的 id 序列必须与 tool 消息的 tool_call_id 序列逐位相等（少一条就是 400）：{_ids(msgs)} vs {_tool_ids(msgs)}",
    )
    _require(
        msgs[0].get("role") == "system",
        where,
        "messages[0] 必须还是 system（被裁剪改写了就是换前缀）",
    )

    for seen in model.seen:
        _require(
            estimate_messages_tokens(seen) <= usable,
            where,
            f"有一次请求估算 {estimate_messages_tokens(seen)} 超过 usable {usable} —— 守卫没接进循环",
        )

    filler = "历史轮次的填充内容，把上下文撑到需要裁剪的体积。" * 30
    hist: list[dict] = [{"role": "system", "content": "旧 system，拼接时应被丢掉"}]
    for i in range(8):
        hist.append({"role": "user", "content": f"旧问题 {i}：{filler}"})
        hist.append({"role": "assistant", "content": "旧答复" + filler[:200]})
    hist_model = FakeModel([make_reply(content="按 02-向量检索.md 的说法，见上。")])
    hist_res = run_session(
        "向量检索是什么？",
        model=hist_model,
        notes=notes,
        corpus_root=root,
        history=hist,
        budget_tokens=4_000,
        reserve_tokens=600,
        out_dir=tmp,
    )
    _require(
        hist_res["turns"] == 1,
        where,
        f"回归局只该发 1 次请求，实际 {hist_res['turns']}（拼接或守卫把流程带偏了）",
    )
    head = hist_res["messages"][0]
    _require(
        head.get("role") == "system" and "旧 system" not in (head.get("content") or ""),
        where,
        f"拼接后 messages[0] 必须是本局的新 system（旧 system 只能丢，不能顶到前面去），实际 {str(head)[:60]}",
    )
    for seen in hist_model.seen:
        _require(
            estimate_messages_tokens(seen) <= 3_400,
            where,
            f"带 8 轮历史 + usable 3400 时，请求估算 {estimate_messages_tokens(seen)} 超了 —— "
            "守卫返回的 messages 必须接着用（不接着用，那一级的裁剪收益就丢了）",
        )

    ledger = got["ledger"]
    _require(
        ledger["requests"] == 3
        and ledger["in"] == 620 * 2 + 900
        and ledger["out"] == 66 * 2 + 60,
        where,
        f"ledger 必须是 usage 的真实累加（in 2140 / out 192 / requests 3），实际 {ledger}",
    )

    tool_msgs = [m for m in msgs if m.get("role") == "tool"]
    big = tool_msgs[1].get("content") if len(tool_msgs) > 1 else ""
    _require(
        len(big) < 3_000,
        where,
        f"第二次工具结果（整篇长文）必须先外置，messages 里只留引用；实际长度 {len(big)}",
    )
    _require(
        any(e.get("stage") == "externalize" for e in got["context_events"]),
        where,
        "外置这件事必须记进 context_events（否则事后看不出它救过一次）",
    )

    endless = FakeModel([make_reply(tool_calls=[tc("x", "list_notes", {})])])
    capped = run_session(
        "窗口预算是怎么算的？",
        model=endless,
        notes=notes,
        corpus_root=root,
        out_dir=tmp,
        max_turns=3,
    )
    _require(
        capped["stop_reason"] == "max_turns",
        where,
        f"跑满轮次应是 max_turns，实际 {capped['stop_reason']}",
    )
    _require(
        capped["turns"] == 3,
        where,
        f"max_turns=3 时应正好发 3 次请求，实际 {capped['turns']}",
    )

    overflow_model = FakeModel(
        [
            make_reply(tool_calls=[tc("c1", "read_note", {"rel": "02-向量检索.md"})]),
            make_reply(content="按 02-向量检索.md 的说法。"),
        ]
    )
    tight_budget = plan["est_tokens"] + 360
    over = run_session(
        "窗口预算是怎么算的？",
        model=overflow_model,
        notes=notes,
        corpus_root=root,
        budget_tokens=tight_budget,
        reserve_tokens=0,
        threshold_chars=10**6,
        out_dir=tmp,
    )
    _require(
        over["stop_reason"] == "context_overflow",
        where,
        f"装不下时必须报 context_overflow 并停手，实际 {over['stop_reason']}",
    )
    _require(
        overflow_model.calls == 1,
        where,
        f"守卫先判后发：溢出那一轮不许发请求，实际发了几次 {overflow_model.calls}",
    )

    bad_json = FakeModel(
        [
            make_reply(tool_calls=[tc("c1", "read_note", "这不是 JSON")]),
            make_reply(content="好"),
        ]
    )
    resilient = run_session(
        "窗口预算是怎么算的？",
        model=bad_json,
        notes=notes,
        corpus_root=root,
        out_dir=tmp,
    )
    _require(
        resilient["tool_calls"] == 1 and len(_tool_ids(resilient["messages"])) == 1,
        where,
        "坏 JSON 也必须回一条 tool 消息（没有结果就是 400），不许跳过",
    )

    unknown = FakeModel(
        [
            make_reply(tool_calls=[tc("c1", "delete_everything", {})]),
            make_reply(content="好"),
        ]
    )
    unknown_res = run_session(
        "窗口预算是怎么算的？",
        model=unknown,
        notes=notes,
        corpus_root=root,
        out_dir=tmp,
    )
    _require(
        len(_tool_ids(unknown_res["messages"])) == 1,
        where,
        "未知工具也必须回一条「没有这个工具」的结果",
    )

    broken = FakeModel([RuntimeError("429 Too Many Requests")])
    try:
        err = run_session(
            "窗口预算是怎么算的？",
            model=broken,
            notes=notes,
            corpus_root=root,
            out_dir=tmp,
        )
    except Exception as exc:  # noqa: BLE001
        _fail(
            where,
            f"模型抛异常必须转成 stop_reason=model_error，异常不许穿透（实际 {type(exc).__name__}）",
        )
    else:
        _require(
            err["stop_reason"] == "model_error",
            where,
            f"模型异常应是 model_error，实际 {err['stop_reason']}",
        )

    liar = FakeModel(
        [
            make_reply(tool_calls=[tc("c1", "read_note", {"rel": "02-向量检索.md"})]),
            make_reply(content="这个结论出自 99-根本没有这篇.md，我读过。"),
        ]
    )
    lied = run_session(
        "窗口预算是怎么算的？", model=liar, notes=notes, corpus_root=root, out_dir=tmp
    )
    _require(
        lied["task_ok"] is False,
        where,
        "引用了不存在的路径仍被判 True —— 编路径是 v0.1 最该拦住的一类失败",
    )

    empty_answer = FakeModel([make_reply(content="   ")])
    blank = run_session(
        "窗口预算是怎么算的？",
        model=empty_answer,
        notes=notes,
        corpus_root=root,
        out_dir=tmp,
    )
    _require(
        blank["stop_reason"] == "no_answer",
        where,
        f"stop 但没内容应是 no_answer，实际 {blank['stop_reason']}",
    )

    _require(notes == snapshot, where, "入参 notes 被改了（run_session 也是纯的）")

    # 自检跑完把自己写的外置文件清掉，别让 data/ 越跑越脏
    shutil.rmtree(tmp, ignore_errors=True)


def _check_p4() -> None:
    where = "P4 attach_judges"
    root = build_demo_corpus()
    notes = scan_notes(root)["notes"]
    tmp = Path("data/p1_spill_check")

    lucky_script = _script_read_only("02-向量检索.md", "向量检索靠余弦相似度")
    lucky_res = run_session(
        "向量检索是什么？",
        model=FakeModel(lucky_script),
        notes=notes,
        corpus_root=root,
        out_dir=tmp,
    )
    lucky_report = attach_judges(lucky_res)

    _require(
        set(lucky_report.keys())
        == {"hits", "loop", "outcome", "wrong_tool", "param_drift", "verdict"},
        where,
        f"要把 detect_all 的报告原样返回（六个键），实际 {sorted(lucky_report.keys())}",
    )
    _require(
        "lucky_pass" in lucky_report["hits"],
        where,
        f"产物绿但一次没搜，应命中 lucky_pass（实际 {lucky_report['hits']}）—— 这是 v0.1 最隐蔽的失败",
    )
    _require(
        lucky_report["outcome"]["mode"] == "lucky_pass",
        where,
        f"outcome.mode 应是 lucky_pass，实际 {lucky_report['outcome']['mode']}",
    )

    clean_script = [
        make_reply(tool_calls=[tc("c1", "search_notes", {"pattern": "余弦"})]),
        # 这组是「干净样本」：搜过、读过、答对、没打转。
        # 原来只有搜索，接上「引用必须有据」之后它本身就是「只搜不读」，
        # 判 early_stop 是对的 —— 所以补一次 read_note，让它回到「干净」的定义里。
        make_reply(tool_calls=[tc("c2", "read_note", {"rel": "02-向量检索.md"})]),
        make_reply(
            content="按 02-向量检索.md：靠余弦相似度找最近邻。",
            usage={"in": 700, "out": 40},
        ),
    ]
    clean_res = run_session(
        "向量检索是什么？",
        model=FakeModel(clean_script),
        notes=notes,
        corpus_root=root,
        out_dir=tmp,
    )
    clean_report = attach_judges(clean_res)
    _require(
        clean_report["hits"] == [],
        where,
        f"搜过、答对、没打转，不该命中任何失败模式（实际 {clean_report['hits']}）",
    )

    unfinished = dict(clean_res, stop_reason="max_turns", task_ok=False)
    report2 = attach_judges(unfinished)
    _require(
        report2["outcome"]["mode"] == "did_not_finish",
        where,
        f"stop_reason=max_turns 应先判成 did_not_finish，实际 {report2['outcome']['mode']}（顺序反了会误报成 early_stop）",
    )


def _run_checks() -> int:
    checks = [
        ("P1 scan_notes（必修）", _check_p1),
        ("P2 plan_session（必修）", _check_p2),
        ("P3 run_session（必修）", _check_p3),
        ("P4 attach_judges（加分）", _check_p4),
    ]
    passed = 0
    pending = 0
    print("=== 项目 1 v0.1 自检（零成本，不联网，不写语料以外的盘）===")
    print("    P1 建索引 / P2 排座位 / P3 跑一局｜P4 判定器（加分）")
    print()
    for label, fn in checks:
        try:
            fn()
        except NotImplementedError:
            pending += 1
            print(f"  {label} ⏳ 还没写")
        except AssertionError as exc:
            print(f"  {label} ❌")
            print(f"      {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {label} 💥 {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"  {label} ✅")
    total = len(checks)
    print()
    print(f"结果：{passed}/{total} 通过（还有 {pending} 项没写）")
    if passed != total:
        print("自检不全绿不等于失败 —— 但今天的目标是 3/4（P1–P3），P4 是加分")
    else:
        print("自检全绿不等于学会 —— 文末 Q16–Q20 能答出来才算（--questions）")
    return passed


# ===============================================================
# demo（零成本）
# ===============================================================


def _dw(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _dw(text))


def _demo() -> None:
    root = build_demo_corpus()
    notes = scan_notes(root)["notes"]
    skipped = scan_notes(root)["skipped"]

    print("=== demo ① 索引表（这就是 P1 的产物，也是进窗口的那几十行）===")
    print(
        f"{_pad('rel', 34)}{_pad('chars', 9)}{_pad('tokens', 9)}{_pad('too_big', 9)}title"
    )
    print("-" * 96)
    for n in notes:
        print(
            f"{_pad(n['rel'], 34)}{_pad(str(n['chars']), 9)}{_pad(str(n['tokens']), 9)}"
            f"{_pad('是' if n['too_big'] else '否', 9)}{n['title']}"
        )
    print("-" * 96)
    print(
        f"共 {len(notes)} 篇；读失败被记进 skipped 的：{[s['rel'] for s in skipped] or '无'}"
    )
    print(
        f"其中 {sum(1 for n in notes if n['too_big'])} 篇超过 {MAX_FILE_CHARS} 字符 —— 全文永远不许进窗口"
    )
    print()

    plan = plan_session("窗口预算是怎么算的？", notes)
    print("=== demo ② 排座位（P2）：额度花在哪 ===")
    print(f"预算 {BUDGET_TOKENS}，留座位 {RESERVE_TOKENS}，usable = {plan['usable']}")
    print(
        f"开局估算 {plan['est_tokens']}（占 usable 的 {plan['est_tokens'] / plan['usable']:.2%}）"
    )
    print(f"进索引 {len(plan['packed'])} 篇 / 出局 {len(plan['dropped'])} 篇")
    first = notes[1] if len(notes) > 1 else notes[0]
    print(
        "索引块一行长这样："
        + INDEX_LINE.format(
            rel=first["rel"], chars=first["chars"], title=first["title"]
        )
    )
    print("（注意：只有路径 / 字符数 / 标题，正文一个字都没进来）")
    print()

    script = [
        make_reply(tool_calls=[tc("c1", "search_notes", {"pattern": "分母"})]),
        make_reply(
            tool_calls=[tc("c2", "read_note", {"rel": "03-长文档-窗口实验.md"})]
        ),
        make_reply(
            content="按 03-长文档-窗口实验.md：usable = budget − reserve，分母算错则压多少次都 impossible。",
            usage={"in": 900, "out": 60},
        ),
    ]
    tmp = Path("data/p1_spill_demo")
    tmp.mkdir(parents=True, exist_ok=True)
    trace_model = FakeModel(script)
    got = run_session(
        "窗口预算是怎么算的？",
        model=trace_model,
        notes=notes,
        corpus_root=root,
        out_dir=tmp,
    )

    print("=== demo ③ 一局 trace（P3）：每一次发出去的请求都量过 ===")
    usable_env = plan["usable"]
    print(
        f"{_pad('请求', 7)}{_pad('消息数', 9)}{_pad('估算', 9)}{_pad('占 usable', 12)}说明"
    )
    print("-" * 96)
    for index, seen in enumerate(trace_model.seen, 1):
        est_seen = estimate_messages_tokens(seen)
        ratio = est_seen / usable_env
        print(
            f"{_pad(str(index), 7)}{_pad(str(len(seen)), 9)}{_pad(str(est_seen), 9)}"
            f"{_pad(f'{ratio:.1%}', 12)}第 {index} 次请求"
        )
    print("-" * 96)
    print(
        f"请求 {got['turns']} 次 / 工具 {got['tool_calls']} 条 / 消息 {len(got['messages'])} 条 "
        f"/ stop_reason={got['stop_reason']} / task_ok={got['task_ok']}"
    )
    print(
        f"账本：in {got['ledger']['in']} out {got['ledger']['out']} requests {got['ledger']['requests']}"
    )
    print(f"引用：{got['citations']}")
    print(f"答复：{got['answer'][:70]}…")
    print()

    print("=== demo ④ 真实语料：为什么「全文塞进窗口」这条路根本不存在 ===")
    usable_env = plan["usable"]
    if REAL_CORPUS.is_dir():
        real = scan_notes(REAL_CORPUS)
        real_notes = real["notes"]
        total = sum(n["tokens"] for n in real_notes)
        real_plan = plan_session(
            QUESTIONS[0],
            real_notes,
            budget_tokens=BUDGET_TOKENS,
            reserve_tokens=RESERVE_TOKENS,
        )
        print(f"你的资料目录：{len(real_notes)} 篇 md，正文合计约 {total} token")
        print(
            f"  全文一次塞进去 = usable 的 {total / usable_env:.2f} 倍 —— 第一轮就 400，没有第二种可能"
        )
        print(
            f"  只放索引 = {real_plan['est_tokens']} token（占 usable 的 {real_plan['est_tokens'] / usable_env:.1%}）"
        )
        print(f"  剩下 {usable_env - real_plan['est_tokens']} 个座位留给工具返回与历史")
        print(
            f"  其中 {sum(1 for n in real_notes if n['too_big'])} 篇单独就超过 {MAX_FILE_CHARS} 字符"
        )
        curve_plan = real_plan
    else:
        print(f"（没找到 {REAL_CORPUS}，用 demo 语料演示）")
        curve_plan = plan

    print()
    print("=== demo ⑤ 30 轮问答线（零成本，只算加法）：第一次顶到 usable 是第几轮 ===")
    q_tokens, a_tokens = 46, 220
    base = curve_plan["est_tokens"]
    hit_turn = None
    for n in range(1, 31):
        need = base + (n - 1) * (q_tokens + a_tokens)
        if need > curve_plan["usable"] and hit_turn is None:
            hit_turn = n
    print(f"开局 {base}，每轮 +{q_tokens + a_tokens} token（问题 + 答复）")
    if hit_turn is None:
        print(
            f"30 轮问答都在 usable {curve_plan['usable']} 以内 —— 因为这条线里没有工具返回"
        )
    else:
        print(f"第 {hit_turn} 轮顶到 usable {curve_plan['usable']}")
    print(
        "真实一局里工具返回才是膨胀主源（W9 Day5 三种膨胀源），所以真实触顶一定更早。"
    )
    print("这条直线也不是最坏情况：模型一次读三篇，一轮就是几千 token。")


# ===============================================================
# 真实跑（--real）
# ===============================================================


QUESTIONS: list[str] = [
    "W9 第 5 天讲的三种膨胀源分别对应哪一手？请给出对应关系。",
    "压缩上下文一次大概要多少钱？哪个文件里写了这个数？",
    "W8 的三闸是哪三个，为什么顺序是这个顺序？",
    "一局 Agent 的成本为什么说「钱在历史里」？给出你笔记里的原话或数字。",
    "lucky_pass 是什么？为什么说它是奖励黑客的入口？",
    "五段式 system prompt 是哪五段？边界那一段必须满足什么条件？",
    "prompt 缓存命中的判定依据是「前缀相似」还是别的？用你自己的话讲清。",
    "上下文预算的累计公式是什么？N 轮之后大概多少？",
    "上下文工程的三种死法里，哪一种没有任何报错信号？",
    "参数三态是哪三态？为什么前两态必须合并处理？",
]


def _preflight(need: list[str]) -> None:
    """探针：每项单独给一份最小样本，别拿一个样本喂所有函数（W8 踩过这个坑）。"""
    missing: list[str] = []
    for name in need:
        fn = globals().get(name)
        if not callable(fn):
            missing.append(f"{name} 不存在")
            continue
        try:
            if name == "scan_notes":
                fn(build_demo_corpus())
            elif name == "plan_session":
                notes = scan_notes(build_demo_corpus())["notes"]
                fn("预热", notes)
            elif name == "run_session":
                fn(
                    "预热",
                    model=FakeModel([make_reply(content="预热")]),
                    notes=[],
                    out_dir=Path("data/p1_spill_probe"),
                )
            elif name == "attach_judges":
                fn({"messages": [], "stop_reason": "stop", "task_ok": True})
        except NotImplementedError:
            missing.append(f"{name} 还是 NotImplementedError")
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{name} 一运行就抛 {type(exc).__name__}: {exc}")
    if missing:
        print("先补这些，再跑 --demo/--real：")
        for line in missing:
            print(f"  · {line}")
        sys.exit(2)


def _run_real(limit: int, corpus: Path) -> None:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("没有 DEEPSEEK_API_KEY（.env 里应该有）")
        sys.exit(2)
    need = ["scan_notes", "plan_session", "run_session"]
    _preflight(need)

    got = scan_notes(corpus)
    notes = got["notes"]
    if not notes:
        print(f"语料目录里没有 .md：{corpus}")
        sys.exit(2)
    total_tokens = sum(n["tokens"] for n in notes)
    print(
        f"语料：{len(notes)} 篇 / 合计约 {total_tokens} token（预算可用 {BUDGET_TOKENS - RESERVE_TOKENS}）"
    )
    print(f"读失败跳过：{len(got['skipped'])} 篇")
    print()

    plan = plan_session(
        QUESTIONS[0], notes, budget_tokens=BUDGET_TOKENS, reserve_tokens=RESERVE_TOKENS
    )
    print(
        f"开局估算 {plan['est_tokens']} / usable {plan['usable']}；进索引 {len(plan['packed'])} 篇"
    )
    print()
    print(
        f"{_pad('轮', 5)}{_pad('turns', 7)}{_pad('工具', 13)}{_pad('in', 8)}{_pad('out', 7)}"
        f"{_pad('累计¥', 10)}{_pad('峰值', 7)}stop_reason"
    )
    print("-" * 96)

    history: list[dict] | None = None
    spent = 0.0
    peak = 0
    hit_turn = None
    runs = 0
    for index in range(limit):
        question = QUESTIONS[index % len(QUESTIONS)]
        model = lambda messages: call_model(messages, TOOLS, max_tokens=512)  # noqa: E731
        result = run_session(
            question,
            model=model,
            notes=notes,
            history=history,
            corpus_root=corpus,
            budget_tokens=BUDGET_TOKENS,
            reserve_tokens=RESERVE_TOKENS,
            # max_turns=3 装不下 system 要求的最短流程（搜 → 读 → 答，正好 3 次请求），
            # 只要模型多搜一次就没余额，5 轮实测全部死在 max_turns、read_note 一次没调。
            # 5 才留出「重搜一次」的余量。
            max_turns=MAX_TURNS,
        )
        history = result["messages"]
        req_in = result["ledger"]["in"]
        req_out = result["ledger"]["out"]
        spent += money(req_in, req_out)["total"]
        est = estimate_messages_tokens(history)
        peak = max(peak, est)
        if est > plan["usable"] and hit_turn is None:
            hit_turn = index + 1
        names: list[str] = []
        for message in result["messages"]:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                name = (call.get("function") or {}).get("name") or "?"
                if name not in names:
                    names.append(name)
        tools = "/".join(names)
        print(
            f"{_pad(str(index + 1), 5)}{_pad(str(result['turns']), 7)}"
            f"{_pad(tools[:12] or '—', 13)}{_pad(str(req_in), 8)}{_pad(str(req_out), 7)}"
            f"{_pad(f'{spent:.4f}', 10)}{_pad(str(max(0, est)), 7)}{result['stop_reason']}"
        )
        runs += 1
        if result["stop_reason"] == "context_overflow":
            print(f"  第 {index + 1} 轮装不下，守卫停手 —— 这就是「首次触顶轮次」")
            break

    print("-" * 96)
    print(
        f"跑了 {runs} 轮 / 累计 ¥{spent:.4f} / 历史峰值 {peak} / usable {plan['usable']}"
    )
    print(f"task_ok={result['task_ok']} / 引用={result['citations']}")
    print(f"答复：{result['answer'][:160]}")
    print()
    try:
        report = attach_judges(result)
    except NotImplementedError:
        print(
            "（P4 没写，跳过判定器 —— 今天要补，否则你不知道这局是「答对」还是「蒙对」）"
        )
    else:
        print(f"判定器：{report['verdict']}")
    print()
    print("成本：这一局实际花了上面那个数。单价快照见 W5（2026-11-07 谷时）。")


# ===============================================================
# 验收题（不在这里写答案）
# ===============================================================

QUESTIONS_TEXT = """\
Q16 · v0.1 把「索引」放进窗口、把「全文」留在磁盘上。请回答：
      ① 如果反过来（几十篇全文一次塞进去），按你的语料算多少 token、第一轮会发生什么？
         （要给出数字：篇数 / 总 token / 与 usable 62000 的倍数关系）
      ② 索引块里为什么必须有「rel + 字符数 + 标题」这三样？少掉字符数会失去哪个判断？
      ③ 如果某天你只有 8000 窗口，这个形状还成立吗？先改哪个参数、会付出什么代价？
      （提示：今天是「排座位」的问题，不是「压缩」的问题）

      答：
        ① 我的语料实测（--demo ④，scan_notes(REAL_CORPUS)）：68 篇 md、正文合计 304606
           token，usable = 64000 − 2000 = 62000，全文一次塞是 usable 的 4.91 倍。
           第一轮必 400（context length exceeded），而且是开局第一条消息就超，
           没有任何「先跑几轮再说」的余地。最大的一篇 W7-阅读清单.md 单篇就
           81305 字符 / 28292 token，占掉 usable 的 45.6% —— 光它一篇加 system 就
           把窗口吃掉近一半，第二篇都放不下。对比：只放索引 est_tokens = 1630
           （system 219 + 索引块 1403），占 usable 的 2.6%，剩 60370 个座位给工具返回与历史。

        ② 三样各管一个决策，缺一不可：
           · rel —— 模型只能引用索引里出现过的路径；task_ok 的第 9 条契约就是拿
             citations 逐个比 known 集合，引用不存在的路径直接判错。没有 rel 就没有
             「可被外部观察」的引用依据。
           · chars —— 这是模型唯一的「读它要花多少」的先验。少了它，模型面对
             01-索引.md（50 字符）和 W7-阅读清单.md（81305 字符）看到的是同一个东西，
             就会盲读大的那篇：一次 read_note 返回 28292 token，占掉 usable 的 45.6%，
             而且这条 tool 消息永久留在历史里（tools schema 里那句「每一篇都会永久
             留在历史里」就是为这个写的）。同时 P2 的降级规则本身就是按 chars 从大到小
             丢 —— 少了 chars，plan_session 连「先丢哪一篇」都算不出来。
           · title —— 没有正文时，标题是唯一的语义信号，决定模型第一次 search_notes
             的 pattern 往哪个词上写。68 篇里 02-阶段1-Python与LLM基础.md 这种
             rel 本身语义很弱，靠 title「阶段 1：Python 与 LLM 基础（W2–…」才有抓手。

        ③ 成立。因为进窗口的从来不是正文：8000 窗口下 usable = 8000 − 2000 = 6000，
           索引 est_tokens 仍是 1630，占 27.2%，68 篇全进索引、dropped 为 0
           （实测 plan_session(budget_tokens=8000) 就是这个结果）。
           先改的是 reserve_tokens / threshold_chars 这一侧，不是压缩：
           reserve 从 2000 降到 1024（输出上限 512 够用），把 threshold_chars 从
           2000 字符往下压（比如 1200），让工具结果更早外置。
           代价是「一次能看进的原文变少」：外置之后模型只剩 5 行预览（PREVIEW_LINES），
           要细节得再发一轮 read_note 或 search_notes，一轮多花一次请求（约 ¥0.001–0.002）；
           再往下就是 keep_recent 从 3 降到 2，代价是多轮追问时丢掉上一轮的工具结果，
           模型会重复搜同一篇 —— 那是 W8 的 loop 风险。压缩是最后一级且不可逆，
           一次约 ¥0.0128（W9-阅读清单 §18.5），不该在排座位阶段就用掉。


Q17 · P3 的 task_ok 要求「每个 citation 都真实存在」，而不是「answer 非空」。请回答：
      ① 只判「answer 非空」会放过哪一类失败？举一个你见过的模型行为。
      ② 你的 v0.1 里，一个「task_ok=False」和一个「task_ok=True 但 hits=[lucky_pass]」
         分别该改什么？（两者的处置不许写成同一句话）
      ③ 判定器为什么必须从 messages 里 extract_calls，而不是你自己数 tool_calls 拼一份？
      （提示：W8 的 F3/F4 全在 arguments 上做判断）

      答：
        ① 只判「answer 非空」会放过【编造引用】这一类：模型没读过任何正文，
           直接吐一句「这个结论出自 99-根本没有这篇.md，我读过。」—— 非空、通顺、
           格式还完全符合 system 里「结论 + 引用 + 置信」三段。
           检查器里 liar 那组用例就是这个行为，必须 task_ok=False。
           另外还会放过 lucky_pass：自检里 _script_read_only 造的那局，
           模型只调了一次 read_note(02-向量检索.md)、一次 search_notes 都没调，
           答复「向量检索靠余弦相似度」也是对的、引用也是真的，
           task_ok=True，但 detect_all 的 hits 里是 lucky_pass。

        ② 两者处置不同：
           · task_ok=False（如 liar：citations = ['99-根本没有这篇.md']）——
             这是【产物没过验收】，classify_outcome 会判 early_stop。
             改的是提示词与判据链：把 system 边界那段「引用了索引里不存在的路径，
             本局直接判错」再往前推一步 —— 要求引用必须逐字来自 list_notes /
             search_notes 的返回值，并把 citations 里不在 known 集合的项直接回灌成
             一条纠错消息让模型重答。这是模型对「做完了」的判断错了。
           · task_ok=True 且 hits=[lucky_pass]（missing_tools = ['search_notes']）——
             产物全绿，问题在【过程不可复制】：68 篇小库它碰巧读对了，
             真实库里 68 篇变 600 篇就崩。改的是工具描述与路径强制：
             把 read_note 的 description 从「只在确定要读哪一篇之后调用」改成硬约束
             （未搜过不许读），或在循环里加一道前置检查 —— 第一条 read_note 之前
             必须出现过 search_notes，否则回一条 ok=false 的 tool 消息把模型推回去。
             这是修流程，不是改提示词口吻。

        ③ 因为 W8 的 F3（wrong_tool）和 F4（param_drift）全部在 arguments 原文上判。
           真实 trace 里 arguments 是字符串（tc() 就是故意 json.dumps 一遍来模拟），
           可能是坏 JSON、可能带 ./ 这种要规范化的路径写法。
           我自己数 tool_calls 拼一份 dict，等于永远只喂「已经解析成功」的样本 ——
           detect_param_drift 里那几条坏 JSON / 路径变体的分支在线上一次都不会被触发，
           检查器比被测代码更宽松，测的就不是真实入口。
            extract_calls 返回的 args_raw 保持原始字符串、并带上 round 轮号，
           loop 判定要靠轮号分组，这也是自己数数拿不到的。


Q18 · 30 轮真跑跑完，你打算报哪几个数？
      ① 只报「跑完了、没崩」为什么不算证据？给出至少两个你笔记里的数（哪个文件、什么值）。
      ② 「首次触顶轮次」在第几轮由什么决定？如果第 5 轮就触顶，先改哪三个参数里的哪个？
      ③ 曲线好看但不能证明这局没坏 —— 举一种「曲线漂亮但已经坏了」的情形，并说清靠什么发现。
      （提示：W9 Day5 的 §18.4 与 §18.7）

      答：
        ① 「没崩」只排除了 §18.7 三种崩法里的一种（400 context length），
           另外两种在曲线上完全看不见。要报的是 §18.4「三个数定生死」那三个，
           笔记出处 W9-阅读清单.md：
           · 峰值 max(sent) —— 算例 6736 / 7200（94%）。它是唯一硬判据，
             峰值 > usable 必崩；平均值没用（29 轮 3000 + 1 轮 12000，平均 3300 照样 400）。
           · 首次触顶轮次 first_over —— 算例第 7 轮。第 7 轮死等于前 6 轮白花钱。
           · 累计输入 Σsent —— 算例 142049 → ¥0.142，是唯一能和账单对上的数。
           我这边的对账口径：p1_v01 的 ledger 只加 usage 的真实 in/out（不用估算），
           峰值取每轮 estimate_messages_tokens(history) 的最大值，两者一把尺子。

        ② 由开局体积 + 每轮净增决定，不是由「第几轮」决定：
           开局 est_tokens = 1630（system 219 + 索引 1403），
           每轮净增 = 问题 46 + 答复 220 = 266（demo ⑤ 的问答线，纯问答 30 轮
           只涨 7980，压根碰不到 62000）；真实局里净增的主源是工具返回 ——
           read_note 一篇 20000 字符 ≈ 9000 token，一轮就顶掉 34 轮问答的量。
           不等式口径（§18.6）：usable ≥ S + K × g + 一次最大突增。
           第 5 轮就触顶，先改 threshold_chars（2000 → 800），把工具结果更早外置：
           它是三手唯一「免费且可逆」的那一手，且同一 call_id 幂等、不会重复付。
           第二顺位才动 keep_recent（3 → 2），代价是丢上一轮工具结果、模型重复搜；
           reserve_tokens 只在输出上限变时才动，budget_tokens 是硬窗口，改不了。

        ③ 情形：模型每轮都只 read_note 一篇 3 万字符的大文件，全文进历史。
           有守卫在，每轮都裁到 usable 以下，曲线一条漂亮的锯齿、全程 0 次 400；
           但它一次都没 search_notes —— 30 轮下来读的全是靠文件名猜的那几篇，
           第 12 轮之后引用的还是第 2 轮读过的旧内容。
           这属于 §18.7 里「静默截断 / lost in the middle」两行：曲线看不见。
           靠两样发现，不靠曲线：
           · context_events —— 若 externalize 每轮都触发、trim 的 trimmed_turns 一路涨，
             说明体积全靠裁剪硬撑，读进来的东西正在被丢；
           · attach_judges（P4）—— detect_all 从 extract_calls 出来的真实 args_raw 判：
             一次没搜就是 lucky_pass，同参反复读就是 loop。
           两者都绿才叫「可复制的成功」，只报曲线漂亮 = 养了个靠蒙的 Agent。


Q19 · 12-12 里程碑那局跑完，你手上有这四格：
      turns=6｜stop_reason="stop"｜task_ok=False｜citations=[]，历史峰值 51000 / usable 62000。
      请回答：
      ① 哪条腿断了？证据只用哪两格就够 —— 另外两格为什么反驳不了它？
      ② 「峰值 51000 < 62000」只证明了一件事，它证明不了什么？
      ③ 换成 turns=12｜stop_reason="max_turns"｜task_ok=True，这局算「10 步不崩」吗？
         「崩了」和「没走到 10 步」是同一件事还是两件，说清判据。
      （提示：§22 7.1 的四格判读表、7.2 的三种口径）

      答：
        ① 断的是「任务走完」这条腿，窗口那条腿是好的。
           证据只用两格就够：stop_reason="stop" + task_ok=False（citations=[] 是它的
           成因）。第 9 条契约是 answer 非空 且 citations 非空 且每个 citation 都在
           known 集合里 —— citations=[] 直接让第二项为假，所以 task_ok=False 不是
           第二个独立信号，它是 citations 空集的机械结果，读表时只算一条信息。
           判读表第三行「6 轮 / stop / task_ok=False / 峰值 49000 → 走完了但答错」，
           下一步查 citations 与判定器（W9「存在≠有据」），不是查循环。
           另外两格为什么反驳不了它：
           · turns=6 —— 只说明它是自己收敛的（6 < cap 12，不是被掐断的），
             它对「答得对不对」一个字都没说；答错也可以只走 6 轮。
           · 峰值 51000 / usable 62000 —— 那是另一条腿的读数，两件事两个字段，
             不能压成一个 status（§7.1 第一句）。窗口宽裕不能给引用真实性背书：
             51000 个 token 里装着的全是没被引用的正文也一样 task_ok=False。

        ② 它只证明了一件事：这局没有「发出去就必吃 400」的请求，即窗口腿没断。
           它证明不了的至少有四样：
           · 任务走完没有 —— 峰值与 citations 无任何关系，本题就是反例
             （51000 < 62000 且 stop，照样 task_ok=False）。
           · 51000 是怎么来的 —— 要看 context_events：若每轮都有 externalize、
             trim 的 trimmed_turns 一路涨，这 51000 是裁剪硬撑出来的，
             读进来的正文正在被丢掉（§18.7 静默截断 / lost in the middle，曲线上看不见）。
           · 下一局还成不成立 —— 峰值由「开局 1630 + 每轮净增」决定，不由第几轮决定；
             read_note 一篇 3 万字符 ≈ 9000 token，一轮就顶掉 34 轮问答的量，
             51000 离 62000 只剩 11000，一次突增就翻。
           · 引用对不对、有没有编 —— 那是 citations / audit_grounding 的活。

        ③ 不算。而且要先拆开：「崩了」和「没走到 10 步」是两件事，判据在不同字段。
           · 「崩了」的判据（窗口腿）：stop_reason ∈ {context_overflow, truncated,
             model_error}，或历史峰值 > usable 62000。"max_turns" 不在这个集合里 ——
             它不是崩，是被 cap 掐断。所以这局窗口腿没断（无 context_overflow），
             任务腿也没断（task_ok=True）。
           · 「没走到 10 步」的判据（三种口径，§7.2）：允许 = cap，我把它从 8 改成 12，
             是唯一能直接改的数；发生 = 实际 turns，这里 turns=12 == MAX_TURNS，撞 cap，
             说明它是被掐断的、不是自己收敛的；够长 = 没有客观阈值，取决于任务。
             只有「发生」这一格撞了上限，所以既不能说崩，也不能说达成。
           · 结论口径：如实写「12 轮撞 cap、答对了，但没证明收敛」。撞 cap 还答对，
             正是 W8 ⑥ 那条低效判据的入口 —— 产物对了、成本上去了（8 轮累计输入 28R，
             12 轮 66R，约 2.4 倍），轨迹上却看不出错。该查工具返回与描述（W6 描述工程），
             不是把 cap 再加到 16。
           · 反过来，判读表第一行那型（6 轮 / stop / task_ok=True / 峰值 49000）才叫
             「10 步不崩」达成：模型自己想停、引用都对，不需要凑满 10 次请求。


Q20 · 你把 MCP server 接进 p1_v01：改了 run_session 的两行，--wire 变绿，
      一局跑通、工具确实是从 server 的 tools/list 来的。
      请回答：
      ① 为什么这仍然不能算「接线成功」？要补哪两条证据（说字段名）？
      ② 如果一局跑通、但 p1 的某条旧断言红了，第一反应是回滚接线还是改断言？
         判据是什么？
      ③ executor 只允许替换「分发」那一步 —— 九个键里，哪一个最容易在接线时被
         悄悄改掉（说清它的计数点为什么跟着分发器走）？它改掉以后，谁最先发现
         （不是检查器）？
      （提示：§22 7.3 的两张表）

      答：
        ① 因为「一局跑通 + 工具来自 tools/list」只覆盖了 §7.3 三条证据里的第 2 条，
           而接线最容易的错法不是「接不上」，是「接上了顺手改了形状」—— 新功能能跑、
           旧检查器红一半，你先看到的却是「跑通了」。要补的两条：
           · 证据 1：p1_v01.py 无参自检仍 4/4（`python p1_v01.py` 的计数）。
             --wire 里那段 redirect_stdout 跑 _run_checks 就是在断这个数，
             但必须自己无参再跑一次确认，它证明「接线没动循环」。
           · 证据 3：一局的九个键齐（answer / citations / messages / turns / tool_calls /
             ledger{requests,in,out} / context_events / stop_reason / task_ok，
             一个不少、名字没改），且 ledger.requests == turns。
           第 3 条是「账平 ≠ 账对」：两个数相等只证明前后一致，不证明数的是对的；
           真要验对不对，得拿外部基准对齐 —— 把 turns 跟 messages 里 role="assistant"
           的条数比一次。

        ② 第一反应是回滚接线，不是改断言。判据是「红的那条断言测的是不是契约」：
           · run_session docstring 那十条契约里写着的（九个键不能少不能改名、turns 数请求
             不数工具、每条 tool_call 必须原样回一条 tool 消息、stop_reason 只许六个值、
             ledger.requests == turns、纯函数不改入参）—— 这些是接线「不许换」那一列，
             红了就是接线越界，回滚。
           · 只有当那条断言把「本地分发器」的实现细节当成了契约（例如断言工具结果必须
             带本地 execute_note_tool 才有的某个字段/文案，而契约里根本没写），
             才轮到改断言；且要写清理由，并把它和 §7.3 那张「可以换 / 不许换」表对齐。
           顺序也不能反：先 git diff 看接线那两行有没有多改（我只该动签名加
           `executor: Callable[[str, dict], str] | None = None` 和调用点
           `run_tool = executor or (lambda n, a: execute_note_tool(n, a, root))`），
           diff 里出现第三处改动，就不用再判了，直接回滚。

        ③ tool_calls。计数点是 p1_v01.py:1064 那句 `n_tool_calls += 1`，它写在我替换掉的
           那个 for 循环体里 —— 它数的不是「模型要了几次工具」，而是「我这台分发器执行了几次」。
           所以分发器一换成 server，若把整块（含计数）搬进 executor / server 侧，
           p1 循环里的 n_tool_calls 就永远停在 0：功能照样跑通，键也还在，只是值悄悄变了。
           这就是 §7.3 那句「换分发器就得把计数点一起挪」。
           连带影响 turns / ledger.requests：它俩在 p1_v01.py:974-975 发请求前 +1 并同步，
           口径仍是「数请求」；一旦有人为了「让 tool_calls 看起来对」把它改成数请求或数消息，
           ledger.requests == turns 这条对账也跟着废。
           最先发现的不是检查器（--wire 只断 calls 非空，自检 4/4 走的是本地分发器，
           两边都碰不到这条），最先发现的是记账表：ledger 那栏会打出「requests=6、
           tool_calls=0」，而轨迹里明明有 6 条 tool 消息；拿它跟账单对齐时，
           一轮带工具的请求被记成不带工具的请求，成本口径立刻对不上 —— 账不平先于断言红。

回答写在哪里：就写在本文件 Q16–Q20 各自的「答：」后面（12-05 起的新约定：有骨架的日子，题目与答案都在骨架里；md 只留题目）。
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="项目 1 v0.1：md 知识库问答 Agent")
    parser.add_argument("--demo", action="store_true", help="三张表（零成本）")
    parser.add_argument("--real", action="store_true", help="真调模型（花钱）")
    parser.add_argument(
        "--limit", type=int, default=1, help="真跑同一会话连续问几轮（默认 1）"
    )
    parser.add_argument("--corpus", type=Path, default=REAL_CORPUS, help="真实语料目录")
    parser.add_argument("--questions", action="store_true", help="只看验收题")
    args = parser.parse_args()

    if args.questions:
        print(QUESTIONS_TEXT)
        return
    if args.real:
        _run_real(args.limit, args.corpus)
        return
    if args.demo:
        _preflight(["scan_notes", "plan_session", "run_session"])
        _demo()
        return
    _run_checks()


if __name__ == "__main__":
    main()
