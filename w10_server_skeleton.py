# -*- coding: utf-8 -*-
"""W10 Day2 · 写一个真 server：把笔记库暴露成 3 个工具（无答案骨架）

昨天你写了协议层的三个函数（帧解码 / 握手分发 / 形状转换），跑自检 31/31。
今天把它们装进一个真的进程：从 stdin 读、往 stdout 写，对外提供三个工具 ——
search_notes（搜）/ read_note（读）/ list_tags（列标签）。

一句话区别：
    昨天答的是「消息该怎么回」；
    今天答的是「这个进程靠什么活着，以及它能被谁用」。

为什么今天不装 mcp SDK：
    装了你会不知道谁在替你做事 —— 帧边界谁切的、握手谁管的、stdout 里除了协议
    还有没有别的东西。手写一遍只有 100 多行，代价远低于「排障时看不懂栈」。

成本：本文件零网络、零 API 调用、不花钱。所有测试用临时目录里的假语料。

运行（无参 = 自检，没有 --check）：
    cd /Users/kevin/agent-learning/agent-learning
    .venv/bin/python w10_server_skeleton.py              # 自检
    .venv/bin/python w10_server_skeleton.py --demo       # 三张表
    .venv/bin/python w10_server_skeleton.py --serve      # 真开一个 stdio server
    .venv/bin/python w10_server_skeleton.py --questions  # Q1–Q3

今天要写五个函数（S1–S4 必修，S5 加分）：
    S1 build_tools()            三份工具声明（name / description / inputSchema）
    S2 validate_args(name, args)  只判参数，不碰盘 —— 这一步抛的错才是 -32602
    S3 call_tool(name, args)    只干活，相信参数已经合法；世界不配合才抛
    S4 serve_stream(inp, out)   主循环：读一行 → 切帧 → 分发 → 写一行
    S5 to_openai_tools(tools)   加分：MCP 形状 → DeepSeek 能吃的形状（Day3 要用）
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Callable, TextIO

# 昨天的三个函数是今天的硬依赖。导入失败或没写完，下面 _preflight() 会拦。
try:
    from w10_mcp_skeleton import (  # noqa: F401
        ERR_INVALID_PARAMS,
        ERR_NOT_INITIALIZED,
        ERR_PARSE,
        LATEST,
        SERVER_INFO,
        SUPPORTED_VERSIONS,
        InvalidParams,
        ProtocolError,
        decode_frames,
        encode_message,
        handle_message,
        new_session,
        to_mcp_tool,
    )
    from w10_mcp_skeleton import (
        REGISTRY as DAY1_REGISTRY,
    )
except ImportError as exc:  # pragma: no cover
    print(f"导入昨天那份骨架失败：{exc}", file=sys.stderr)
    print("先确认 w10_mcp_skeleton.py 与这个文件在同一个目录。", file=sys.stderr)
    raise SystemExit(2)


# ===============================================================
# 一、常量（改这些比改函数体安全）
# ===============================================================

TOOL_SEARCH = "search_notes"
TOOL_READ = "read_note"
TOOL_TAGS = "list_tags"

# 工具名的固定顺序。tools/list 按这个顺序回，检查器比的是序列不是集合。
TOOL_ORDER = (TOOL_SEARCH, TOOL_READ, TOOL_TAGS)

TOP_K_DEFAULT = 5
TOP_K_MAX = 20  # schema 里声明的 maximum 必须等于这个数
MAX_LINES_DEFAULT = 200
MAX_LINES_MAX = 400  # 同上；超了要 clamp，不是报错

# 不是「笔记库里的笔记」的文件，read_note 一律拒。
ALLOWED_SUFFIX = ".md"

# 真 server 的默认根。--serve 时才用到；自检与演示都用临时目录。
NOTES_ROOT = Path(
    os.environ.get("MCP_NOTES_ROOT") or "/Users/kevin/WorkBuddy/AI学习"
).expanduser()


# ===============================================================
# 二、文件层面的工具（给好的，不用改）
# ===============================================================


def _parse_frontmatter(text: str) -> tuple[list[str], str]:
    """拆最简 YAML frontmatter，返回 (tags 列表, 正文)。

    只认一种写法：文件第一行是 ---，到下一个 --- 结束；里面有一行以 tags: 开头，
    逗号分隔。认不出来就当没有 frontmatter，正文是全文。

    今天为什么要它：搜索得只搜正文。把 frontmatter 也算进去，tags 里写过的词
    会让命中次数虚高，而「虚高」在排障时会让你以为工具坏了。
    """
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return [], text
    end: int | None = None
    for index, line in enumerate(lines[1:], 1):
        if line.strip() == "---":
            end = index
            break
    if end is None:
        return [], text

    tags: list[str] = []
    for line in lines[1:end]:
        stripped = line.strip()
        if not stripped.startswith("tags:"):
            continue
        raw = stripped.split(":", 1)[1]
        for part in raw.replace("，", ",").split(","):
            name = part.strip()
            if name and name not in tags:
                tags.append(name)
    return tags, "\n".join(lines[end + 1 :])


def _safe_join(root: Path, rel: str) -> Path:
    """把相对路径解析成 root 下面的绝对路径；越界就抛 InvalidParams。

    坑（W6 踩过）：边界不能用字符串前缀判 —— root 是 /tmp/ws 时，/tmp/ws-evil
    也以 /tmp/ws 开头。要 resolve 之后用 is_relative_to 比较路径段。

    另一个坑：这是「参数非法」不是「执行失败」。越界是调用方给的参数不对，
    应该让模型看见 -32602（它可以改），而不是 isError（它会以为工具坏了）。
    """
    if not isinstance(rel, str) or not rel.strip():
        raise InvalidParams("rel 必须是非空字符串")
    candidate = (root / rel).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise InvalidParams(f"路径越界：{rel}（只能读笔记库里面的文件）")
    return candidate


def _read_text(path: Path) -> str:
    """读 UTF-8 文本。读不出来就抛普通异常（交给 isError），不要 errors='ignore'。

    为什么不 ignore：ignore 会把「这份文件不是文本」变成「这份文件的内容少了几个字」，
    而少了几个字的下游表现是「引用与被引用的原文对不上」—— 一个查不出根因的错。
    """
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(
            f"{path.name} 不是 UTF-8 文本（第 {exc.start} 字节起解不动）"
        ) from exc


def _scan_notes(root: Path) -> list[Path]:
    """列出 root 下所有 .md（递归），按相对路径字典序。"""
    return sorted(
        (p for p in root.rglob(f"*{ALLOWED_SUFFIX}") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )


# ===============================================================
# 三、今天要写的四个函数
# ===============================================================


def build_tools() -> list[dict]:
    """S1 · 三份工具声明，就是 tools/list 要回的那些条目。

    契约：

      1. 返回长度 3 的 list，顺序必须与 TOOL_ORDER 一致
         （search_notes、read_note、list_tags）。
      2. 每一项是 {"name": str, "description": str, "inputSchema": dict}，
         不要多塞键（客户端会拒不认识的东西）。
      3. inputSchema 必须是 {"type": "object", "properties": {...}, "required": [...]}，
         且 required 里的名字必须在 properties 里。
      4. 三份声明：

         search_notes
             query    string，必填
             top_k    integer，非必填，默认 5，schema 里声明 minimum=1、maximum=TOP_K_MAX

         read_note
             rel         string，必填
             start_line  integer，非必填，minimum=1
             max_lines   integer，非必填，schema 里声明 minimum=1、maximum=MAX_LINES_MAX

         list_tags
             无参数：properties = {}，required = []

      5. description 至少 20 个字符，并且要回答「什么时候该用我」——
         只写「搜索笔记」这种功能简介，等于没写（W6 那节的口径）。
      6. 返回值不许和任何模块级常量共享引用：改一个返回值的 inputSchema，
         下一次 build_tools() 必须还是干净的。今天的写法里最容易在这里踩到：
         把某个 SCHEMA 常量直接塞进返回值。

    提示：
        写成「三个字面量 dict」最直白；写成「循环 + 一份规格表」更好维护，
        但循环里别忘了深拷贝 —— 检查器第 10 条就是冲这个来的。
    """
    # 直接写字面量：每次调用都新建三份 dict / schema，天然不与模块级常量共享引用，
    # 也就不会踩「客户端改了 schema，下一次 tools/list 跟着变脏」这个坑。
    return [
        {
            "name": TOOL_SEARCH,
            "description": (
                "在笔记库全文检索一个关键词，返回命中最多的若干篇的相对路径与命中处数。"
                "不知道内容在哪一篇、只知道大概提到过什么词时先用它定位；"
                "拿到路径后再用 read_note 读原文。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要搜的关键词或短语，大小写不敏感，子串匹配",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": TOP_K_MAX,
                        "default": TOP_K_DEFAULT,
                        "description": f"最多返回几篇，默认 {TOP_K_DEFAULT}，上限 {TOP_K_MAX}",
                    },
                },
                "required": ["query"],
            },
        },
        {
            "name": TOOL_READ,
            "description": (
                "按相对路径读取库里某一篇 Markdown 的原文，带真实行号，可分页。"
                "已经用 search_notes 或 list_tags 拿到确切路径、需要引用原文时用它；"
                "路径必须是库内的 .md 相对路径。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "rel": {
                        "type": "string",
                        "description": "相对笔记库根目录的路径，例如 sub/03-嵌套.md，必须以 .md 结尾",
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "从第几行开始读（含 frontmatter），默认 1",
                    },
                    "max_lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_LINES_MAX,
                        "default": MAX_LINES_DEFAULT,
                        "description": f"最多读几行，默认 {MAX_LINES_DEFAULT}，上限 {MAX_LINES_MAX}",
                    },
                },
                "required": ["rel"],
            },
        },
        {
            "name": TOOL_TAGS,
            "description": (
                "列出笔记库 frontmatter 里出现过的全部标签及各自多少篇。"
                "库里有什么分类完全不知道、或者搜索零命中需要换个思路时用它摸底；"
                "本工具不接受任何参数。"
            ),
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        },
    ]


def validate_args(name: str, args: dict, root: Path | None = None) -> None:
    """S2 · 只判参数，不碰盘、不干活。

    为什么单独一个函数（今天最值钱的一条）：
        分发器的两个出口是按「哪一步抛的」分的 —— validate 抛 InvalidParams 走
        error -32602，fn 抛任何异常走 result + isError=true。同一个 InvalidParams
        写在 call_tool 里，出口就变成 isError：模型以为「这个工具坏了」，而实际是
        「我参数写错了」。校验的位置决定了模型的下一步动作。

    契约：

      1. args 必须是 dict，否则 InvalidParams。
      2. args 里出现不认识的键 → InvalidParams。别默默忽略：模型会以为参数生效了。
         唯一例外是 list_tags（它本来就没有参数）。
      3. 只许抛 InvalidParams。这里不许读文件、不许查存在性 ——
         「文件不存在」是世界的状态，判在这儿会把它变成 -32602（模型会一直改路径）。
      4. 判越界可以在这儿做：_safe_join 只做路径解析（resolve 不要求文件存在），
         它自己会抛 InvalidParams，直接调它即可。

    三个工具各自的判据：

    search_notes
        query 必须是非空字符串（strip 后非空）。
        top_k 若给了：必须是 int（bool 是 int 的子类，要单独排掉）且 ≥ 1。
        top_k 超过 TOP_K_MAX【不报错】—— 上限是保护我自己余量的，
        调用方想多要几条是合理请求，执行侧 clamp 就行。schema 里写 maximum 是提示。

    read_note
        rel 必须是非空字符串，且扩展名是 .md（顺序：先判扩展名，再判越界）。
        然后调 _safe_join(root, rel) 判越界（它会抛 InvalidParams）。
        start_line / max_lines 若给了：必须是 int（排掉 bool）且 ≥ 1。
        上限同样不报错，执行侧 clamp。

    list_tags
        不判。传什么都不拦（客户端可能带空对象）。

    注意 root：判越界需要根目录。签名里没有 root 参数，那就用模块级 NOTES_ROOT ——
    但检查器会用临时语料，所以 make_registry 传进来的 root 得能被读到。
    最简单的做法：给 validate_args 加一个 root 关键字参数（默认 None → NOTES_ROOT），
    make_registry 已经按关键字把 root 递进来了（看它的实现）。
    """
    root = root or NOTES_ROOT

    # 契约 1：args 必须是 dict。分发器一般已判过，这里兜住直接调用的路径。
    if not isinstance(args, dict):
        raise InvalidParams("arguments 必须是对象")

    # 契约 2：不认识的键要拦。默默忽略的话，模型会以为参数生效了。
    # list_tags 是唯一例外 —— 它本来就没有参数，客户端常带一个空对象。
    if name == TOOL_SEARCH:
        allowed = {"query", "top_k"}
    elif name == TOOL_READ:
        allowed = {"rel", "start_line", "max_lines"}
    else:
        allowed = set(args)  # list_tags（及其它名字）：不判

    unknown = sorted(set(args) - allowed)
    if unknown:
        raise InvalidParams(f"{name} 不认识参数 {unknown}（可用：{sorted(allowed)}）")

    if name == TOOL_SEARCH:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise InvalidParams("query 必须是非空字符串")
        top_k = args.get("top_k")
        if top_k is not None:
            # bool 是 int 的子类，True 会蒙过 isinstance，必须单独排掉。
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                raise InvalidParams("top_k 必须是整数")
            if top_k < 1:
                raise InvalidParams("top_k 必须 ≥ 1")
        # 超过 TOP_K_MAX 不在这里报错：上限是保护服务端余量的，执行侧 clamp 即可。

    elif name == TOOL_READ:
        rel = args.get("rel")
        if not isinstance(rel, str) or not rel.strip():
            raise InvalidParams("rel 必须是非空字符串")
        # 顺序要紧：先判扩展名（不花代价、不碰盘），再判越界（安全边界）。
        # 反过来会让「不存在」和「不是 .md」的报错文案不同，等于送对方一个目录枚举 oracle。
        if not rel.endswith(ALLOWED_SUFFIX):
            raise InvalidParams(f"rel 必须以 {ALLOWED_SUFFIX} 结尾")
        _safe_join(root, rel)  # 越界时它自己抛 InvalidParams，这里不吞
        for key in ("start_line", "max_lines"):
            value = args.get(key)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise InvalidParams(f"{key} 必须是整数")
                if value < 1:
                    raise InvalidParams(f"{key} 必须 ≥ 1")
            # 上限同样不报错，交给 call_tool clamp。

    # list_tags：不判，传什么都不拦。
    return None


def call_tool(name: str, args: dict, root: Path | None = None) -> str:
    """S3 · 三个工具的实现。假定参数已经过 validate_args，仍然要防「世界不配合」。

    通用契约：

      1. 这里的失败都是「世界没配合」：文件不存在、读不出 UTF-8、磁盘没了。
         一律抛普通异常（外层会翻成 result + isError=true，模型能看到并改策略）。
      2. 参数已经合法的情况下还要再兜一层：比如 start_line 超过总行数 ——
         这件事只有读了文件才知道，所以只能在这儿判。判出来抛 InvalidParams 也认，
         但要清楚：经由分发器走过来时，它会被当成 isError。
      3. 输出是给模型看的文本，不是给人看的。不许带绝对路径（客户端会把工具结果
         原样记进日志，等于把主机目录结构送出去）。

    三个工具各自的契约：

    search_notes(query, top_k=5)
        1. 只搜正文（用 _parse_frontmatter 剥掉 frontmatter），大小写不敏感，
           子串匹配。为什么剥：tags 里写过的词会让命中次数虚高，而虚高在排障时
           看起来就像工具坏了。
        2. 文件名也参与：正文一次都没命中、但路径里有这个词 → 记 1 处。
        3. 排序：命中次数降序，次数相同按相对路径字典序。
        4. top_k 传进来可能是 999，clamp 到 TOP_K_MAX；没传时默认 TOP_K_DEFAULT。
        5. 输出两段结构：
               第一行：命中 N 篇（query：<原样的 query>）
               每篇一行：- <相对路径>（M 处）｜首个命中 Lx，
                         用 read_note(rel=..., start_line=..., max_lines=30) 只读那一段
               「（M 处）」这四个字符是检查器认的锚点，追加内容一律放在它后面。
           零命中不是异常，给一句有出路的提示：
               命中 0 篇（query：xxx）
               没有匹配的笔记。可以试试换个词，或用 list_tags 看看库里有哪些分类。
        6. 读不出 UTF-8 的笔记跳过，不要让一篇坏文件毁掉整个搜索。

    read_note(rel, start_line=1, max_lines=200)
        1. 空文件 → 返回 "（这篇是空的）"，不抛异常。
        2. start_line 超过文件总行数 → InvalidParams（参数不合理，调用方能改）。
        3. max_lines 超过 MAX_LINES_MAX → clamp。
        4. 输出：
               第一行：<归一后的相对路径> 第 <a>–<b> 行（共 <n> 行）
               之后每行：<行号> | <该行原文>
             行号是文件里的真实行号（含 frontmatter 那几行），这样「引用第 12 行」
             才能被别的人打开文件核对。
        5. 被截断时（还有行没显示），末尾必须多一行：
               …（还有 N 行未显示，用 start_line=<下一行行号> 继续）
           截断而不提示，等于让模型以为「这篇到这儿就结束了」——
           它会基于半篇写结论，而且没人报错。

    list_tags()
        1. 扫所有 .md，取 frontmatter 里的 tags，按 tag 聚合文件数。
        2. 输出：第一行「标签 N 个」，之后每个 tag 一行「- <tag>（M 篇）」，
           按 tag 的字典序（str 排序，不是按篇数）。
        3. 一个 tag 都没有时，给一句怎么加 tag 的提示。

    Returns:
        工具结果文本。它会是 content[0].text —— 模型只能读到这个字符串。
    """
    root = root or NOTES_ROOT

    if name == TOOL_SEARCH:
        query = args.get("query") or ""
        # 没传时用默认值；传了也可能超上限（validate 故意放行），clamp 而不是报错。
        top_k = args.get("top_k")
        top_k = TOP_K_DEFAULT if top_k is None else min(top_k, TOP_K_MAX)

        lowered = query.lower()
        hits: list[tuple[int, str, int]] = []  # (命中次数, 相对路径, 首个命中行号)
        for path in _scan_notes(root):
            try:
                text = _read_text(path)
            except Exception:
                # 一篇坏文件不该毁掉整个搜索：读不出来就跳过。
                continue
            _, body = _parse_frontmatter(text)  # 只搜正文，tags 里的词会让命中数虚高
            count = body.lower().count(lowered)
            rel = path.relative_to(root).as_posix()
            # body 是从 frontmatter 之后切出来的，行号要加回被剥掉的那几行。
            # 没有 frontmatter 时 _parse_frontmatter 原样返回 text，offset 自然为 0。
            offset = len(text.split("\n")) - len(body.split("\n"))
            first_line = 0
            if count:
                for i, body_line in enumerate(body.split("\n")):
                    if lowered in body_line.lower():
                        first_line = offset + i + 1
                        break
            if count == 0 and lowered in rel.lower():
                count = 1  # 正文零命中但文件名里有这个词 → 记 1 处
                first_line = 1
            if count > 0:
                hits.append((count, rel, first_line))

        # 命中次数降序；次数相同按相对路径字典序，保证结果稳定。
        hits.sort(key=lambda item: (-item[0], item[1]))
        total = len(hits)
        lines = [f"命中 {total} 篇（query：{query}）"]
        if not hits:
            lines.append(
                "没有匹配的笔记。可以试试换个词，或用 list_tags 看看库里有哪些分类。"
            )
        for count, rel, first_line in hits[:top_k]:
            line = f"- {rel}（{count} 处）"
            if first_line:
                line += (
                    f"｜首个命中 L{first_line}"
                    f"，用 read_note(rel=\"{rel}\", start_line={max(1, first_line - 3)}, max_lines=30)"
                    " 只读那一段"
                )
            lines.append(line)
        return "\n".join(lines)

    if name == TOOL_READ:
        path = _safe_join(root, args["rel"])
        rel = path.relative_to(
            root.resolve()
        ).as_posix()  # 归一后的相对路径，绝不输出绝对路径
        text = _read_text(path)  # 读不出 UTF-8 → RuntimeError → 外层 isError
        lines_all = text.split("\n")
        # 文件以换行结尾时 split 会多出一个空尾元素，不算真实的一行。
        if lines_all and lines_all[-1] == "":
            lines_all.pop()
        n = len(lines_all)
        if n == 0:
            return "（这篇是空的）"

        start_line = args.get("start_line") or 1
        if start_line > n:
            # 只有读了文件才知道「起点超出总行数」——参数不合理，调用方能改。
            raise InvalidParams(f"start_line={start_line} 超出总行数 {n}")
        max_lines = args.get("max_lines")
        max_lines = (
            MAX_LINES_DEFAULT if max_lines is None else min(max_lines, MAX_LINES_MAX)
        )

        end = min(start_line - 1 + max_lines, n)  # 显示到第几行（含，1-based）
        header = f"{rel} 第 {start_line}–{end} 行（共 {n} 行）"
        body = [f"{i} | {lines_all[i - 1]}" for i in range(start_line, end + 1)]
        if end < n:
            # 截断必须说清还剩多少、从哪继续 —— 否则模型以为这篇到此为止，会基于半篇写结论。
            body.append(f"…（还有 {n - end} 行未显示，用 start_line={end + 1} 继续）")
        return "\n".join([header, *body])

    if name == TOOL_TAGS:
        counts: dict[str, int] = {}
        for path in _scan_notes(root):
            try:
                text = _read_text(path)
            except Exception:
                continue  # 与搜索同口径：坏文件跳过，不毁掉整个列表
            tags, _ = _parse_frontmatter(text)
            for tag in tags:
                counts[tag] = counts.get(tag, 0) + 1

        if not counts:
            return (
                "标签 0 个\n"
                "没有任何标签。在笔记开头的 frontmatter 里加一行「tags: 标签1, 标签2」即可。"
            )
        # 按 tag 字典序（str 排序），不是按篇数 —— 稳定比「热门优先」更重要。
        lines = [f"标签 {len(counts)} 个"]
        lines += [f"- {tag}（{counts[tag]} 篇）" for tag in sorted(counts)]
        return "\n".join(lines)

    # 走到这里说明分发器放行了一个不存在的工具名 —— 不该发生，兜底成执行失败。
    raise RuntimeError(f"未知工具：{name}")


def serve_stream(inp: TextIO, out: TextIO, root: Path | None = None) -> dict:
    """S3 · 主循环：这个进程靠什么活着。

    契约：

      1. 循环里用 inp.readline() 读；返回 "" 就是 EOF，跳出循环。
      2. 读到的内容拼进 buffer，用昨天的 decode_frames(buffer) 切帧，
         把返回的 rest 留在 buffer 里等下一次 read。
         说清一件事免得白折腾：readline() 一定读到换行才返回，所以这里的 rest
         实际上恒为空串、「半包」只会在 EOF 那一轮出现。仍要留 rest，是因为
         真实 SDK 常用 read(n) 而非 readline —— 换成 read(n) 时结构不用改。
      3. 每条消息交给 handle_message(msg, session, 今天的 registry)：
         返回 dict 就用 encode_message 编成一行写进 out；返回 None 就什么都不写。
         用 for 遍历 msgs 而不是只取 msgs[0]：现在只会有一条，但改成 read(n) 之后
         一次就可能是三条，写死取第一条会静默丢掉后面两条。
      4. decode_frames 抛 ProtocolError 时：
         往 out 写一条 error（code 用 exc.code，id 用 None），
         并且必须把 buffer 清空，然后继续下一轮。
         不清空的后果：那条坏行会永远留在 buffer 里，之后每一条正常消息
         都会被它连累报同一个错 —— 客户端看到的现象是「server 从某一刻起全错」，
         而它自己不知道那条坏行是什么时候进来的。
      5. out 上只许出现协议行。任何日志、任何 print 调试，一律 file=sys.stderr。
         这一条没有报错提示，坏了只会表现为客户端「偶发 JSON 解析错误」。
      6. 正常结束时返回 session（检查器会读它的 initialized）。EOF 那一轮读到的
         半条消息不许当消息发出去 —— 它没写完，客户端也没有在等它的回包。

    Args:
        inp: 输入流（真跑时是 sys.stdin，自检时是 io.StringIO）。
        out: 输出流（真跑时是 sys.stdout）。
        root: 笔记库根目录，None 表示用模块级 NOTES_ROOT。

    Returns:
        session dict。
    """
    root = root or NOTES_ROOT
    session = new_session()
    registry = make_registry(root)
    buffer = ""  # 跨轮次的状态：上一轮没切完的半条消息攒在这儿

    while True:
        line = inp.readline()
        if line == "":  # EOF：流关了，这一局结束
            break
        buffer += line

        try:
            msgs, rest = decode_frames(buffer)
        except ProtocolError as exc:
            # 坏帧要变成一条响应，不能让它穿透把进程弄死。
            out.write(
                encode_message(
                    {
                        "jsonrpc": "2.0",
                        "id": None,  # 坏帧里取不出可靠的 id，按协议回 null
                        "error": {"code": exc.code, "message": str(exc)},
                    }
                )
            )
            out.flush()
            # 必须清空：不清空的话那条坏行永远留在 buffer 里，
            # 之后每条正常消息都被它连累报同一个错（客户端看到的是「server 全错了」）。
            buffer = ""
            continue

        buffer = rest  # readline 下恒为空串；换成 read(n) 时这里就是真正的半包
        # 用 for 而不是只取 msgs[0]：一次 read 可能切出多条，写死取第一条会静默丢掉其余。
        for msg in msgs:
            reply = handle_message(msg, session, registry)
            if reply is None:  # notification：协议规定不许回包
                continue
            out.write(encode_message(reply))
            out.flush()

    return session


def to_openai_tools(tools: list[dict]) -> list[dict]:
    """S4（加分）· MCP 的 tools 条目 → DeepSeek 认的 tools 形状。



    昨天 M3 做的是反方向（OpenAI → MCP）。今天这一趟是 Day3 的接口：
    接进 p1_v01 时，你得把 server 报上来的工具清单翻译成模型认的格式。

    契约：
      1. 返回 list[dict]，每项 {"type": "function", "function": {...}}。
      2. function 里三样：name、description、parameters。
         parameters 是 inputSchema 的深拷贝（不是同一个对象 —— 上游改 schema
         不该悄悄改掉你的清单）。
      3. 不许带 inputSchema 这个键：模型那边不认识它。
      4. 不修改入参。

    提示：三行就能写完。写完用 --demo 表③ 对一眼左右两边。
    """
    # 方向与昨天 M3 相反：MCP 条目扁平（name 在顶层），OpenAI 包一层 function。
    # parameters 必须深拷贝 —— 上游之后改 schema 不该悄悄改掉你已经发给模型的清单。
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": copy.deepcopy(tool["inputSchema"]),
            },
        }
        for tool in tools
    ]


# ===============================================================
# 四、装配（给好的，不用改）
# ===============================================================


def make_registry(root: Path | None = None) -> dict[str, dict]:
    """把 build_tools() 的三份声明、validate_args、call_tool 装配成 handle_message 要的形状。

    handle_message 需要每项有 description / inputSchema / validate / fn：
        spec["validate"](arguments) 抛 InvalidParams → 它翻成 -32602
        spec["fn"](**arguments)     抛任何异常     → 它翻成 isError=true
    两个出口靠「哪一步抛的」分开，所以校验和干活必须是两个函数，不能合成一个。
    """
    registry: dict[str, dict] = {}
    for tool in build_tools():
        name = tool["name"]

        def checker(arguments: dict, _name: str = name) -> None:
            validate_args(_name, arguments, root=root)

        def runner(_name: str = name, **kwargs: Any) -> str:
            return call_tool(_name, kwargs, root=root)

        registry[name] = {
            "description": tool["description"],
            "inputSchema": tool["inputSchema"],
            "validate": checker,
            "fn": runner,
        }
    return registry


def _preflight() -> None:
    """硬依赖检查：昨天的 M1/M2/M3 必须能用，否则今天写的全是悬空的。

    每个探针用自己那份样本数据 —— 别拿一份 messages 去喂所有探针（会 KeyError，
    然后被误报成「你没写完」）。
    """
    problems: list[str] = []

    try:
        msgs, rest = decode_frames(
            '{"jsonrpc":"2.0","id":1,"method":"ping"}\n{"jsonrpc":"2.0","id":2,"meth'
        )
        if len(msgs) != 1 or not rest.startswith('{"jsonrpc"'):
            problems.append("decode_frames：期望 1 条完整 + 1 条半包，实际对不上")
    except NotImplementedError:
        problems.append("decode_frames（昨天 M1）还没写")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"decode_frames 抛了 {type(exc).__name__}: {exc}")

    try:
        session = new_session()
        first = handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": LATEST, "clientInfo": {"name": "probe"}},
            },
            session,
            DAY1_REGISTRY,
        )
        if not first or "result" not in first:
            problems.append("handle_message：initialize 没回 result")
        second = handle_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            session,
            DAY1_REGISTRY,
        )
        if second is not None:
            problems.append("handle_message：notification 回包了（协议规定不许回）")
        third = handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, session, DAY1_REGISTRY
        )
        if "tools" not in (third or {}).get("result", {}):
            problems.append("handle_message：tools/list 没回 tools")
    except NotImplementedError:
        problems.append("handle_message（昨天 M2）还没写")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"handle_message 抛了 {type(exc).__name__}: {exc}")

    try:
        got = to_mcp_tool(
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "x",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            }
        )
        if got.get("name") != "echo" or "inputSchema" not in got:
            problems.append("to_mcp_tool（昨天 M3）行为不对")
    except NotImplementedError:
        problems.append("to_mcp_tool（昨天 M3，加分）还没写 —— 它只被 S4 用到")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"to_mcp_tool 抛了 {type(exc).__name__}: {exc}")

    if problems:
        print("前置条件不满足，先补齐昨天那三个函数：", file=sys.stderr)
        for item in problems:
            print(f"  - {item}", file=sys.stderr)
        print("昨天那份：.venv/bin/python w10_mcp_skeleton.py", file=sys.stderr)
        raise SystemExit(2)


# ===============================================================
# 五、假语料（给好的，不用改）
# ===============================================================

BASE_FILES: dict[str, str] = {
    "01-方法论.md": (
        "---\n"
        "tags: 方法论, 上下文\n"
        "---\n"
        "上下文工程是本周主题。\n"
        "上下文预算不写清楚，晚一点就会溢出。\n"
    ),
    "W9-阅读清单.md": (
        "---\n"
        "tags: W9, 上下文\n"
        "---\n"
        "# W9 · 上下文工程\n"
        "裁剪、外置、压缩、缓存：四个手法都要看上下文预算。\n"
        "压完还得能装得下 —— 压缩请求的输入也是上下文。\n"
    ),
    "sub/03-嵌套.md": (
        "---\n"
        "tags: 方法论\n"
        "---\n"
        "嵌套目录里的笔记，用来验「相对路径能读到子目录」。\n"
        "关键词：嵌套。\n"
    ),
    "05-文件名 含空格.md": "文件名里有空格，用来验工具不会被空格绊倒。\n",
    "04-空笔记.md": "",
    "notes.txt": "这不是 .md，read_note 应该拒。\n",
}


def build_corpus(root: Path) -> Path:
    """造一份假语料。数字都是设计好的，检查器里那几个数不是猜的：

    搜索「上下文」：W9-阅读清单 3 处、01-方法论 2 处（frontmatter 里的 tags 不算）
    搜索「关键词」：sub/03-嵌套 1 处
    搜索「w9」    ：W9-阅读清单 1 处（文件名 + 正文各含一处，大小写不敏感）
    搜索「批量命中」：bulk/ 下 25 篇，用来测 top_k 的默认值与上限
    08-长文件     ：450 行，用来测 max_lines 的默认值 200 与上限 400
    07-坏编码     ：GBK 字节，read_note 必须抛「读不出」，不能读成半篇
    """
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in BASE_FILES.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    long_lines = [f"第 {i} 行：填充内容，只为了把行数堆到 450。" for i in range(1, 451)]
    (root / "08-长文件.md").write_text("\n".join(long_lines) + "\n", encoding="utf-8")

    (root / "07-坏编码.md").write_bytes("中文内容是 GBK 编码".encode("gbk"))

    bulk = root / "bulk"
    bulk.mkdir(parents=True, exist_ok=True)
    for i in range(25):
        (bulk / f"{i:02d}-批量.md").write_text(
            f"这篇是为了测 top_k 造的，正文里有批量命中这个词。\n", encoding="utf-8"
        )
    return root


def _tmp_corpus() -> Path:
    """临时目录里的语料。用 tempfile 而不是项目目录：检查器不该动你的真实笔记。"""
    holder = Path(tempfile.mkdtemp(prefix="w10srv_"))
    return build_corpus(holder / "notes")


# ===============================================================
# 六、检查器（给好的，不用改）
# ===============================================================


def _expect_invalid(fn: Callable[[], Any], label: str) -> tuple[str, str]:
    """断言「这里必须抛 InvalidParams」。抛了别的类型也算错，理由要写清。"""
    try:
        got = fn()
    except InvalidParams:
        return label, "ok"
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        return label, f"抛了 {type(exc).__name__}（该抛 InvalidParams）：{exc}"
    return label, f"没抛异常，直接返回了 {str(got)[:40]!r}"


def _expect_plain_error(fn: Callable[[], Any], label: str) -> tuple[str, str]:
    """断言「这里必须抛普通异常（不是 InvalidParams）」。

    为什么这条重要：参数错与执行错的出口不同。文件不存在如果报 -32602，
    模型会以为「路径写错了」然后一直改路径；它该知道的是「这个路径没错，但没这文件」。
    """
    try:
        got = fn()
    except NotImplementedError:
        raise
    except InvalidParams as exc:
        return label, f"抛了 InvalidParams（该是普通的执行失败）：{exc}"
    except Exception:
        return label, "ok"
    return label, f"没抛异常，直接返回了 {str(got)[:40]!r}"


def _count_result_lines(text: str, prefix: str = "- ") -> list[str]:
    return [line for line in text.split("\n") if line.startswith(prefix)]


def _check_s1() -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    tools = build_tools()

    if not isinstance(tools, list):
        return [("返回必须是 list", f"实际是 {type(tools).__name__}")]
    rows.append(
        ("返回 3 份工具声明", "ok" if len(tools) == 3 else f"实际 {len(tools)} 份")
    )

    names = [t.get("name") for t in tools if isinstance(t, dict)]
    rows.append(
        (
            "顺序与名字",
            "ok"
            if names == list(TOOL_ORDER)
            else f"实际 {names}，期望 {list(TOOL_ORDER)}",
        ),
    )

    missing_keys: list[str] = []
    for tool in tools:
        if not isinstance(tool, dict):
            missing_keys.append(f"{tool!r} 不是 dict")
            continue
        for key in ("name", "description", "inputSchema"):
            if key not in tool:
                missing_keys.append(f"{tool.get('name')} 缺 {key}")
        extra = set(tool) - {"name", "description", "inputSchema"}
        if extra:
            missing_keys.append(f"{tool.get('name')} 多了键 {sorted(extra)}")
    rows.append(
        (
            "每份只有 name/description/inputSchema",
            "ok" if not missing_keys else "；".join(missing_keys),
        )
    )

    short_desc: list[str] = []
    for tool in tools:
        description = tool.get("description") or ""
        if not isinstance(description, str) or len(description) < 20:
            short_desc.append(f"{tool.get('name')} 只有 {len(description)} 字符")
        elif "TODO" in description:
            short_desc.append(f"{tool.get('name')} 的 description 还是 TODO")
    rows.append(
        ("description 至少 20 字符", "ok" if not short_desc else "；".join(short_desc))
    )

    bad_type: list[str] = []
    for tool in tools:
        schema = tool.get("inputSchema") or {}
        if schema.get("type") != "object":
            bad_type.append(f"{tool.get('name')} type={schema.get('type')!r}")
        if not isinstance(schema.get("properties"), dict):
            bad_type.append(f"{tool.get('name')} properties 不是 dict")
        required = schema.get("required")
        if not isinstance(required, list):
            bad_type.append(f"{tool.get('name')} required 不是 list")
            continue
        lost = [name for name in required if name not in schema.get("properties", {})]
        if lost:
            bad_type.append(
                f"{tool.get('name')} 的 required 里有 properties 没有的 {lost}"
            )
    rows.append(
        (
            "inputSchema 形状正确（required 都在 properties 里）",
            "ok" if not bad_type else "；".join(bad_type),
        )
    )

    by_name = {t.get("name"): t for t in tools}
    search_schema = (by_name.get(TOOL_SEARCH) or {}).get("inputSchema") or {}
    top_k_schema = (search_schema.get("properties") or {}).get("top_k") or {}
    ok_top_k = (
        top_k_schema.get("maximum") == TOP_K_MAX
        and top_k_schema.get("minimum") == 1
        and top_k_schema.get("type") == "integer"
    )
    rows.append(
        (
            f"search_notes 声明了 top_k 上限 {TOP_K_MAX}",
            "ok"
            if ok_top_k
            else f"实际 {top_k_schema}（schema 里不写上限，模型就会一直传大值）",
        )
    )

    read_schema = (by_name.get(TOOL_READ) or {}).get("inputSchema") or {}
    max_lines_schema = (read_schema.get("properties") or {}).get("max_lines") or {}
    ok_max_lines = (
        max_lines_schema.get("maximum") == MAX_LINES_MAX
        and max_lines_schema.get("minimum") == 1
    )
    rows.append(
        (
            f"read_note 声明了 max_lines 上限 {MAX_LINES_MAX}",
            "ok" if ok_max_lines else f"实际 {max_lines_schema}",
        )
    )

    tags_schema = (by_name.get(TOOL_TAGS) or {}).get("inputSchema") or {}
    ok_tags = tags_schema.get("properties") == {} and tags_schema.get("required") == []
    rows.append(("list_tags 声明为无参数", "ok" if ok_tags else f"实际 {tags_schema}"))

    shared: list[str] = []
    for i in range(len(tools)):
        for j in range(i + 1, len(tools)):
            if tools[i].get("inputSchema") is tools[j].get("inputSchema"):
                shared.append(
                    f"{tools[i].get('name')} 与 {tools[j].get('name')} 共用同一个 schema 对象"
                )
    rows.append(("三份 schema 互不共享引用", "ok" if not shared else "；".join(shared)))

    # 污染测试：改返回值，不该影响下一次 build_tools()
    before = json.dumps(build_tools(), ensure_ascii=False, sort_keys=True)
    tools[0]["inputSchema"].setdefault("properties", {})["__污染__"] = {
        "type": "string"
    }
    after = json.dumps(build_tools(), ensure_ascii=False, sort_keys=True)
    rows.append(
        (
            "改动返回值不污染下一次调用",
            "ok"
            if "__污染__" not in after and before == after
            else "返回的 inputSchema 直接引用了模块内部对象",
        )
    )

    return rows


def _check_s2() -> list[tuple[str, str]]:
    """S2 组：只验 validate_args —— 它判得对不对，以及它有没有越界去判「世界」。"""
    root = _tmp_corpus()
    rows: list[tuple[str, str]] = []

    def check(name: str, **args: Any) -> None:
        validate_args(name, args, root=root)

    def ok_if_no_raise(label: str, fn: Callable[[], Any], why: str) -> tuple[str, str]:
        try:
            fn()
            return label, "ok"
        except NotImplementedError:
            raise
        except Exception as exc:  # noqa: BLE001
            return label, f"抛了 {type(exc).__name__}：{exc}（{why}）"

    rows.append(
        _expect_invalid(
            lambda: validate_args(TOOL_SEARCH, "上下文", root=root), "args 不是 dict"
        )
    )
    rows.append(_expect_invalid(lambda: check(TOOL_SEARCH, query="   "), "空 query"))
    rows.append(
        _expect_invalid(
            lambda: check(TOOL_SEARCH, query="上下文", top_k="5"), "top_k 是字符串"
        )
    )
    rows.append(
        _expect_invalid(
            lambda: check(TOOL_SEARCH, query="上下文", top_k=True), "top_k 是 bool"
        )
    )
    rows.append(
        _expect_invalid(lambda: check(TOOL_SEARCH, query="上下文", top_k=0), "top_k=0")
    )
    rows.append(
        _expect_invalid(
            lambda: check(TOOL_SEARCH, query="上下文", kwarg=1), "不认识的键"
        )
    )

    rows.append(
        ok_if_no_raise(
            f"top_k 超上限不算参数错（交给执行侧 clamp 到 {TOP_K_MAX}）",
            lambda: check(TOOL_SEARCH, query="上下文", top_k=999),
            "上限是保护自己的余量，调用方想多要几条是合理请求",
        )
    )

    rows.append(_expect_invalid(lambda: check(TOOL_READ, rel=""), "rel 是空串"))
    rows.append(
        _expect_invalid(lambda: check(TOOL_READ, rel="notes.txt"), "非 .md 文件")
    )
    rows.append(_expect_invalid(lambda: check(TOOL_READ, rel="../外面.md"), "越界路径"))
    rows.append(
        _expect_invalid(lambda: check(TOOL_READ, rel="/etc/passwd"), "绝对路径")
    )
    rows.append(
        _expect_invalid(
            lambda: check(TOOL_READ, rel="01-方法论.md", start_line=0), "start_line=0"
        )
    )
    rows.append(
        _expect_invalid(
            lambda: check(TOOL_READ, rel="01-方法论.md", max_lines=True),
            "max_lines 是 bool",
        )
    )

    rows.append(
        ok_if_no_raise(
            "合法的 .. 归一后不算越界",
            lambda: check(TOOL_READ, rel="sub/../01-方法论.md"),
            "resolve 之后仍在库内就该放行",
        )
    )
    rows.append(
        ok_if_no_raise(
            "文件不存在不归它管（不许在这儿查存在性）",
            lambda: check(TOOL_READ, rel="99-没有这篇.md"),
            "查了存在性，「没这个文件」就会变成 -32602，模型会一直改路径",
        )
    )
    rows.append(
        ok_if_no_raise(
            "list_tags 传多余参数不报错",
            lambda: check(TOOL_TAGS, whatever=1),
            "客户端可能带空对象",
        )
    )

    return rows


def _check_s3() -> list[tuple[str, str]]:
    """S3 组：只验 call_tool —— 活了没活对，世界不配合时出哪个口。"""
    root = _tmp_corpus()
    rows: list[tuple[str, str]] = []

    def call(name: str, **args: Any) -> str:
        """调工具；万一它抛了，折成一个带记号字符串，让这一条断言红，而不是整组崩掉。

        为什么不让它抛出去：整组崩掉只报一行「抛了 XXX」，后面十几条断言全都没跑 ——
        你会以为只错了一处。
        """
        try:
            return call_tool(name, args, root=root)
        except NotImplementedError:
            raise
        except Exception as exc:  # noqa: BLE001
            return f"⛔ {type(exc).__name__}: {exc}"

    # ---- search_notes ----
    text = call(TOOL_SEARCH, query="上下文")
    rows.append(
        (
            "搜索命中篇数",
            "ok" if "命中 2 篇" in text else f"实际首行 {text.split(chr(10))[0]!r}",
        )
    )

    lines = _count_result_lines(text)
    first_rel = lines[0] if lines else ""
    rows.append(
        (
            "按命中次数降序（W9 在前）",
            "ok"
            if first_rel.startswith("- W9-阅读清单.md")
            else f"第一行是 {first_rel!r}",
        )
    )
    rows.append(
        (
            "命中次数写对了（W9 3 处 / 01 2 处）",
            "ok"
            if "W9-阅读清单.md（3 处）" in text and "01-方法论.md（2 处）" in text
            else f"实际 {lines}",
        )
    )

    case_text = call(TOOL_SEARCH, query="w9")
    rows.append(
        (
            "大小写不敏感且文件名参与",
            "ok"
            if "命中 1 篇" in case_text and "W9-阅读清单.md" in case_text
            else f"实际 {case_text[:60]!r}",
        )
    )

    default_text = call(TOOL_SEARCH, query="批量命中")
    default_lines = _count_result_lines(default_text)
    rows.append(
        (
            f"默认 top_k={TOP_K_DEFAULT}（25 篇命中只回 5 行）",
            "ok"
            if "命中 25 篇" in default_text and len(default_lines) == TOP_K_DEFAULT
            else f"回了 {len(default_lines)} 行",
        )
    )

    clamp_text = call(TOOL_SEARCH, query="批量命中", top_k=999)
    clamp_lines = _count_result_lines(clamp_text)
    rows.append(
        (
            f"top_k 超上限 clamp 到 {TOP_K_MAX}（不报错）",
            "ok"
            if "命中 25 篇" in clamp_text and len(clamp_lines) == TOP_K_MAX
            else f"回了 {len(clamp_lines)} 行",
        )
    )

    zero = call(TOOL_SEARCH, query="这段词库里没有")
    rows.append(
        (
            "零命中不是异常，且给出路",
            "ok"
            if "命中 0 篇" in zero and ("试试" in zero or "换" in zero)
            else f"实际 {zero[:60]!r}",
        )
    )

    # ---- read_note ----
    one = call(TOOL_READ, rel="01-方法论.md")
    rows.append(
        (
            "默认读全文（首行有第 1–N 行）",
            "ok"
            if re.search(r"01-方法论\.md 第 1–\d+ 行（共 \d+ 行）", one)
            else f"实际首行 {one.split(chr(10))[0]!r}",
        )
    )
    rows.append(
        (
            "每行带行号（n | 内容；行号是文件里的真实行号，不是正文的第几行）",
            "ok"
            if re.search(r"^4 \| 上下文工程是本周主题。$", one, re.M)
            else "行号格式不对，或行号从正文重新数了",
        )
    )

    nested = call(TOOL_READ, rel="sub/03-嵌套.md")
    rows.append(
        (
            "能读子目录",
            "ok" if "嵌套目录里的笔记" in nested else f"实际 {nested[:40]!r}",
        )
    )

    rows.append(
        _expect_invalid(
            lambda: call_tool(
                TOOL_READ, {"rel": "01-方法论.md", "start_line": 9999}, root=root
            ),
            "start_line 超出总行数 → InvalidParams（只有读了文件才知道）",
        )
    )

    normalized = call(TOOL_READ, rel="sub/../01-方法论.md")
    rows.append(
        (
            "合法的 .. 归一后不算越界",
            "ok"
            if "上下文工程是本周主题" in normalized
            else f"实际 {normalized[:40]!r}",
        )
    )

    rows.append(
        _expect_plain_error(
            lambda: call_tool(TOOL_READ, {"rel": "99-没有这篇.md"}, root=root),
            "文件不存在 → 普通异常",
        )
    )
    rows.append(
        _expect_plain_error(
            lambda: call_tool(TOOL_READ, {"rel": "07-坏编码.md"}, root=root),
            "坏编码 → 普通异常",
        )
    )

    empty = call(TOOL_READ, rel="04-空笔记.md")
    rows.append(
        (
            "空文件不抛，回一句说明",
            "ok"
            if not empty.startswith("⛔") and "空" in empty
            else f"实际 {empty[:40]!r}",
        )
    )

    long_default = call(TOOL_READ, rel="08-长文件.md")
    body_lines = [
        line for line in long_default.split("\n") if re.match(r"^\d+ \| ", line)
    ]
    rows.append(
        (
            f"max_lines 默认 {MAX_LINES_DEFAULT}",
            "ok"
            if len(body_lines) == MAX_LINES_DEFAULT
            else f"实际 {len(body_lines)} 行",
        )
    )
    rows.append(
        (
            f"截断时提示还剩多少行（450−{MAX_LINES_DEFAULT}=250）",
            "ok"
            if "还有 250 行" in long_default and "start_line=201" in long_default
            else "没提示或数字不对",
        )
    )

    long_clamped = call(TOOL_READ, rel="08-长文件.md", max_lines=10000)
    clamped_lines = [
        line for line in long_clamped.split("\n") if re.match(r"^\d+ \| ", line)
    ]
    rows.append(
        (
            f"max_lines 超上限 clamp 到 {MAX_LINES_MAX}",
            "ok"
            if len(clamped_lines) == MAX_LINES_MAX
            else f"实际 {len(clamped_lines)} 行",
        )
    )

    # ---- list_tags ----
    tags_text = call(TOOL_TAGS)
    tags_lines = _count_result_lines(tags_text)
    rows.append(
        (
            "标签数与计数（3 个；上下文 2 篇）",
            "ok"
            if "标签 3 个" in tags_text
            and "上下文（2 篇）" in tags_text
            and "方法论（2 篇）" in tags_text
            else f"实际 {tags_text[:80]!r}",
        )
    )
    rows.append(
        (
            "按 tag 字典序（W9 最前）",
            "ok"
            if tags_lines and tags_lines[0].startswith("- W9（1 篇）")
            else f"第一行 {tags_lines[0] if tags_lines else '空'!r}",
        )
    )
    rows.append(
        (
            "list_tags 传了多余参数不报错",
            "ok" if "标签 3 个" in call(TOOL_TAGS, whatever=1) else "多参数时失败了",
        )
    )

    return rows


def _script_lines() -> list[str]:
    """S3 用的一局剧本。10 条消息，覆盖握手、三类调用、坏帧、半包。"""

    def frame(obj: dict) -> str:
        return encode_message(obj)

    return [
        frame({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
        frame(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {
                    "protocolVersion": LATEST,
                    "clientInfo": {"name": "kevin-cli"},
                },
            }
        ),
        frame({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        frame({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}),
        frame(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": TOOL_SEARCH, "arguments": {"query": "上下文"}},
            }
        ),
        frame(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": TOOL_READ, "arguments": {"rel": "../外面.md"}},
            }
        ),
        frame(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": TOOL_READ, "arguments": {"rel": "99-没有这篇.md"}},
            }
        ),
        "这一行根本不是 JSON\n",  # 坏行：协议错误 + buffer 必须清空
        frame(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": TOOL_TAGS, "arguments": {}},
            }
        ),
        '{"jsonrpc":"2.0","id":99,"method":"tools/call","params":{"name":"list',  # 半包，没有换行
    ]


def _run_script() -> tuple[list[dict], dict, str]:
    """跑一局剧本，返回 (回包列表, session, 漏到 sys.stdout 上的东西)。"""
    root = _tmp_corpus()
    script = "".join(_script_lines())
    inp = io.StringIO(script)
    out = io.StringIO()

    # 把 sys.stdout 也接管住：日志打到 stdout 在真机上就是「客户端偶发 JSON 解析错误」，
    # 而在自检里如果不接管，它只会飘到终端上，断言永远看不见。
    leaked = io.StringIO()
    with contextlib.redirect_stdout(leaked):
        session = serve_stream(inp, out, root=root)

    raw = out.getvalue()
    replies: list[dict] = []
    for index, line in enumerate(raw.split("\n"), 1):
        if not line.strip():
            continue
        try:
            replies.append(json.loads(line))
        except json.JSONDecodeError:
            replies.append({"__bad__": line, "__line__": index})
    return replies, session, leaked.getvalue()


def _check_s4() -> list[tuple[str, str]]:
    """S4 组：走一局完整的连接 —— 四条消息规则、三个出口、坏帧恢复。"""
    rows: list[tuple[str, str]] = []
    replies, session, leaked = _run_script()
    root = _tmp_corpus()

    rows.append(
        (
            "一行都没漏到 sys.stdout（日志必须走 stderr）",
            "ok"
            if not leaked.strip()
            else f"stdout 上有 {len(leaked)} 字符：{leaked.strip()[:40]!r}（客户端会把它当坏帧）",
        )
    )

    dirty = [r for r in replies if "__bad__" in r]
    rows.append(
        (
            "out 上只有协议行（没有任何日志混进去）",
            "ok"
            if not dirty
            else f"第 {dirty[0]['__line__']} 行不是 JSON：{dirty[0]['__bad__'][:40]!r}",
        )
    )

    ids = [r.get("id") for r in replies]
    rows.append(
        (
            "回包条数与 id 序列（通知不回、半包不出）",
            "ok" if ids == [1, 2, 4, 5, 6, 7, None, 9] else f"实际 {ids}",
        )
    )

    def by_id(rid: Any) -> dict:
        for reply in replies:
            if reply.get("id") == rid:
                return reply
        return {}

    first = by_id(1)
    rows.append(
        (
            "握手前 tools/list → -32002",
            "ok"
            if (first.get("error") or {}).get("code") == ERR_NOT_INITIALIZED
            else f"实际 {first}",
        )
    )

    rows.append(
        (
            "notified 不回包（回包数比输入少 2）",
            "ok" if len(replies) == 8 else f"回了 {len(replies)} 条",
        )
    )

    listed = (by_id(4).get("result") or {}).get("tools")
    rows.append(
        (
            "tools/list 回的是今天这三份工具",
            "ok"
            if isinstance(listed, list)
            and [t.get("name") for t in listed] == list(TOOL_ORDER)
            else f"实际 {listed}",
        )
    )

    searched = by_id(5).get("result") or {}
    rows.append(
        (
            "工具的文本结果真的进了 content",
            "ok"
            if searched.get("isError") is False
            and isinstance(searched.get("content"), list)
            and "W9-阅读清单.md" in (searched["content"][0].get("text") or "")
            else f"实际 {str(searched)[:80]}",
        )
    )

    refused = by_id(6)
    rows.append(
        (
            "参数越界 → -32602（不是 isError）",
            "ok"
            if (refused.get("error") or {}).get("code") == ERR_INVALID_PARAMS
            else f"实际 {refused}",
        )
    )

    failed = by_id(7).get("result") or {}
    rows.append(
        (
            "文件不存在 → result + isError=true",
            "ok"
            if failed.get("isError") is True and "error" not in by_id(7)
            else f"实际 {str(failed)[:80]}",
        )
    )

    bad = [r for r in replies if (r.get("error") or {}).get("code") == ERR_PARSE]
    rows.append(
        (
            "坏行回一条 -32700",
            "ok"
            if len(bad) == 1 and bad[0].get("id") is None
            else f"实际 {len(bad)} 条",
        )
    )

    after_bad = by_id(9).get("result") or {}
    rows.append(
        (
            "坏行之后那条仍正常（buffer 被清空了）",
            "ok"
            if "标签 3 个" in str(after_bad)
            else f"实际 {str(after_bad)[:60]}（buffer 没清空，坏行把它毒死了）",
        )
    )

    rows.append(
        (
            "session 已置 initialized",
            "ok" if session.get("initialized") is True else f"实际 {session}",
        )
    )

    return rows


def _check_s5() -> list[tuple[str, str]]:
    """S5 组（加分）：形状转换 —— Day3 接线要用的那一行。"""
    rows: list[tuple[str, str]] = []
    tools = build_tools()
    snapshot = json.dumps(tools, ensure_ascii=False, sort_keys=True)

    converted = to_openai_tools(tools)
    rows.append(
        (
            "3 项且都是 type=function",
            "ok"
            if isinstance(converted, list)
            and len(converted) == 3
            and all(item.get("type") == "function" for item in converted)
            else f"实际 {str(converted)[:80]}",
        )
    )

    functions = [item.get("function") or {} for item in converted]
    rows.append(
        (
            "function 里有 name/description/parameters",
            "ok"
            if all({"name", "description", "parameters"} <= set(fn) for fn in functions)
            else f"实际 {[sorted(fn) for fn in functions]}",
        )
    )
    rows.append(
        (
            "不含 inputSchema 这个键（模型不认识）",
            "ok"
            if all("inputSchema" not in fn for fn in functions)
            else "还带着 inputSchema",
        )
    )

    shared = any(
        fn.get("parameters") is tools[i].get("inputSchema")
        for i, fn in enumerate(functions)
    )
    rows.append(
        (
            "parameters 是深拷贝不是同一个对象",
            "ok" if not shared else "直接引用了入参的 inputSchema",
        )
    )

    after = json.dumps(tools, ensure_ascii=False, sort_keys=True)
    rows.append(
        (
            "不修改入参",
            "ok" if after == snapshot else "把入参改了（上游的清单被你顺手改掉）",
        )
    )

    return rows


def _run_checks() -> int:
    groups = (
        ("S1 build_tools（工具声明）", _check_s1),
        ("S2 validate_args（只判参数）", _check_s2),
        ("S3 call_tool（三个工具的实现）", _check_s3),
        ("S4 serve_stream（主循环，跑一局）", _check_s4),
        ("S5 to_openai_tools（加分）", _check_s5),
    )
    print("=== W10 Day2 自检（零成本，不联网，只用临时语料）===")
    print("    声明 S1 ｜ 校验 S2 ｜ 执行 S3 ｜ 循环 S4 ｜ 形状转换 S5（加分）")
    print()

    _preflight()

    total = 0
    passed = 0
    missing = 0
    for label, fn in groups:
        print(f"  {label}")
        try:
            rows = fn()
        except NotImplementedError:
            print("    ⏳ 还没写")
            missing += 1
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"    ❌ 抛了 {type(exc).__name__}: {exc}")
            total += 1
            continue
        bad = 0
        for name, verdict in rows:
            total += 1
            if verdict == "ok":
                passed += 1
            else:
                bad += 1
                print(f"    ❌ {name} —— {verdict}")
        if bad == 0:
            print(f"    ✅ {len(rows)} 条断言全过")
    print()
    print(f"结果：{passed}/{total} 通过（还有 {missing} 项没写）")
    if missing or passed < total:
        print("自检全绿不等于学会 —— 文末 Q1–Q3 能答出来才算（--questions）")
    return 0


# ===============================================================
# 七、演示（给好的，不用改）
# ===============================================================


def _pad(text: str, width: int) -> str:
    """按显示宽度补齐。中文占两格，按 len() 算会错位。"""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(1, width - shown)


def _demo_tools() -> None:
    print("表① tools/list 会回什么（三份声明）")
    try:
        tools = build_tools()
    except NotImplementedError:
        print("  ⏳ S1 还没写，跳过")
        print()
        return
    print(f"  {_pad('name', 16)}{_pad('必填', 14)}{_pad('可选', 26)}schema 声明的上限")
    print("  " + "-" * 96)
    for tool in tools:
        schema = tool.get("inputSchema") or {}
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        optional = [k for k in props if k not in required]
        caps = []
        for key in optional:
            limit = props[key].get("maximum")
            if limit is not None:
                caps.append(f"{key}≤{limit}")
        print(
            f"  {_pad(str(tool.get('name')), 16)}"
            f"{_pad('、'.join(required) or '（无）', 14)}"
            f"{_pad('、'.join(optional) or '（无）', 26)}"
            f"{'、'.join(caps) or '—'}"
        )
    print()
    print("  读法：schema 里写上限，模型就不会一直传 999。但 schema 是提示不是保证 ——")
    print("       服务端照样要 clamp，S2 那两条断言就是验这个的。")
    print()


def _demo_session() -> None:
    print("表② 一局完整连接（走 serve_stream，9 条消息 + 1 条坏行 + 1 条半包）")
    try:
        replies, session, leaked = _run_script()
    except NotImplementedError:
        print("  ⏳ S4 还没写，跳过")
        print()
        return
    except Exception as exc:  # noqa: BLE001
        print(f"  ❌ 抛了 {type(exc).__name__}: {exc}")
        print("     契约要求坏帧被接住并回 -32700 —— 让异常穿出去，进程就死了。")
        print()
        return

    labels = {
        1: "握手前 tools/list",
        2: "initialize",
        4: "notified 之后 tools/list",
        5: "call search 上下文",
        6: "call read ../外面.md",
        7: "call read 不存在的文件",
        None: "坏行（根本不是 JSON）",
        9: "坏行之后 call list_tags",
    }
    print(f"  {_pad('id', 6)}{_pad('这一步', 28)}{_pad('回什么', 10)}detail")
    print("  " + "-" * 100)
    for reply in replies:
        rid = reply.get("id")
        label = labels.get(rid, "?")
        if "error" in reply:
            kind = "error"
            detail = f"{reply['error']['code']} {reply['error']['message'][:44]}"
        else:
            body = reply.get("result") or {}
            kind = "result"
            if "content" in body:
                detail = f"isError={body.get('isError')} {str((body['content'] or [{}])[0].get('text'))[:40]!r}"
            elif "tools" in body:
                detail = (
                    "tools=[" + ",".join(t.get("name", "") for t in body["tools"]) + "]"
                )
            elif "protocolVersion" in body:
                detail = f"protocolVersion={body['protocolVersion']}"
            else:
                detail = str(body)[:40]
        print(f"  {_pad(str(rid), 6)}{_pad(label, 28)}{_pad(kind, 10)}{detail}")
    print()
    print(
        f"  输入 10 条，回了 {len(replies)} 条：通知不回、半包不出、坏行回一条 -32700，"
    )
    print("  而它后面那条 list_tags 照常工作 —— 这就是「buffer 必须清空」在救你。")
    print("  session.initialized =", session.get("initialized"))
    if leaked.strip():
        print(
            f"  ⚠️ 有 {len(leaked)} 字符漏到了 sys.stdout —— 真机上这就是客户端解析失败：{leaked.strip()[:40]!r}"
        )
    print()


def _demo_errors() -> None:
    print(
        "表③ 六类失败各走哪个出口（走真分发：validate 抛 → -32602；执行抛 → isError）"
    )
    root = _tmp_corpus()
    try:
        registry = make_registry(root)
    except NotImplementedError:
        print("  ⏳ S1 还没写，跳过")
        print()
        return

    session = new_session()
    handle_message(
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": LATEST, "clientInfo": {"name": "demo"}},
        },
        session,
        registry,
    )
    handle_message(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}, session, registry
    )

    cases = [
        ("工具名写错", {"name": "nope", "arguments": {}}, "-32602"),
        (
            "search: query 是空串",
            {"name": TOOL_SEARCH, "arguments": {"query": " "}},
            "-32602",
        ),
        (
            "read: rel 越界",
            {"name": TOOL_READ, "arguments": {"rel": "../外面.md"}},
            "-32602",
        ),
        (
            "read: rel 指向不存在的文件",
            {"name": TOOL_READ, "arguments": {"rel": "99-没有.md"}},
            "isError",
        ),
        (
            "read: rel 指向坏编码文件",
            {"name": TOOL_READ, "arguments": {"rel": "07-坏编码.md"}},
            "isError",
        ),
        ("call list_tags（正常）", {"name": TOOL_TAGS, "arguments": {}}, "result"),
    ]

    print(f"  {_pad('这一步', 28)}{_pad('该走', 10)}实际")
    print("  " + "-" * 96)
    for index, (label, params, expect) in enumerate(cases, 1):
        msg = {"jsonrpc": "2.0", "id": index, "method": "tools/call", "params": params}
        try:
            got = handle_message(copy.deepcopy(msg), session, registry)
        except NotImplementedError:
            print("  ⏳ S2 或 S3 还没写，跳过")
            print()
            return
        except Exception as exc:  # noqa: BLE001
            print(
                f"  ❌ 抛了 {type(exc).__name__}: {exc}（分发器必须把失败翻成响应，不许穿透）"
            )
            print()
            return
        if got and "error" in got:
            outcome = f"error {got['error']['code']}：{got['error']['message'][:38]}"
        else:
            body = (got or {}).get("result") or {}
            content = (body.get("content") or [{}])[0]
            outcome = f"result isError={body.get('isError')}：{str(content.get('text')).replace(chr(10), ' / ')[:34]}"
        print(f"  {_pad(label, 28)}{_pad(expect, 10)}{outcome}")

    print()
    print(
        "  读法：上面三条是「请求不该被发出来」（validate 判的），中间两条是「请求合法但"
    )
    print(
        "       世界没配合」（执行时判的），最后一条是正常。出口混了，模型就再也看不到"
    )
    print(
        "       「这个工具失败过」—— 而「校验写在哪个函数里」直接决定走哪条，这是今天 S2/S3"
    )
    print("       必须分开的唯一理由。")
    print()

    print("  MCP 形状 → DeepSeek 形状（Day3 接线要用）")
    try:
        tools = to_openai_tools(build_tools())
    except NotImplementedError:
        print("  ⏳ S5 还没写，跳过")
        print()
        return
    sample = tools[0]
    print(
        f"    MCP   : {{'name': {build_tools()[0]['name']!r}, 'description': ..., 'inputSchema': {{...}}}}"
    )
    print(
        f"    OpenAI: {{'type': {sample.get('type')!r}, 'function': {sorted((sample.get('function') or {}))}}}"
    )
    print()


def _demo() -> None:
    _demo_tools()
    _demo_session()
    _demo_errors()


# ===============================================================
# 八、真开一个 server（给好的，不用改）
# ===============================================================


def _serve(root: Path | None = None) -> None:
    target = (root or NOTES_ROOT).resolve()
    if not target.is_dir():
        print(f"笔记库不存在：{target}", file=sys.stderr)
        raise SystemExit(2)
    count = len(_scan_notes(target))
    print(f"[server] notes_root={target} / {count} 篇 md", file=sys.stderr)
    print("[server] stdout 只走协议；日志走 stderr。Ctrl-D 退出。", file=sys.stderr)
    try:
        session = serve_stream(sys.stdin, sys.stdout, root=target)
    except NotImplementedError:
        print(
            "[server] serve_stream 还没写，先跑一次无参自检看缺哪几项", file=sys.stderr
        )
        raise SystemExit(2)
    print(
        f"[server] 连接结束，initialized={session.get('initialized')}", file=sys.stderr
    )


# ===============================================================
# 九、验收题（Q1–Q3）
# ===============================================================

QUESTIONS = [
    {
        "id": "Q1",
        "text": (
            "昨天的 M1 已经能切帧了，今天还用 serve_stream 又包了一层循环。\n"
            "     ① 这一层多出来的东西是什么？（说清它管的是哪件 M1 管不到的事）\n"
            "     ② 坏帧之后为什么必须清空 buffer？不清空的症状长什么样？\n"
            "     ③ 如果日志用 print 打到 stdout，客户端会报什么错、错在哪一行？"
        ),
        "hint": "回读正文 §3.2、§3.3。要点里必须有「buffer 是跨轮的状态」和「毒死后面所有消息」。",
        "answer": [
            "① M1 管的是「一段字符串里，哪几条是完整消息」，它不知道消息从哪来、回包往哪去、"
            "     一条之后还有没有下一条。serve_stream 管的是这一局的存活：跟流绑定（readline / EOF）、"
            "     把 rest 在轮次之间存住（readline 下它一直是空串，换成 read(n) 就不是了）、"
            "     把每条消息交给 handle_message、把回包编成一行写出去、"
            "     以及把「协议出错过」这件事变成一条响应而不是一次崩溃。"
            "     一句话：M1 是纯函数，S3 是有状态的循环 —— 状态就是 buffer 和 session。",
            "② decode_frames 是按 \\n 切的，切完的 parts[:-1] 被消费掉、rest 留在返回值里。"
            "     但它抛 ProtocolError 时没有返回值，调用方手里的 buffer 还留着那条坏行。"
            "     下一轮 buffer += 新读到的内容，再解码时坏行又被切一次 —— 于是每一条正常消息"
            "     都先撞上那条坏行，报同一个错。症状：客户端看到「从某一刻起每条请求都失败」，"
            "     而失败信息说的是那条坏行，时间戳却是后来的消息。不清空就是死循环式误报。",
            "③ 客户端报的是 JSON 解析错误，位置在它自己的读取缓冲里 —— 不是你 print 的那一行。"
            "     因为 stdout 是字节流，它按行切、按 JSON 解；你那行日志就是一行坏帧。"
            "     而它切到哪儿出错取决于缓冲怎么攒的，所以报出来的行号会飘。"
            "     致命的地方：你的 server 一切正常（日志都在），坏的是客户端那一侧，"
            "     它的报错里没有你的行号、没有你的函数名。所以规矩是日志一律 stderr。",
        ],
    },
    {
        "id": "Q2",
        "text": (
            "今天三个工具里，read_note 会遇到四种「不顺」：rel 是空串、rel 越界、\n"
            "     文件不存在、文件不是 UTF-8。\n"
            "     ① 四种各走哪个出口？判据是一句话，说出来。\n"
            "     ② 为什么「不存在」不能报 -32602？用模型接下来的行为说明。\n"
            "     ③ 为什么扩展名检查要排在越界检查之前？（顺序反了会多泄漏什么）\n"
            "     ④ 同样是抛 InvalidParams，写在 validate_args 里和写在 call_tool 里，\n"
            "        模型看到的有什么不同？为什么今天非要拆成两个函数？"
        ),
        "hint": "回读正文 §3.1 的 b/c 两条 + §2.7。要点里必须有「错在参数还是错在世界」和「出口按哪一步抛的分」。",
        "answer": [
            "① 空串、越界、非 .md、start_line 超界 → InvalidParams（-32602）；"
            "     不存在、坏编码 → 普通异常 → result + isError=true。"
            "     判据一句话：错在【参数】还是错在【世界】。参数是调用方能改的东西；"
            "     世界是「路径没错，但这台机器上没有这个文件 / 这份文件不是文本」。",
            "② 报 -32602 的意思是「你这条请求不该被发出来」，模型的下一步动作必然是改参数 ——"
            "     它会改拼写、换个相近的名字、再试一次、再试一次。它永远不会得出「这个文件不存在」"
            "     这个结论，因为协议层告诉它的是「我发错了」。而真实情况是它发得没错。"
            "     反过来，isError=true 会把「没有这个文件」作为一条工具结果交回对话，"
            "     模型读到之后可以换一篇读、或者如实告诉用户。",
            "③ 反了会帮调用方枚举文件。先判存在、再判扩展名的话，"
            "     「不存在」与「不是 .md」的报错文案不同 —— 拿一串候选路径打过去，"
            "     看报错落在哪个分支，就能问出「这个目录里有哪些文件、哪些是别的扩展名」。"
            "     这就是把目录结构当 oracle 用。所以顺序是：格式（不花代价就能判）→ 越界（安全边界）→"
            "     存在（要碰盘）→ 内容。",
            "④ 写在 validate_args 里：分发器在 validate 那一步接住 InvalidParams，回 error -32602 ——"
            "     模型看到的是「请求非法」，会去改参数。写在 call_tool 里：分发器的 fn 那一步"
            "     把任何异常都兜成 result + isError=true —— 同一句话，模型读到的是「工具执行失败」，"
            "     它会去换工具、换路，而不会去改那个其实写错的参数。"
            "     所以要拆：两个出口是按「哪一步抛的」分的，校验的位置就是出口的开关。"
            "     这也是 W6 三层分工（只判断 / 只干活）在这里第二次出现。",
        ],
    },
    {
        "id": "Q3",
        "text": (
            "今天这个 server 一共 100 多行，三个工具都是本地文件读写。\n"
            "     ① 它凭什么算「MCP server」而不是「一个普通脚本」？至少说两条。\n"
            "     ② 明天要把它接进 p1_v01.py 替掉硬编码的三个工具。最小改动是什么？\n"
            "        （说清「替掉」替的是哪一段、哪些东西必须保持不变）\n"
            "     ③ 如果这周只做一件事，你会选「把 server 接到 Agent 上」还是\n"
            "        「用 mcp SDK 重写一遍」？给出判据而不是结论。"
        ),
        "hint": "回读 §3.4 与 W10-阅读清单 §2.1。要点里必须有「发现」和「同一套语义、两个壳」。",
        "answer": [
            "① 两条：一是【发现】—— 客户端不需要内置任何工具定义，靠 initialize 协商 + tools/list"
            "     运行时拉清单，schema 由 server 现算；脚本是编译期写死的。"
            "     二是【进程边界 + 协议】—— 它跑在独立进程里，只通过 stdin/stdout 上的 JSON-RPC"
            "     说话，握手、版本、id 对账、错误分层都是协议的一部分；脚本是同一个进程里的函数调用。"
            "     补一条：能力可替换 —— 换成别人写的 server，客户端一行代码都不用改，这正是 M×N 变 M+N。",
            "② 替的是 p1_v01 里「tools schema 常量」和「本地工具分发器」这两段；"
            "     必须保持不变的是：messages 的形状（assistant 原样回传 + 每条 tool_call 都要有 tool 结果）、"
            "     task_ok / 判定器那一套尺子、上下文守卫与成本账本、以及三闸的顺序。"
            "     最小改动就是换掉「schema 从哪来」和「调用打到哪」两个函数体，循环本身不动 ——"
            "     如果循环要改，说明你在重写 Agent 而不是接线，那就容易把上周的尺子一起改坏。",
            "③ 判据是「这一周的时间要买什么」。买「能讲清 MCP 怎么落地」→ 接 Agent（一天的活，"
            "     产出是一局真跑证据，面试能讲「我把自研 server 接进了自己的循环」）。"
            "     买「会用 SDK」→ 重写（半天的活，但产出和昨天手写的那份重叠，能力增量小）。"
            "     我选接 Agent：SDK 的 API 三个月会变，协议与接线不会；而且接上之后第二天就有"
            "     真实数据可看（工具从哪来、调用怎么回），重写没有新信息。",
        ],
    },
]

# 答题区：先在这儿写，写完再跑 --questions 对照。三题各 4–6 行。
ANSWERS = """\
Q1 ·
答：① M1 的 decode_frames 是纯函数，只管「一段字符串里哪几条是完整消息」；serve_stream 管的是
       「这一局进程的存活」——跟流绑定（readline/EOF）、把 rest 跨轮次存住、逐条分发给
       handle_message、把回包编成一行写出去、把协议出错翻成响应而不是崩溃。多出来的状态就是
       buffer 和 session。② decode_frames 抛 ProtocolError 时没有返回值，调用方 buffer 里那条
       坏行还在；不清空则下一轮新消息拼上坏行再解码，又切出同一条坏行——每条正常消息都报同一个
       错，客户端看到「从某一刻起 server 全坏了」，且报错内容说的是那条旧坏行。③ 客户端按行切、
       按 JSON 解，stdout 上那行日志就是一行坏帧，报的是它自己读取缓冲里的 JSON 解析错误——
       行号取决于它怎么攒缓冲，会飘；你的 server 一切正常，排障时无从下手。所以日志一律 stderr。

Q2 ·
答：判据一句话：错在【参数】还是错在【世界】。① 空串、越界、非 .md 走 InvalidParams（-32602，
       validate_args 判）；不存在、坏编码走普通异常（result + isError=true，call_tool 判）。
       ② -32602 的含义是「请求不该发出来」，模型的下一步必然是改参数——换拼写、换相近名字、
       反复重试，永远不会得出「这文件不存在」的结论；isError 才能把「没有这个文件」作为工具
       结果送回对话，让它换一篇或如实告知。③ 若先判越界/存在再判扩展名，「不存在」与「非 .md」
       报错文案不同，拿一串候选路径打过去看报错落在哪个分支，就能枚举出目录里有哪些文件——
       把目录结构当 oracle 泄漏了。所以顺序：格式→越界→存在→内容。④ 同一个 InvalidParams，
       写在 validate_args 里被分发器的 validate 步接住 → error -32602，模型去改参数；写在
       call_tool 里被 fn 步兜住 → isError=true，模型以为工具坏了，去换工具换路而不会改那个
       真正写错的参数。两个出口按「哪一步抛的」分，校验的位置就是出口的开关，必须拆。

Q3 ·
答：① 一是【发现】：客户端不内置任何工具定义，靠 initialize 协商 + tools/list 运行时拉清单，
       schema 由 server 现算；普通脚本是编译期写死的。二是【进程边界 + 协议】：独立进程，只通过
       stdin/stdout 上的 JSON-RPC 说话，握手、版本协商、id 对账、错误分层（-32602 与 isError）
       都是协议行为；脚本是同进程函数调用。② 替的是 p1_v01 里「tools schema 常量」和「本地
       工具分发器」两段——schema 改为 server 的 tools/list 经 to_openai_tools 转换而来，调用
       改为发 tools/call 帧；必须保持不变的是 messages 形状（assistant 原样回传、每个 tool_call
       都要有 tool 结果）、task_ok 判定器、上下文守卫与成本账本、三闸顺序。循环本身不动，
       循环要改就说明在重写 Agent 而不是接线。③ 判据是「这一周的时间买什么」：买「能讲清 MCP
       怎么落地」→ 接 Agent，产出是一局真跑证据；买「会用 SDK」→ 重写，产出与手写那份重叠，
       能力增量小。选接 Agent——SDK 的 API 会过时，协议与接线的理解不会，且接上后有真实数据可看。

"""


def _questions() -> None:
    print("=== W10 Day2 验收题 ===")
    print(
        "规矩：先合上文件用自己的话说，卡住再看 hint。判分只看能不能答出要点，不看文采。"
    )
    print("答题位置：本文件末尾的 ANSWERS（写完再来看下面的对照）。")
    print()
    for q in QUESTIONS:
        print(f"{q['id']} · {q['text']}")
        print()
        print(f"    提示（卡住再看）：{q['hint']}")
        print()

    filled = re.sub(r"(答：\s*)", "", ANSWERS)
    filled = re.sub(r"Q\d ·", "", filled).strip()
    print("-" * 72)
    if not filled:
        print("ANSWER 区还是空的 —— 现在去写，别往下看。")
        print("-" * 72)
        return
    print("以下是对照要点 —— 上面三题先自己说完再看")
    print("-" * 72)
    for q in QUESTIONS:
        print(f"{q['id']} 对照要点")
        for line in q.get("answer") or ["（还没写）"]:
            print(f"  {line}")
        print()


# ===============================================================
# 十、入口
# ===============================================================


def main() -> int:
    args = sys.argv[1:]
    if "--demo" in args:
        _preflight()
        _demo()
        return 0
    if "--serve" in args:
        _preflight()
        _serve()
        return 0
    if "--questions" in args:
        _questions()
        return 0
    return _run_checks()


if __name__ == "__main__":
    raise SystemExit(main())
