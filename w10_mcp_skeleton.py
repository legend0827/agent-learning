#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
W10 Day 1 · MCP 协议骨架（无答案）

今天要写三个函数：

  M1 decode_frames   把 stdio 缓冲切成一条条 JSON-RPC 消息（含半包处理）
  M2 handle_message  一条消息进来，决定回什么
  M3 to_mcp_tool     OpenAI 的 tools 定义 → MCP 的 tools/list 条目（加分）

运行：
  .venv/bin/python w10_mcp_skeleton.py               # 自检（零成本、不联网）
  .venv/bin/python w10_mcp_skeleton.py --demo        # 三张表，看协议长什么样
  .venv/bin/python w10_mcp_skeleton.py --questions   # 验收题 Q1–Q3（答案写在文件末尾）

今天不花钱：本文件不发任何网络请求，也不需要 DEEPSEEK_API_KEY。

为什么先写这三个函数、不装 SDK：
  装 SDK 三十秒就能 echo 一个 server，但你会不知道「谁在替你做什么」。
  这三个函数正好是 SDK 遮住的三层：帧边界、握手状态、错误分层。
  写完再看 SDK，你能一眼认出哪一行是你的 M2、哪一行是你的 M3。
"""

from __future__ import annotations

import copy
import json
import unicodedata
from typing import Any, Callable

# ===============================================================
# 一、协议常量（给好的，不用改）
# ===============================================================

# MCP 的协议版本用日期命名。截止 2025-06 有三版，新的在前。
# 真实项目里以官方文档为准；这里只为了演示「版本协商」这件事。
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
LATEST = SUPPORTED_VERSIONS[0]

# JSON-RPC 2.0 的标准错误码 + MCP 自己加的一个
ERR_PARSE = -32700            # 收到的根本不是 JSON
ERR_INVALID_REQUEST = -32600  # 是 JSON，但不是合法请求（缺 jsonrpc / 缺 method）
ERR_METHOD_NOT_FOUND = -32601 # 方法名不认识
ERR_INVALID_PARAMS = -32602   # 方法认识，参数不合法（含「工具名不存在」）
ERR_INTERNAL = -32603         # 服务端自己崩了
ERR_NOT_INITIALIZED = -32002  # MCP 自加：还没握手就想干活

SERVER_INFO = {"name": "kevin-notes", "version": "0.1.0"}


class ProtocolError(Exception):
    """帧层/请求层不合法。带 code，方便直接翻成 JSON-RPC error。"""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class InvalidParams(Exception):
    """参数校验没通过。工具自己的 validate 抛这个，M2 翻成 -32602。"""


# ===============================================================
# 二、三个本地工具（给好的，不用改）
#     每个工具 = 描述 + 入参 schema + 校验器 + 实现
#     校验器和实现分开，是为了让「参数错」和「执行错」能走不同出口。
# ===============================================================


def _t_echo(text: str) -> str:
    return text


def _v_echo(args: dict) -> None:
    if not isinstance(args.get("text"), str):
        raise InvalidParams("text 必须是字符串")


def _t_add(a: int, b: int) -> int:
    return a + b


def _v_add(args: dict) -> None:
    for key in ("a", "b"):
        value = args.get(key)
        # bool 是 int 的子类，不排掉的话 True 会被当成 1
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidParams(f"{key} 必须是整数")


def _t_boom() -> str:
    raise RuntimeError("下游 503")


def _v_boom(args: dict) -> None:
    return None


REGISTRY: dict[str, dict[str, Any]] = {
    "echo": {
        "description": "把 text 原样返回。用于验证链路是否通。",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        "validate": _v_echo,
        "fn": _t_echo,
    },
    "add": {
        "description": "两个整数相加。用于验证参数类型校验。",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
        "validate": _v_add,
        "fn": _t_add,
    },
    "boom": {
        "description": "一定会失败的工具。用来观察「工具失败」长什么样。",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "validate": _v_boom,
        "fn": _t_boom,
    },
}


# ===============================================================
# 三、编码与两个小工具（给好的，不用改）
# ===============================================================


def encode_message(obj: dict) -> str:
    """把一条消息编码成「一行」。stdio 传输要求一条消息一行，中间不许有裸换行。

    注意：真实 server 里 json.dumps 遇到包含换行的字符串会转义成 \\n，所以这里
    天然满足「一行一条」；真正会出事的是你自己 print 的日志。
    """
    line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if "\n" in line:  # 兜底：万一有人传了 indent
        raise AssertionError("encode 之后仍含裸换行，客户端会把它切成两条")
    return line + "\n"


def _result(rid: Any, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _error(rid: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def new_session() -> dict:
    """一次连接的会话状态。M2 要往里写，检查器会读它。"""
    return {"initialized": False, "protocol": None, "client": None}


# ===============================================================
# 四、今天要写的三个函数
# ===============================================================


def decode_frames(buffer: str) -> tuple[list[dict], str]:
    """M1 · 把缓冲区切成完整消息，剩下半条原样退回。

    为什么需要这个函数：
        stdio 不是「一次 read = 一条消息」。内核缓冲区可能在任意字节处截断，
        你这次 read 到的是 `{"jsonrpc":"2.0","id":3,"meth`，下一次才补齐。
        如果每次 read 就直接 json.loads，你会随机崩在「消息很长」的那一条上，
        而且崩的位置看起来毫无规律。

    契约（照这个写，别加别减）：
        1. 按 "\\n" 切分。只有以 "\\n" 结尾的部分才算完整的一条。
        2. 最后一段没有 "\\n" 结尾 → 它是半条，放进返回值第二项 rest，原样保留。
        3. 空行（只有空白字符的行）跳过：既不算消息，也不进 rest。
        4. 每一行必须能 json.loads 成 dict，且 "jsonrpc" == "2.0"。
           否则抛 ProtocolError：
             解不出 JSON      → code=ERR_PARSE
             能解出但不是合法请求 → code=ERR_INVALID_REQUEST
        5. 返回值：(消息列表, rest)。没有完整消息时返回 ([], buffer)。

    提示：错误信息里带上「第几条」会好排障，但检查器只验 code，不验文案。

    Args:
        buffer: 上一次 rest + 这次新读到的内容拼起来的字符串。

    Returns:
        (msgs, rest)
    """
    parts = buffer.split("\n")
    
    rest = parts[-1]
    if not rest.strip():
        rest = ""

    msgs: list[dict] = []
    for index, line in enumerate(parts[:-1], 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProtocolError(ERR_PARSE, f"第 {index} 条不是合法 JSON：{exc}") from exc
        if not isinstance(obj, dict) or obj.get("jsonrpc") != "2.0":
            raise ProtocolError(
                ERR_INVALID_REQUEST,
                f"第 {index} 条不是合法的 JSON-RPC 2.0 消息（缺 jsonrpc 或不是对象）",
            )
        msgs.append(obj)

    return msgs, rest


def _failure_text(exc: Exception, args: dict) -> str:
    """把工具异常翻成两样模型能用的东西：哪一篇 + 为什么。

    绝对路径和 errno 一律不许出现：
      · /private/var/... /Users/kevin/... 是这台机器的目录布局。模型拿到它不会
        学到「这篇不存在」，反而会把它当成「可以照着重试的路径」，下一轮接着试；
      · [Errno 2] 是 Python 的说法，不是「这篇不存在」这个事实。

    篇名取【请求参数】里的 rel，不取异常里的 filename —— 后者是绝对路径，
    正是要剥掉的那个东西。
    """
    rel = args.get("rel") if isinstance(args, dict) else None
    if not isinstance(rel, str):
        rel = ""
    # IsADirectoryError 要先判：它和 FileNotFoundError 都是 OSError 的子类，
    # 顺序反了会被「找不到」吃掉，原因就说错了。
    if isinstance(exc, IsADirectoryError):
        why = "这是目录，不是笔记"
    elif isinstance(exc, FileNotFoundError):
        why = "这篇不存在"
    elif isinstance(exc, PermissionError):
        why = "没有读权限"
    elif isinstance(exc, UnicodeDecodeError):
        why = "不是 UTF-8 文本"
    else:
        why = f"执行失败（{type(exc).__name__}）"
    return f"{rel}：{why}" if rel else why


def handle_message(
    msg: dict, session: dict, registry: dict[str, dict]
) -> dict | None:
    """M2 · 一条消息进来，决定回什么。

    返回值有两种：
        回一个 dict   —— 要发给客户端的响应
        回 None       —— 这是 notification，协议规定不许回

    怎么判断是不是 notification：看有没有 "id" 键。没有就是。

    契约（顺序很重要，别调换）：

      A. msg["jsonrpc"] 不是 "2.0"
            → error(ERR_INVALID_REQUEST)，id 取 msg.get("id")（可能是 None）

      B. method 不是字符串
            → error(ERR_INVALID_REQUEST)

      C. method == "notifications/initialized"
            → session["initialized"] = True，返回 None
            （前提是之前 initialize 过；没 initialize 过就只是无视，返回 None）

      D. 还没 initialized，且 method != "initialize"
            → notification 就返回 None（不回），请求就返回 error(ERR_NOT_INITIALIZED)

      E. params 存在但不是 dict
            → notification 返回 None，请求返回 error(ERR_INVALID_PARAMS)

      F. method == "initialize"
            版本协商：客户端给的 protocolVersion 在 SUPPORTED_VERSIONS 里就回它，
            否则回 LATEST（不是报错 —— 规范里由客户端决定认不认）。
            写 session["protocol"] / session["client"]（client 取 params.clientInfo.name）
            返回 result = {
                "protocolVersion": <协商结果>,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            }

      G. method == "tools/list"
            返回 result = {"tools": [...]}，每个条目 = 
            {"name": 工具名, "description": desc, "inputSchema": schema}
            （用 registry 现算，别写死三行）

      H. method == "tools/call"
            params.name 不是字符串或 registry 里没有 → error(ERR_INVALID_PARAMS)
            params.arguments 不是 dict（缺省算 {}） → error(ERR_INVALID_PARAMS)
            然后：
              先 spec["validate"](args)，抛 InvalidParams → error(ERR_INVALID_PARAMS)
              再 spec["fn"](**args)，抛任何异常 → result 里 isError=True，
                  content=[{"type":"text","text": _failure_text(exc, args)}]
                  （只留「哪一篇 + 为什么」；绝对路径和 errno 不许进模型）
              成功 → result 里 isError=False，content 同上但 text 是 str(返回值)
            注意：这里两个出口不能混。工具「执行失败」是协议层的成功。

      I. 其它 method
            → error(ERR_METHOD_NOT_FOUND)

    排障提示：
        写完先跑 --demo 表②。它会按剧本发 7 条消息，你能一眼看出哪一条回错了。
         第 2 条（initialize 之后、notified 之前就 tools/list）是今天最容易错的一格。
    """
    rid = msg.get("id")
    is_notification = "id" not in msg

    def refuse(code: int, message: str) -> dict | None:
        return None if is_notification else _error(rid, code, message)

    if msg.get("jsonrpc") != "2.0":
        return refuse(ERR_INVALID_REQUEST, "jsonrpc 必须是 \"2.0\"")

    method = msg.get("method")
    if not isinstance(method, str):
        return refuse(ERR_INVALID_REQUEST, "method 必须是字符串")

    if method == "notifications/initialized":
        if session.get("protocol") is not None:
            session["initialized"] = True
        return None

    if not session.get("initialized") and method != "initialize":
        return refuse(ERR_NOT_INITIALIZED, "尚未完成 initialize 握手")

    params = msg.get("params")
    if params is not None and not isinstance(params, dict):
        return refuse(ERR_INVALID_PARAMS, "params 必须是对象")
    params = params or {}

    # 走到这里说明方法合法或未知，但 notification 一律不许回包（JSON-RPC 硬规矩）
    if is_notification:
        return None

    if method == "initialize":
        requested = params.get("protocolVersion")
        negotiated = requested if requested in SUPPORTED_VERSIONS else LATEST
        session["protocol"] = negotiated
        client_info = params.get("clientInfo")
        session["client"] = (
            client_info.get("name") if isinstance(client_info, dict) else None
        )
        return _result(
            rid,
            {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        )

    if method == "tools/list":
        tools = [
            {
                "name": name,
                "description": spec["description"],
                "inputSchema": spec["inputSchema"],
            }
            for name, spec in registry.items()
        ]
        return _result(rid, {"tools": tools})

    if method == "tools/call":
        name = params.get("name")
        spec = registry.get(name) if isinstance(name, str) else None
        if spec is None:
            return refuse(ERR_INVALID_PARAMS, f"工具不存在：{name!r}")
        args = params.get("arguments", {})
        if not isinstance(args, dict):
            return refuse(ERR_INVALID_PARAMS, "arguments 必须是对象")
        try:
            spec["validate"](args)
        except InvalidParams as exc:
            return refuse(ERR_INVALID_PARAMS, str(exc))
        try:
            value = spec["fn"](**args)
        except Exception as exc:  # noqa: BLE001
            return _result(
                rid,
                {
                    "content": [{"type": "text", "text": _failure_text(exc, args)}],
                    "isError": True,
                },
            )
        return _result(
            rid,
            {"content": [{"type": "text", "text": str(value)}], "isError": False},
        )

    return refuse(ERR_METHOD_NOT_FOUND, f"未知方法：{method}")


def to_mcp_tool(openai_tool: dict) -> dict:
    """M3（加分）· OpenAI function calling 的 tools 定义 → MCP 的 tools/list 条目。

    左边（W6 用的形状）：
        {"type": "function",
         "function": {"name": ..., "description": ..., "parameters": {...}}}

    右边（MCP 的形状）：
        {"name": ..., "description": ..., "inputSchema": {...}}

    契约：
        1. 只保留 name / description / inputSchema 三个键，顶层 "type" 和
           "function" 这层壳都要拆掉。
        2. function.parameters 改名为 inputSchema，内容原样搬（不要往里面加东西）。
        3. 如果 parameters 缺 "type" 或不是 "object"，补成 {"type": "object", ...}。
           理由：MCP 要求入参 schema 必须是 object 类型。
        4. 不要就地改入参（copy 一份）。

    这一题的意义：W6 的 tools 和 W10 的 tools/list 是同一套语义的两个壳。
    以后接任何国产模型走 MCP，桥接层干的活就是这一行转换。
    """
    fn = copy.deepcopy(openai_tool.get("function") or {})
    schema = fn.get("parameters")
    schema = copy.deepcopy(schema) if isinstance(schema, dict) else {}
    if schema.get("type") != "object":
        schema = {"type": "object", **schema}
    return {
        "name": fn.get("name"),
        "description": fn.get("description"),
        "inputSchema": schema,
    }


# ===============================================================
# 五、检查器（给好的，不用改）
#     每条断言都要求一个确定的形状，不看「有没有抛异常」。
# ===============================================================


def _check_m1() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []

    buf = (
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n'
        "\n"
        '{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'
        '{"jsonrpc":"2.0","id":3,"meth'
    )
    msgs, rest = decode_frames(buf)
    out.append(("两条完整 + 一条半条 → 只出 2 条", "ok" if len(msgs) == 2 else f"出了 {len(msgs)} 条"))
    out.append(
        (
            "半条原样留在 rest 里",
            "ok"
            if rest == '{"jsonrpc":"2.0","id":3,"meth'
            else f"rest = {rest!r}（应当是不含换行的那半条）",
        )
    )
    out.append(("空行不产生消息", "ok" if all(isinstance(m, dict) for m in msgs) else "确实混进了非对象"))

    msgs2, rest2 = decode_frames("")
    out.append(
        (
            "空缓冲 → ([], \"\")",
            "ok" if msgs2 == [] and rest2 == "" else f"({msgs2!r}, {rest2!r})",
        )
    )

    # 坏 JSON
    try:
        decode_frames('{"jsonrpc":"2.0",\n')
    except ProtocolError as exc:
        out.append(
            (
                "坏 JSON → ProtocolError(ERR_PARSE)",
                "ok" if exc.code == ERR_PARSE else f"code = {exc.code}（应为 {ERR_PARSE}）",
            )
        )
    except Exception as exc:  # noqa: BLE001
        out.append(("坏 JSON → ProtocolError(ERR_PARSE)", f"抛了 {type(exc).__name__}，不是 ProtocolError"))
    else:
        out.append(("坏 JSON → ProtocolError(ERR_PARSE)", "没抛，坏消息被当成好消息了"))

    # 缺 jsonrpc
    try:
        decode_frames('{"id":9,"method":"x"}\n')
    except ProtocolError as exc:
        out.append(
            (
                "缺 jsonrpc → ProtocolError(ERR_INVALID_REQUEST)",
                "ok"
                if exc.code == ERR_INVALID_REQUEST
                else f"code = {exc.code}（应为 {ERR_INVALID_REQUEST}）",
            )
        )
    except Exception as exc:  # noqa: BLE001
        out.append(
            ("缺 jsonrpc → ProtocolError(ERR_INVALID_REQUEST)", f"抛了 {type(exc).__name__}，不是 ProtocolError")
        )
    else:
        out.append(("缺 jsonrpc → ProtocolError(ERR_INVALID_REQUEST)", "没抛，非法请求被放行了"))

    return out


def _check_m2() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    reg = copy.deepcopy(REGISTRY)

    def call(msg: dict, sess: dict) -> dict | None:
        # 每次都给深拷贝：被测函数如果就地改了 msg，不会污染后面的用例
        return handle_message(copy.deepcopy(msg), sess, copy.deepcopy(reg))

    sess = new_session()
    got = call({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, sess)
    out.append(
        (
            "握手前 tools/list → -32002",
            "ok"
            if isinstance(got, dict) and (got.get("error") or {}).get("code") == ERR_NOT_INITIALIZED
            else f"回了 {got!r}",
        )
    )

    init = {
        "jsonrpc": "2.0",
        "id": "a",
        "method": "initialize",
        "params": {"protocolVersion": SUPPORTED_VERSIONS[0], "clientInfo": {"name": "kevin-cli"}},
    }
    got = call(init, sess)
    out.append(
        (
            "initialize 回同一个协议版本",
            "ok"
            if isinstance(got, dict)
            and (got.get("result") or {}).get("protocolVersion") == SUPPORTED_VERSIONS[0]
            else f"回了 {got!r}",
        )
    )
    out.append(
        (
            "initialize 声明 tools 能力",
            "ok" if isinstance(got, dict) and "tools" in ((got.get("result") or {}).get("capabilities") or {}) else "capabilities 里没有 tools",
        )
    )
    out.append(
        (
            "流程 1/3：协议版本存进 session",
            "ok" if sess.get("protocol") == SUPPORTED_VERSIONS[0] else f"session.protocol = {sess.get('protocol')!r}",
        )
    )

    old = new_session()
    got = call({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}}, old)
    out.append(
        (
            "客户端报不认识的版本 → 回 LATEST，不报错",
            "ok"
            if isinstance(got, dict)
            and (got.get("result") or {}).get("protocolVersion") == LATEST
            and "error" not in got
            else f"回了 {got!r}",
        )
    )
    out.append(("协商结果写回 session（不是客户端的原值）", "ok" if old.get("protocol") == LATEST else f"session.protocol = {old.get('protocol')!r}"))

    # 关键一格：initialize 响应回来了，但客户端还没发 initialized 通知
    got = call({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, sess)
    out.append(
        (
            "流程 2/3：只回 initialize、没收到 notified → 仍 -32002",
            "ok"
            if isinstance(got, dict) and (got.get("error") or {}).get("code") == ERR_NOT_INITIALIZED
            else f"回了 {got!r}（这一步放行的话，握手就少一环）",
        )
    )

    got = call({"jsonrpc": "2.0", "method": "notifications/initialized"}, sess)
    out.append(("notified 不回包（None）", "ok" if got is None else f"回了 {got!r}",))
    out.append(("流程 3/3：notified 之后 session 置位", "ok" if sess.get("initialized") is True else "initialized 还是 False"))

    got = call({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, sess)
    names = []
    if isinstance(got, dict) and isinstance(got.get("result"), dict):
        names = [t.get("name") for t in got["result"].get("tools") or []]
    out.append(
        (
            "tools/list 列出三个工具（名字与 registry 一致）",
            "ok" if sorted(names) == sorted(reg.keys()) else f"列出 {names}",
        )
    )
    entry = {}
    if isinstance(got, dict):
        for tool in ((got.get("result") or {}).get("tools") or []):
            if tool.get("name") == "add":
                entry = tool
    out.append(
        (
            "tools/list 每个条目有 inputSchema",
            "ok" if isinstance(entry.get("inputSchema"), dict) and entry["inputSchema"].get("type") == "object" else f"add 的条目 = {entry!r}",
        )
    )

    ok_call = {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "hi"}}}
    got = call(ok_call, sess)
    body = (got or {}).get("result") or {}
    text = ""
    if isinstance(body.get("content"), list) and body["content"]:
        text = body["content"][0].get("text")
    out.append(
        (
            "tools/call 成功 → content[0].text = 结果",
            "ok" if text == "hi" and body.get("isError") is False else f"回了 {got!r}",
        )
    )

    bad_name = {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}
    got = call(bad_name, sess)
    out.append(
        (
            "工具名不存在 → -32602（不是 isError）",
            "ok" if isinstance(got, dict) and (got.get("error") or {}).get("code") == ERR_INVALID_PARAMS else f"回了 {got!r}",
        )
    )

    bad_arg = {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "add", "arguments": {"a": "x", "b": 1}}}
    got = call(bad_arg, sess)
    out.append(
        (
            "参数类型不合法 → -32602",
            "ok" if isinstance(got, dict) and (got.get("error") or {}).get("code") == ERR_INVALID_PARAMS else f"回了 {got!r}",
        )
    )

    broken = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "boom", "arguments": {}}}
    got = call(broken, sess)
    body = (got or {}).get("result") or {}
    out.append(
        (
            "工具内部异常 → result.isError=True（协议层成功）",
            "ok"
            if isinstance(got, dict) and "result" in got and body.get("isError") is True and "error" not in got
            else f"回了 {got!r}",
        )
    )

    # 绝对路径不许进 tool 结果：换成一个带真实绝对路径的 FileNotFoundError。
    # 就地换 reg["boom"]["fn"] 而不是改 _t_boom：后者是全局夹具，tools/list 与
    # id=7 那条也在用；reg 是 deepcopy，替换只影响这一条及它之后的断言。
    def _leaky(*_args: Any, **_kwargs: Any) -> str:
        raise FileNotFoundError(
            2, "No such file or directory", "/private/var/x/notes/没有这一篇.md"
        )

    reg["boom"]["fn"] = _leaky
    leak = call(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "boom", "arguments": {"rel": "03-空笔记.md"}},
        },
        sess,
    )
    leak_body = (leak or {}).get("result") or {}
    leak_text = ((leak_body.get("content") or [{}])[0] or {}).get("text") or ""
    out.append(
        (
            "错误文本不含绝对路径，且留着篇名",
            # 两条都要验：只验「不含 /private」，把整段文案删空也能过 ——
            # 那不是修好了，是把信息也删了。
            "ok"
            if "/private" not in leak_text and "03-空笔记.md" in leak_text
            else f"text = {leak_text!r}",
        )
    )

    got = call({"jsonrpc": "2.0", "id": 8, "method": "no/such/method"}, sess)
    out.append(
        (
            "未知方法 → -32601",
            "ok" if isinstance(got, dict) and (got.get("error") or {}).get("code") == ERR_METHOD_NOT_FOUND else f"回了 {got!r}",
        )
    )

    got = call({"jsonrpc": "2.0", "id": "s-9", "method": "tools/list"}, sess)
    out.append(
        (
            "字符串 id 原样回传（不许被转成数字）",
            "ok"
            if isinstance(got, dict) and got.get("id") == "s-9" and not isinstance(got.get("id"), int)
            else f"回了 id={got.get('id')!r}",
        )
    )

    got = call({"jsonrpc": "2.0", "id": 42, "method": "tools/list"}, sess)
    out.append(
        (
            "整数 id 原样回传（不许被转成字符串）",
            "ok" if isinstance(got, dict) and got.get("id") == 42 and isinstance(got.get("id"), int) else f"回了 id={got.get('id')!r}",
        )
    )

    got = call({"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "x"}}}, sess)
    out.append(("无 id 的 tools/call → 不回包", "ok" if got is None else f"回了 {got!r}"))

    return out


def _check_m3() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    src = {
        "type": "function",
        "function": {
            "name": "read_note",
            "description": "读一篇笔记",
            "parameters": {
                "type": "object",
                "properties": {"rel": {"type": "string"}},
                "required": ["rel"],
            },
        },
    }
    snapshot = copy.deepcopy(src)
    params_ref = src["function"]["parameters"]
    got = to_mcp_tool(src)

    out.append(
        (
            "拆掉 type/function 这层壳",
            "ok" if "type" not in got and "function" not in got else f"残留键 = {sorted(got.keys())}",
        )
    )
    out.append(("parameters 改名 inputSchema 且内容不变", "ok" if got.get("inputSchema") == snapshot["function"]["parameters"] else f"inputSchema = {got.get('inputSchema')!r}"))
    out.append(("不就地改入参", "ok" if src == snapshot else "原始 dict 被改了"))
    out.append(
        (
            "inputSchema 是新对象（不是原 dict 的引用）",
            "ok"
            if got.get("inputSchema") is not params_ref
            else "直接把入参挂上去了：以后谁改输出，原配置跟着变",
        )
    )
    out.append(("name/description 保留原值", "ok" if got.get("name") == "read_note" and got.get("description") == "读一篇笔记" else "名字或描述丢了"))

    no_type = {"type": "function", "function": {"name": "x", "description": "d", "parameters": {"properties": {}}}}
    got2 = to_mcp_tool(no_type)
    out.append(
        (
            "参数缺 type=object 时补上",
            "ok" if (got2.get("inputSchema") or {}).get("type") == "object" else f"inputSchema = {got2.get('inputSchema')!r}",
        )
    )
    return out


def _run_checks() -> int:
    groups = (("M1 decode_frames", _check_m1), ("M2 handle_message", _check_m2), ("M3 to_mcp_tool（加分）", _check_m3))
    total = 0
    passed = 0
    print("=== W10 Day1 自检（零成本，不联网）===")
    print("    帧解码 M1 ｜ 握手与分发 M2 ｜ 形状转换 M3（加分）")
    print()
    for label, fn in groups:
        print(f"  {label}")
        try:
            rows = fn()
        except NotImplementedError:
            print("    ⏳ 还没写")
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
    missing = 0
    for label, fn in groups:
        try:
            fn()
        except NotImplementedError:
            missing += 1
        except Exception:  # noqa: BLE001
            pass
    print(f"结果：{passed}/{total} 通过（还有 {missing} 项没写）" if total else f"结果：{missing} 项都还没写（⏳）")
    if missing or passed < total:
        print("自检全绿不等于学会 —— 文末 Q1–Q3 能答出来才算（--questions）")
    return 0


# ===============================================================
# 六、演示（给好的，不用改）
# ===============================================================


def _pad(text: str, width: int) -> str:
    """按显示宽度补齐。中文占两格，按 len() 算会错位。"""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(1, width - shown)


def _demo_frames() -> None:
    print("表① 帧解码：两条完整 + 一条半条")
    buffer = (
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n'
        '{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'
        '{"jsonrpc":"2.0","id":3,"meth'
    )
    try:
        msgs, rest = decode_frames(buffer)
    except NotImplementedError:
        print("  ⏳ M1 还没写，跳过")
        print()
        return
    print(f"  输入 {len(buffer)} 字符 / 有 {buffer.count(chr(10))} 个换行")
    print(f"  解出 {len(msgs)} 条：" + "、".join(str(m.get("method")) for m in msgs))
    print(f"  剩下半条 {len(rest)} 字符：{rest!r}")
    print("  读法：这半条不能丢，下次 read 接在后面才能拼回一条完整消息。")
    print()


def _demo_dispatch() -> None:
    print("表② 一条连接上的 9 条消息")
    script = [
        ("握手前就 tools/list", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
        ("initialize", {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": SUPPORTED_VERSIONS[0], "clientInfo": {"name": "kevin-cli"}}}),
        ("未 notified 就 list", {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        ("notified 通知", {"jsonrpc": "2.0", "method": "notifications/initialized"}),
        ("tools/list", {"jsonrpc": "2.0", "id": 4, "method": "tools/list"}),
        ("call echo", {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "hi"}}}),
        ("call 名字写错", {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}),
        ("call 参数类型错", {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "add", "arguments": {"a": "x", "b": 1}}}),
        ("call 工具自己崩", {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "boom", "arguments": {}}}),
    ]
    sess = new_session()
    print(f"  {_pad('#', 4)}{_pad('这一步', 26)}{_pad('回什么', 12)}detail")
    print("  " + "-" * 92)
    for index, (label, msg) in enumerate(script, 1):
        try:
            got = handle_message(copy.deepcopy(msg), sess, copy.deepcopy(REGISTRY))
        except NotImplementedError:
            print("  ⏳ M2 还没写，跳过")
            print()
            return
        except Exception as exc:  # noqa: BLE001
            print(f"  ❌ 第 {index} 条抛了 {type(exc).__name__}: {exc}")
            print("     契约要求 handle_message 把失败翻成响应，不许让异常穿出来 ——")
            print("     否则一条坏消息就能把整个连接打断，而客户端只会看到超时。")
            print()
            return
        if got is None:
            kind, detail = "不回", "notification"
        elif "error" in got:
            kind = "error"
            detail = f"{got['error']['code']} {got['error']['message']}"
        else:
            kind = "result"
            body = got.get("result") or {}
            if "content" in body:
                detail = f"isError={body.get('isError')} text={body['content'][0]['text']!r}"
            elif "protocolVersion" in body:
                detail = f"protocolVersion={body['protocolVersion']}"
            elif "tools" in body:
                detail = "tools=[" + ",".join(t["name"] for t in body["tools"]) + "]"
            else:
                detail = str(body)[:40]
        print(f"  {_pad(str(index), 4)}{_pad(label, 26)}{_pad(kind, 12)}{detail}")
    print()
    print("  读法：第 3 行是今天最容易写错的一格 —— 只回了 initialize、还没收到 notified，")
    print("       这时 tools/list 必须仍被拒。放行就等于把三步握手压成一步。")
    print()


def _demo_convert() -> None:
    print("表③ OpenAI 的 tools 定义 → MCP 的 tools/list 条目")
    src = {
        "type": "function",
        "function": {
            "name": "read_note",
            "description": "读一篇笔记",
            "parameters": {"type": "object", "properties": {"rel": {"type": "string"}}, "required": ["rel"]},
        },
    }
    print("  左边（W6）：" + json.dumps(src, ensure_ascii=False))
    try:
        got = to_mcp_tool(copy.deepcopy(src))
    except NotImplementedError:
        print("  ⏳ M3 还没写，跳过")
        print()
        return
    print("  右边（W10）：" + json.dumps(got, ensure_ascii=False))
    print("  读法：只拆了一层壳。「parameters」改名「inputSchema」，语义一个字没变。")
    print()


def _demo() -> None:
    print("=== W10 Day1 演示（零成本，不联网）===")
    print()
    _demo_frames()
    _demo_dispatch()
    _demo_convert()


# ===============================================================
# 七、验收题（答在下面，不许抄）
# ===============================================================

QUESTIONS = [
    {
        "id": "Q1",
        "text": (
            "你的 server 功能全对，但客户端一连就报「Invalid JSON」。"
            "① 最可能的原因是什么？\n"
            "     ② 为什么这个 bug 在你自己的日志里看起来完全正常？\n"
            "     ③ 除了日志，还有哪一类输出也会撞同一个坑？"
        ),
        "hint": "回读 §1.4 的三条硬规矩。要点里必须有「stdout 是协议通道」和「失败出现在客户端」。",
        "answer": [
            "① 最可能的原因：往 stdout 里混进了不是协议内容的东西，或者一条消息不是一行。",
            "     具体两类：a) print 了日志 / 进度条 / 依赖库自己的输出（requests、transformers 的",
            "     warning），异常 traceback 落到了 stdout；b) json.dumps 带了 indent=2，或者字符串里",
            "     有没被转义的裸换行 —— 一条消息被写成三行，客户端按行切就得到三条，其中两条不是 JSON。",
            "     两种都表现为「客户端一连就报 Invalid JSON」，因为它的 M1 拿到的第一行是「[INFO] start」。",
            "② 因为 stdout 是协议通道，不是给人看的通道。终端里日志和消息挨着显示，人眼自动把",
            "     「[INFO] xxx」识别成日志跳过，看起来完全正常；而进程退出码是 0、stderr 干干净净、",
            "     你的日志一行没少 —— 失败只出现在客户端那一侧（它报 Invalid JSON 然后断开），",
            "     服务端这边没有任何一条日志会说自己错了。这就是「失败出现在客户端」。",
            "③ 同一类坑还有：",
            "     · 依赖库在 import 期/调用期直接 print（版本告警、tqdm 进度条默认写 stderr 但常被重定向）；",
            "     · 未捕获异常走到 stdout 的 traceback；",
            "     · 编码层：BOM、Windows 的 \\r\\n、彩色 ANSI 转义；",
            "     · 把大结果直接 print 出去当调试（多行）；把工具返回原样 print（内容里有换行）。",
            "     规矩只有三条：stdout 只写协议帧；日志一律 stderr；一条消息一行（序列化不缩进）。",
        ],
    },
    {
        "id": "Q2",
        "text": (
            "同一次 tools/call 里，三种失败必须走三个不同出口：\n"
            "     ① 工具名根本不存在；② 参数类型不对；③ 工具自己抛了 503。\n"
            "     分别回什么？并说清：如果把 ③ 也写成 JSON-RPC error，模型下一步会怎么做、\n"
            "     为什么那个行为是错的。"
        ),
        "hint": "回读 §1.7。要点里必须出现 -32602 / isError 两个词，并说清「谁该重试」。",
        "answer": [
            "三个出口：",
            "① 工具名不存在 → JSON-RPC error，code = -32602（ERR_INVALID_PARAMS），没有 result。",
            "     这是「你请求的东西我不认识」，请求根本没进工具。",
            "② 参数类型不对（validate 抛 InvalidParams）→ 同样是 error -32602。",
            "     也是请求本身不合法，服务端没执行任何东西。",
            "③ 工具自己抛 503 → 协议层【成功】：回 result，content=[{type:text,",
            "     text:'执行失败：下游 503'}]，isError = true。绝不能回 error。",
            "",
            "分界线：①② 是「这条请求不该被发送」，由客户端/模型负责改正；③ 是「请求合法但",
            "世界没配合」，是一次真实的执行结果，必须作为工具观察结果回到对话里。",
            "",
            "如果把 ③ 也写成 JSON-RPC error 会怎样：error 不在 tool 消息里，模型看不到它。",
            "客户端只会把它当成协议故障自己吞掉或抛异常，模型的上下文里那条 tool 结果是空的/缺失的",
            "（严重的直接 400：tool_calls 有发出、tool 结果没跟上）。于是模型下一步只有两种表现：",
            "  · 它以为这个工具没有返回内容，就凭记忆/猜测继续往下写结论（幻觉，且没人知道它没数据）；",
            "  · 或者它反复重发同一个调用，指望这次有结果 —— 重试的决策权被错误地交给了模型。",
            "正确的分工是：isError=true 是「把失败如实告诉模型」，由【模型】决定换路径、",
            "换个参数、还是如实上报「下游 503 拿不到数据」；而 -32602 是「根本不该重试」，",
            "该重试的是【客户端/框架】层（比如 503 的退避重试属于 W8 的 retry/熔断，不是模型的事）。",
            "一句话：模型只能读 content，读不到 error 字段 —— 所以凡是模型需要「知道」的失败，",
            "都必须是 result + isError=true。",
        ],
    },
    {
        "id": "Q3",
        "text": (
            "W6 你写过一个 tools 参数喂给 DeepSeek，今天又写了一个 tools/list 喂给客户端。\n"
            "     ① 它们是不是同一个东西？用一句话说清关系。\n"
            "     ② MCP 比 W6 的 tools 多出了什么？（至少两项，且必须是 W6 里没有的）\n"
            "     ③ 如果公司让你把内部 API 接给三个不同的大模型客户端，你会怎么选？"
        ),
        "hint": "回读 §1.6 的对照表。要点里必须有「同一套语义、两个壳」和「发现 + 生命周期」。",
        "answer": [
            "① 是同一套语义的两个壳：都在向模型/客户端声明「我有哪些能力、名字是什么、",
            "     入参是什么 JSON Schema」。M3 那一层转换（拆 type/function 壳、parameters 改名",
            "     inputSchema）能一行写完，恰好证明语义没有增减 —— 变的只是外壳和「谁来拿」。",
            "     区别在方向：W6 是我在请求里【静态写死】给某一家模型；MCP 是客户端在连接建立后",
            "     【问我索要】，我随时可以给出一份不同的清单。",
            "② MCP 比 W6 的 tools 多出来的（W6 里确实没有的）：",
            "     · 发现（discovery）：工具清单是运行时 tools/list 拉出来的，客户端不必内置任何",
            "       一个工具定义；配合 capabilities.tools.listChanged，清单还能中途变更并主动通知。",
            "       W6 是编译期写死在代码里的 list，改了要改代码重发版。",
            "     · 生命周期与协商：initialize → 协议版本协商（SUPPORTED_VERSIONS）→ capabilities",
            "       双向声明 → initialized 通知，三步握手走完才能干活（M2 的 -32002 就是它的守门人）。",
            "       W6 里一个 http 请求，没有握手、没有版本、没有「对端会什么」。",
            "     · 跨进程/跨语言的传输与错误分层：stdio 帧 + JSON-RPC，工具是另一个进程甚至另一台",
            "       机器上的程序，什么语言写的都行；错误分成协议层 error 与 isError 两层（Q2）。",
            "       W6 的工具就是我同进程里的一个 python 函数，异常直接在我手里。",
            "     · 能力不止 tools：还有 resources / prompts / sampling / roots 这些 W6 完全没有的类别。",
            "③ 选 MCP，写一次 server，三个客户端各自接标准协议；",
            "     理由是规模：内部 API 是 1 份，客户端是 N 家。走 W6 那种私有形状，是 1×N 份适配",
            "     （每家的 tools 字段名、schema 方言、流式与错误约定都得单独对一遍），而且下季度",
            "     换模型/加第四家客户端，又要再来一轮；走 MCP 是 1 份实现 + N 个现成客户端，",
            "     新增客户端成本为 0。另外权限可以收在 server 一处（鉴权、限流、审计只写一遍），",
            "     分散在三份适配层里就变成三个可能漏的地方。",
            "     代价要说清楚：多一层进程和协议编解码（stdio 帧、握手、序列化），比直接调函数慢、",
            "     调试链路长。所以判据是「消费方是不是 ≥2 且不可控」——只有自家一个进程用，",
            "     就别上 MCP，直接函数调用更划算。",
        ],
    },
]


def _questions() -> None:
    print("=== W10 Day1 验收题 ===")
    print("规矩：先合上文件用自己的话说，卡住再看 hint。判分只看能不能答出要点，不看文采。")
    print()
    for q in QUESTIONS:
        print(f"{q['id']} · {q['text']}")
        print()
        print(f"    提示（卡住再看）：{q['hint']}")
        print()
        print("    答：")
        print("      ")
        print()

    print("-" * 72)
    print("以下是对照答案 —— 上面三题先自己说完再看")
    print("-" * 72)
    for q in QUESTIONS:
        print(f"{q['id']} 参考答案")
        for line in q.get("answer") or ["（还没写）"]:
            print(f"  {line}")
        print()


# ===============================================================
# 八、入口
# ===============================================================


def main() -> int:
    import sys

    args = sys.argv[1:]
    if "--demo" in args:
        _demo()
        return 0
    if "--questions" in args:
        _questions()
        return 0
    return _run_checks()


if __name__ == "__main__":
    raise SystemExit(main())
