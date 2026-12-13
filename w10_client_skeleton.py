# -*- coding: utf-8 -*-
"""W10 Day3 · 客户端那一侧：把 server 接进 p1_v01（无答案骨架）

前两天你做了两件事：
    Day1  一条消息该怎么回（帧 / 握手 / 错误分层）
    Day2  这个进程靠什么活着（三个工具 + 主循环，64/64）

今天做第三件：让 Agent 靠它活。
    把 p1_v01.py 里【编译期写死的 TOOLS 常量】换成【运行期从 tools/list 拉来的清单】，
    把【同进程的 execute_note_tool】换成【跨进程的 tools/call】。

一句话：能力从「你写死在代码里」变成「进程启动时才出现」。

这一层为什么不能省：
    昨天 server 全绿，只证明「它能回包」。它能不能被一个真 Agent 用起来，
    取决于客户端这边的四件事 —— 握手一次、id 对账、isError 不许抛、进程要收尾。
    这四件事写错，server 再好也白搭：你会看到「工具调用全部失败」但 server 日志一切正常。

成本：
    本文件自检 / --demo / --live 全部零网络、零 API 调用、不花钱。
    只有 --real 会调模型：一局约 0.03–0.05 元，先 --limit 1。

运行（无参 = 自检，没有 --check）：
    cd /Users/kevin/agent-learning/agent-learning
    .venv/bin/python w10_client_skeleton.py              # 自检（假管道，零依赖）
    .venv/bin/python w10_client_skeleton.py --demo       # 三张表
    .venv/bin/python w10_client_skeleton.py --live       # 起真 server 跑一遍握手与三个工具（不花钱）
    .venv/bin/python w10_client_skeleton.py --wire       # 检查 p1_v01 的 executor 接线改完没
    .venv/bin/python w10_client_skeleton.py --questions  # Q1–Q3

今天要写五个函数（C1–C4 必修，C5 加分）：
    C1 handshake(transport)                 三步握手，且顺序不能反
    C2 request(transport, method, params)   发一条请求并把「属于它的」响应认出来
    C3 call_tool(transport, name, args)     tools/call，返回 (文本, isError)
    C4 make_executor(transport)             把 C3 包成 p1_v01 要的 (name, args) -> str
    C5 session(...)                         加分：一局的生命周期（起 → 握手 → 用 → 收）
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import json
import os
import select
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Callable, Iterable

# 昨天的 server 是今天的硬依赖。它没写完，下面 _preflight() 会拦。
try:
    from w10_server_skeleton import (  # noqa: F401
        NOTES_ROOT as SERVER_NOTES_ROOT,
    )
    from w10_server_skeleton import (
        TOOL_READ,
        TOOL_SEARCH,
        TOOL_TAGS,
        to_openai_tools,
    )
except ImportError as exc:  # pragma: no cover
    print(f"导入昨天的 server 骨架失败：{exc}", file=sys.stderr)
    print("先确认 w10_server_skeleton.py 与这个文件在同一个目录。", file=sys.stderr)
    raise SystemExit(2)


# ===============================================================
# 一、常量
# ===============================================================

CLIENT_NAME = "kevin-agent"
CLIENT_VERSION = "0.1.0"

#: 我支持的协议版本。真接别人的 server 时，这个数要去官方文档抄当月的。
PROTOCOL_VERSION = "2025-06-18"

#: 一次请求等多久算超时（秒）。真跑一局时读一行可能要等模型之外的东西。
DEFAULT_TIMEOUT = 10.0

#: 默认要起的 server 命令：同一个解释器、同一份目录。
SERVER_SCRIPT = Path(__file__).with_name("w10_server_skeleton.py")

#: 今天 p1_v01 要改的那个参数名。--wire 用它探测，别改成别的名字。
P1_EXECUTOR_PARAM = "executor"


# ===============================================================
# 二、三类异常：分清楚「谁的错」比错误文案重要
# ===============================================================


class McpError(RuntimeError):
    """server 明确回了 error 帧（JSON-RPC 层）。

    典型来源：参数不合法（-32602）、方法不存在（-32601）、没握手（-32002）。

    这一类【不是】工具失败。它意味着「这条请求本身不该发出来」，
    模型的下一步是改请求（改参数名、改范围），不是换工具。
    """

    def __init__(self, code: int, message: str, method: str | None = None):
        self.code = code
        self.method = method
        where = f"（{method}）" if method else ""
        super().__init__(f"[{code}] {message}{where}")


class McpClosed(RuntimeError):
    """连接没了：stdout 读到 EOF，或者 transport 已经被关掉。

    这一类是【终局】：不是重试能解决的。上层该做的是「这一局结束」，
    而不是把它当成一次工具失败继续往下跑 —— 继续跑只会每条工具调用都失败。
    """


class ProtocolBroken(RuntimeError):
    """对端回的东西不符合协议：不是 JSON、没有 content、一条消息里有裸换行。

    这也是终局。它说明对面不是你以为的那个 server（版本不对、stdout 被污染、
    中间有代理）。重试同一个请求没有意义。
    """


# ===============================================================
# 三、两种 transport（给好的，不用改）
# ===============================================================
#
# transport 只干一件事：把「一条 dict」变成「一行字节」，再反过来。
# 它不认识 method，也不认识 id —— 那些是 C1/C2 的事。
# 这样分层的好处：自检时换成 FakeTransport，一行代码就能造出「服务端先发通知」
# 「id 对不上」「读到一半 EOF」这些真 server 很难稳定复现的场景。


class StdioTransport:
    """真进程：subprocess + 两条管道。

    契约（检查器与 C1/C2 都按这个用）：
        write_line(obj)      写一行 JSON（不带裸换行）
        read_line(timeout)   读一行并解析成 dict；EOF 抛 McpClosed，坏 JSON 抛 ProtocolBroken
        next_id              下一个可用的请求 id（从 1 起，只增不减）
        notices              读到的「没有 id」或「id 不是我要的」消息，按顺序存在这儿
        closed               close() 之后为 True
        close()              关 stdin → 等它自己退 → 超时才 kill
        stderr_tail(n)       最后 n 行 stderr（排障用）
    """

    def __init__(
        self,
        cmd: list[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ):
        self.cmd = [str(part) for part in cmd]
        self._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            cwd=str(cwd) if cwd else None,
            env={**os.environ, **(env or {})},
            text=True,
            encoding="utf-8",
        )
        self.next_id = 1
        self.notices: list[dict] = []
        self.closed = False

    # ---- 写 ----

    def write_line(self, obj: dict) -> None:
        if self.closed:
            raise McpClosed("transport 已经关闭，不能再写")
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        if "\n" in line:
            # 一条消息一行是 stdio 的硬规矩。这里兜住，免得对端把一条切成两条。
            raise ProtocolBroken("要写出的消息里含裸换行，对端会切成两条")
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    # ---- 读 ----

    def read_line(self, timeout: float | None = None) -> dict:
        if self.closed:
            raise McpClosed("transport 已经关闭，不能再读")
        assert self.proc.stdout is not None
        if timeout is not None:
            ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
            if not ready:
                # 注意：不在这里 kill。超时是「这一次没等到」，由上层决定要不要收摊。
                raise TimeoutError(f"等 server 回包超过 {timeout}s")
        line = self.proc.stdout.readline()
        if line == "":
            code = self.proc.poll()
            raise McpClosed(f"server 的 stdout 关了（exitcode={code}）")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProtocolBroken(
                f"server 回了一行不是 JSON 的东西：{line[:80]!r}"
            ) from exc
        if not isinstance(obj, dict):
            raise ProtocolBroken(f"server 回的不是对象：{type(obj).__name__}")
        return obj

    # ---- 收 ----

    def close(self, *, grace: float = 2.0) -> int | None:
        """正常收摊：关 stdin 让它自己退，退不掉才 kill。

        为什么不能直接 kill：stdio server 的退出条件是「stdin 读到 EOF」。
        直接 kill 会让它没机会把 session 收尾（写日志、刷盘、清临时文件）。
        真服务器里这一步对应的就是「优雅关闭」。
        """
        if self.closed:
            return self.proc.poll()
        self.closed = True
        with contextlib.suppress(Exception):
            assert self.proc.stdin is not None
            self.proc.stdin.close()
        try:
            return self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=2)
            return self.proc.poll()

    def stderr_tail(self, n: int = 6) -> list[str]:
        try:
            self._stderr_file.flush()
            self._stderr_file.seek(0)
            lines = self._stderr_file.read().splitlines()
        except Exception:  # noqa: BLE001  排障信息读不到不算失败
            return []
        return lines[-n:]


class FakeTransport:
    """脚本化的假管道：自检用。它不写盘、不起进程、不联网。

    script 里每一项可以是：
        dict         —— 下一次 read_line 返回它
        Exception    —— 下一次 read_line 抛它
        callable     —— 传自己进去，返回值当作下一次 read_line 的结果

    callable 的用处：断言「读到这一行的时候，代码已经写了哪些东西」。
    C1 的「必须先收到 initialize 的 result，才许发 notified」就是靠它验的。
    """

    def __init__(self, script: Iterable[Any] = (), *, next_id: int = 1):
        self.script = list(script)
        self.sent: list[dict] = []
        self.notices: list[dict] = []
        self.next_id = next_id
        self.closed = False
        self._cursor = 0

    def write_line(self, obj: dict) -> None:
        if self.closed:
            raise McpClosed("transport 已经关闭，不能再写")
        self.sent.append(copy.deepcopy(obj))

    def read_line(self, timeout: float | None = None) -> dict:
        if self._cursor >= len(self.script):
            raise McpClosed("脚本读完了（相当于 EOF）")
        item = self.script[self._cursor]
        self._cursor += 1
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(self)
        return copy.deepcopy(item)

    def close(self, *, grace: float = 2.0) -> int | None:
        self.closed = True
        return 0


# ===============================================================
# 四、今天要写的五个函数
# ===============================================================


def handshake(
    transport,
    *,
    protocol_version: str = PROTOCOL_VERSION,
    client_info: dict | None = None,
    timeout: float | None = DEFAULT_TIMEOUT,
) -> dict:
    """TODO C1 · 三步握手。顺序反了不会崩，只会在某些时序下拿不到工具。

    契约：

      1. 第一条写出：{"jsonrpc":"2.0","id":<transport.next_id>,"method":"initialize",
                     "params":{"protocolVersion":..., "clientInfo":{...}}}
         - id 用 transport.next_id（用完后由 C2 负责自增；这里只取一次也可以，
           但下一件事是 C2，所以统一口径：谁取 id 谁 +1）
         - clientInfo 默认 {"name": CLIENT_NAME, "version": CLIENT_VERSION}
         - 不许自己拼 protocolVersion 的默认值到 params 之外的地方

      2. 必须【先等到 initialize 的 result】，才发
         {"jsonrpc":"2.0","method":"notifications/initialized"}（这条没有 id）。
         这一条最容易写成「发完 initialize 顺手把 notified 也发了」——
         服务端收到 notified 时本地状态还没置位，行为取决于它的实现顺序，
         你会在「有时候工具列表是空的」这种偶发问题上耗一整天。

      3. 返回 dict，四个键：
            {"protocolVersion": str,   # 用【server 回的】那个值，不是你发的
             "serverInfo": dict,       # server 自报的名字与版本
             "capabilities": dict,     # server 说它支持什么
             "raw": dict}              # 原始 result，排障时看

      4. initialize 回的是 error 帧（C2 会抛 McpError）→ 让它穿透，
         【不发】notified、不发 tools/list。握手没成，后面每一步都没有意义。

      5. 不得顺手调 tools/list。握手只谈能力，不谈清单。

    提示：这一条不要复用 C2 的 request —— C2 会再写一条请求，你就发两次 initialize 了。
    自己写最小循环：写一条 → 读到 id 匹配为止（中间插进来的通知记进 notices）。
    写完先跑 C1 那组断言：9 条。
    """
    # ① 取 id：谁取谁 +1（和 C2 同一口径），保证下一条请求不会撞上这个 id
    rid = transport.next_id
    transport.next_id += 1

    # ② 第一条：initialize。protocolVersion / clientInfo 都放进 params，不许散到别处
    transport.write_line(
        {
            "jsonrpc": "2.0",
            "id": rid,
            "method": "initialize",
            "params": {
                "protocolVersion": protocol_version,
                "clientInfo": client_info
                or {"name": CLIENT_NAME, "version": CLIENT_VERSION},
            },
        }
    )

    # ③ 最小读循环：读到 id 匹配的那条为止。
    #    中间插进来的通知（没有 id）不许当成响应，记进 notices 继续读 —— 和 C2 同一套对账。
    while True:
        msg = transport.read_line(timeout)
        if "id" not in msg or msg.get("id") != rid:
            transport.notices.append(msg)
            continue
        # ④ error 帧：McpError 直接穿透。握手没成，notified 和 tools/list 都不该发。
        if "error" in msg:
            err = msg["error"] or {}
            raise McpError(
                err.get("code", 0), err.get("message", ""), method="initialize"
            )
        result = msg.get("result") or {}
        break

    # ⑤ 拿到 result 之后才发 initialized 通知（没有 id）。
    #    顺序反了 = server 状态还没置位就收到「就绪」，工具清单可能永远是空的。
    transport.write_line({"jsonrpc": "2.0", "method": "notifications/initialized"})

    # ⑥ 返回协商结果：protocolVersion 用【server 回的】，不是我发出去的那个
    return {
        "protocolVersion": result.get("protocolVersion", ""),
        "serverInfo": result.get("serverInfo") or {},
        "capabilities": result.get("capabilities") or {},
        "raw": result,
    }


def request(
    transport,
    method: str,
    params: dict | None = None,
    *,
    timeout: float | None = DEFAULT_TIMEOUT,
) -> dict:
    """TODO C2 · 发一条请求，把「属于它的那条响应」认出来。

    为什么这不是「写一行、读一行」：
        server 会主动发通知（notifications/tools/list_changed），
        也可能有上一条请求的响应迟到。你读到的那一行，不一定是你在等的那条。
        唯一可靠的对账凭据是 id —— 这是 W6 那条「id 是唯一对账凭据」第三次出现。

    契约（顺序即依赖）：

      1. rid = transport.next_id，然后 transport.next_id += 1。
      2. 写出 {"jsonrpc":"2.0","id":rid,"method":method}。
         params 是 None → 【不带】params 这个键；params 是 {} → 带上（空对象也是参数）。

      3. 循环读，按下面三种情况处理，直到拿到自己的那条：
         a. 没有 "id" 键 → 是通知：transport.notices.append(msg)，继续读
         b. 有 id 但 != rid → 不是给我的（迟到的旧响应）：同样记进 notices，继续读
         c. id == rid：
              · 含 "error" → 抛 McpError(code, message, method=method)
              · 否则返回 msg["result"]；键不存在时返回 {}（不要返回 None）

      4. EOF / transport 已关 → McpClosed 直接穿透（不要吞成 {}）。
         吞掉它的后果是上层以为「工具返回了空结果」，然后基于空结果作答。

      5. TimeoutError 与 ProtocolBroken 一律穿透，【不许重试】。
         重试是上层的事（W8 那条：重试安全性由副作用决定），client 不做决定。

      6. 一次调用只写一条消息。不许在这里做「发两次碰运气」。

    提示：c 分支的 error 帧长这样，取 code 和 message 两个键：
        {"jsonrpc":"2.0","id":7,"error":{"code":-32602,"message":"..."}}
    写完先跑 C2 那组断言：12 条。
    """
    # ① 取 id：谁取谁 +1。id 是唯一对账凭据 —— 读到的行不一定就是你要的那条。
    rid = transport.next_id
    transport.next_id += 1

    # ② 组装请求帧。params=None → 干脆不带这个键；params={} → 要带（空对象也是参数）
    msg: dict = {"jsonrpc": "2.0", "id": rid, "method": method}
    if params is not None:
        msg["params"] = params
    # ⑥ 一次调用只写一条消息，不做「发两次碰运气」
    transport.write_line(msg)

    # ③ 读循环：一直读到 id == rid 的那条为止。
    #    EOF(McpClosed)、超时(TimeoutError)、坏协议(ProtocolBroken) 一律穿透 ——
    #    重试与否是上层的事（重试安全性由副作用决定），client 不做决定。
    while True:
        got = transport.read_line(timeout)

        # a. 没有 id 键 → 是 server 主动发的通知，记下来继续读，不算响应
        if "id" not in got:
            transport.notices.append(got)
            continue

        # b. 有 id 但不是我要的 → 迟到的旧响应，同样记进 notices，不许丢掉
        if got["id"] != rid:
            transport.notices.append(got)
            continue

        # c. 对上了。error 帧 → McpError（带上 method，排障要知道是哪条请求）
        if "error" in got:
            err = got["error"] or {}
            raise McpError(err.get("code", 0), err.get("message", ""), method=method)

        # 正常响应：返回 result 本体；键不存在时给 {}（返回 None 会让上层崩在解包上）
        return got.get("result") or {}


def call_tool(
    transport,
    name: str,
    args: dict | None = None,
    *,
    timeout: float | None = DEFAULT_TIMEOUT,
) -> tuple[str, bool]:
    """TODO C3 · 调一个工具，返回 (给模型看的文本, 是不是工具级失败)。

    今天最值钱的一条在这里：isError 不是异常。

        server 那边，工具执行失败（文件不存在、坏编码、下游 503）是
        【协议层的成功】—— 它是一个正常 result，只是 isError=true。
        客户端如果把它转成 Python 异常，你的循环会走进「工具炸了」的分支，
        模型永远看不到「这个文件不存在」这句话，于是它不会换一篇，
        它会一直重试同一篇直到轮次用完。

        JSON-RPC 的 error（-32602 那种）才该抛 —— 那说明请求本身不该发出来。

    契约：

      1. 走 C2 发 tools/call：
            params = {"name": name, "arguments": args or {}}
         —— args 是 None 要变成 {}。传 None 过去，server 的 validate 会把
            「arguments 不是对象」判成 -32602，而模型根本没写错什么。

      2. result["content"] 是【数组】，不是字符串。把 type == "text" 的段
         按顺序用 "\\n" 拼起来；不是 text 的段（image / audio / resource）
         用 "[<type>]" 占位 —— 丢掉它，模型会以为工具什么也没返回。

      3. isError 缺省按 False 处理（很多 server 成功时干脆不带这个键）。

      4. 返回 (text, is_error)。isError=true 时【正常返回】，不抛。

      5. result 里没有 content，或 content 不是 list → 抛 ProtocolBroken。
         这是 server 违约（不是工具失败），不能伪装成「空结果」交给模型。

      6. McpError / McpClosed / TimeoutError / ProtocolBroken 一律穿透。

    写完先跑 C3 那组断言：9 条。
    """
    # ① 走 C2 发 tools/call。args 是 None 必须变成 {}：
    #    传 None 过去，server 的 validate 会把「arguments 不是对象」判成 -32602，
    #    而模型根本没写错什么 —— 这是客户端自己造的错。
    result = request(
        transport,
        "tools/call",
        {"name": name, "arguments": args or {}},
        timeout=timeout,
    )

    # ⑤ 没有 content / content 不是数组 = server 违约（协议层错误），
    #    不能伪装成「空结果」交给模型，否则模型以为工具什么都没查到。
    content = result.get("content")
    if not isinstance(content, list):
        raise ProtocolBroken(
            f"{name} 的 result 里没有 content 数组：{type(content).__name__}"
        )

    # ② content 是【数组】：按顺序把 text 段拼起来。
    #    非 text 段（image/audio/resource）用 [<type>] 占位 —— 直接丢掉，
    #    模型会以为工具返回了空，从而重复调用同一个工具。
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        else:
            # 段本身没有 type 时也要有占位，不许静默丢弃
            block_type = block.get("type") if isinstance(block, dict) else None
            parts.append(f"[{block_type or 'unknown'}]")
    text = "\n".join(parts)

    # ③④ isError 缺省按 False（很多 server 成功时不带这个键）；
    #    即便 True 也【正常返回】不抛 —— 工具失败是协议层的成功，
    #    它是给模型看的【数据】，模型看到「文件不存在」才会换一篇。
    return text, bool(result.get("isError", False))


def make_executor(transport, *, timeout: float | None = DEFAULT_TIMEOUT):
    """TODO C4 · 把 C3 包成 p1_v01 认识的那个签名：(name, args) -> str。

    为什么需要这一层：
        p1_v01 里的本地分发器 execute_note_tool(name, args, root) 返回【一个字符串】，
        而且它对「未知工具」「参数缺失」都返回一段 JSON 结果、从不抛。
        接了 MCP 之后，结果变成 content 数组、失败变成 isError、参数错变成 -32602。
        形状对不上，就得在夹缝里做一次翻译 —— 这就是「接线 = 两次形状转换」的第二次
        （第一次是 tools 清单的形状）。

    契约：

      1. 返回一个可调用对象，签名正好是 (name: str, args: dict | None) -> str。
         p1 会这样用它：content = executor(name, args or {})

      2. 正常：把 C3 的 text 原样返回（不要再包一层 JSON —— p1 会把这段文本
         直接当 tool 消息的 content 给模型看）。

      3. isError=true：返回一段 JSON 文本
            {"ok": false, "error": "<那段文本>"}
         理由：p1 那一层对「工具失败」的既有表达就是这个形状（它的本地分发器
         对未知工具、参数缺失都这么回）。接进来要【保持下游看得懂】，
         不是发明一种新格式。

      4. McpError（-32602 之类）：也翻成同样的 JSON，但多带两个键：
            {"ok": false, "error": "...", "code": <int>}
         理由：这是「参数不对」，模型改一下还能继续，所以是数据不是异常。
         和 isError 的区别只在于你要不要在文案里提示它改参数。

      5. 其余异常（McpClosed / TimeoutError / ProtocolBroken）一律穿透。
         连接断了就是这一局完了，假装「工具失败」只会让模型继续瞎调，
         而每一次都会失败。

    写完先跑 C4 那组断言：7 条。
    """

    def executor(name: str, args: dict | None = None) -> str:
        # p1 会这样调：content = executor(name, args or {}) —— 签名必须正好是 (name, args)
        try:
            # 复用 C3：拿到 (文本, isError)
            text, is_error = call_tool(transport, name, args, timeout=timeout)
        except McpError as exc:
            # ④ JSON-RPC 层的错（-32602 参数不合法等）：模型改一下参数还能继续，
            #    所以是【数据】不是异常 —— 翻成 p1 认识的 JSON，多带 code 方便定位。
            return json.dumps(
                {"ok": False, "error": str(exc), "code": exc.code},
                ensure_ascii=False,
            )
        # ⑤ 其余异常（McpClosed / TimeoutError / ProtocolBroken）一律穿透：
        #    连接断了就是这一局完了，假装「工具失败」只会让模型继续瞎调。

        if is_error:
            # ③ 工具级失败：保持 p1 本地分发器的既有形状 {"ok": false, "error": ...}，
            #    下游（模型和它的提示词）看得懂这个格式，不要发明新格式。
            return json.dumps({"ok": False, "error": text}, ensure_ascii=False)

        # ② 成功：原样返回文本，不再包一层 JSON —— p1 会把这段直接当 tool 消息给模型
        return text

    return executor


@contextlib.contextmanager
def session(
    cmd: list[str] | None = None,
    *,
    transport_factory: Callable[..., Any] | None = None,
    env: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
):
    """TODO C5（加分）· 一局的生命周期：起 → 握手 → 拉清单 → 用 → 收。

    with 结束后必须【一定】关掉 transport，异常路径也一样。
    没有这一条，每跑一次就漏一个进程 —— 跑 30 轮就是 30 个 python 卡在那儿，
    而且它们都攥着你的笔记库目录。

    契约：

      1. 用 transport_factory（默认 StdioTransport）造 transport：
            factory(cmd or 默认命令, env=env)
         —— 检查器会传一个返回 FakeTransport 的工厂，所以这里不许直接 new。

      2. yield (transport, tools)：
         tools 是【OpenAI 形状】的清单，来自 request(transport, "tools/list")
         的 result["tools"]，再经 to_openai_tools（昨天 S5）转换。
         不要在这里自己写一遍转换 —— 昨天那个函数就是为今天准备的。

      3. 退出时（正常 / 抛异常都要）：transport.close()。
         用 try/finally，不要用 except。

      4. 不许吞 with 块里的异常。

    写完先跑 C5 那组断言：5 条。
    """
    # ① 用工厂造 transport（不许直接 new —— 自检会传返回 FakeTransport 的工厂）
    factory = transport_factory or StdioTransport
    transport = factory(cmd or default_server_cmd(), env=env)
    try:
        # ② 起 → 握手 → 拉清单。握手不过（McpError 等）直接穿透，with 块不会拿到半成品。
        handshake(transport, timeout=timeout)
        result = request(transport, "tools/list", timeout=timeout)
        # 复用昨天的 to_openai_tools 做形状转换（MCP 扁平条目 → OpenAI function 包装），
        # 不要在这里再写一遍 —— 那个函数就是为今天准备的。
        tools = to_openai_tools(result.get("tools") or [])
        yield transport, tools
    finally:
        # ③ 正常 / 异常都要关：try/finally 而不是 except，也不吞 with 块里的异常（④）。
        #    漏关 = 每跑一次漏一个进程，30 轮就是 30 个 python 攥着你的笔记库。
        transport.close()


# ===============================================================
# 五、给好的部分：默认 server 命令与 p1 接线探测
# ===============================================================


def default_server_cmd(notes_root: str | Path | None = None) -> list[str]:
    """起 server 的命令。用同一个解释器，避免 activate 那个坑。"""
    cmd = [sys.executable, str(SERVER_SCRIPT), "--serve"]
    return cmd


def server_env(notes_root: str | Path | None = None) -> dict[str, str]:
    """给子进程的环境变量。MCP_NOTES_ROOT 是昨天 server 认的那个键。"""
    env = dict(os.environ)
    if notes_root is not None:
        env["MCP_NOTES_ROOT"] = str(notes_root)
    return env


def audit_system_tools(system_text: str, tools: list[dict]) -> list[str]:
    """体检：system prompt 里对工具的描述，和 tools/list 来的现实对不对得上。

    为什么需要它：接线之后 tools 是 server 给的，但 system 里那段「工具」文字
    是你手写的。两边一旦不一致，你就在让模型按一份过期的说明书工作 ——
    它会把参数名写成旧的，然后收到 -32602。

    返回一串问题（空列表 = 没发现问题）。三类：
        1. system 里提到的工具名，tools 里没有
        2. tools 里有工具，system 一个字没提
        3. system 里写了某个参数名，但该工具没有这个参数

    已知限制：它是字符串比对，不解析语义。够用 —— 它只需要抓「明显的谎话」。
    """
    names = [(t.get("function") or {}).get("name") or "" for t in tools]
    names = [n for n in names if n]
    problems: list[str] = []

    known_params: dict[str, set[str]] = {}
    for tool in tools:
        fn = tool.get("function") or {}
        params = (fn.get("parameters") or {}).get("properties") or {}
        known_params[fn.get("name") or ""] = set(params)

    for name in names:
        if name not in system_text:
            problems.append(f"tools 里有 {name}，system prompt 里一个字没提")

    # system 里出现的、看着像工具名的词（含下划线且不是已知工具名）
    for word in set(system_text.replace("，", " ").replace("。", " ").split()):
        token = word.strip("`（）()[]【】「」:：,，.。；;")
        if "_" not in token or token in names:
            continue
        if token.endswith(".py") or token.endswith(".md"):
            continue
        problems.append(f"system 里提到 {token}，但 tools 里没有这个工具")

    # 参数名：system 里提到、但所有工具都没有的
    all_params = {p for ps in known_params.values() for p in ps}
    for candidate in ("pattern", "query", "rel", "start_line", "max_lines", "top_k"):
        if candidate in system_text and candidate not in all_params:
            problems.append(
                f"system 里提到参数 {candidate}，但 server 的工具没有这个参数"
                f"（现有：{sorted(all_params)}）"
            )
    return problems


# ===============================================================
# 六、自检（断言都在这儿；不通过就说明还没写对）
# ===============================================================

_EXPECTED = {"C1": 11, "C2": 16, "C3": 11, "C4": 9, "C5": 6}

INIT_RESULT = {
    "protocolVersion": "2024-11-05",  # 故意回一个旧版本：断言要的是「用 server 回的」
    "capabilities": {"tools": {"listChanged": False}},
    "serverInfo": {"name": "notes-server", "version": "0.2.1"},
}

TOOLS_RESULT = {
    "tools": [
        {
            "name": "search_notes",
            "description": "在笔记库全文检索一个关键词，返回命中最多的若干篇。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
        {
            "name": "read_note",
            "description": "按相对路径读取库里某一篇 Markdown 的原文，带真实行号。",
            "inputSchema": {
                "type": "object",
                "properties": {"rel": {"type": "string"}},
                "required": ["rel"],
            },
        },
    ]
}


class _Probe:
    """收集断言结果。一条断言一行，标签就是检查器打印的那句话。"""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, label: str, cond: Any, detail: str = "") -> None:
        self.rows.append((label, bool(cond), detail))

    def eq(self, label: str, got: Any, want: Any) -> None:
        self.rows.append((label, got == want, f"got={got!r} want={want!r}"))

    def raises(self, label: str, exc_type: type, fn: Callable[[], Any]) -> Any:
        """断言抛了指定类型；返回异常对象给后续断言用。"""
        try:
            value = fn()
        except exc_type as exc:
            self.rows.append((label, True, ""))
            return exc
        except BaseException as exc:  # noqa: BLE001
            self.rows.append((label, False, f"抛了 {type(exc).__name__}: {exc}"))
            return None
        self.rows.append((label, False, f"没抛，返回 {value!r}"))
        return None


def _check_c1(p: _Probe) -> None:
    def before_result(tr):
        p.check(
            "initialize 之后、拿到 result 之前，没有发 notified",
            len(tr.sent) == 1 and tr.sent[0].get("method") == "initialize",
            f"sent={[m.get('method') for m in tr.sent]}",
        )
        return {"jsonrpc": "2.0", "id": 1, "result": INIT_RESULT}

    tr = FakeTransport([before_result])
    got = handshake(tr)

    p.eq("第一条是 initialize", tr.sent[0].get("method"), "initialize")
    p.eq(
        "params.protocolVersion 用的是我传的那个",
        (tr.sent[0].get("params") or {}).get("protocolVersion"),
        PROTOCOL_VERSION,
    )
    p.check(
        "params.clientInfo 里有非空的 name",
        bool(((tr.sent[0].get("params") or {}).get("clientInfo") or {}).get("name")),
        f"clientInfo={(tr.sent[0].get('params') or {}).get('clientInfo')}",
    )
    p.eq("一共只写了两条消息（握手不带副作用）", len(tr.sent), 2)
    p.eq(
        "第二条是 notifications/initialized",
        tr.sent[1].get("method"),
        "notifications/initialized",
    )
    p.check(
        "第二条没有 id（通知不许有 id）", "id" not in tr.sent[1], f"第二条={tr.sent[1]}"
    )
    p.eq(
        "返回值里的 protocolVersion 用 server 回的那个（不是自己发的）",
        (got or {}).get("protocolVersion"),
        INIT_RESULT["protocolVersion"],
    )
    p.eq(
        "返回值里带 serverInfo",
        ((got or {}).get("serverInfo") or {}).get("name"),
        "notes-server",
    )

    # 握手失败时：不许发 notified
    bad = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32600, "message": "版本不支持"},
            }
        ]
    )
    exc = p.raises(
        "initialize 回 error 时抛 McpError", McpError, lambda: handshake(bad)
    )
    p.check(
        "握手失败后没有补发 notified（只写了一条）",
        len(bad.sent) == 1,
        f"sent={[m.get('method') for m in bad.sent]}",
    )
    _ = exc


def _check_c2(p: _Probe) -> None:
    tr = FakeTransport([{"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}], next_id=1)
    got = request(tr, "tools/list")
    p.eq("id 用的是 transport.next_id（第一次是 1）", tr.sent[0].get("id"), 1)
    p.eq("next_id 用完后自增到 2", tr.next_id, 2)
    p.eq("返回的是 result 本体", got, {"ok": True})

    tr2 = FakeTransport(
        [
            {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
            {"jsonrpc": "2.0", "id": 99, "result": {"stale": True}},
            {"jsonrpc": "2.0", "id": 1, "result": {"mine": True}},
        ]
    )
    got2 = request(tr2, "tools/list", {"cursor": "a"})
    p.eq("遇到通知不算响应，继续读到自己的那条", got2, {"mine": True})
    p.check(
        "通知被记进 transport.notices（不是丢掉）",
        len(tr2.notices) >= 1
        and tr2.notices[0].get("method") == "notifications/tools/list_changed",
        f"notices={tr2.notices}",
    )
    p.check(
        "id 对不上的迟到响应也记进 notices",
        any(item.get("id") == 99 for item in tr2.notices),
        f"notices={tr2.notices}",
    )
    p.eq("带 params 时 params 原样写出", tr2.sent[0].get("params"), {"cursor": "a"})

    tr3 = FakeTransport([{"jsonrpc": "2.0", "id": 1, "result": {}}])
    request(tr3, "ping")
    p.check(
        "params 是 None 时不带 params 这个键",
        "params" not in tr3.sent[0],
        f"sent={tr3.sent[0]}",
    )

    tr4 = FakeTransport([{"jsonrpc": "2.0", "id": 1, "result": {}}])
    request(tr4, "ping", {})
    p.check(
        "params 是 {} 时要带上（空对象也是参数）",
        "params" in tr4.sent[0],
        f"sent={tr4.sent[0]}",
    )

    tr5 = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32602, "message": "未知工具 nope"},
            }
        ]
    )
    exc = p.raises("error 帧抛 McpError", McpError, lambda: request(tr5, "tools/call"))
    p.eq("McpError 保留原始 code", getattr(exc, "code", None), -32602)
    p.check(
        "McpError 的文案里带 method（排障要知道是哪条请求）",
        "tools/call" in str(exc or ""),
        f"str={str(exc)}",
    )

    tr6 = FakeTransport([])
    p.raises(
        "读到 EOF 抛 McpClosed（不许返回 {}）", McpClosed, lambda: request(tr6, "ping")
    )

    tr7 = FakeTransport([TimeoutError("等超时")])
    p.raises(
        "TimeoutError 穿透（client 不做重试决定）",
        TimeoutError,
        lambda: request(tr7, "ping"),
    )

    tr8 = FakeTransport(
        [ProtocolBroken("对面不是 JSON"), {"jsonrpc": "2.0", "id": 1, "result": {}}]
    )
    p.raises("ProtocolBroken 穿透", ProtocolBroken, lambda: request(tr8, "ping"))
    p.eq("读坏之后没有继续消费后面的消息", len(tr8.notices) + tr8._cursor, 1)


def _check_c3(p: _Probe) -> None:
    tr = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [
                        {"type": "text", "text": "命中 2 篇"},
                        {"type": "text", "text": "- a.md（3 处）"},
                    ],
                    "isError": False,
                },
            }
        ]
    )
    text, is_err = call_tool(tr, "search_notes", {"query": "预算"})
    p.eq("发出的是 tools/call", tr.sent[0].get("method"), "tools/call")
    p.eq(
        "params.name 是工具名",
        (tr.sent[0].get("params") or {}).get("name"),
        "search_notes",
    )
    p.eq(
        "params.arguments 原样传出",
        (tr.sent[0].get("params") or {}).get("arguments"),
        {"query": "预算"},
    )
    p.eq("多段 text 用换行拼起来", text, "命中 2 篇\n- a.md（3 处）")
    p.eq("isError=false 时返回 False", is_err, False)

    tr2 = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [{"type": "text", "text": "文件不存在"}]},
            }
        ]
    )
    text2, err2 = call_tool(tr2, "read_note", None)
    p.eq(
        "args 传 None 时 arguments 发 {}",
        (tr2.sent[0].get("params") or {}).get("arguments"),
        {},
    )
    p.eq("isError 缺省按 False 处理", err2, False)
    p.eq("缺省时文本照原样返回", text2, "文件不存在")

    tr3 = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [{"type": "text", "text": "读不出"}],
                    "isError": True,
                },
            }
        ]
    )
    text3, err3 = call_tool(tr3, "read_note", {"rel": "x.md"})
    p.eq("isError=true 时正常返回、不抛", (text3, err3), ("读不出", True))

    tr4 = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [{"type": "image", "data": "..."}]},
            }
        ]
    )
    text4, _ = call_tool(tr4, "read_note", {"rel": "x.md"})
    p.check("非 text 段要有占位，不许静默丢掉", "[image]" in text4, f"text={text4!r}")

    tr5 = FakeTransport([{"jsonrpc": "2.0", "id": 1, "result": {"isError": False}}])
    p.raises(
        "result 没有 content 抛 ProtocolBroken",
        ProtocolBroken,
        lambda: call_tool(tr5, "x", {}),
    )


def _check_c4(p: _Probe) -> None:
    tr = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [{"type": "text", "text": "第 1–9 行"}],
                    "isError": False,
                },
            }
        ]
    )
    ex = make_executor(tr)
    p.check("make_executor 返回可调用对象", callable(ex), f"type={type(ex).__name__}")
    out = ex("read_note", {"rel": "a.md"})
    p.eq("正常时原样返回文本（不包 JSON）", out, "第 1–9 行")
    p.eq("调用时走的是 tools/call", tr.sent[0].get("method"), "tools/call")

    tr2 = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [{"type": "text", "text": "这篇是空的"}],
                    "isError": False,
                },
            }
        ]
    )
    ex2 = make_executor(tr2)
    ex2("read_note", None)
    p.eq(
        "args 为 None 时 arguments 是 {}",
        (tr2.sent[0].get("params") or {}).get("arguments"),
        {},
    )

    tr3 = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [{"type": "text", "text": "文件不存在"}],
                    "isError": True,
                },
            }
        ]
    )
    ex3 = make_executor(tr3)
    raw = ex3("read_note", {"rel": "none.md"})
    try:
        parsed = json.loads(raw)
    except Exception:  # noqa: BLE001
        parsed = None
    p.check(
        "isError 时返回的是可解析的 JSON 文本", isinstance(parsed, dict), f"raw={raw!r}"
    )
    p.eq("isError 时 ok 是 False", (parsed or {}).get("ok"), False)
    p.check(
        "isError 时 error 里保留了原文",
        "文件不存在" in str((parsed or {}).get("error")),
        f"parsed={parsed}",
    )

    tr4 = FakeTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32602, "message": "不认识参数 pattern"},
            }
        ]
    )
    ex4 = make_executor(tr4)
    raw4 = ex4("search_notes", {"pattern": "x"})
    try:
        parsed4 = json.loads(raw4)
    except Exception:  # noqa: BLE001
        parsed4 = None
    p.check("McpError 也翻成 JSON、不抛", isinstance(parsed4, dict), f"raw={raw4!r}")

    tr5 = FakeTransport([McpClosed("server 崩了")])
    ex5 = make_executor(tr5)
    p.raises(
        "连接断了要穿透（不许假装工具失败）",
        McpClosed,
        lambda: ex5("read_note", {"rel": "a.md"}),
    )


def _check_c5(p: _Probe) -> None:
    fake = FakeTransport(
        [
            {"jsonrpc": "2.0", "id": 2, "result": INIT_RESULT},
            {"jsonrpc": "2.0", "id": 3, "result": TOOLS_RESULT},
        ],
        next_id=2,
    )

    def factory(cmd, **kwargs):
        return fake

    with session(transport_factory=factory) as (tr, tools):
        p.check("yield 出来的第一个是 transport", tr is fake, f"tr={type(tr).__name__}")
        p.eq("tools 数量与 server 报的一致", len(tools or []), 2)
        p.check(
            "tools 是 OpenAI 形状（有 type/function，不是裸 name/inputSchema）",
            bool(tools)
            and tools[0].get("type") == "function"
            and "inputSchema" not in (tools[0].get("function") or {}),
            f"first={tools[0] if tools else None}",
        )

    p.check("with 结束后 transport 被关掉", fake.closed, f"closed={fake.closed}")
    p.eq(
        "退出前后没有多余写入",
        [m.get("method") for m in fake.sent],
        ["initialize", "notifications/initialized", "tools/list"],
    )

    fake2 = FakeTransport(
        [
            {"jsonrpc": "2.0", "id": 2, "result": INIT_RESULT},
            {"jsonrpc": "2.0", "id": 3, "result": TOOLS_RESULT},
        ],
        next_id=2,
    )
    try:
        with session(transport_factory=lambda *a, **k: fake2):
            raise ValueError("模拟 with 块里炸了")
    except ValueError:
        pass
    p.check(
        "with 块里抛异常时，transport 也被关掉", fake2.closed, f"closed={fake2.closed}"
    )


# ===============================================================
# 七、判定器：跑五组，报「几条过」
# ===============================================================

_CHECKS: dict[str, Callable[[_Probe], None]] = {
    "C1": _check_c1,
    "C2": _check_c2,
    "C3": _check_c3,
    "C4": _check_c4,
    "C5": _check_c5,
}

_TITLES = {
    "C1": "handshake（三步握手）",
    "C2": "request（发一条、认出自己的那条）",
    "C3": "call_tool（isError 不抛）",
    "C4": "make_executor（包成 p1 的签名）",
    "C5": "session（一局的生命周期，加分）",
}


def _run_checks(verbose: bool = True) -> tuple[int, int, int]:
    """返回 (通过数, 总数, 未写数)。未写 = 全是 NotImplementedError。"""
    passed = total = 0
    pending = 0
    if verbose:
        print("=== W10 Day3 自检（零成本，不联网，假管道）===")
        print("    握手 C1 ｜ 对账 C2 ｜ 调用 C3 ｜ 适配 C4 ｜ 生命周期 C5（加分）\n")
    for key in ("C1", "C2", "C3", "C4", "C5"):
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
            # 异常穿透会把整组断言吞掉 —— 兜成一条红，让别组继续跑
            probe.rows.append(
                (f"整组没跑完就抛了：{type(exc).__name__}: {exc}", False, "")
            )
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
            expected = _EXPECTED[key]
            if len(probe.rows) != expected:
                print(
                    f"    ⚠ 断言条数 {len(probe.rows)} ≠ 设计值 {expected}（检查器自己漏了）"
                )
            print()
    if verbose:
        print(f"结果：{passed}/{total} 通过（还有 {pending} 项没写）")
    return passed, total, pending


# ===============================================================
# 八、--demo：三张表（看得见的东西比断言更有说服力）
# ===============================================================


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格（中文算 2 格）。"""
    import unicodedata as _u

    shown = sum(2 if _u.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(1, width - shown)


def _demo_handshake() -> None:
    print("表① 握手的三步（假 server，脚本化）")
    print("-" * 74)
    # 脚本里要放【完整响应帧】：有 id、result 包在里面 —— 与真 server 的 stdout 一致，
    # 否则 handshake 按 C2 的对账规则会把它当成通知丢掉、继续读到 EOF。
    tr = FakeTransport([{"jsonrpc": "2.0", "id": 1, "result": INIT_RESULT}])
    try:
        got = handshake(tr)
    except NotImplementedError:
        print("  ⏳ C1 还没写")
        print()
        return
    for index, msg in enumerate(tr.sent, 1):
        print(
            f"  {index}. → {_pad(str(msg.get('method')), 30)}{'带 id' if 'id' in msg else '无 id（通知）'}"
        )
    print(
        f"  ← 协商版本 {got.get('protocolVersion')}｜server={got.get('serverInfo', {}).get('name')}"
    )
    print()


def _demo_exit() -> None:
    print("表② 同一个失败，三个出口（这就是今天最值钱的一张表）")
    print("-" * 74)
    print(
        f"  {_pad('失败', 22)}{_pad('server 出口', 20)}{_pad('client 收到', 16)}模型下一步"
    )
    rows = [
        ("工具名拼错", "-32602", "McpError", "改名字（它会去改）"),
        ("参数名写旧了(pattern)", "-32602", "McpError", "改参数名"),
        ("文件不存在", "isError=true", "(文本, True)", "换一篇 / 如实说"),
        ("server 进程崩了", "EOF", "McpClosed", "这局结束（不是重试）"),
    ]
    for a, b, c, d in rows:
        print(f"  {_pad(a, 22)}{_pad(b, 20)}{_pad(c, 16)}{d}")
    print()
    print("  一句话：只有「连接没了」才该抛到上层；其余三种都是【数据】。")
    print()


def _demo_audit() -> None:
    print("表③ 接线体检：p1 的 system prompt 与 server 的工具现实")
    print("-" * 74)
    # 直接抄 p1_v01 里的那段 system（只取「工具」一节够用）
    system_text = (
        "需要内容时：先用 search_notes 按正则定位，再用 read_note 读那一篇；"
        "不确定有哪些文件时才用 list_notes。"
    )
    tools = to_openai_tools(TOOLS_RESULT["tools"])
    print(f"  system 说的：search_notes 按【正则】｜list_notes 可用")
    print(f"  server 有的：{[(t['function']['name']) for t in tools]}")
    print(f"  server 的 search_notes 只收 query（子串），不收 pattern（正则）")
    print()
    problems = audit_system_tools(system_text, tools)
    if not problems:
        print("  体检：没发现问题（说明 system 已经改过了）")
    else:
        print("  体检发现：")
        for item in problems:
            print(f"    · {item}")
    print(
        "  体检抓不到的一类：「按正则定位」vs server 的「子串匹配」——这是语义差异，得人读。"
    )
    print()


# ===============================================================
# 九、--live：起真 server（零成本，最值钱的证据）
# ===============================================================


def _build_probe_corpus() -> Path:
    """给 --live 造一份三篇的小语料，别去扫 130 多篇真笔记（慢，而且数字会变）。"""
    root = Path(tempfile.mkdtemp(prefix="w10_live_"))
    (root / "01-上下文.md").write_text(
        "---\ntags: agent, 上下文\n---\n# 上下文\n上下文预算是这一节的重点，上下文会膨胀。\n",
        encoding="utf-8",
    )
    (root / "02-预算.md").write_text(
        "---\ntags: agent\n---\n# 预算\n可用预算 = 窗口 − 预留。\n",
        encoding="utf-8",
    )
    (root / "03-无关.md").write_text("# 无关\n这篇什么也没写。\n", encoding="utf-8")
    return root


def _live() -> int:
    root = _build_probe_corpus()
    tr = StdioTransport(default_server_cmd(root), env=server_env(root))
    try:
        info = handshake(tr)
        print(
            f"握手完成：server={info.get('serverInfo')}｜版本={info.get('protocolVersion')}"
        )
        result = request(tr, "tools/list")
        names = [t.get("name") for t in result.get("tools") or []]
        print(f"tools/list：{names}")

        text, is_err = call_tool(tr, "search_notes", {"query": "上下文", "top_k": 3})
        print(f"search_notes 返回（isError={is_err}）：")
        for line in text.splitlines():
            print(f"    {line}")

        text2, err2 = call_tool(
            tr, "read_note", {"rel": "01-上下文.md", "max_lines": 3}
        )
        print(f"read_note 返回（isError={err2}）：")
        for line in text2.splitlines():
            print(f"    {line}")

        text3, err3 = call_tool(tr, "read_note", {"rel": "不存在的.md"})
        print(
            f"读不存在的文件（isError={err3}）：{text3.splitlines()[0] if text3 else ''}"
        )

        # 故意触发协议错误：server 应该回 -32602，client 应该抛 McpError
        try:
            call_tool(tr, "read_note", {"rel": "../越界.md"})
        except McpError as exc:
            print(f"越界路径 → McpError：{exc}")
        else:
            print("越界路径没有报错 —— 去看 server 的 S2 是不是漏了 _safe_join")
    except NotImplementedError as exc:
        print(f"⏳ 还没写：{exc}")
        return 2
    finally:
        code = tr.close()
        print(f"\n收摊：exitcode={code}")
        for line in tr.stderr_tail(4):
            print(f"  [server stderr] {line}")
    return 0


# ===============================================================
# 十、--wire：p1_v01 接线改完没（探测，不改他的文件）
# ===============================================================


def _wire() -> int:
    import p1_v01

    sig = inspect.signature(p1_v01.run_session)
    if P1_EXECUTOR_PARAM not in sig.parameters:
        print("p1_v01.run_session 还没有 executor 参数 —— 接线没做。")
        print()
        print("要改两处（都在 p1_v01.py）：")
        print("  1）run_session 的签名里加一行：")
        print(
            f"         {P1_EXECUTOR_PARAM}: Callable[[str, dict], str] | None = None,"
        )
        print("  2）把「调用本地分发器」那一行换成「有 executor 就走它」：")
        print(
            "         run_tool = executor or (lambda n, a: execute_note_tool(n, a, root))"
        )
        print("         content = run_tool(name, args or {})")
        print()
        print("判据：改完 p1_v01.py 自己的自检仍然是 4/4（不许为了接线把旧断言弄红）。")
        return 2

    # 用假 model 跑一局：第一轮要一次工具，第二轮 stop。全程不联网。
    notes_dir = p1_v01.build_demo_corpus()
    notes = p1_v01.scan_notes(notes_dir)["notes"]
    calls: list[str] = []

    def fake_executor(name: str, args: dict) -> str:
        calls.append(name)
        return "（假结果）这一篇讲的是上下文预算。"

    script = [
        {
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search_notes",
                            "arguments": '{"query":"预算"}',
                        },
                    }
                ],
            },
            "finish_reason": "tool_calls",
            "usage": {"in": 100, "out": 20},
        },
        {
            "message": {
                "role": "assistant",
                "content": "结论：预算就是窗口减预留 [01-索引.md]",
                "tool_calls": None,
            },
            "finish_reason": "stop",
            "usage": {"in": 200, "out": 30},
        },
    ]
    seq = iter(script)

    def fake_model(messages):
        return copy.deepcopy(next(seq))

    result = p1_v01.run_session(
        "预算是什么",
        model=fake_model,
        notes=notes,
        corpus_root=notes_dir,
        **{P1_EXECUTOR_PARAM: fake_executor},
    )
    print(
        f"跑通一局（假模型）：turns={result['turns']}｜tool_calls={result['tool_calls']}"
    )
    print(f"executor 被调了 {len(calls)} 次：{calls}")
    print(f"stop_reason={result['stop_reason']}｜task_ok={result['task_ok']}")
    if not result["task_ok"]:
        # 假 executor 返回的是一句自造的文本，没有真实行号可追，第二把尺子判它无据 —— 这是对的。
        print("  （task_ok=False 正常：假结果没有真实引用可追，第二把尺子在工作）")
    if not calls:
        print("❌ 工具没走 executor —— 接线那行可能没换（还在调 execute_note_tool）")
        return 1
    print("✅ 接线通了：工具调用确实从这个 executor 走。")

    # 旧检查器还得绿：这是「接线不动循环」的判据
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        passed = p1_v01._run_checks()
    print(f"p1_v01 自检：{passed}/4（应为 4/4）")
    return 0 if passed == 4 else 1


# ===============================================================
# 十一、--real：真跑一局（花钱，先 --limit 1）
# ===============================================================


def _real(limit: int, notes_root: Path) -> int:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("没有 DEEPSEEK_API_KEY")
        return 2
    import p1_v01

    sig = inspect.signature(p1_v01.run_session)
    if P1_EXECUTOR_PARAM not in sig.parameters:
        print("run_session 还没有 executor 参数，先跑 --wire 看改法。")
        return 2

    got = p1_v01.scan_notes(notes_root)
    notes = got["notes"]
    if not notes:
        print(f"语料目录里没有 .md：{notes_root}")
        return 2
    print(f"语料：{len(notes)} 篇（跳过 {len(got['skipped'])} 篇）")
    print(f"成本：一局限 8 轮，约 0.03–0.05 元；这次跑 {limit} 局。\n")

    tr = StdioTransport(default_server_cmd(notes_root), env=server_env(notes_root))
    try:
        handshake(tr)
        tools = to_openai_tools(request(tr, "tools/list").get("tools") or [])
        names = [t["function"]["name"] for t in tools]
        print(f"工具来自 server：{names}")
        for index, question in enumerate(p1_v01.QUESTIONS[:limit], 1):
            executor = make_executor(tr)
            model = lambda messages: p1_v01.call_model(messages, tools)  # noqa: E731
            result = p1_v01.run_session(
                question,
                model=model,
                notes=notes,
                corpus_root=notes_root,
                **{P1_EXECUTOR_PARAM: executor},
            )
            money = p1_v01.money(result["ledger"]["in"], result["ledger"]["out"])
            used: list[str] = []
            for msg in result["messages"]:
                if msg.get("role") != "assistant":
                    continue
                for call in msg.get("tool_calls") or []:
                    name = (call.get("function") or {}).get("name") or "?"
                    if name not in used:
                        used.append(name)
            print(f"第 {index} 局：{question[:36]}")
            print(
                f"  turns={result['turns']}｜工具={used}｜stop={result['stop_reason']}"
                f"｜task_ok={result['task_ok']}｜¥{money['total']:.4f}"
            )
            print(f"  引用={result['citations']}")
            print(f"  答案={result['answer'][:240]}")
            from w9_closeout_skeleton import audit_grounding

            g = audit_grounding(
                result["messages"], result["citations"], text_results_ok=True
            )
            print(f"  读过={g['read_rels']}｜无据={g['ungrounded']}")
            events = result["context_events"] or [{}]
            peak = max((e.get("tokens_after") or 0) for e in events)
            print(
                f"  ledger in={result['ledger']['in']} out={result['ledger']['out']}"
                f"｜峰值={peak} usable={events[0].get('usable')}"
            )
    except NotImplementedError as exc:
        print(f"⏳ 还没写：{exc}")
        return 2
    finally:
        tr.close()
    return 0


# ===============================================================
# 十二、验收题（题干在这儿；答案写在文末 ANSWERS）
# ===============================================================

QUESTIONS_TEXT = """\
Q1 · 接线时你只换了两样东西，循环一行没动。请回答：
     ① 换的这两样各是什么，它们分别对应 MCP 的哪两条消息；
     ② 为什么 tools 不需要作为参数传进 run_session（提示：run_session 的 model 是什么）；
     ③ 接完线用什么判据证明「循环没被弄坏」—— 给出可执行的那一条，不是「看起来正常」。

Q2 · 同一个「文件不存在」，昨天你做 server 时让它走 isError，今天你做 client 时
     必须让它继续往上走、不许转成 Python 异常。请回答：
     ① 如果 client 把它转成异常，你的 Agent 循环里会发生什么（说到 stop_reason 那一层）；
     ② 那为什么 -32602 反而应该抛成异常；
     ③ 这两条和 W8「重试安全性由副作用决定」是同一个判据吗，为什么。

Q3 · 接线之后 p1_v01 的 system prompt 里还写着「search_notes 按正则定位」「list_notes」，
     而 server 的工具是 query 子串、且没有 list_notes。请回答：
     ① 这会以什么形式暴露出来（模型会怎么错、你会在哪个字段看到）；
     ② 为什么 task_ok 抓不到这个错；
     ③ 修的时候改哪一边（system 还是 server），判据是什么。
"""

ANSWERS = """\
Q1 ·
答：① 换的两样：一是工具清单 —— 编译期写死的 TOOLS 常量换成运行期 tools/list 拉来、
    再经 to_openai_tools 转成 OpenAI 形状（对应 tools/list 这条消息）；
    二是执行器 —— 同进程 execute_note_tool 换成 make_executor 包出来的闭包，
    每次调用发一条 tools/call、把 (文本, isError) 翻成 p1 认识的字符串（对应 tools/call）。
    ② 因为 run_session 的 model 是注入的闭包（lambda messages: call_model(messages, tools)），
    tools 被闭包捕获，在「发给模型」那一层生效；run_session 只管循环，不该认识 tools 的形状。
    ③ 两条可执行判据：本文件 --wire 用假模型跑一局，断言 executor 确实被调到；
    且 p1_v01 自己的自检仍然 4/4 —— 旧断言不红，才证明循环没被弄坏。

Q2 ·
答：① 转成异常，循环没有「工具失败」这个分支接它：要么整局被炸掉，
    要么被兜成一条非模型可读的文本 —— 模型永远看不到「文件不存在」这句话，
    不知道要换目标，只会重复调同一个工具直到轮次用完，stop_reason 停在 max_turns、
    task_ok=False。而 isError 走正常 tool 消息，模型看到失败原因才会换一篇或如实说。
    ② -32602 意味着工具根本没执行、请求本身不该发出来（参数名写旧了）。
    它对模型没有信息量（模型看不到 schema，不知道该改成什么），重试同一条永远一样错；
    抛出来是让【开发者】看见接线/schema 不一致，而不是喂给模型。
    ③ 是同一个判据。W8 问「副作用发生了没有」，MCP 分层问「工具执行了没有」——
    是一回事：isError 已执行、可能有副作用 → 是数据，模型自己决定换不换；
    -32602 未执行、零副作用 → 是协议错，重试同一条无意义，该改请求；
    EOF 是状态已坏 → 终止这一局。三层都先问「副作用有没有发生」再决定出口。

Q3 ·
答：① 模型按过期的说明书干活：调 search_notes 时传 pattern（server 只认 query）
    → server 判 -32602 → executor 翻成 {"ok": false, ...} 的 tool 消息；
    或直接调 list_notes → server 报「未知工具」，同样落在 messages 里的 tool 消息上。
    现场在 messages 的 tool 内容、ledger 和 turns 里 —— 轮次被这些失败白白烧掉。
    ② task_ok 只看「引用可追 + 答案成形」，不看过程。模型碰巧自己改对了参数、
    或绕过去了，引用照样指向真实存在的行号，task_ok 照样 True —— 错误被自愈掩盖，
    成本只悄悄体现在 ledger 里。
    ③ 改 system，让它对齐 server 的现实。判据：tools/list 是运行期的权威来源，
    system 里那段是手写的二手说明书 —— 真相只能有一个来源。
    反过来给 server 加 list_notes、把 query 改成正则，是迁就一段过期文案、让能力倒退。
    audit_system_tools 能抓名字级的谎（list_notes 那条就是它抓的），
    「正则 vs 子串」这种语义差只能人读 diff。
"""


# ===============================================================
# 十三、入口
# ===============================================================


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if "--questions" in args:
        print(QUESTIONS_TEXT)
        print("—— 你的答案（文件末尾 ANSWERS）——")
        print(ANSWERS)
        return 0

    if "--demo" in args:
        _demo_handshake()
        _demo_exit()
        _demo_audit()
        return 0

    if "--live" in args:
        return _live()

    if "--wire" in args:
        return _wire()

    if "--real" in args:
        limit = 1
        if "--limit" in args:
            index = args.index("--limit")
            limit = int(args[index + 1])
        root = Path(os.environ.get("MCP_NOTES_ROOT") or SERVER_NOTES_ROOT)
        return _real(limit, root)

    passed, total, pending = _run_checks()
    if pending == 5:
        print("\n五个函数都还是空的。从 C1 开始，一次只写一个，写完就重跑。")
    elif passed == total and pending == 0:
        print("\n全绿。但自检全绿不等于学会 —— 文末 Q1–Q3 能答出来才算（--questions）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
