# -*- coding: utf-8 -*-
"""W10 Day4 · 传输层：把 stdio 换成 streamable HTTP（无答案骨架）

前三天你做的事，一句话一件：
    Day1  一条消息该怎么回（帧 / 三步握手 / 错误分层）
    Day2  这个进程靠什么活着（三个工具 + 主循环，64/64）
    Day3  让 Agent 靠它活（握手 / 对账 / isError 不抛 / 进程收尾，53/53）

今天做第四件：把底下那条管道换掉，上面四件事一个字不改。

一句话：能力从哪里来，和「能力怎么运过来」是两件事；今天只换运输方式。

为什么这层值得单独一天：
    昨天收尾时我说过一句「这是分层的回报」—— 那句话今天要兑现成证据。
    如果 C1/C2/C3 换传输时要改代码，说明它们偷偷依赖了 stdio 的性质
    （假设「一行就是一条消息」「写完立刻能读回」「连接就是会话」），
    那么这套分层是假的，将来接别人的 server 你还会再痛一次。

    所以今天最硬的一条断言不是「HTTP 能跑」，而是：
        同一份 handshake / request / call_tool，跑在 HttpTransport 上也全绿。

成本：
    本文件自检 / --demo 零网络零成本（全部注入假 HTTP）。
    --live 起一个本地 http.server，走真 socket，但不调任何模型，也是 0 元。
    今天没有 --real：这条路上花钱的不是模型，是你的部署。

运行（无参 = 自检，没有 --check）：
    cd /Users/kevin/agent-learning/agent-learning
    .venv/bin/python w10_transport_skeleton.py              # 自检（假 HTTP，零依赖）
    .venv/bin/python w10_transport_skeleton.py --demo       # 三张表
    .venv/bin/python w10_transport_skeleton.py --live       # 本地起真 HTTP server 跑一遍（0 元）
    .venv/bin/python w10_transport_skeleton.py --questions  # Q1–Q3

今天要写四个（T1–T3 必修，T4 加分）：
    T1 build_http_request(state, message)   一条 JSON-RPC 消息 → 一个 HTTP 请求
    T2 parse_sse(text)                      SSE 文本 → 消息列表
    T3 HttpTransport                        把「一问一答」装成 transport 契约
    T4 plan_http_retry(...)                 加分：HTTP 层的重试判据
"""

from __future__ import annotations

import copy
import json
import sys
import threading
import unicodedata
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Iterable

# 昨天那四个契约是今天的硬依赖 —— 今天要证明「它们不用改」。
try:
    from w10_client_skeleton import (  # noqa: F401
        CLIENT_NAME,
        CLIENT_VERSION,
        PROTOCOL_VERSION,
        McpClosed,
        McpError,
        ProtocolBroken,
        call_tool,
        handshake,
        request,
    )
except ImportError as exc:  # pragma: no cover
    print(f"导入昨天的客户端骨架失败：{exc}", file=sys.stderr)
    print("先确认 w10_client_skeleton.py 与这个文件在同一个目录。", file=sys.stderr)
    raise SystemExit(2)


# ===============================================================
# 一、常量
# ===============================================================

#: streamable HTTP 的单一入口。规范里就是一个 endpoint 扛所有方法，
#: 不是 /initialize、/tools/list 各一个 —— 这一点和 REST 的习惯相反。
MCP_ENDPOINT = "/mcp"

#: 本地演练用的地址。真接别人的 server 时换成 https。
DEFAULT_HTTP_URL = "http://127.0.0.1:8765/mcp"

#: Accept 必须两个都写。只写 application/json，支持 SSE 的 server 会回 406。
ACCEPT_BOTH = "application/json, text/event-stream"

#: 服务端把会话 id 放在这个 header 里。它不在 body 里 —— 这是最容易放错的地方。
SESSION_HEADER = "Mcp-Session-Id"

#: 协议版本也可以放在 header 里带。老 server 不认这个 header，多带不报错。
VERSION_HEADER = "MCP-Protocol-Version"

#: HTTP 层的重试上限（只对幂等请求生效）。工具调用一律不重试，见 T4。
MAX_HTTP_ATTEMPTS = 3


# ===============================================================
# 二、两类新异常：HTTP 层比 stdio 多一层失败
# ===============================================================
#
# stdio 只有两层：JSON-RPC error（协议内）、管道断了（终局）。
# HTTP 多出中间一层：状态码。它既不是「请求本身错」，也不是「连接没了」，
# 而是「这次没成，但下次可能成」—— 这一层最容易被当成「重试就好」。


class McpHttpError(RuntimeError):
    """server 回了 4xx/5xx。

    expired=True 是给 404 用的：带着 session id 却被判 404，说明会话没了
    （server 重启过、或超过空闲超时）。这时候该重新握手，而不是重试那条请求。
    """

    def __init__(self, status: int, message: str, *, expired: bool = False):
        self.status = status
        self.expired = expired
        tail = "（会话已失效，要重新握手）" if expired else ""
        super().__init__(f"[HTTP {status}] {message}{tail}")


# ===============================================================
# 三、给好的部分：假 HTTP 与本地真 server
# ===============================================================
#
# 自检的写法沿用前三天：把网络换成脚本。
# 今天要注入的东西是「一个 http 函数」，签名 (req) -> response。
# 这样 T3 不需要知道 urllib，检查器也不需要开端口。


class FakeHttp:
    """脚本化的假 HTTP 客户端。零网络。

    script 里每一项可以是：
        dict        —— 下一次请求的响应：{"status":200,"headers":{},"body":"..."}
        Exception   —— 下一次请求直接抛（模拟 DNS / 连接重置）
        callable    —— 传 (req, self) 进去，返回值当响应

    calls 记下每一次请求的完整内容，T3 的「session header 带没带」就靠它。
    """

    def __init__(self, script: Iterable[Any] = ()):
        self.script = list(script)
        self.calls: list[dict] = []

    def __call__(self, req: dict) -> dict:
        self.calls.append(copy.deepcopy(req))
        if not self.script:
            raise AssertionError(
                "假 HTTP 的脚本用完了 —— 说明被测代码多发了一次请求（或没按顺序发）"
            )
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(req, self)
        return copy.deepcopy(item)


def resp(status: int = 200, body: Any = None, headers: dict | None = None) -> dict:
    """造一个假响应。body 是 dict 会自动转 JSON 字符串；None 表示空 body。"""
    if isinstance(body, (dict, list)):
        body = json.dumps(body, ensure_ascii=False)
    return {"status": status, "headers": dict(headers or {}), "body": body or ""}


def json_headers(session_id: str | None = None) -> dict:
    headers = {"Content-Type": "application/json"}
    if session_id:
        headers[SESSION_HEADER] = session_id
    return headers


def sse_headers() -> dict:
    return {"Content-Type": "text/event-stream"}


def urllib_http(req: dict, timeout: float = 10.0) -> dict:
    """真的发一个 HTTP 请求。--live 用它，自检不用。

    4xx/5xx 会被 urllib 抛成 HTTPError —— 这里统一转成响应 dict，
    让「状态码」这件事留在 HttpTransport 里判断，不散到调用方。
    """
    data = req["body"].encode("utf-8") if req.get("body") else None
    r = urllib.request.Request(
        req["url"], data=data, method=req["method"], headers=req.get("headers") or {}
    )
    try:
        with urllib.request.urlopen(r, timeout=timeout) as got:
            return {
                "status": got.status,
                "headers": dict(got.headers),
                "body": got.read().decode("utf-8", "replace"),
            }
    except urllib.error.HTTPError as exc:
        return {
            "status": exc.code,
            "headers": dict(exc.headers or {}),
            "body": exc.read().decode("utf-8", "replace"),
        }


# ===============================================================
# 四、今天要写的四个函数
# ===============================================================


def build_http_request(state: dict, message: dict) -> dict:
    """TODO T1 · 把一条 JSON-RPC 消息装成一个 HTTP 请求描述。

    为什么这一层要单独写：stdio 里「发一条消息」就是往管道写一行，
    没有 header、没有方法、没有 URL。HTTP 里这条消息要落到一个请求里，
    而 header 里藏了三个状态：会话是谁、协议版本、能收什么格式。

    契约：

      1. 返回 dict，四个键：{"method": str, "url": str, "headers": dict, "body": str}
         - url 直接用 state["url"]
         - body 是 json.dumps(message, ensure_ascii=False)
         - headers 的键名用 HTTP 习惯的大小写；比对时不区分大小写

      2. method 恒为 "POST"。通知（没有 id）也走 POST —— 它只是不需要回 body。
         不许因为「是通知」就换成别的 HTTP 方法。

      3. headers 必须含：
            Content-Type: application/json
            Accept: application/json, text/event-stream
         Accept 两个都要。只写前一个，支持 SSE 的 server 会回 406，
         而你会以为是「服务端不支持」—— 其实是你的客户端不会收。

      4. state["session_id"] 非空时才带 Mcp-Session-Id，值是它。
         空 / None / 键不存在 → 这一项干脆不出现（不要写成空字符串，
         有些 server 会拿空值当「会话 id 是空」直接拒）。

      5. 但 method == "initialize" 时，一律不带 Mcp-Session-Id ——
         哪怕 state 里还留着上一次的旧 id。重新握手的意思是开一个新会话，
         带着旧 id 去初始化，server 可能把两条会话搅在一起。

      6. state["protocol_version"] 非空时带 MCP-Protocol-Version。

      7. body 里必须是【单条消息】，不是数组。HTTP 支持批量（batch），
         但批量会把「一条请求对应一条响应」这个前提打掉，
         你昨天那套对账（C2 靠 id 认领）就失去意义了。

    写完先跑 T1 那组断言。
    """
    # ① 消息落进 body：单条（不是批量数组），ensure_ascii=False 让中文原样出现，
    #    否则 body 里全是 \uXXXX，排障时根本读不动（T1 断言就是拿中文验这一点的）
    body = json.dumps(message, ensure_ascii=False)

    # ② 两个固定 header。Accept 必须同时给 json 与 event-stream：
    #    只写 json，支持 SSE 的 server 会回 406 —— 那是「你的客户端不会收」，
    #    不是「服务端不支持」，误判方向会浪费一整天。
    headers = {"Content-Type": "application/json", "Accept": ACCEPT_BOTH}

    # ③ 会话 header：非空才带（空字符串会被某些 server 直接拒）。
    #    但 initialize 一律不带 —— 重新握手 = 开新会话，
    #    带着旧 id 去初始化，server 可能把两条会话的状态搅在一起。
    session_id = state.get("session_id")
    if session_id and message.get("method") != "initialize":
        headers[SESSION_HEADER] = session_id

    # ④ 协议版本 header：非空才带。老 server 不认这个头，多带不报错。
    if state.get("protocol_version"):
        headers[VERSION_HEADER] = state["protocol_version"]

    # ⑤ method 恒为 POST：通知（没有 id）也走 POST，它只是不需要回 body，
    #    不构成换 HTTP 方法的理由。
    return {"method": "POST", "url": state["url"], "headers": headers, "body": body}


def parse_sse(text: str) -> list[dict]:
    """TODO T2 · 把 SSE 文本切成一条条消息。

    为什么不能「按行 json.loads」：SSE 的 body 里，一条消息可能横跨多行 data，
    行与行之间还有空行、注释、event 字段。按行解析你会得到一堆半截 JSON。

    SSE 的最小规则（今天只用到这五条）：

      · 以 ":" 开头的行是注释（心跳），丢弃
      · "data:" 后面是载荷；同一事件里出现多次 data，要拼成一条
        （规范里拼接符是换行；拼完能过 json.loads 才算对，所以断言只验「合成一条」）
      · 空行 = 一个事件结束
      · "event:" / "id:" / "retry:" 今天不用，但绝不许当成 data
      · 最后一段如果没有结尾空行，也要吐出来 —— 否则最后一个响应永远读不到

    契约：

      1. 返回 list[dict]，按出现顺序。
      2. 每个 data 拼完必须是 JSON 对象；不是对象（数组、数字、字符串）→
         抛 ProtocolBroken。这不是「工具失败」，是 server 违约。
      3. 空文本 → []；只有注释 → []。
      4. 不认识的字段行（"event:" "id:" "retry:"）忽略，不许中断解析。
      5. 真 server 常发 CRLF 行尾。这件事我验过：json.loads 容得下尾随的 "\\r"，
         所以它不是考点，别在这儿花时间 —— 但这一条本身值得记：
         看着像坑的东西，先验一下再决定要不要防。

    写完先跑 T2 那组断言。
    """
    msgs: list[dict] = []
    #: 当前事件攒下来的 data 载荷（同一事件里多条 data 要拼成一条）
    data_lines: list[str] = []

    def flush() -> None:
        """空行（或文本结尾）到达：把攒下的 data 合成一条消息。"""
        nonlocal data_lines
        if not data_lines:
            # 只有注释 / 只有 event: 行的事件 → 没有载荷，什么都不吐
            return
        payload = "\n".join(data_lines)  # 规范：多条 data 用换行拼接
        data_lines = []
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError as exc:
            # 拼完都过不了 json.loads = server 违约，不是「工具失败」
            raise ProtocolBroken(
                f"SSE 的 data 拼完不是合法 JSON：{payload[:80]!r}"
            ) from exc
        if not isinstance(obj, dict):
            # 合法 JSON 但不是对象（数组/数字/字符串）同样是违约，
            # 静默跳过会让上层永远等不到本该有的响应
            raise ProtocolBroken(f"SSE 的 data 不是 JSON 对象：{type(obj).__name__}")
        msgs.append(obj)

    # splitlines 同时兼容 \n 与 \r\n（CRLF），且不会留下尾随的 "\r"
    for line in text.splitlines():
        if not line:
            flush()  # 空行 = 一个事件结束
            continue
        if line.startswith(":"):
            continue  # 注释（心跳），丢弃
        field, sep, value = line.partition(":")
        if not sep:
            continue  # 没有冒号的行今天用不上，忽略而不是中断解析
        if value.startswith(" "):
            value = value[1:]  # 规范：冒号后紧跟的一个空格不属于值
        if field == "data":
            data_lines.append(value)
        # event: / id: / retry: 走到这里直接被忽略 —— 绝不许当成 data

    flush()  # 末段没有结尾空行也要吐出来，否则最后一个响应永远读不到
    return msgs


class HttpTransport:
    """TODO T3 · 把 HTTP 的「一问一答」装成 transport 契约。

    这是今天唯一需要动脑的地方，因为两种传输的形状根本不同：

        stdio：  write_line 写进管道     read_line 从管道读一行
        HTTP：   一条消息 = 一个 POST    响应体里可能有 0 条、1 条、多条消息

    难点在于「写」和「读」不再是两个独立的动作：HTTP 里真正发出去的时刻
    是你调用 http 函数的那一下。而 stdio 里写完就是发出去了。

    契约（检查器与昨天的 C1/C2 都按这个用）：

      write_line(obj)
        1. 用 T1 造请求（state 就是 self.state）。
        2. 调 self.http(req)，拿 {"status","headers","body"}。
        3. status >= 400 → 抛 McpHttpError(status, 摘要)。
           · status == 404 且 self.session_id 非空 → expired=True
           · 其余 4xx/5xx → expired=False
        4. status 是 200/202/204：
           · body 为空（202 就是这种）→ 什么都不往 inbox 放，也不许报错。
             通知的响应就是 202 + 空 body，把「没有回包」当失败是最常见的错。
           · Content-Type 含 text/event-stream → parse_sse(body)
           · 否则 json.loads(body) 当一条消息
           · 解析出来的消息按顺序 extend 进 self.inbox
        5. 响应 header 里有 Mcp-Session-Id（键名不区分大小写）→ 更新
           self.session_id 和 self.state["session_id"]。initialize 那次就是靠这个拿到会话。
        6. 一条消息发一次 POST。不许在这里重试（重试是 T4 的事）。

      read_line(timeout=None)
        7. self.inbox 非空 → 弹出第一个返回（先进先出）。
        8. 空 → 抛 TimeoutError。注意是 TimeoutError，不是 McpClosed：
           HTTP 没有「连接还在等」这回事，没有消息就是没有；
           而 McpClosed 意味着「这个会话彻底没了」，两者上层处置不同。

      close()
        9. self.session_id 非空时发一个 DELETE（header 只带 Mcp-Session-Id）。
           这是 MCP 的「主动结束会话」，对应 stdio 的「关 stdin」。
        10. DELETE 失败不许抛 —— 收尾是尽力而为，不该让一局因为收尾失败而失败。
        11. 最后置 self.closed = True。

    已经给好的属性：next_id（从 1 起）、notices、inbox、closed、state。
    写完先跑 T3 那组断言 —— 其中三条是「昨天的 C1/C2/C3 跑在你这层上」。
    """

    def __init__(
        self,
        http: Callable[[dict], dict],
        *,
        url: str = DEFAULT_HTTP_URL,
        protocol_version: str | None = None,
    ):
        self.http = http
        self.state: dict = {
            "url": url,
            "session_id": None,
            "protocol_version": protocol_version,
        }
        self.next_id = 1
        self.notices: list[dict] = []
        self.inbox: list[dict] = []
        self.closed = False

    #: 给 T3 断言用的只读视图（不用改）
    @property
    def session_id(self) -> str | None:
        return self.state.get("session_id")

    def write_line(self, obj: dict) -> None:
        # ① 用 T1 把「一条消息」装成「一个请求」—— header 里的三个状态全在 T1 决定
        req = build_http_request(self.state, obj)

        # ② 真正发出去。HTTP 与 stdio 形状不同的根源就在这：
        #    stdio 写完还要另读一行；HTTP 的「读」就藏在「写」的返回值里。
        #    ⑥ 一条消息只发一次 POST，这里绝不重试（重试判据是 T4 的事）。
        res = self.http(req)
        status = res.get("status", 0)

        # ⑤ 会话 id 从【响应 header】里来（键名不区分大小写）。
        #    initialize 那次就是靠这一步拿到会话 —— 它不在 body 里。
        #    放在状态码判断之前：即使这次请求失败，server 若回了新会话也不该丢。
        for key, value in (res.get("headers") or {}).items():
            if str(key).lower() == SESSION_HEADER.lower():
                self.state["session_id"] = str(value)
                break

        # ③ 4xx/5xx：HTTP 层特有的中间态。
        #    404 + 本地有会话 = 「带着身份却不被认」→ 会话没了，标记 expired，
        #    上层该重新握手，而不是重试那条请求。
        if status >= 400:
            expired = status == 404 and bool(self.session_id)
            raise McpHttpError(
                status, f"{req['method']} {req['url']} 失败", expired=expired
            )

        # ④ 200/202/204。body 为空（202 就是这样）→ 什么都不放、也不报错。
        #    通知的响应就是 202 + 空 body；把「没有回包」当失败是最常见的错。
        body = res.get("body") or ""
        if not body.strip():
            return

        content_type = ""
        for key, value in (res.get("headers") or {}).items():
            if str(key).lower() == "content-type":
                content_type = str(value).lower()
                break

        if "text/event-stream" in content_type:
            # SSE：一个响应体里可能是 0 条、1 条、多条消息，按出现顺序进 inbox
            incoming = parse_sse(body)
        else:
            # 普通 JSON：整个 body 就是一条消息
            try:
                msg = json.loads(body)
            except json.JSONDecodeError as exc:
                raise ProtocolBroken(f"响应体不是合法 JSON：{body[:80]!r}") from exc
            if not isinstance(msg, dict):
                raise ProtocolBroken(f"响应体不是 JSON 对象：{type(msg).__name__}")
            incoming = [msg]

        # ④ extend 而非 replace：上一条请求攒下的消息不能被这一条冲掉，
        #    先进先出交给 read_line，对账（C2 靠 id 认领）才有意义。
        self.inbox.extend(incoming)

    def read_line(self, timeout: float | None = None) -> dict:
        # ⑦ 有货就先进先出。timeout 在这里没有意义 —— 响应在 write_line
        #    那一刻就已经全部到达，HTTP 没有「连接还挂着、稍后再读」这回事。
        if self.inbox:
            return self.inbox.pop(0)
        # ⑧ 空 = 没有。抛 TimeoutError 而不是 McpClosed：
        #    McpClosed 意味着「会话彻底没了」（终局），TimeoutError 只是
        #    「这次没等到」—— 上层对两者的处置完全不同，不许混用。
        raise TimeoutError("inbox 为空：HTTP 响应里没有更多消息")

    def close(self) -> None:
        # ⑨ 主动结束会话：DELETE + 只带 Mcp-Session-Id。
        #    stdio 里「关 stdin」就是收尾；HTTP 里会话是 server 侧的状态，
        #    不 DELETE 它就一直占着资源。没有会话时没什么可结束的，直接跳过。
        if self.session_id:
            try:
                self.http(
                    {
                        "method": "DELETE",
                        "url": self.state["url"],
                        "headers": {SESSION_HEADER: self.session_id},
                        "body": "",
                    }
                )
            except Exception:  # noqa: BLE001
                # ⑩ 收尾是尽力而为：DELETE 失败（连接早断了、server 已停）
                #    不许让一整局因为收尾失败而失败。
                pass
        # ⑪ 无论 DELETE 成没成，这层都算关了
        self.closed = True


def plan_http_retry(
    status: int,
    *,
    is_tool_call: bool,
    attempts: int,
    retry_after: float | None = None,
    has_session: bool = False,
) -> dict:
    """TODO T4（加分）· HTTP 层的重试判据。

    stdio 里几乎没有「重试」这个动作：管道断了就是断了。
    HTTP 会主动给你「可以重试」的信号（503、429、Retry-After），
    于是人特别容易在这里写出「失败就再来一次」—— 而工具调用不幂等。

    契约：返回 {"action": str, "wait_ms": int, "why": str}
    action 只有四个值："retry" / "wait_then_retry" / "rehandshake" / "fail"

      1. is_tool_call=True → fail，wait_ms=0。
         哪怕 503 + Retry-After，也不许重试：这个工具可能已经写了一半。
         判据和 W8 那条一模一样 —— 重试安全性由副作用决定，不由错误类型决定。
         注意这一条要【排在最前面】：它比状态码优先。

      2. status == 404 且 has_session=True → rehandshake，wait_ms=0。
         会话过期不是请求错，重发同一条永远 404。

      3. status in (400, 401, 403, 406, 422) → fail，wait_ms=0。
         这些是「请求本身不对」，重发一百次也一样。

      4. status == 429 → wait_then_retry。
         wait_ms = retry_after 给的值（秒 → 毫秒），没给就 1000。
         上限 30000 —— Retry-After 是别人的观测，cap 是给自己兜底，不许压过观测。

      5. status >= 500 且 attempts < MAX_HTTP_ATTEMPTS → retry，wait_ms=0。
         这里的 attempts 是「已经试过几次」，不是「还能试几次」。

      6. status >= 500 且 attempts >= MAX_HTTP_ATTEMPTS → fail。

      7. 其余（200/202/204 等）→ fail，why 说明「这个状态码不该走到重试判断」。

    写完先跑 T4 那组断言。
    """

    def decide(action: str, wait_ms: int, why: str) -> dict:
        return {"action": action, "wait_ms": wait_ms, "why": why}

    # ① 排在最前面、比状态码优先：工具调用一律不重试。
    #    503/429 是 server 在说「我忙」，它不知道（你也不能假设）这个工具
    #    已经写到哪一步 —— 可能文件已经写了一半，重试就是写两遍。
    #    判据和 W8 那条完全一致：重试安全性由【副作用】决定，不由错误类型决定。
    if is_tool_call:
        return decide("fail", 0, "工具调用不幂等，副作用可能已经发生，不重试")

    # ② 404 + 带着会话 = 会话过期（server 重启过 / 空闲超时）。
    #    不是 fail（请求本身没错），也不是 retry（重发同一条永远 404）；
    #    唯一的出路是重新握手拿一个新会话。
    if status == 404 and has_session:
        return decide("rehandshake", 0, "带着会话却被判 404：会话已失效，重发无用")

    # ③ 请求本身不对：参数、鉴权、Accept 协商、schema。
    #    这些错是确定性的，重发一百次结果一模一样。
    #    406 尤其典型 —— 多半是你的 Accept 少写了 text/event-stream。
    if status in (400, 401, 403, 406, 422):
        return decide("fail", 0, "请求本身不对，重发不会改变结果")

    # ④ 429 = server 明确让你等。Retry-After 是【别人的观测】，照它等；
    #    cap 30s 是给自己兜底（不许压过观测，除非观测本身离谱）。
    #    没给观测时用 1000ms 起步。
    if status == 429:
        wait_ms = int(retry_after * 1000) if retry_after is not None else 1000
        return decide(
            "wait_then_retry", min(wait_ms, 30000), "限流：按 Retry-After 等，上限 30s"
        )

    # ⑤⑥ 5xx：临时故障，只读请求值得再试。
    #    attempts 是【已经试过几次】，所以判据是 < 上限才继续；试满就认输 ——
    #    次数是预算，不是希望。
    if status >= 500:
        if attempts < MAX_HTTP_ATTEMPTS:
            return decide("retry", 0, f"5xx 临时故障，已试 {attempts} 次，还可再试")
        return decide("fail", 0, f"5xx 且已试满 {attempts} 次，次数是预算不是希望")

    # ⑦ 走到这里说明调用方把 2xx 送进了重试判断 —— 那是控制流写错了，
    #    不是一种可重试的失败。fail 并把它说出来，而不是悄悄「再来一次」。
    return decide("fail", 0, f"HTTP {status} 不是失败状态码，不该走到重试判断")


# ===============================================================
# 五、自检（断言都在这儿；不通过就说明还没写对）
# ===============================================================

#: 每个 TODO 应该有多少条断言。数量对不上会打 ⚠（说明检查器自己漏了）。
_EXPECTED = {"T1": 10, "T2": 12, "T3": 24, "T4": 11}

#: 一段真形状的 SSE：注释 + 单行 data + 多行 data + 末帧无空行。
SSE_SAMPLE = (
    ": keep-alive\n"
    "\n"
    "event: message\n"
    'data: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n'
    "\n"
    "event: message\n"
    'data: {"jsonrpc":"2.0","id":2,"result":\n'
    'data: {"tools":[]}}\n'
    "\n"
    "event: message\n"
    'data: {"jsonrpc":"2.0","method":"notifications/tools/list_changed"}'
)

#: 昨天 handshake 期望的 initialize 结果（版本故意给旧的，验「用 server 回的」）
INIT_RESULT = {
    "protocolVersion": "2024-11-05",
    "capabilities": {"tools": {"listChanged": False}},
    "serverInfo": {"name": "notes-http", "version": "0.3.0"},
}

TOOLS_RESULT = {
    "tools": [
        {
            "name": "search_notes",
            "description": "在笔记库全文检索，返回命中的若干篇。",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "name": "read_note",
            "description": "按相对路径读一篇 Markdown，带真实行号。",
            "inputSchema": {
                "type": "object",
                "properties": {"rel": {"type": "string"}},
                "required": ["rel"],
            },
        },
    ]
}


class _Probe:
    """收集断言结果。一条一行，标签就是打印出来的那句话。"""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, label: str, cond: Any, detail: str = "") -> None:
        self.rows.append((label, bool(cond), detail))

    def eq(self, label: str, got: Any, want: Any) -> None:
        self.rows.append((label, got == want, f"got={got!r} want={want!r}"))

    def raises(self, label: str, exc_type: type, fn: Callable[[], Any]) -> Any:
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


def _lower_headers(headers: dict) -> dict:
    """HTTP header 名不区分大小写 —— 断言必须先归一，否则会误伤合法实现。"""
    return {str(k).lower(): str(v) for k, v in (headers or {}).items()}


def _accept_ok(headers: dict) -> bool:
    got = _lower_headers(headers).get("accept", "")
    return "application/json" in got and "text/event-stream" in got


def _check_t1(p: _Probe) -> None:
    state = {
        "url": "http://127.0.0.1:9/mcp",
        "session_id": None,
        "protocol_version": None,
    }
    # 消息里带中文：body 用不用 ensure_ascii=False 才看得出来（否则这个差别不可观测）
    msg = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "search_notes", "arguments": {"query": "上下文 预算"}},
    }
    req = build_http_request(copy.deepcopy(state), copy.deepcopy(msg))

    p.eq("有 id 的消息用 POST", req.get("method"), "POST")
    p.eq("url 用 state 里那个", req.get("url"), state["url"])
    p.eq("body 就是这条消息本身", json.loads(req.get("body") or "{}"), msg)
    p.check(
        "中文不转成 \\uXXXX（ensure_ascii=False）",
        "上下文" in (req.get("body") or ""),
        f"body 前 60 字：{(req.get('body') or '')[:60]!r}",
    )
    p.check(
        "Accept 同时要了 json 与 event-stream",
        _accept_ok(req.get("headers")),
        f"Accept={_lower_headers(req.get('headers')).get('accept')!r}",
    )
    p.check(
        "Content-Type 是 application/json",
        "application/json"
        in _lower_headers(req.get("headers")).get("content-type", ""),
        f"Content-Type={_lower_headers(req.get('headers')).get('content-type')!r}",
    )
    p.check(
        "没有会话时干脆不带 Mcp-Session-Id",
        "mcp-session-id" not in _lower_headers(req.get("headers")),
        f"headers={_lower_headers(req.get('headers'))}",
    )

    with_sess = build_http_request(
        {"url": state["url"], "session_id": "s-42", "protocol_version": "2025-06-18"},
        copy.deepcopy(msg),
    )
    p.eq(
        "有会话时带上它，值就是那个",
        _lower_headers(with_sess.get("headers")).get("mcp-session-id"),
        "s-42",
    )
    p.eq(
        "protocol_version 非空时带 MCP-Protocol-Version",
        _lower_headers(with_sess.get("headers")).get("mcp-protocol-version"),
        "2025-06-18",
    )

    # 重新握手要开新会话：state 里留着旧 id 也不许带
    rehand = build_http_request(
        {"url": state["url"], "session_id": "s-old", "protocol_version": None},
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    p.check(
        "initialize 不带旧会话 id（重新握手 = 开新会话）",
        "mcp-session-id" not in _lower_headers(rehand.get("headers")),
        f"headers={_lower_headers(rehand.get('headers'))}",
    )


def _check_t2(p: _Probe) -> None:
    msgs = parse_sse(SSE_SAMPLE)

    p.eq("一段 SSE 解析出 3 条消息（注释不算）", len(msgs), 3)
    p.check(
        "解析结果都是 dict",
        all(isinstance(m, dict) for m in msgs),
        f"{[type(m).__name__ for m in msgs]}",
    )
    p.eq("第一条 id 是 1", (msgs[0] if msgs else {}).get("id"), 1)
    p.eq(
        "多行 data 合成一条（不是两条半截 JSON）",
        (msgs[1] if len(msgs) > 1 else {}).get("result"),
        {"tools": []},
    )
    p.eq("顺序保持：id 依次是 1 / 2 / 无", [m.get("id") for m in msgs], [1, 2, None])
    p.eq(
        "第三条是通知（没有 id），method 完整",
        (msgs[2] if len(msgs) > 2 else {}).get("method"),
        "notifications/tools/list_changed",
    )
    p.check(
        "event: 那行没被当成数据（结果里没有 event 键）",
        all("event" not in m for m in msgs),
        f"{[list(m)[:3] for m in msgs]}",
    )
    p.check(
        "注释（心跳）没变成消息内容",
        all("keep-alive" not in json.dumps(m, ensure_ascii=False) for m in msgs),
        "",
    )
    p.eq("空文本解析成空列表", parse_sse(""), [])
    p.eq("只有注释也是空列表", parse_sse(": ping\n\n"), [])

    p.raises(
        "data 不是 JSON 对象时抛 ProtocolBroken（不是静默跳过）",
        ProtocolBroken,
        lambda: parse_sse("data: 这不是 JSON\n\n"),
    )
    p.raises(
        "data 是合法 JSON 但不是对象（数组）也要抛",
        ProtocolBroken,
        lambda: parse_sse("data: [1,2]\n\n"),
    )


def _check_t3(p: _Probe) -> None:
    # ---- 1) 基本写入与读出 ----
    http = FakeHttp([resp(200, {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})])
    tr = HttpTransport(http)
    tr.write_line({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    p.eq("有 id 的消息发了一个 POST", len(http.calls), 1)
    p.eq(
        "HTTP 方法就是 POST",
        http.calls[0].get("method") if http.calls else None,
        "POST",
    )
    got = tr.read_line(1.0)
    p.eq(
        "响应体里的那条消息进了 inbox，read_line 拿到它",
        got.get("result"),
        {"ok": True},
    )

    # ---- 2) 会话 id 从 header 记下，之后自动带 ----
    http2 = FakeHttp(
        [
            resp(
                200,
                {"jsonrpc": "2.0", "id": 1, "result": INIT_RESULT},
                json_headers("sess-7"),
            ),
            resp(202, None),
            resp(200, {"jsonrpc": "2.0", "id": 2, "result": {"tools": []}}),
        ]
    )
    tr2 = HttpTransport(http2)
    tr2.write_line({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    tr2.read_line(1.0)
    p.eq("响应 header 里的会话 id 被记下来了", tr2.session_id, "sess-7")

    tr2.write_line({"jsonrpc": "2.0", "method": "notifications/initialized"})
    p.eq("202 空 body 不抛异常，也不往 inbox 塞东西", len(tr2.inbox), 0)
    p.eq("通知也发一个 POST（不换 HTTP 方法）", len(http2.calls), 2)

    tr2.write_line({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    third = http2.calls[2] if len(http2.calls) > 2 else {}
    p.eq(
        "第三条请求带上了会话 id",
        _lower_headers(third.get("headers")).get("mcp-session-id"),
        "sess-7",
    )

    # ---- 3) SSE 响应 ----
    sse_body = (
        "event: message\n"
        'data: {"jsonrpc":"2.0","id":5,"result":{"content":[{"type":"text","text":"第 1 行"}]}}\n'
        "\n"
    )
    http3 = FakeHttp([resp(200, sse_body, sse_headers())])
    tr3 = HttpTransport(http3)
    tr3.write_line({"jsonrpc": "2.0", "id": 5, "method": "tools/call"})
    sse_msg = tr3.read_line(1.0)
    p.eq(
        "text/event-stream 的响应被解析成消息",
        ((sse_msg.get("result") or {}).get("content") or [{}])[0].get("text"),
        "第 1 行",
    )

    # ---- 3b) 一个响应体里两条消息（server 可以这么干）----
    multi = (
        'data: {"jsonrpc":"2.0","method":"notifications/tools/list_changed"}\n'
        "\n"
        'data: {"jsonrpc":"2.0","id":6,"result":{"ok":1}}\n'
        "\n"
    )
    http_m = FakeHttp([resp(200, multi, sse_headers())])
    tr_m = HttpTransport(http_m)
    tr_m.write_line({"jsonrpc": "2.0", "id": 6, "method": "tools/list"})
    p.eq("一个响应里的两条消息都进了 inbox", len(tr_m.inbox), 2)
    p.eq("第一条是通知（先来先读）", tr_m.read_line(1.0).get("id"), None)
    p.eq("第二条才是我的响应", tr_m.read_line(1.0).get("result"), {"ok": 1})

    # ---- 4) 状态码分三类 ----
    http4 = FakeHttp([resp(500, "boom")])
    tr4 = HttpTransport(http4)
    err = p.raises(
        "5xx 抛 McpHttpError",
        McpHttpError,
        lambda: tr4.write_line({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
    )
    p.check(
        "5xx 不算会话过期",
        err is not None and not err.expired,
        f"expired={getattr(err, 'expired', None)}",
    )

    http5 = FakeHttp([resp(404, "session not found", json_headers("sess-9"))])
    tr5 = HttpTransport(http5)
    tr5.state["session_id"] = "sess-9"
    err2 = p.raises(
        "带着会话却收到 404 → 抛 McpHttpError",
        McpHttpError,
        lambda: tr5.write_line({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
    )
    p.check(
        "404 + 有会话 = 会话过期（expired=True）",
        err2 is not None and err2.expired,
        f"expired={getattr(err2, 'expired', None)}",
    )

    p.raises(
        "inbox 空时抛 TimeoutError（不是 McpClosed）",
        TimeoutError,
        lambda: HttpTransport(FakeHttp([])).read_line(0.1),
    )

    # ---- 5) 收尾 ----
    http6 = FakeHttp(
        [
            resp(
                200, {"jsonrpc": "2.0", "id": 1, "result": {}}, json_headers("sess-3")
            ),
            resp(204, None),
        ]
    )
    tr6 = HttpTransport(http6)
    tr6.write_line({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    tr6.read_line(1.0)
    tr6.close()
    last = http6.calls[-1] if http6.calls else {}
    p.eq("close() 发了一个 DELETE 结束会话", last.get("method"), "DELETE")
    p.eq(
        "DELETE 带上了会话 id",
        _lower_headers(last.get("headers")).get("mcp-session-id"),
        "sess-3",
    )
    p.check("close() 之后 closed 为 True", tr6.closed is True, f"closed={tr6.closed}")

    # 收尾失败不许让一局失败：DELETE 抛异常时 close 仍要正常返回
    http8 = FakeHttp(
        [
            resp(
                200, {"jsonrpc": "2.0", "id": 1, "result": {}}, json_headers("sess-x")
            ),
            RuntimeError("DELETE 的时候连接断了"),
        ]
    )
    tr8 = HttpTransport(http8)
    tr8.write_line({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    tr8.read_line(1.0)
    try:
        tr8.close()
    except Exception as exc:  # noqa: BLE001
        p.check(
            "DELETE 失败时 close() 不抛（收尾是尽力而为）",
            False,
            f"抛了 {type(exc).__name__}: {exc}",
        )
    else:
        p.check("DELETE 失败时 close() 不抛（收尾是尽力而为）", True, "")
        p.check(
            "即便 DELETE 失败，closed 仍然是 True",
            tr8.closed is True,
            f"closed={tr8.closed}",
        )

    # ---- 6) 分层证明：昨天的 C1/C2/C3 一行不改，跑在这层上 ----
    http7 = FakeHttp(
        [
            resp(
                200,
                {"jsonrpc": "2.0", "id": 1, "result": INIT_RESULT},
                json_headers("sess-lay"),
            ),
            resp(202, None),
            resp(200, {"jsonrpc": "2.0", "id": 2, "result": TOOLS_RESULT}),
            resp(
                200,
                "event: message\n"
                'data: {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"# 预算\\n1 上下文"}],"isError":false}}\n'
                "\n",
                sse_headers(),
            ),
        ]
    )
    tr7 = HttpTransport(http7)
    try:
        info = handshake(tr7)
    except NotImplementedError:
        p.check(
            "昨天的 handshake 跑在 HttpTransport 上",
            False,
            "w10_client_skeleton 的 C1 还没写",
        )
        info = {}
    else:
        p.eq(
            "昨天的 handshake 跑在 HttpTransport 上（版本用 server 回的）",
            (info or {}).get("protocolVersion"),
            INIT_RESULT["protocolVersion"],
        )

    try:
        listed = request(tr7, "tools/list")
    except NotImplementedError:
        p.check(
            "昨天的 request 拉到了工具清单", False, "w10_client_skeleton 的 C2 还没写"
        )
        listed = {}
    else:
        p.eq(
            "昨天的 request 拉到了工具清单（2 个工具）",
            len((listed or {}).get("tools") or []),
            2,
        )

    try:
        text, is_err = call_tool(tr7, "read_note", {"rel": "01.md"})
    except NotImplementedError:
        p.check(
            "昨天的 call_tool 跑在 HttpTransport 上",
            False,
            "w10_client_skeleton 的 C3 还没写",
        )
        text, is_err = "", True
    else:
        p.check(
            "昨天的 call_tool 拿到了文本，且 isError 为 False",
            "预算" in (text or "") and is_err is False,
            f"text={text!r} is_err={is_err}",
        )


def _check_t4(p: _Probe) -> None:
    def plan(**kw):
        base = {"is_tool_call": False, "attempts": 1}
        base.update(kw)
        return plan_http_retry(base.pop("status"), **base)

    p.eq(
        "工具调用遇到 503 也不重试（可能已经写了一半）",
        plan(status=503, is_tool_call=True).get("action"),
        "fail",
    )
    p.eq(
        "工具调用遇到 429 + Retry-After 也不重试",
        plan(status=429, is_tool_call=True, retry_after=2.0).get("action"),
        "fail",
    )
    p.eq(
        "404 且带会话 = 会话过期，该重新握手",
        plan(status=404, has_session=True).get("action"),
        "rehandshake",
    )
    p.eq("400 不重试（请求本身不对）", plan(status=400).get("action"), "fail")
    p.eq("406 不重试（客户端 Accept 写错了）", plan(status=406).get("action"), "fail")

    r429 = plan(status=429, retry_after=2.5)
    p.eq("429 走 wait_then_retry", r429.get("action"), "wait_then_retry")
    p.eq("429 的等待时长按 Retry-After 换成毫秒", r429.get("wait_ms"), 2500)
    p.eq(
        "429 没给 Retry-After 时用 1000ms 兜底",
        plan(status=429).get("wait_ms"),
        1000,
    )
    p.eq(
        "Retry-After 超长也要被 cap 到 30s",
        plan(status=429, retry_after=999).get("wait_ms"),
        30000,
    )
    p.eq("503 且还没试满 → retry", plan(status=503, attempts=1).get("action"), "retry")
    p.eq(
        "503 且已经试满 → fail（attempts 数的是已试次数）",
        plan(status=503, attempts=MAX_HTTP_ATTEMPTS).get("action"),
        "fail",
    )


_CHECKS = {"T1": _check_t1, "T2": _check_t2, "T3": _check_t3, "T4": _check_t4}

_TITLES = {
    "T1": "build_http_request（一条消息 → 一个请求）",
    "T2": "parse_sse（SSE 文本 → 消息列表）",
    "T3": "HttpTransport（一问一答装成 transport）",
    "T4": "plan_http_retry（HTTP 层重试判据，加分）",
}


def _run_checks(verbose: bool = True) -> tuple[int, int, int]:
    """返回 (通过数, 总数, 未写数)。未写 = 全是 NotImplementedError。"""
    passed = total = 0
    pending = 0
    if verbose:
        print("=== W10 Day4 自检（零成本，不联网，假 HTTP）===")
        print("    请求 T1 ｜ SSE T2 ｜ 传输 T3 ｜ 重试 T4（加分）\n")
    for key in ("T1", "T2", "T3", "T4"):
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
# 六、--demo：三张表
# ===============================================================


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格（中文算 2 格）。"""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(1, width - shown)


def _demo_layers() -> None:
    print("表① 同一条消息，两种传输：上层一个字不改")
    print("-" * 78)
    print(f"  {_pad('上层动作', 22)}{_pad('stdio 里是什么', 26)}HTTP 里是什么")
    rows = [
        ("写一条消息", "往子进程 stdin 写一行", "POST 一个 body"),
        ("读一条消息", "从 stdout 读一行", "从响应体解析（可能是 SSE）"),
        ("拿会话 id", "进程活着就是会话", "响应 header 里的 Mcp-Session-Id"),
        ("收尾", "关 stdin 等它退", "DELETE /mcp"),
        ("重试", "基本没有这个概念", "503 / 429 主动叫你重试"),
    ]
    for a, b, c in rows:
        print(f"  {_pad(a, 22)}{_pad(b, 26)}{c}")
    print()
    print("  上面五行里，只有「写 / 读 / 收尾」落在 transport 内。")
    print("  握手、对账、isError 的判定 —— 一个字都不用改。这就是分层的证据。")
    print()


def _demo_sse() -> None:
    print("表② 一段真形状的 SSE：3 条消息藏在 12 行文本里")
    print("-" * 78)
    # 列宽按最长那一行算，别写死 —— 中文和长 JSON 都会撑破
    shown = [
        (repr(line)[1:-1] if line else "(空行)") for line in SSE_SAMPLE.splitlines()
    ]
    width = (
        max(
            sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in t)
            for t in shown
        )
        + 2
    )
    for line, text in zip(SSE_SAMPLE.splitlines(), shown):
        if not line:
            mark = "← 空行 = 一条消息结束"
        elif line.startswith(":"):
            mark = "← 注释，丢"
        elif line.startswith("event:"):
            mark = "← 类型，不是数据"
        else:
            mark = "← 载荷"
        print(f"  {_pad(text, width)}{mark}")
    try:
        msgs = parse_sse(SSE_SAMPLE)
    except NotImplementedError:
        print("\n  ⏳ T2 还没写")
        print()
        return
    print(f"\n  解析结果：{len(msgs)} 条")
    for index, msg in enumerate(msgs, 1):
        head = f"id={msg.get('id')}" if "id" in msg else "无 id（通知）"
        print(
            f"    {index}. {_pad(head, 14)}{msg.get('method') or list(msg.get('result') or {})}"
        )
    print()


def _demo_retry() -> None:
    print("表③ HTTP 层的重试判据（这张表决定你会不会把工具跑两遍）")
    print("-" * 78)
    print(f"  {_pad('情况', 30)}{_pad('动作', 20)}为什么")
    rows = [
        ("工具调用 + 503", "fail", "可能已经写了一半，重试 = 写两次"),
        ("工具调用 + 429", "fail", "同上；排队不是重跑的理由"),
        ("只读请求 + 503（试 1 次）", "retry", "没副作用，值得再试"),
        ("只读请求 + 503（试满 3 次）", "fail", "次数是预算，不是希望"),
        ("404 + 带会话", "rehandshake", "会话过期了，重发同一条永远 404"),
        ("400 / 401 / 403 / 406", "fail", "请求本身不对，重发一百次也一样"),
        ("429 + Retry-After", "wait_then_retry", "别人的观测，照它等，但 cap 30s"),
    ]
    for a, b, c in rows:
        print(f"  {_pad(a, 30)}{_pad(b, 20)}{c}")
    print()
    print("  一句话：HTTP 让你更想重试（它有状态码、有 Retry-After），")
    print("  而工具调用不幂等 —— 判据还是 W8 那条：副作用发生了没有。")
    print()


# ===============================================================
# 七、--live：本地起一个真 HTTP server（0 元，走真 socket）
# ===============================================================


class _LiveHandler(BaseHTTPRequestHandler):
    """一个只会说 MCP 的最小 HTTP server。够验传输，不验业务。"""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # 静音，别把访问日志打到 stdout
        return

    def _send(self, status: int, body: str = "", headers: dict | None = None) -> None:
        raw = body.encode("utf-8")
        self.send_response(status)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if raw:
            self.wfile.write(raw)

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length).decode("utf-8")
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            self._send(400, "bad json")
            return

        method = msg.get("method")
        rid = msg.get("id")

        if method == "initialize":
            self._send(
                200,
                json.dumps({"jsonrpc": "2.0", "id": rid, "result": INIT_RESULT}),
                {**json_headers("live-sess-1")},
            )
        elif method == "notifications/initialized":
            self._send(202)  # 通知的响应就是 202 + 空 body
        elif method == "tools/list":
            self._send(
                200,
                json.dumps({"jsonrpc": "2.0", "id": rid, "result": TOOLS_RESULT}),
                json_headers(),
            )
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "read_note":
                rel = args.get("rel") or "(未给)"
                text = f"# {rel}\n第 1 行：这是从 HTTP 传输取回来的内容"
                result = {"content": [{"type": "text", "text": text}], "isError": False}
            elif name == "search_notes":
                result = {
                    "content": [{"type": "text", "text": "命中 1 篇：01.md"}],
                    "isError": False,
                }
            else:
                result = {
                    "content": [{"type": "text", "text": f"未知工具：{name}"}],
                    "isError": True,
                }
            frame = json.dumps(
                {"jsonrpc": "2.0", "id": rid, "result": result}, ensure_ascii=False
            )
            self._send(200, f"event: message\ndata: {frame}\n\n", sse_headers())
        else:
            self._send(
                200,
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "error": {"code": -32601, "message": "没这个方法"},
                    }
                ),
                json_headers(),
            )

    def do_DELETE(self):  # noqa: N802
        self._send(204)


def _live() -> int:
    """起真 server → 用 HttpTransport 走一遍握手与两个工具 → 收摊。"""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LiveHandler)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}{MCP_ENDPOINT}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"=== --live：本地真 HTTP server 在 {url} ===")
    print("    走真 socket，不调模型，0 元\n")

    tr = HttpTransport(urllib_http, url=url, protocol_version=PROTOCOL_VERSION)
    try:
        info = handshake(tr)
        print(
            f"  1. 握手     协议版本 {info.get('protocolVersion')}｜server={info.get('serverInfo', {}).get('name')}"
        )
        print(f"              会话 id = {tr.session_id}")
        listed = request(tr, "tools/list")
        names = [t.get("name") for t in (listed.get("tools") or [])]
        print(f"  2. tools/list   {len(names)} 个：{names}")
        text, is_err = call_tool(tr, "read_note", {"rel": "01-上下文.md"})
        print(
            f"  3. tools/call   isError={is_err}｜第一行：{text.splitlines()[0] if text else ''}"
        )
        print("      （这一条走的是 text/event-stream 响应，T2 没写对这里就会空）")
        text2, is_err2 = call_tool(tr, "no_such_tool", {})
        print(f"  4. 不存在的工具  isError={is_err2}｜{text2[:40]}")
        print(f"  5. 会话状态     inbox 还剩 {len(tr.inbox)} 条未读（正常是 0）")
    except NotImplementedError:
        print("  ⏳ 有 TODO 还没写，跑不到底")
        return 1
    finally:
        try:
            tr.close()
        except NotImplementedError:
            # 还没写 close 的时候也要把 server 停掉，否则下次跑端口占用
            pass
        server.shutdown()
        print("\n  6. 收尾      DELETE 已发（或还没写），server 已停")

    print("\n全绿。但这一层跑通不代表你会用 —— 文末 Q1–Q3 能答出来才算（--questions）")
    return 0


# ===============================================================
# 八、验收题（题干在这儿；答案写在文末 ANSWERS）
# ===============================================================

QUESTIONS_TEXT = """\
Q1 · 今天最硬的一条断言是「同一份 handshake / request / call_tool 跑在 HttpTransport 上」。
     请回答：
     ① 这条断言过了，能证明什么；它证明不了什么（举一个它抓不到的错）；
     ② 如果换传输时 C2 需要改代码，说明它偷偷依赖了 stdio 的哪一条性质；
     ③ 你能想到的、下一个会暴露这个依赖的场景是什么（提示：不是 HTTP）。

Q2 · HTTP 会主动给你「可以重试」的信号：503、429、Retry-After。
     请回答：
     ① 为什么「工具调用 + 503」必须直接 fail，哪怕 server 说了 Retry-After；
     ② 404 为什么要单独拿出来当 rehandshake，而不是 fail 也不是 retry；
     ③ 这三条和 W8「重试安全性由副作用决定」是同一个判据吗，差在哪。

Q3 · 你的 server 现在跑在 stdio 上，一切正常。有人说「换成 HTTP 更先进、更适合上云」。
     请回答：
     ① 什么情况下你必须换（说出具体场景，不是「为了先进」）；
     ② 换了以后你多出哪三个新麻烦；
     ③ 本地单机跑自己的笔记库，选哪个，判据是什么。
"""

ANSWERS = """\
Q1 ·
答：① 过了能证明：C1/C2/C3 只依赖 write_line / read_line / close 这个契约，
    没有偷偷假设「一行就是一条消息」「写完立刻能读回」「连接就是会话」——
    分层是真的，边界划在了对的位置上。
    它证明不了的：这套断言的响应全是脚本喂的。举一个抓不到的错——
    HttpTransport 把 404（会话过期）标成 expired 之后，close/rehandshake 这条
    恢复路径 C1/C2/C3 从没走过，脚本里也没有 404，分层测试照样全绿；
    「会话过期怎么办」是传输层自己的事，上层复用测试天然覆盖不到它。
    ② C2 的核心是 id 对账。若它要改，最可能依赖的是 stdio 的
    「一问一答严格锁步：写一条之后读到的第一行就是它的响应」。
    HTTP 里一个响应体可能同时装着通知 + 我的响应（顺序还不保证），
    锁步假设一破，「读一行直接当响应」的写法就得改。
    ③ WebSocket / 双向长连接 + 并发请求。那里 in-flight 请求不止一条、
    通知随时插队，「写一条读一条」的依赖会第二次暴露——和 W6
    「id 是唯一对账凭据」在并发场景下第三次出现是同一件事。

Q2 ·
答：① 503 只说明 server 此刻不健康，不说明「这条请求没被执行」——
    它可能已经打到了工具、写到一半才挂。Retry-After 是对「流量/健康」的
    观测，不是对「这条请求未执行」的保证。工具不幂等，重试 = 副作用可能
    发生两遍，所以只能 fail，把决定权交还给看得见副作用的上层/用户。
    ② 404 + 带着会话，语义是「你这个会话不存在」——不是请求错（fail 会
    把一个可恢复的状态误判成终局），也不是临时故障（retry 是拿同一个失效
    会话重发，永远 404）。错的是【状态】不是【请求】，唯一有意义的出路是
    重建状态：重新握手拿新会话。
    ③ 是同一个判据的一部分，但 HTTP 多了一个维度。①就是 W8 判据的原样
    搬运：先问「副作用发生了没有」再决定能不能重发。而 ②（404→rehandshake）
    和 ③（400/406→fail）跟副作用无关——请求在会话层/参数层就被拒了，
    根本没执行、零副作用，此时判据变成「重发在语义上有没有意义」：
    确定性错误重发无意义，状态过期要修状态而不是重发。
    一句话：副作用决定「敢不敢重发」，错误语义决定「重发有没有用」，两问都过才 retry。

Q3 ·
答：① 必须换的具体场景：a) 出现跨机器的第二个消费者——笔记本上的 Agent
    和云上的 Agent 要用同一个笔记库；b) 多个用户/多个 Agent 共享一个 server，
    需要集中鉴权与审计；c) server 要独立部署、独立重启升级而不重拉起所有客户端。
    共同点：能力和消费者不再同机同生命周期。「为了先进」不是场景。
    ② 三个新麻烦：a) 会话成了显式状态——要拿 id、要处理过期（404）重握手、
    收尾要 DELETE，stdio 里「进程活着就是会话」这个免费午餐没了；
    b) 错误多了一层状态码——406/429/503 各有含义，重试判据变复杂，
    还引入「非幂等工具不许重试」的新纪律；
    c) 响应不再是「一行一条」——SSE 多行多条、批量、CRLF，解析面变大，
    外加部署本身的端口/TLS/防火墙/鉴权面。
    ③ 选 stdio。判据：有没有【跨进程/跨机器的第二个消费者】。
    本地单机自己的笔记库，消费者永远只有我自己起的 Agent——HTTP 换来的
    三样东西（会话、状态码、部署面）全是纯成本、零收益；stdio 的生命周期
    与进程天然一致，零端口零鉴权面。先进与否不是选型判据，消费者在哪才是。
"""


# ===============================================================
# 九、入口
# ===============================================================


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if "--questions" in args:
        print(QUESTIONS_TEXT)
        print("—— 你的答案（文件末尾 ANSWERS）——")
        print(ANSWERS)
        return 0

    if "--demo" in args:
        _demo_layers()
        _demo_sse()
        _demo_retry()
        return 0

    if "--live" in args:
        return _live()

    passed, total, pending = _run_checks()
    if pending == 4:
        print("\n四项都还是空的。顺序建议：T2（纯文本、零依赖）→ T1 → T3 → T4。")
    elif passed == total and pending == 0:
        print("\n全绿。但自检全绿不等于学会 —— 文末 Q1–Q3 能答出来才算（--questions）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
