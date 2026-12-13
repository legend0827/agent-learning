# -*- coding: utf-8 -*-
"""W10 Day5 · 多 server + 并行调用（无答案骨架）

前四天你做的事，一句话一件：
    Day1  一条消息该怎么回（帧 / 三步握手 / 错误分层）
    Day2  这个进程靠什么活着（三个工具 + 主循环，64/64）
    Day3  让 Agent 靠它活（握手 / 对账 / isError 不抛，53/53）
    Day4  换运输方式（stdio → streamable HTTP，四个上层契约不动）

今天做第五件：一个 client 连多个 server，然后把「一轮里的多个工具调用」并行发出去。

一句话：昨天你只有一条管道，今天有 N 条；管道多了，第一件要解决的不是速度，
是「谁是谁」—— 工具重名、结果归位、失败隔离。

为什么今天不是「接着写 async」：
    原排期写的是「A 方案：全程 async 从这周开始」。今天改成线程版，理由三条，写在
    W10-阅读清单 §零 的 12-11 排期说明里，不在这儿重复。简单说：你 Day4 还没写，
    今天前 67 分钟在还债；而且「并行到底省了多少」这个数，线程版十分钟就能量出来，
    拿这个数再去决定要不要为 async 重写一层，比反过来稳。

今天要写四个（M1–M3 必修，M4 加分）：
    M1 merge_tools(sources)      两个 server 的工具清单 → 一张模型能看的表 + 路由表
    M2 route_call(registry, name) 名字 → 该发给哪个 server；表里没有就本地报错
    M3 run_batch(calls, dispatch) 一轮多个调用：server 间并行、server 内串行、结果按请求顺序
    M4 plan_batch(calls, ...)     加分：整批最坏耗时与预算

成本：本文件自检 / --demo 全程零网络零成本（注入假分发器，延迟是脚本化的）。
今天没有 --live，也没有 --real，理由见「为什么今天没有 --live」那一段。

运行（无参 = 自检，没有 --check）：
    cd /Users/kevin/agent-learning/agent-learning
    .venv/bin/python w10_multi_skeleton.py              # 自检（假分发器，零依赖）
    .venv/bin/python w10_multi_skeleton.py --demo       # 三张表（含实测耗时）
    .venv/bin/python w10_multi_skeleton.py --questions  # Q1–Q3
"""

from __future__ import annotations

import concurrent.futures
import copy
import sys
import threading
import time
import unicodedata
from typing import Any, Callable

# 今天的两个硬依赖，都是前几天的产出：
#   1) to_openai_tools —— Day2 的加分项 S4，今天变成必需品（合并完必须转形状）
#   2) 客户端那三个契约 —— 今天不碰它们，但 M3 的 dispatch 最终会接到它们上面
try:
    from w10_server_skeleton import to_openai_tools
    from w10_client_skeleton import (  # noqa: F401
        McpError,
        call_tool,
        default_server_cmd,
        handshake,
        make_executor,
        request,
        server_env,
    )
except ImportError as exc:  # pragma: no cover
    print(f"导入前几天的骨架失败：{exc}", file=sys.stderr)
    print("先确认 w10_server_skeleton.py / w10_client_skeleton.py 与这个文件在同一目录。", file=sys.stderr)
    raise SystemExit(2)


# ===============================================================
# 一、常量
# ===============================================================

#: server 名与工具名之间的分隔符。双下划线是 MCP 生态里的常见写法
#: （Anthropic 自己的客户端用的是 mcp__server__tool 这种三段式）。
#: 单下划线不行：search_notes 自己就带下划线，拆不回来。
SERVER_SEP = "__"

#: 单个工具调用的默认超时。注意这是「每一条」的，不是「一整批」的 —— 这个区别是 M4。
DEFAULT_PER_CALL_TIMEOUT = 5.0

#: 同时最多开几个 server。不是「同时最多几条调用」—— 差别见 M3 契约第 4 条。
DEFAULT_MAX_PARALLEL = 4

NOTES = "notes"
WEB = "web"


# ===============================================================
# 二、一个本地异常：表里没有这个名字
# ===============================================================
#
# 为什么不用 KeyError：
#   KeyError 的文案是给程序员看的（'search_notes'），它出现在日志里你会去翻代码；
#   而这件事要告诉的是模型 —— 「没有这个工具，你改个名字或换个做法」。
#   两者要走的后续动作完全不同，所以类型也要分开。
#
# 为什么不继承 McpError：
#   McpError 是「server 回的 error 帧」。这一条根本没发出去，它发生在本地。
#   混在一起，你就分不清「是我发错了」还是「对面拒了」。


class ToolNotFound(LookupError):
    """路由表里没有这个名字。发生在本地，一个字节都没发出去。"""


# ===============================================================
# 三、给好的部分：两个 server 的工具清单 + 假分发器
# ===============================================================

#: notes server 报上来的两个工具（Day2 你写的那个 server 就是这个形状）。
TOOLS_NOTES: list[dict] = [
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

#: web server 报上来的两个工具。注意第一个和 notes 重名 —— 这不是我编的，
#: 真实世界里两个 server 都提供 search 是常态（一个查库、一个查网）。
TOOLS_WEB: list[dict] = [
    {
        "name": "search_notes",
        "description": "在公开网页里检索，走搜索 API，返回标题与摘要。",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
            "required": ["query"],
        },
    },
    {
        "name": "fetch_page",
        "description": "抓一个网页，返回正文纯文本。",
        "inputSchema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
]


class FakeDispatcher:
    """脚本化的假分发器：签名 (server, name, args) -> str。

    为什么需要它：
        并行这件事的真假，只能靠「同时有几个在飞」来判。真 server 上你没法控制
        谁先返回，也没法让某一条稳定地慢 —— 那样写出来的断言是噪声。
        这里用 sleep 造延迟、用锁记峰值，一次跑完就知道你的实现到底并行了没有。

    它记三样东西，检查器全靠这三样：
        peak[server]  这个 server 上同时有几个在飞（串行实现恒为 1）
        total_peak    全局同时有几个在飞（并行实现应该 >= 2）
        done          完成顺序 [(server, name), ...]（用来证明「完成顺序 ≠ 请求顺序」）
    """

    def __init__(
        self,
        latency: dict[str, float] | None = None,
        *,
        fail: set[tuple[str, str]] | None = None,
        default_latency: float = 0.02,
    ):
        self.latency = dict(latency or {})
        self.default_latency = default_latency
        self.fail = set(fail or ())
        self.calls: list[tuple[str, str, dict]] = []
        self.done: list[tuple[str, str]] = []
        self.peak: dict[str, int] = {}
        self.inflight: dict[str, int] = {}
        self.total_peak = 0
        self._lock = threading.Lock()

    def __call__(self, server: str, name: str, args: dict | None = None) -> str:
        with self._lock:
            self.calls.append((server, name, dict(args or {})))
            self.inflight[server] = self.inflight.get(server, 0) + 1
            self.peak[server] = max(self.peak.get(server, 0), self.inflight[server])
            live = sum(self.inflight.values())
            self.total_peak = max(self.total_peak, live)
        try:
            time.sleep(self.latency.get(server, self.default_latency))
            if (server, name) in self.fail:
                raise RuntimeError(f"{server}.{name} 在下游 500 了")
            return f"[{server}] {name} 的结果"
        finally:
            with self._lock:
                self.inflight[server] -= 1
                self.done.append((server, name))


def _one_call(
    dispatch: Callable[[str, str, dict], str],
    server: str,
    name: str,
    args: dict,
    timeout: float,
) -> str:
    """给好的小工具：带超时地跑一次 dispatch。

    线程不会被「取消」—— future.result(timeout=) 超时之后，那个线程还在跑，
    只是你不再等它了。所以超时那条的副作用可能还在后面发生。
    这正是 W8 那条判据的第三层：你不知道它执行到哪一步，所以不许重试。
    """
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(dispatch, server, name, args)
        return future.result(timeout=timeout)
    finally:
        pool.shutdown(wait=False)


# ===============================================================
# 四、TODO M1 · 把 N 个 server 的工具清单合成一张表
# ===============================================================


def merge_tools(sources: dict[str, list[dict]]) -> dict:
    """TODO M1 · {server: [MCP 工具条目]} → {tools, registry, conflicts}。

    为什么这一层不能省：
        模型只看得到一张 tools 表。它不知道「这张表是几个 server 凑出来的」，
        也不会因为两个 server 都有一个 search_notes 就自己分清楚。
        分不清的后果很具体：模型想查笔记，调到了查网页那个，拿回来一堆
        不相干的摘要，然后它以为笔记库里没有，换关键词重试 —— 三轮就烧完了。

    契约：

      1. 返回三个键：tools / registry / conflicts。

      2. tools 是 OpenAI 形状（每项 {"type":"function","function":{...}}）。
         直接用上面导入的 to_openai_tools，别自己再写一遍形状转换 ——
         那是 Day2 的 S4，今天它是必需品，不是加分项。

      3. 名字消歧规则：
         - 只在一个 server 出现的名字，原样保留（昨天的 p1 才不用改）。
         - 出现在两个及以上 server 的名字，【每一个】都改成
               f"{server}{SERVER_SEP}{原名}"
           不许「先来的保留原名、后来的加前缀」。因为「谁先来」取决于 dict 的
           迭代顺序，而 dict 顺序取决于你从哪个 server 先收到 tools/list ——
           同一份能力，两次运行可能给出两套名字，日志和缓存全对不上。

      4. registry：消歧后的名字 → (server, 原名)，必须覆盖 tools 里的每一条。
         这是 M2 唯一的输入。

      5. conflicts：被改名的那些原名，按字典序排。它是给人看的（排障、日志、
         以及「这个 server 集合有重叠，要不要合并」这个判断），不参与路由。

      6. 合并后的 description 里要带来源 server。理由：模型靠 description 选工具，
         两个 search 的描述如果长得一样，它只能瞎猜。带上来源它才知道
         「notes 那个查我自己的库，web 那个查外面」。

      7. 输出顺序要稳定：server 按名字字典序，server 内部保持上游给的顺序。
         tools 表在 prompt 最前面，顺序一变，前缀缓存整段失效（W9 那条）。

      8. 不修改入参。sources 里的 list 和 dict 一个都不许动。

    写完先跑 M1 那组断言：12 条。
    """
    # ① 先数每个原名出现在几个 server 里 —— 「重名」必须由统计得出，
    #    不能靠「谁先来」：契约第 3 条说了，先到先得会让同一份能力
    #    在不同运行里产出两套名字（dict 顺序取决于 tools/list 谁先回）。
    counts: dict[str, int] = {}
    for server, tools in sources.items():
        for tool in tools or []:
            counts[tool["name"]] = counts.get(tool["name"], 0) + 1
    dup = {name for name, n in counts.items() if n >= 2}
    # conflicts 只是给人看的诊断信息，按字典序排保证可 diff
    conflicts = sorted(dup)

    tools_out: list[dict] = []
    registry: dict[str, tuple[str, str]] = {}
    # ② 外层按 server 字典序（契约第 7 条：输出顺序稳定，
    #    tools 表在 prompt 最前面，顺序一变 W9 的前缀缓存整段失效）；
    #    server 内部保持上游给的顺序，不打乱。
    for server in sorted(sources):
        for tool in sources[server] or []:
            orig = tool["name"]
            # ③ 重名的【每一个】都加前缀，唯一名字原样保留（昨天的 p1 不用改）
            merged = f"{server}{SERVER_SEP}{orig}" if orig in dup else orig

            # ④ description 带上来源：模型只看 description 选工具，
            #    两个 search 描述长得一样它只能瞎猜
            desc = tool.get("description") or ""
            entry = {
                "name": merged,
                "description": f"{desc}（来源 server：{server}）",
                # 这里只放引用，真正的拷贝发生在 to_openai_tools 里
                # （它对 parameters 做 deepcopy），所以入参依然一个字节没动
                "inputSchema": tool["inputSchema"],
            }
            # ⑤ 形状转换复用 Day2 的 S4，不自己再写一遍
            tools_out.extend(to_openai_tools([entry]))
            # ⑥ registry 覆盖每一条：消歧后的名字 → (server, 原名)。
            #    没改名的也进表，值是 (server, 同名) —— M2 只需要查一张表，
            #    不必知道这个名字改没改过。
            registry[merged] = (server, orig)

    return {"tools": tools_out, "registry": registry, "conflicts": conflicts}


# ===============================================================
# 五、TODO M2 · 名字 → 该发给谁
# ===============================================================


def route_call(registry: dict, name: str) -> tuple[str, str]:
    """TODO M2 · 消歧后的名字 → (server, 原名)。

    这一层看着只有三行，但它决定了一件很贵的事：错在本地还是错在远端。

    契约：

      1. 命中：返回 (server, 原名)。原名是 server 自己认识的那个名字，
         不是带前缀的。带前缀发过去，server 会回 -32602「没有这个工具」。

      2. 表里没有这个名字：抛 ToolNotFound。不是 KeyError，不是返回 None。
         理由见文件开头那个异常的注释：模型要看到的是「没这个工具」，
         不是「字典里没有这个键」。

      3. 异常文案里要带那个名字。否则模型看到「找不到工具」，不知道该改哪个。

      4. 大小写不同就是不同的名字，不做模糊匹配、不做「最像的那个」。
         模型偶尔会把 read_note 写成 Read_Note。这时候正确动作是报错让它改，
         不是猜 —— 猜错了它会以为工具坏了，然后放弃整条路。

      5. 前缀里的 server 不存在（比如 "other__read_note"）：同样抛 ToolNotFound，
         不许漏出 KeyError 或 ValueError。对调用方来说，这两种情况是同一件事：
         这个名字我没法路由。

      6. 纯查表：不修改 registry，不发请求。

    写完先跑 M2 那组断言：10 条。
    """
    # 精确查表：不做大小写折叠、不做模糊匹配、不做「最像的那个」。
    # 猜错的代价是让模型以为工具坏了，从而放弃整条本来可行的路。
    pair = registry.get(name)
    if pair is None:
        # 两种情况在这里汇成一个出口：名字压根没登记，以及前缀里的 server
        # 不存在（"other__read_note"）。对调用方来说它们是同一件事 ——
        # 这个名字我没法路由。所以绝不让 KeyError / ValueError 漏出去。
        #
        # 用 ToolNotFound 而不是 KeyError：KeyError 的文案是给程序员看的，
        # 而这句话要说给模型听 —— 「没有这个工具，你改个名字或换个做法」。
        # 文案必须带上那个名字，否则模型不知道该改哪个。
        raise ToolNotFound(f"没有名为 {name!r} 的工具")
    # 命中：还回 server 自己认识的那个【原名】。
    # 带前缀发过去，server 会回 -32602「没有这个工具」—— 那是我们自造的错。
    server, orig = pair
    return server, orig


# ===============================================================
# 六、TODO M3 · 一轮多个调用，怎么发
# ===============================================================


def run_batch(
    calls: list[dict],
    dispatch: Callable[[str, str, dict], str],
    *,
    per_call_timeout: float = DEFAULT_PER_CALL_TIMEOUT,
    max_parallel_servers: int = DEFAULT_MAX_PARALLEL,
) -> list[dict]:
    """TODO M3 · 并行发一批工具调用，按请求顺序还回来。

    calls 里每条形如：
        {"id": "c1", "server": "notes", "name": "read_note", "args": {"rel": "a.md"}}

    契约：

      1. 返回 list[dict]，条数 == len(calls)，并且【按 calls 的顺序】，
         不是按谁先返回。每条至少四个键：id / ok / content / error。

      2. 成功那条：ok=True，content 是 dispatch 返回的字符串，error=None。

      3. 失败那条：ok=False，content=None，error 是一个字符串，里面要含异常类名
         （比如 "RuntimeError: ..."）。一条失败不许影响别的条 ——
         并行里最贵的错是「一个 500 把整批带走」，模型那一轮就白跑了。

      4. 同一个 server 的调用【串行】，不同 server 才【并行】。
         并行度 = 不同 server 的个数，最多 max_parallel_servers。
         理由：stdio 的 server 是一个进程、一条管道、一个主循环。你在同一条管道上
         塞五条请求，它只会按到达顺序一条条处理 —— 你的「并行」在它那边就是排队，
         收益为零，而「谁先到」变成不可控，风险为正。

      5. 单条超时：超过 per_call_timeout 的那条 ok=False，error 里要含 "timeout"，
         其余照常返回。整批不许因为一条慢的卡死 —— 那条慢的可能永远不回来。

      6. 不修改入参 calls。

    提示（不写答案，只给方向）：
        - 先按 server 分桶，每个桶一个任务，桶内串行 —— 这样「并行度 = server 数」
          是结构上成立的，不用靠锁去凑。
        - 分桶之后，把每个桶丢进 concurrent.futures.ThreadPoolExecutor；
          每个桶内部对每一条调 _one_call(...)，它已经帮你把超时兜好了。
        - 归位用 dict：{id: 结果}，最后按 calls 的顺序取。

    写完先跑 M3 那组断言：17 条。其中三条是耗时断言（0.24 秒 vs 0.48 秒那种），
    机器忙的时候偶尔会抖，抖了再跑一次；一直抖说明你的实现真没并行。
    """
    if not calls:
        return []

    # ① 按 server 分桶。这是整个实现的关键一步：
    #    「server 间并行、server 内串行」不是靠锁凑出来的，而是结构上成立的 ——
    #    一个桶 = 一个 server = 一个任务，桶内 for 循环天然串行。
    #    反过来说，同一个 server 上开并发是负收益：stdio 那边是一个进程、
    #    一条管道、一个主循环，五条请求在它那边只是排队，
    #    而「谁先到」变成了不可控 —— 收益为零、风险为正。
    buckets: dict[str, list[dict]] = {}
    for call in calls:
        buckets.setdefault(call["server"], []).append(call)

    def run_bucket(server: str, items: list[dict]) -> list[dict]:
        rows: list[dict] = []
        for call in items:
            try:
                # _one_call 已经把「单条超时」兜好了：
                # 它自己起一个线程 + future.result(timeout=)。
                # 注意线程不会被取消 —— 超时之后那个线程还在跑，
                # 副作用可能照样发生。这正是 W8 那条判据的第三层：
                # 不知道执行到哪一步，所以这条绝不允许重试。
                content = _one_call(
                    dispatch, server, call["name"], call.get("args") or {}, per_call_timeout
                )
                rows.append({"id": call["id"], "ok": True, "content": content, "error": None})
            except BaseException as exc:  # noqa: BLE001
                # 兜住一切（含 TimeoutError）：一条失败不许把整批带走。
                # 「一个 500 把整批炸了」是并行里最贵的错 —— 模型那一轮白跑，
                # 而它本来只需要看到「这一条不行，换别的做法」。
                name = type(exc).__name__
                if "timeout" in name.lower() or isinstance(exc, TimeoutError):
                    # 超时那条的 str(exc) 常常是空的，必须自己补上 "timeout"
                    # 这个关键词，否则上层和模型都看不出是超时还是别的错。
                    detail = f"{name}(timeout): 超过 {per_call_timeout:g}s 未返回"
                else:
                    # 其余异常带上类名（如 "RuntimeError: ..."）：
                    # 模型/日志需要靠它分清「下游 500」和「参数不对」。
                    detail = f"{name}: {exc}"
                rows.append({"id": call["id"], "ok": False, "content": None, "error": detail})
        return rows

    # ② 桶之间并行，并行度 = min(server 数, max_parallel_servers)。
    #    上限是给「几十个 server」那种场景留的闸门，不是给单条用的。
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, min(max_parallel_servers, len(buckets)))
    )
    collected: dict[str, dict] = {}
    try:
        futures = [pool.submit(run_bucket, srv, items) for srv, items in buckets.items()]
        for fut in futures:
            # 这里不再传 timeout：单条超时已在桶内处理过了。
            # 两层超时叠在一起只会让「谁该为慢负责」变得说不清。
            for row in fut.result():
                collected[row["id"]] = row
    finally:
        # wait=False：已经超时的线程本来就收不回来（见 _one_call 的注释），
        # 在这儿等它等于把刚省下的时间又赔回去。
        pool.shutdown(wait=False)

    # ③ 归位：按 calls 的顺序取，而不是按谁先返回。
    #    模型那边靠 tool_call_id 对号，位置错了它就把 A 的结果当成 B 的。
    return [collected[call["id"]] for call in calls]


# ===============================================================
# 七、TODO M4（加分）· 整批预算
# ===============================================================


def plan_batch(calls: list[dict], *, per_call_s: float, budget_s: float) -> dict:
    """TODO M4（加分）· 这一批最坏要跑多久，装不装得进预算。

    为什么「每条 5 秒超时」不够：
        一轮里模型给了 8 个调用，8 × 5 = 40 秒。用户等 40 秒，或者你的上游网关
        30 秒就断了。每条都「没有超时」，整批还是炸了 —— 所以要有一个整批的数。

    契约：

      1. 返回 {"worst_s": float, "fits": bool, "per_server": {server: 条数}}。

      2. 最坏耗时 = max(每个 server 的条数) × per_call_s。
         不是 总条数 × per_call_s（那是全串行，你已经在 M3 里否掉了）；
         也不是 per_call_s（那是「并行无限」，server 内并不并行）。

      3. 空 calls：worst_s = 0.0，fits = True。

      4. fits = worst_s <= budget_s。

    写完先跑 M4 那组断言：6 条。
    """
    # 按 server 数条数（这里只要计数，不需要真的分桶存下调用）
    per_server: dict[str, int] = {}
    for call in calls:
        srv = call["server"]
        per_server[srv] = per_server.get(srv, 0) + 1

    # 最坏耗时 = 「最挤的那个 server」的条数 × 单条耗时。
    #   · 不是 总条数 × per_call_s —— 那是全串行，M3 里已经否掉了；
    #   · 也不是 per_call_s —— 那假设了并行无限，而 server 内并不并行。
    # 所以瓶颈永远落在「条数最多的那一个 server」上，别的 server 再闲也帮不上它。
    # 空批单独兜：max() 对空序列会抛，而且 0 秒本来就该装得下任何预算。
    busiest = max(per_server.values()) if per_server else 0
    worst_s = float(busiest * per_call_s)

    # fits 是「最坏情况装得下吗」，不是「平均情况」。
    # 预算这件事一旦按平均算，就总是在最差的那一次爆掉。
    return {"worst_s": worst_s, "fits": worst_s <= budget_s, "per_server": per_server}


# ===============================================================
# 八、自检（断言都在这儿；不通过就说明还没写对）
# ===============================================================

#: 每个 TODO 应该有多少条断言。数量对不上会打 ⚠（说明检查器自己漏了）。
_EXPECTED = {"M1": 12, "M2": 10, "M3": 17, "M4": 6}

_TITLES = {
    "M1": "merge_tools（多张清单 → 一张表 + 路由表）",
    "M2": "route_call（名字 → 该发给谁）",
    "M3": "run_batch（server 间并行、server 内串行、结果按序）",
    "M4": "plan_batch（整批预算，加分）",
}

#: 三条调用、两个 server。notes 慢、web 快，所以完成顺序必然和请求顺序不同 ——
#: 这是 M3 第 1 条断言的夹具，别改延迟。
CALLS_MIXED: list[dict] = [
    {"id": "c1", "server": NOTES, "name": "read_note", "args": {"rel": "a.md"}},
    {"id": "c2", "server": WEB, "name": "search_notes", "args": {"query": "mcp"}},
    {"id": "c3", "server": NOTES, "name": "search_notes", "args": {"query": "预算"}},
]

#: 4 条分在 2 个 server，每个 server 2 条。全并行 ≈ 0.24s，全串行 ≈ 0.48s。
CALLS_TWO_SERVERS: list[dict] = [
    {"id": "a1", "server": NOTES, "name": "read_note", "args": {"rel": "a.md"}},
    {"id": "a2", "server": WEB, "name": "fetch_page", "args": {"url": "https://x"}},
    {"id": "a3", "server": NOTES, "name": "search_notes", "args": {"query": "q"}},
    {"id": "a4", "server": WEB, "name": "search_notes", "args": {"query": "q"}},
]

#: 4 条全在 1 个 server。并行度只能是 1，所以 ≈ 0.40s。
CALLS_ONE_SERVER: list[dict] = [
    {"id": "b1", "server": NOTES, "name": "read_note", "args": {"rel": "a.md"}},
    {"id": "b2", "server": NOTES, "name": "read_note", "args": {"rel": "b.md"}},
    {"id": "b3", "server": NOTES, "name": "search_notes", "args": {"query": "q"}},
    {"id": "b4", "server": NOTES, "name": "search_notes", "args": {"query": "q"}},
]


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


def _by_name(tools: list[dict]) -> dict[str, dict]:
    """tools 列表 → {name: function 体}。取不到就返回空 dict，让断言自己报。"""
    out: dict[str, dict] = {}
    for item in tools or []:
        fn = item.get("function") if isinstance(item, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            out[fn["name"]] = fn
    return out


def _check_m1(p: _Probe) -> None:
    sources = {NOTES: copy.deepcopy(TOOLS_NOTES), WEB: copy.deepcopy(TOOLS_WEB)}
    snap = copy.deepcopy(sources)
    got = merge_tools(sources)
    if not isinstance(got, dict):
        p.check("返回值是个 dict（tools / registry / conflicts）", False, f"got={type(got).__name__}")
        return

    tools = got.get("tools") or []
    registry = got.get("registry") or {}
    names = [t.get("function", {}).get("name") for t in tools if isinstance(t, dict)]
    pref_notes = f"{NOTES}{SERVER_SEP}search_notes"
    pref_web = f"{WEB}{SERVER_SEP}search_notes"

    # ①②③ 消歧的三个面：重名的都改、没重名的不改、改名之后原名不许残留
    p.check(
        "重名的两个 search 都加了前缀",
        pref_notes in names and pref_web in names,
        f"names={names}",
    )
    p.check(
        "没重名的两个工具保持原名",
        "read_note" in names and "fetch_page" in names,
        f"names={names}",
    )
    p.check(
        "被改名的原名不再单独出现",
        "search_notes" not in names,
        f"names={names}",
    )
    p.eq("conflicts 就是那个重名的原名", got.get("conflicts"), ["search_notes"])

    # ④ registry 要覆盖每一条，而且能反查回 server 与原名
    p.eq("registry 覆盖 tools 里的每一条", len(registry), len(names))
    p.eq(
        "registry 能反查回 (server, 原名)",
        tuple(registry.get(pref_web) or ()),
        (WEB, "search_notes"),
    )
    p.eq(
        "没改名的也进 registry，值是 (server, 同名)",
        tuple(registry.get("read_note") or ()),
        (NOTES, "read_note"),
    )

    # ⑥ description 里带来源 —— 模型靠它区分两个 search
    body = _by_name(tools)
    missing = []
    for merged, pair in registry.items():
        srv = pair[0] if isinstance(pair, (tuple, list)) and pair else None
        desc = (body.get(merged) or {}).get("description") or ""
        if srv and srv not in desc:
            missing.append(f"{merged} 的描述里没有 {srv}")
    p.check(
        "每条 description 里都带了来源 server",
        not missing and bool(registry),
        "；".join(missing[:3]) or f"registry 条数={len(registry)}",
    )

    # parameters 必须是 inputSchema 的等价物（形状转换别把 schema 弄丢）
    p.eq(
        "parameters 就是上游的 inputSchema",
        (body.get(pref_notes) or {}).get("parameters"),
        TOOLS_NOTES[0]["inputSchema"],
    )

    # ⑦ 顺序稳定：把 dict 顺序反过来，名字序列必须一模一样
    reversed_sources = {WEB: copy.deepcopy(TOOLS_WEB), NOTES: copy.deepcopy(TOOLS_NOTES)}
    try:
        again = merge_tools(reversed_sources)
        names2 = [t.get("function", {}).get("name") for t in (again.get("tools") or [])]
    except Exception as exc:  # noqa: BLE001
        names2 = [f"第二次调用抛了 {type(exc).__name__}: {exc}"]
    p.eq("换个 dict 顺序，输出顺序不变", names2, names)

    # ⑧ 不修改入参
    p.check(
        "不修改入参（sources 原样）",
        sources == snap,
        f"diff 键={[k for k in snap if sources.get(k) != snap[k]]}",
    )

    # ⑨ 空输入
    empty = merge_tools({})
    p.check(
        "空输入给空结果（三个键都在）",
        isinstance(empty, dict)
        and empty.get("tools") == []
        and empty.get("registry") == {}
        and empty.get("conflicts") == [],
        f"got={empty!r}",
    )


def _check_m2(p: _Probe) -> None:
    sources = {NOTES: copy.deepcopy(TOOLS_NOTES), WEB: copy.deepcopy(TOOLS_WEB)}
    registry = merge_tools(sources).get("registry") or {}
    snap = copy.deepcopy(registry)
    pref_notes = f"{NOTES}{SERVER_SEP}search_notes"

    p.eq(
        "带前缀的名字路由回它自己的 server 与原名",
        tuple(route_call(registry, pref_notes) or ()),
        (NOTES, "search_notes"),
    )
    p.eq(
        "没改名的名字也能路由",
        tuple(route_call(registry, "fetch_page") or ()),
        (WEB, "fetch_page"),
    )

    exc = p.raises("表里没有的名字抛 ToolNotFound", ToolNotFound, lambda: route_call(registry, "delete_note"))
    p.check(
        "抛的是 ToolNotFound 本身，不是 KeyError",
        type(exc) is ToolNotFound,
        f"got={type(exc).__name__}",
    )
    p.check(
        "异常文案里带那个名字",
        "delete_note" in str(exc or ""),
        f"文案={str(exc)!r}",
    )

    p.raises(
        "大小写不同就是不命中（不许猜）",
        ToolNotFound,
        lambda: route_call(registry, "Read_Note"),
    )
    p.raises(
        "前缀里的 server 不存在也抛 ToolNotFound",
        ToolNotFound,
        lambda: route_call(registry, f"other{SERVER_SEP}read_note"),
    )
    p.raises(
        "空表里任何名字都抛 ToolNotFound",
        ToolNotFound,
        lambda: route_call({}, "read_note"),
    )
    p.check(
        "纯查表：不修改 registry",
        registry == snap,
        f"键数 {len(registry)} → {len(snap)}",
    )
    # 路由不该自己加前缀或去前缀，返回的原名要能被 server 直接用
    p.eq(
        "返回的原名不带前缀（server 认识的是这个）",
        (route_call(registry, pref_notes) or (None, None))[1],
        "search_notes",
    )


def _check_m3(p: _Probe) -> None:
    # ① 完成顺序与请求顺序不同，结果仍按请求顺序
    disp = FakeDispatcher({NOTES: 0.15, WEB: 0.03})
    got = run_batch(copy.deepcopy(CALLS_MIXED), disp)
    p.eq("返回条数等于请求条数", len(got or []), len(CALLS_MIXED))
    p.eq(
        "结果按请求顺序（不是完成顺序）",
        [r.get("id") for r in (got or [])],
        ["c1", "c2", "c3"],
    )
    p.check(
        "夹具真的造成了乱序完成（否则上面那条没区分力）",
        [s for s, _ in disp.done] != [NOTES, WEB, NOTES],
        f"完成顺序={disp.done}",
    )
    p.check(
        "三条都成功，content 就是 dispatch 的返回",
        all(r.get("ok") for r in (got or []))
        and [r.get("content") for r in (got or [])]
        == ["[notes] read_note 的结果", "[web] search_notes 的结果", "[notes] search_notes 的结果"],
        f"got={[(r.get('ok'), r.get('content')) for r in (got or [])]}",
    )

    # ② 一条失败不影响别的
    disp_fail = FakeDispatcher({NOTES: 0.02, WEB: 0.02}, fail={(WEB, "fetch_page")})
    got_fail = run_batch(copy.deepcopy(CALLS_TWO_SERVERS), disp_fail)
    rows = {r.get("id"): r for r in (got_fail or [])}
    bad = rows.get("a2") or {}
    p.check("失败那条 ok=False 且 content 为 None", bad.get("ok") is False and bad.get("content") is None, f"got={bad!r}")
    p.check(
        "失败那条的 error 里带异常类名",
        "RuntimeError" in str(bad.get("error") or ""),
        f"error={bad.get('error')!r}",
    )
    p.check(
        "其余三条照常成功",
        all((rows.get(k) or {}).get("ok") for k in ("a1", "a3", "a4")),
        f"got={ {k: (rows.get(k) or {}).get('ok') for k in ('a1','a3','a4')} }",
    )

    # ③ 并行：2 个 server 各 2 条，耗时 ≈ 0.24 而不是 0.48
    disp_par = FakeDispatcher({NOTES: 0.12, WEB: 0.12})
    t0 = time.monotonic()
    run_batch(copy.deepcopy(CALLS_TWO_SERVERS), disp_par)
    elapsed = time.monotonic() - t0
    p.check(
        "两个 server 真的同时在飞（全局峰值 >= 2）",
        disp_par.total_peak >= 2,
        f"total_peak={disp_par.total_peak}",
    )
    p.check(
        "4 条分 2 个 server 的耗时接近 0.24s，不是 0.48s",
        elapsed <= 0.36,
        f"实测 {elapsed:.3f}s",
    )

    # ④ 同一个 server 内串行
    disp_one = FakeDispatcher({NOTES: 0.10})
    t0 = time.monotonic()
    got_one = run_batch(copy.deepcopy(CALLS_ONE_SERVER), disp_one)
    elapsed_one = time.monotonic() - t0
    p.check(
        "同一个 server 的峰值并发恒为 1",
        disp_one.peak.get(NOTES) == 1,
        f"peak={disp_one.peak}",
    )
    p.check(
        "4 条全在一个 server 上要排队（>= 0.32s）",
        elapsed_one >= 0.32,
        f"实测 {elapsed_one:.3f}s",
    )
    p.check(
        "排队也不影响结果顺序",
        [r.get("id") for r in (got_one or [])] == ["b1", "b2", "b3", "b4"],
        f"got={[r.get('id') for r in (got_one or [])]}",
    )

    # ⑤ 单条超时：不许拖死整批
    slow_calls = [
        {"id": "t1", "server": "slow", "name": "x", "args": {}},
        {"id": "t2", "server": WEB, "name": "fetch_page", "args": {"url": "https://x"}},
    ]
    disp_slow = FakeDispatcher({"slow": 0.40, WEB: 0.02})
    t0 = time.monotonic()
    got_slow = run_batch(slow_calls, disp_slow, per_call_timeout=0.15)
    elapsed_slow = time.monotonic() - t0
    rows_slow = {r.get("id"): r for r in (got_slow or [])}
    p.check(
        "超时那条 ok=False、content 为 None、error 含 timeout",
        (rows_slow.get("t1") or {}).get("ok") is False
        and (rows_slow.get("t1") or {}).get("content") is None
        and "timeout" in str((rows_slow.get("t1") or {}).get("error") or "").lower(),
        f"got={rows_slow.get('t1')!r}",
    )
    p.check(
        "整批没有被那条慢的卡住（< 0.35s）",
        elapsed_slow < 0.35,
        f"实测 {elapsed_slow:.3f}s",
    )
    p.check(
        "同一批里另一条照常成功",
        (rows_slow.get("t2") or {}).get("ok") is True,
        f"got={rows_slow.get('t2')!r}",
    )

    # ⑥ 空输入与不改入参
    p.eq("空 calls 给空 list", run_batch([], FakeDispatcher()), [])
    snap = copy.deepcopy(CALLS_TWO_SERVERS)
    run_batch(CALLS_TWO_SERVERS, FakeDispatcher({NOTES: 0.01, WEB: 0.01}))
    p.check(
        "不修改入参 calls",
        CALLS_TWO_SERVERS == snap,
        "传进去的那个 list 被改了",
    )


def _check_m4(p: _Probe) -> None:
    got = plan_batch(CALLS_TWO_SERVERS, per_call_s=6.0, budget_s=20.0)
    p.eq("per_server 数对了（notes 2 / web 2）", got.get("per_server"), {NOTES: 2, WEB: 2})
    p.eq("最坏 = 每个 server 最多条数 × 单条耗时 = 12s", round(got.get("worst_s", -1), 3), 12.0)
    p.check("12s 装得进 20s 预算", got.get("fits") is True, f"got={got.get('fits')!r}")

    one = plan_batch(CALLS_ONE_SERVER, per_call_s=6.0, budget_s=20.0)
    p.eq("全在一个 server 上：4 × 6 = 24s（不是 6s）", round(one.get("worst_s", -1), 3), 24.0)
    p.check("24s 装不进 20s 预算", one.get("fits") is False, f"got={one.get('fits')!r}")

    empty = plan_batch([], per_call_s=6.0, budget_s=20.0)
    p.check(
        "空批：0 秒且装得下",
        empty.get("worst_s") == 0.0 and empty.get("fits") is True,
        f"got={empty!r}",
    )


_CHECKS: dict[str, Callable[[_Probe], None]] = {
    "M1": _check_m1,
    "M2": _check_m2,
    "M3": _check_m3,
    "M4": _check_m4,
}


def _run_checks(verbose: bool = True) -> tuple[int, int, int]:
    """返回 (通过数, 总数, 未写数)。未写 = 该组第一条就 NotImplementedError。"""
    passed = total = 0
    pending = 0
    if verbose:
        print("=== W10 Day5 自检（零成本，不联网，假分发器）===")
        print("    合并 M1 ｜ 路由 M2 ｜ 并行 M3 ｜ 预算 M4（加分）\n")
    for key in ("M1", "M2", "M3", "M4"):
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
            probe.rows.append((f"整组没跑完就抛了：{type(exc).__name__}: {exc}", False, ""))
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
                print(f"    ⚠ 断言条数 {len(probe.rows)} ≠ 设计值 {expected}（检查器自己漏了）")
            print()
    if verbose:
        print(f"结果：{passed}/{total} 通过（还有 {pending} 项没写）")
    return passed, total, pending


# ===============================================================
# 九、--demo：三张表
# ===============================================================


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格（中文算 2 格）。"""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(1, width - shown)


def _demo_merge() -> None:
    print("表① 两个 server 的清单，合成一张模型能看的表")
    print("-" * 78)
    try:
        got = merge_tools({NOTES: copy.deepcopy(TOOLS_NOTES), WEB: copy.deepcopy(TOOLS_WEB)})
    except NotImplementedError:
        print("  ⏳ M1 还没写\n")
        return
    registry = got.get("registry") or {}
    print(f"  {_pad('上游 server', 14)}{_pad('上游名字', 18)}{_pad('合并后名字', 26)}说明")
    for srv, tools in ((NOTES, TOOLS_NOTES), (WEB, TOOLS_WEB)):
        for tool in tools:
            orig = tool["name"]
            merged = next((k for k, v in registry.items() if tuple(v) == (srv, orig)), "?")
            note = "重名 → 两边都加前缀" if orig in (got.get("conflicts") or []) else "唯一 → 原名保留"
            print(f"  {_pad(srv, 14)}{_pad(orig, 18)}{_pad(merged, 26)}{note}")
    print()
    print(f"  conflicts = {got.get('conflicts')}")
    print("  模型只看得到最右那列。它不知道有两个 server，也不知道 search 被改过名。")
    print()


def _demo_parallel() -> None:
    print("表② 并行的账（实测，不是估的）")
    print("-" * 78)
    print(f"  {_pad('场景', 30)}{_pad('调用数', 10)}{_pad('server 数', 12)}{_pad('耗时', 12)}同 server 峰值")
    rows = [
        ("4 条全在 1 个 server", CALLS_ONE_SERVER, {NOTES: 0.10}),
        ("4 条分在 2 个 server", CALLS_TWO_SERVERS, {NOTES: 0.12, WEB: 0.12}),
    ]
    for label, calls, latency in rows:
        disp = FakeDispatcher(latency)
        t0 = time.monotonic()
        try:
            run_batch(copy.deepcopy(calls), disp)
        except NotImplementedError:
            print(f"  {_pad(label, 30)}⏳ M3 还没写")
            continue
        cost = time.monotonic() - t0
        servers = len({c["server"] for c in calls})
        peak = ",".join(f"{k}:{v}" for k, v in sorted(disp.peak.items()))
        print(f"  {_pad(label, 30)}{_pad(str(len(calls)), 10)}{_pad(str(servers), 12)}{_pad(f'{cost:.2f}s', 12)}{peak}")
    print()
    print("  同一个 server 上塞 4 条，耗时是 4 倍 —— 它是一条管道，你只是在排队。")
    print("  并行度等于 server 数，不等于调用数。这句话是今天最省时间的一句。")
    print()


def _demo_budget() -> None:
    print("表③ 整批预算：per_call_s = 6s，预算 20s")
    print("-" * 78)
    print(f"  {_pad('场景', 30)}{_pad('最坏耗时', 14)}装得下吗")
    cases = [
        ("1 个 server 3 条", [{"server": NOTES}] * 3, 18.0),
        ("1 个 server 5 条", [{"server": NOTES}] * 5, 30.0),
        ("2 个 server 3+5 条", [{"server": NOTES}] * 3 + [{"server": WEB}] * 5, 30.0),
        ("4 个 server 各 2 条", [{"server": f"s{i}"} for i in range(4) for _ in range(2)], 12.0),
    ]
    for label, calls, hand in cases:
        try:
            got = plan_batch(calls, per_call_s=6.0, budget_s=20.0)
            worst = got.get("worst_s")
            fits = got.get("fits")
        except NotImplementedError:
            worst, fits = hand, (hand <= 20.0)
        print(f"  {_pad(label, 30)}{_pad(f'{worst:g}s', 14)}{'是' if fits else '否'}")
    print()
    print("  最右那行是今天唯一的好消息：server 越多，同样的预算能装越多调用。")
    print("  坏消息在第二行：能力全在一个 server 上时，加预算也救不了排队。")
    print()


# ===============================================================
# 十、为什么今天没有 --live
# ===============================================================
#
# 前四天每天都有 --live，今天故意没有，理由三条：
#
#   1. 今天的核心是「并行有没有真的并行」。这件事要靠耗时来判，而两个真进程的
#      启动、GC、调度抖动足以把 0.24 秒和 0.48 秒的差别搅成噪声 —— 写出来的断言
#      会变成「跑三次过两次」，那种断言比没有更糟。
#   2. 假分发器能精确控制「谁慢、谁先回、谁 500」，真 server 不能。今天要验的
#      恰恰是这三个东西。
#   3. 真 server 那一段你昨天已经验过了（--live 五步）。今天的代码没有一行碰
#      传输层，接真 server 的收益是零。
#
# 想亲眼看一下的话，明天里程碑那局会把两个 server 真起来（notes 一个、web 一个），
# 那时验的是「整条链路」，不是这一层。


# ===============================================================
# 十一、验收题（题干在这儿；答案写在文末 ANSWERS）
# ===============================================================

QUESTIONS_TEXT = """\
Q1 · 两个 server 都有一个叫 search_notes 的工具，合并时你给它俩都加了前缀。
     请回答：
     ① 为什么不能「先到的保留原名、后到的加前缀」—— 说出它会在什么时候咬你；
     ② 加了前缀之后，模型那边看到的东西变了什么，它凭什么区分这两个 search；
     ③ 如果不加前缀、也不报错，你会看到什么症状，最容易把它误判成什么。

Q2 · 有一条规矩：同一个 server 的调用串行，不同 server 才并行。
     请回答：
     ① 为什么同一个 stdio server 上并行没有收益（说出那条管道的事实，别只说「会排队」）；
     ② 换成 HTTP server，这条规矩还成立吗，判据是什么；
     ③ 「并行度 = server 数」对预算是好消息还是坏消息，举一个具体的数。

Q3 · run_batch 必须按请求顺序返回，而完成顺序可能完全不同。
     请回答：
     ① 为什么不能按完成顺序返回（模型那边靠什么对上号）；
     ② 一条失败时，你选「整批失败」还是「那条失败、其余照常」，各自的代价是什么；
     ③ 某条超时了，它的 content 该给什么，为什么不能给空字符串。
"""

ANSWERS = """\
Q1 ·
答：
① 「先到先得」把命名这件事绑在了**时序**上，而时序在这个系统里是不可控的。
   tools/list 谁先回来，取决于三个进程的启动快慢、OS 调度、甚至磁盘冷热的差别
   （notes 那个要扫笔记目录，冷启动就是比 web 慢半秒）。后果分两类：
     · 可复现性没了：同一份能力集合，今天叫 search_notes、明天叫
       notes__search_notes。日志检索搜不到、W9 那套前缀缓存整段失效
       （tools 表在 prompt 最前面，一个字符变了后面全 miss）、
       任何按工具名做的统计和缓存键全部对不上。
     · 更难查的是它**只在换机器 / 换并发度之后出现**。你本地跑一百次都对，
       线上偶发「模型说这个工具不存在」，因为模型是按训练时/上次会话里
       那套名字在调。
   全加前缀的好处是：名字只由「server 名 + 原名」这个**集合**决定，
   与到达顺序无关 → 函数是纯的、可复现的、可缓存的。
   注意代价：唯一名字保持原名，所以昨天的 p1 不用改；只有真重名的才变。

② 模型的 tools 参数里，那一项的 name 从 search_notes 变成了
   notes__search_notes / web__search_notes，两条同时在场；
   description 里多了来源（「来源 server：notes」/「来源 server：web」），
   inputSchema 也各自保留（notes 那个只有 query，web 那个多一个 top_k）。
   它区分靠的**只有 description 和参数表** —— 它看不到 registry，
   不知道背后有几个 server，也不知道这个名字被改过。
   所以「往 description 里塞来源」不是装饰，是**唯一一条信息通道**：
   名字消歧解决了「不撞车」，description 才解决「选哪个」。
   反过来说，如果两个 search 的 description 一字不差，加了前缀也只是
   让模型在两个看不出差别的选项里二选一 —— 消歧是必要的，远不是充分的。

③ 症状：后注册的那个把前一个悄悄覆盖了（dict 后者胜），表里只剩一个 search_notes。
   模型调它，拿到的是**另一个 server 的合法结果** —— 不是报错，是「成功但答错」。
   具体表现：它想查笔记，实际打到 web，拿回一堆网页摘要；它认为
   「笔记库里没有相关内容」，换关键词再试两轮，三轮之后放弃或者开始编。
   最容易误判成**「检索质量差 / 提示词写得不好 / 模型能力不行」**，
   于是去改 prompt —— 而真正的问题是路由表少了一个键。
   这一类「静默串味」比崩溃贵得多：崩溃会立刻告诉你这里有 bug。
   所以 M1 要把 conflicts 单独吐出来，它是给人看的报警。

Q2 ·
答：
① 事实层面：一个 stdio server 是**一个 OS 进程 + 一根 stdin + 一根 stdout +
   一个 for 循环**。它读 stdin 是**顺序**的：readline → handle_message →
   write → flush → 下一次 readline。你在客户端开五条线程同时写，
   这五条只是排进 OS 管道缓冲区，被那个循环一条条取走。
   所以：
     · 收益 = 0。真正的耗时在 server 侧干活（扫盘、算），那是同一个进程、
       同一个 GIL、同一次循环，串行做几遍就是几倍时间。
     · 风险 > 0。管道里字节流是原子的（一行一条），但**处理顺序**由
       server 的循环决定，不由你提交顺序决定；一旦 server 内部有共享状态
       （游标、缓存、当前目录），交错就产生了。
     · 更糟的是你**看不见排队**：客户端只知道自己发了五条，
       延迟全算在「这条调用真慢」上，超时参数会越调越离谱。
   一句话：客户端的并发度不能超过 server 的处理能力，超出的部分
   不会变成吞吐，只会变成延迟和不确定性。

② 不成立 —— 但判据不是「stdio 还是 HTTP」，而是**「这个 server 能不能
   同时处理多条请求」**。HTTP 那一侧的变量是：
     · 一个 uvicorn/gunicorn worker，如果 handler 是同步阻塞的，
       它仍然是一条循环，并发只是排队 → 规矩照旧；
     · 多 worker / 异步 handler / 后面挂了负载均衡 → 真能并行；
     · 但还有一个跟传输无关的闸门：**共享状态**。同一个 session id
       （Day4 那条 Mcp-Session-Id）通常绑着一条会话的状态机，
       两个请求同时打进去，能不能并发取决于 server 有没有做并发保护；
       工具本身有副作用（写文件、下单）时，并行就是竞态。
   所以正确的问法不是「它是不是 HTTP」，而是「我有没有从 server 那里
   **拿到**并发的许可」—— 它没声明（MCP 的 capabilities / 文档），
   就按串行算。默认串行是**安全侧**：顶多少赚一点时间，
   默认并行则是拿正确性换时间。
   真要放开，应该做成「按 server 配置一个并发度」，默认 1，
   而不是全局打开 —— 这也正好是 M3 里 max_parallel_servers 该待的位置。

③ 双向看，得看瓶颈在哪。
   好消息：预算随 server 数**摊薄**。单条 6s、预算 20s：
     1 个 server 4 条 → 最坏 24s，装不下；
     4 个 server 各 1 条 → 最坏 6s，装得下，同样的 4 条。
   坏消息（更要紧的那半）：**最坏耗时 = 最挤那个 server 的条数 × 单条**，
   跟总条数无关，也跟你有多少空闲 server 无关。
   1 个 server 5 条 + 3 个 server 各 1 条 → 最坏仍是 30s，
   那三个闲着的 server 一秒钟都帮不上。
   结论直接指向架构：预算告急时该做的是**把工具拆到不同 server**
   （或者一个 server 起多进程），而不是把预算调大；
   「能力全在一个进程里」这件事，加时间是救不了的。

Q3 ·
答：
① 模型那一轮返回的是 tool_calls **数组**，每个带一个 id
   （call_abc123 之类）。下一轮你把结果发回去时，每条 tool 消息靠
   tool_call_id 认领自己那一条 —— 也就是说**协议层有 id，位置本来不该重要**。
   但两件事让「按完成顺序返回」仍然致命：
     · 你的代码要把「结果」和「tool_call_id」配对，靠的就是返回顺序与
       请求顺序一致（M3 用 {id: 结果} 再按 calls 取，就是在补这个不变量）。
       按完成顺序返回，等于把这个配对责任推给调用方，迟早配错。
     · 更现实的是：配错的后果不是报错，是**张冠李戴**。A 的正文贴在 B 的
       id 上，模型读到「read_note 的返回值是一堆网页摘要」，
       它不会怀疑自己的调用顺序，只会怀疑工具坏了、笔记库坏了。
   顺带一条工程理由：结果顺序稳定 = 上下文前缀稳定，
   同一批调用重放时 W9 的缓存还能命中；完成顺序每次都不同，缓存必然 miss。

② 我选「那条失败、其余照常」（M3 契约第 3 条）。
   整批失败的代价：一条 500 把另外三条**已经成功的**结果全扔掉，
   模型这一轮什么也看不到，只能整轮重来 —— 花双份 token，
   而且如果失败是稳定复现的（工具真的坏了），就变成死循环。
   更糟的是重试：整批重发意味着那三条成功的**再执行一遍**，
   副作用类工具直接翻倍（W8 那条判据：重试安全性由副作用决定）。
   那条失败的代价：模型可能只看成功的那几条就往下走，
   把失败当成「没查到」而不是「查失败」—— 这是真风险。
   所以补偿动作不在「要不要整批失败」，而在**error 必须写清楚**：
   带异常类名、带原因（超时要写明 timeout），让模型能分清
   「空结果」和「没拿到结果」。这两件事对模型应该是两个不同的事实。
   唯一该升级成整批终止的是**终局错误**：连接断了、进程死了、
   会话过期到重握手都救不回来 —— 那时剩下的一定也失败，
   早停比等所有桶各自超时更省时间。

③ 给 None（配 ok=False 和一条 error），绝不能给空字符串。
   空字符串是一个**合法的工具返回值**：read_note 读一篇空文件就是空串，
   search 没命中也常返回空。一旦超时也返回 ""，
   「我查了，没有」和「我压根没查到」在模型眼里就是同一件事 ——
   它会基于一个不存在的事实继续推理，这叫幻觉的原材料。
   而且它不会报错，所以这个 bug 可以活到上线很久。
   超时的严重性还在于**你不知道它执行到哪一步**：
   _one_call 的注释写了，future.result 超时之后那个线程还在跑，
   副作用可能在你返回之后才发生。所以这条除了 content=None，
   还必须标记「不可重试、不可确认」——
   这正是 W8 那三层判据里最难的一层（不知道状态 → 不重试、不声称成功）。
   同理 error 里要含 "timeout"：让上层能把它跟「下游明确拒绝」区分开，
   前者可能已经生效，后者确定没生效。
"""


# ===============================================================
# 十二、入口
# ===============================================================


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if "--questions" in args:
        print(QUESTIONS_TEXT)
        print("—— 你的答案（文件末尾 ANSWERS）——")
        print(ANSWERS)
        return 0

    if "--demo" in args:
        _demo_merge()
        _demo_parallel()
        _demo_budget()
        return 0

    passed, total, pending = _run_checks()
    if pending == 4:
        print("\n四项都还是空的。顺序建议：M1（纯数据整理）→ M2（三行）→ M3 → M4。")
    elif passed == total and pending == 0:
        print("\n全绿。但自检全绿不等于学会 —— 文末 Q1–Q3 能答出来才算（--questions）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
