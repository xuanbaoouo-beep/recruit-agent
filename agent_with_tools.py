import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# 查库统一走 db.py 的连接池，不再自己连 SQLite 文件
from db import query
import kb

load_dotenv()

URL = "https://api.deepseek.com/chat/completions"
# 模型名从 .env 读，读不到就用括号里的默认值。
# 为什么要这样：想换模型（比如换成 deepseek-reasoner）时只改 .env 一行，
# 不用碰代码、不用重新确认代码有没有改错。
# os.getenv 的第二个参数是"兜底值"；不写的话读不到会返回 None，
# 后面拼进请求体就会变成 "model": null，接口直接报错。
MODEL = os.getenv("MODEL", "deepseek-chat")

BASE = Path(__file__).parent
JD_FILE = BASE / "data" / "jd.txt"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_candidate",
            "description": "按候选人姓名查询他的简历信息（学历、工作年限、城市、投递时间）",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名，例如：张三"}
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_candidates_by_city",
            "description": "列出某个城市的所有候选人姓名",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，例如：上海"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type":"function",
        "function":{
            "name": "filter_candidates",
            "description": "按城市和最低工作年限筛选候选人，返回符合条件的人数与姓名,例如: 上海 2年",
            "parameters": {
                "type": "object",
                "properties":{
                    "city": {"type": "string", "description": "城市名，例如：上海"},
                    "min_years": {"type": "integer", "description": "最低工作年限，例如：2"}
                },
                "required": ["city", "min_years"]
                }
            }
        },
    {
        "type": "function",
        "function": {
            "name": "match_candidate_to_jd",
            # description 要写清"返回什么"，否则模型不知道这个工具能拿来回答问题
            "description": "判断某位候选人是否符合当前招聘岗位(JD)要求，返回是否匹配和一句话理由",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名，例如：张三"}
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",

            # ---- description 是工具定义里最值钱的一段文字 ----
            # 模型就是靠这段话判断"什么时候该用这个工具、参数该填成什么样"。
            # 它不参与业务逻辑，却直接决定模型选不选、填对填不对。
            #
            # 三个必须写清的东西：
            #   ① 资料范围：不写清，模型会拿它去查候选人（那里该用 get_candidate）
            #   ② query 的填法：这是本项目最关键的一句——
            #      检索是关键词匹配，用户原话里"几轮""几天"这类词文档里根本没有，
            #      原样传进去会检索失败。所以要明确要求模型**先改写成关键词**。
            #      这就是常说的 query rewriting，模型自己就能做，不用额外写代码。
            #   ③ 返回什么：让模型知道结果是"文档片段 + 出处"，
            #      回答时可以注明依据来自哪份文件。
            "description": (
                "检索公司内部文字资料，包括员工手册（年假、加班、报销）、"
                "招聘流程（面试轮次、offer 审批、背调）和岗位说明。"
                "回答制度、流程、规则类问题时用它；查候选人信息不要用它。"
                "query 参数请填关键词，不要填整句问话："
                "例如问「面试一共几轮」就填「面试 轮次 流程」，"
                "问「年假有几天」就填「年假 天数」。"
            ),

            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词，多个词用空格分隔，例如：年假 天数",
                    }
                },
                # required 里的字段模型必须给；不在里面的可以不给
                "required": ["query"],
            },
        },
    },
]


def get_candidate(name):
    rows = query("SELECT * FROM candidates WHERE name = %s", (name,))
    if rows:
        return rows[0]
    return {"error": f"没有找到候选人 {name}"}


def list_candidates_by_city(city):
    rows = query("SELECT name FROM candidates WHERE address = %s", (city,))
    return {"city": city, "names": [r["name"] for r in rows]}


def filter_candidates(city, min_years):
    rows = query(
        "SELECT name FROM candidates WHERE address = %s AND years >= %s",
        (city, min_years),
    )
    return {"city": city, "min_years": min_years, "names": [r["name"] for r in rows]}


def search_knowledge(query):
    """
    检索公司内部资料（员工手册 / 招聘流程 / 岗位说明），返回最相关的几段原文。

    这是 kb.search() 的"工具版"。为什么不直接把 kb.search 挂在 run_tool 上，
    非要再包一层：因为**返回值是给模型看的**，和给程序员调试看的不一样。

    三处刻意的加工：
      ① 删掉 score、hits
         这两个是调参用的中间量。塞给模型只会占 token，还可能诱导它
         在回答里说"相似度 0.0190"这种用户完全不想看的东西。
      ② 把 doc_name 改名成 source
         "出处"是模型能理解、能转述给用户的概念（"依据员工手册"）。
      ③ 空结果要显式说出来
         这是 RAG 最容易翻车的地方：检索没查到，模型不会说"没查到"，
         而是凭着常识编一段。所以要在结果里直接写一句"没查到，请如实告知"，
         把"不许编"这句话放到离模型最近的地方。

    为什么这里不写 try/except：
      run_tool 外面已经有一层兜底，任何异常都会变成 {"error": ...} 回给模型。
      在这里再包一层，只会把错误信息包得更模糊，反而不好排查。
    """
    hits = kb.search(query)

    if not hits:
        return {
            "query": query,
            "count": 0,
            "results": [],
            # 这句话不是说给用户听的，是说给模型听的：明确禁止它自由发挥
            "hint": "知识库里没有相关内容，请直接告诉用户没有查到，不要自行推测",
        }

    return {
        "query": query,
        "count": len(hits),
        # 列表推导式：把每一行（字典）重新组装成模型需要的形状。
        # r["doc_name"] 换成 source，r["content"] 原样保留，score/hits 丢掉。
        "results": [
            {"source": r["doc_name"], "content": r["content"]}
            for r in hits
        ],
    }

# 工具内部调用模型产生的用量（比如 match_candidate_to_jd 里那次"评委"调用），
# 先记在这个"票据盒"里，由主循环每轮结束后收走。
# 为什么不用返回值传：工具结果会原样回传给模型，塞一个 _usage 字段
# 会污染上下文、浪费 token，而模型根本不需要知道花了多少钱。
_TOOL_USAGE = []


def drain_tool_usage(stats):
    """把票据盒里的用量结算进总账，然后清空。"""
    while _TOOL_USAGE:
        u = _TOOL_USAGE.pop()
        stats["prompt_tokens"] += u.get("prompt_tokens", 0)
        stats["completion_tokens"] += u.get("completion_tokens", 0)


def ask_json(messages):
    """
    一次"只要 JSON"的模型调用，不带工具。

    为什么单独写一个：
      ask() 是给 Agent 主循环用的（带上 tools 菜单、返回 message）。
      工具内部做判断时，我们不需要它再去调工具，只想要一段结构化的 JSON，
      所以这里用第 3 周学过的 response_format 强制 JSON 输出。

    注意：生产环境里这里也应该复用 ask() 的重试逻辑，
          为了这一课不把代码堆太长，暂时只保留 timeout + raise_for_status。
    """
    key = os.getenv("DEEPSEEK_API_KEY")
    body = {
        "model": MODEL,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    resp = requests.post(
        URL,
        headers={"Authorization": f"Bearer {key}"},
        json=body,
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    # 这次调用也花钱了，先把票放进票据盒，由主循环统一结算
    _TOOL_USAGE.append(data.get("usage") or {})
    return json.loads(data["choices"][0]["message"]["content"])


def match_candidate_to_jd(name):
    """
    判断某个候选人是否符合当前岗位（JD）要求。

    这是"工具内部再调一次模型"的典型模式：
      外层 Agent 负责决定"要判断谁"，
      内层这次调用只干一件小事——当评委，输出 {match, reason}。

    为什么不把 JD 和简历直接塞给外层模型？
      因为外层模型的上下文里已经有对话历史、工具结果，
      再塞 JD + 简历会重复占用 token；而且"判断"和"对话"混在一起，
      prompt 容易互相干扰。拆成两步，各自专注。

    代价：一次工具调用 = 多花一次模型请求的钱（这块暂未计入 stats）。
    """
    candidate = get_candidate(name)
    if "error" in candidate:
        return candidate          # 查无此人，直接把错误交回去，不用浪费一次模型调用

    jd = JD_FILE.read_text(encoding="utf-8")

    judge_messages = [
        {
            "role": "system",
            "content": '你是招聘评委。只输出 JSON：{"match": true 或 false, "reason": "不超过 30 字的理由"}',
        },
        {
            "role": "user",
            "content": f"岗位要求：\n{jd}\n\n候选人：\n{json.dumps(candidate, ensure_ascii=False)}",
        },
    ]

    result = ask_json(judge_messages)
    result["name"] = name        # 补上姓名，方便外层模型对上是谁
    return result


def run_tool(name, arguments):
    """
    执行模型"点单"的工具。

    name:      模型选中的工具名（必须和 TOOLS 菜单里的 function.name 一致）
    arguments: 模型填好的参数。注意：它是 JSON 字符串，不是字典

    约定：无论成功失败，都返回一个字典。
          出错时返回 {"error": "..."} 而不是抛异常，
          因为这条错误会作为 role=tool 的内容回给模型，
          模型看到后有机会自己改参数重试，而不是让整个请求崩掉。
    """
    try:
        # 第一步：字符串 → 字典。例如 '{"city": "上海"}' 变成 {"city": "上海"}
        args = json.loads(arguments)

        # 第二步：按工具名分发。模型只负责"挑哪道菜"，
        # 真正走哪条分支、调用哪个函数，由这里的代码决定。
        if name == "get_candidate":
            return get_candidate(args["name"])
        if name == "list_candidates_by_city":
            return list_candidates_by_city(args["city"])
        if name == "filter_candidates":
            return filter_candidates(args["city"], args["min_years"])
        if name == "match_candidate_to_jd":
            return match_candidate_to_jd(args["name"])
        # 检索类工具：参数只有 query。
        # 注意这里用的是 args["query"] —— 和菜单里 required 写的字段名必须一模一样，
        # 差一个字母就会走到下面的 KeyError 分支，模型只会收到"缺少参数"。
        if name == "search_knowledge":
            return search_knowledge(args["query"])

        # 模型理论上不会点菜单外的工具，但真发生过（幻觉），所以要兜住
        return {"error": f"未知工具 {name}"}

    except json.JSONDecodeError:
        # 模型给的参数不是合法 JSON。把错误信息交回去，它通常会重试一次
        return {"error": f"参数不是合法 JSON：{arguments}"}
    except KeyError as e:
        # 参数缺了，例如要求 city + min_years 却只给了 city。
        # e 会被格式化成 "'min_years'" 这样带引号的形式，正好告诉模型缺哪个
        return {"error": f"缺少必需参数 {e}，请检查参数后重试"}
    except Exception as e:
        # 兜底：数据库锁住、表被删、类型不对……任何没预料到的错都在这里收住。
        # 没有这一层，一个工具的异常会一路冒到 /ask，直接 500
        return {"error": f"工具执行失败：{e}"}


RETRY_TIMES = 3     # 最多尝试几次（含第一次）
RETRY_BASE = 2      # 退避基数：等待 1s → 2s → 4s，避免把接口打得更死

TOOL_RESULT_LIMIT = 2000   # 单次工具结果最多回传给模型多少字符（约 1000~1500 汉字）
LIST_LIMIT = 20            # 列表类结果最多回传多少条


def clip_result(result):
    """
    把工具结果压成"模型够用的大小"，返回字符串（直接作为 role=tool 的 content）。

    为什么要截断：
      工具一次可能查回上千条记录，全塞进 messages 会：
        ① 撑爆上下文（模型有上限，超了直接报错）
        ② 每轮都重复付费（历史会被反复发送）
        ③ 淹没重点（模型反而抓不住关键信息）

    两步处理：
      ① 列表按条数截断 —— 最常见的情况（查回 3000 个人名），保留前 LIST_LIMIT 条，
         并在结果里加一个 truncated 字段，告诉模型"还有更多，别以为只有这些"
      ② 字符兜底截断 —— 单条内容特别长（长文本、大 JSON）时，按字符数硬切
    """
    # ① 结构层面的截断：只处理"字典里装列表"这种最常见形态
    if isinstance(result, dict):
        for key, value in result.items():
            if isinstance(value, list) and len(value) > LIST_LIMIT:
                # {**result, ...} 是"复制一份再改某个键"，不改动原对象
                result = {
                    **result,
                    key: value[:LIST_LIMIT],
                    "truncated": f"{key} 共 {len(value)} 条，只返回前 {LIST_LIMIT} 条",
                }
                break    # 一个结果里通常只有一个大列表，处理完就够

    text = json.dumps(result, ensure_ascii=False)

    # ② 字符层面的兜底：防止单条超长内容绕过上一步
    if len(text) <= TOOL_RESULT_LIMIT:
        return text
    return text[:TOOL_RESULT_LIMIT] + f"……（结果过长已截断，原始共 {len(text)} 字符）"


def ask(messages):
    """
    请求模型，返回 message 对象（可能带 tool_calls，也可能只有 content）。

    重试策略（这是本课的重点）：
      - 超时、连接断开、5xx、429：都是"临时性故障"，值得重试
      - 4xx（400 参数错 / 401 key 错 / 402 余额不足）：重试一百次也一样，立刻失败
    连续 RETRY_TIMES 次都失败，才抛 RuntimeError，交给上层去决定怎么兜底。
    """
    key = os.getenv("DEEPSEEK_API_KEY")
    body = {"model": MODEL, "messages": messages, "tools": TOOLS}

    last_error = None

    for attempt in range(1, RETRY_TIMES + 1):
        retryable = False        # 默认：这次的失败不值得重试
        try:
            resp = requests.post(
                URL,
                headers={"Authorization": f"Bearer {key}"},
                json=body,
                timeout=60,          # 单次请求最多等 60 秒，否则网络卡住就永远不返回
            )
            resp.raise_for_status()  # 4xx/5xx 在这里变成 HTTPError
            data = resp.json()
            # 同时返回 message 和 usage：
            # message 是模型的回答（可能带 tool_calls），usage 是这次消耗的 token 数
            return data["choices"][0]["message"], data.get("usage", {})

        except requests.HTTPError as e:
            # 拿到状态码，才能区分"该重试"还是"重试也没用"
            status = e.response.status_code if e.response is not None else 0
            if 400 <= status < 500:
                raise                # 自己的请求有问题，重试纯属浪费时间和钱
            last_error = e
            print(f"  [ask] 第 {attempt} 次失败（HTTP {status}），稍后重试")
            retryable = True

        except (requests.Timeout, requests.ConnectionError) as e:
            # 超时 / DNS 解析失败 / 连接被重置，都是网络侧临时问题
            last_error = e
            print(f"  [ask] 第 {attempt} 次超时或断网，稍后重试")
            retryable = True

        # 还有下一次机会才等待；等待时间指数增长：1s、2s、4s
        if retryable and attempt < RETRY_TIMES:
            time.sleep(RETRY_BASE ** (attempt - 1))

    # 走到这里说明所有尝试都失败了，把最后一次的原因带上，方便日志定位
    raise RuntimeError(f"模型接口连续 {RETRY_TIMES} 次失败：{last_error}")


# 最多跑几轮，同样从 .env 读。
# 注意外面的 int(...)：环境变量读出来永远是字符串 "5"，
# 不转成整数的话 range("5") 会直接 TypeError。
MAX_ROUNDS = int(os.getenv("MAX_ROUNDS", "5"))

# DeepSeek 计价。
# 约定：.env 里按官网口径填"元 / 百万 token"（比如 2 和 8），
# 代码里统一除以 1_000_000 换成"元 / token"。
# 为什么不让人直接在 .env 写 0.000002？—— 人眼数零容易错，写 2 更好核对。
INPUT_PRICE = float(os.getenv("INPUT_PRICE", "2")) / 1_000_000
OUTPUT_PRICE = float(os.getenv("OUTPUT_PRICE", "8")) / 1_000_000


def run_agent(messages):
    """
    跑完一次完整的 Agent 交互，返回 (回答文本, 统计信息)。

    统计信息里带：跑了几轮、输入/输出 token、预估费用。
    为什么要统计：
      Agent 一轮问答可能调用模型 2~5 次（每轮工具调用都要再问一次），
      不统计根本不知道钱花在哪、哪次提问特别贵。
    """
    # "tools" 记下这次问答一共调了哪些工具，评测脚本靠它判断"工具选得对不对"。
    # 为什么放进 stats 而不是另开返回值：调用方本来就只接两个返回值，
    # 多塞一个字段不用改任何现有调用。
    stats = {
        "rounds": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost": 0.0,
        "tools": [],
    }
    _TOOL_USAGE.clear()        # 清掉上一个请求可能残留的票据

    for i in range(MAX_ROUNDS):
        stats["rounds"] = i + 1
        started = time.time()

        # ask 现在返回两个值：message（回答）和 usage（token 消耗）
        message, usage = ask(messages)
        elapsed = time.time() - started

        # 累加 token。用 .get(..., 0) 是因为个别响应可能不带 usage 字段，
        # 直接 usage["prompt_tokens"] 会 KeyError，把一个统计问题变成故障
        stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
        stats["completion_tokens"] += usage.get("completion_tokens", 0)

        # 出口一：模型不要工具了，直接给答案
        if "tool_calls" not in message:
            messages.append({"role": "assistant", "content": message["content"]})
            stats["cost"] = (
                stats["prompt_tokens"] * INPUT_PRICE
                + stats["completion_tokens"] * OUTPUT_PRICE
            )
            print(f"  [第 {stats['rounds']} 轮] 耗时 {elapsed:.1f}s｜无需工具，直接作答")
            print(
                f"  [汇总] {stats['rounds']} 轮｜输入 {stats['prompt_tokens']} token"
                f"｜输出 {stats['completion_tokens']} token｜约 {stats['cost']:.4f} 元"
            )
            return message["content"], stats

        # 模型要工具：先把这份点单原样记进历史
        messages.append(
            {
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": message["tool_calls"],
            }
        )

        tool_names = []
        for call in message["tool_calls"]:
            name = call["function"]["name"]
            tool_names.append(name)
            result = run_tool(name, call["function"]["arguments"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    # 用 clip_result 而不是直接 json.dumps：
                    # 保证回传给模型的内容永远不超过上限
                    "content": clip_result(result),
                }
            )

        # 工具内部那次模型调用（match_candidate_to_jd 的"评委"）也要算钱
        drain_tool_usage(stats)

        # 记下这一轮调了哪些工具，供评测脚本判断"工具选得对不对"
        stats["tools"].extend(tool_names)
        # 注意不要打印完整工具结果——那会把控制台刷爆，细节留在日志文件里
        print(
            f"  [第 {stats['rounds']} 轮] 耗时 {elapsed:.1f}s"
            f"｜调用 {', '.join(tool_names)}"
            f"｜本轮 token 输入 {usage.get('prompt_tokens', 0)}"
            f" / 输出 {usage.get('completion_tokens', 0)}"
        )

    # 出口二：跑满 MAX_ROUNDS 还没结束，兜底（此时也要把已花的钱算清楚）
    stats["cost"] = (
        stats["prompt_tokens"] * INPUT_PRICE
        + stats["completion_tokens"] * OUTPUT_PRICE
    )
    print(f"  [汇总] 达到最大轮次 {MAX_ROUNDS}，强制结束｜约 {stats['cost']:.4f} 元")
    return "轮次太多，先停一下", stats


def ask_stream(messages):
    """
    流式请求模型：模型吐几个字，我们就立刻拿到几个字。

    和 ask() 的区别：
      ask()        stream 关闭，必须等模型把整段写完，才一次性返回
      ask_stream() stream 开启，返回的是一根"水管"，可以一勺一勺地舀

    这个函数把 SSE 协议的原始格式解析成三种干净的事件：
      ("content", "文字片段")  模型又生成了几个字
      ("tool_calls", [...])    这一轮模型要调用工具（完整点单）
      ("usage", {...})         这一轮的 token 消耗

    SSE 原始数据长这样（每行以 data: 开头，空行表示一条消息结束）：
      data: {"choices":[{"delta":{"content":"你"}}]}
      data: {"choices":[{"delta":{"content":"好"}}]}
      data: [DONE]
    """
    key = os.getenv("DEEPSEEK_API_KEY")
    body = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOLS,
        "stream": True,
        # 流式默认不回报用量。这一项要求服务端在 [DONE] 之前
        # 补发一个 choices 为空、只带 usage 的包，成本才统计得到。
        "stream_options": {"include_usage": True},
    }

    resp = requests.post(
        URL,
        headers={"Authorization": f"Bearer {key}"},
        json=body,
        stream=True,      # 关键：别一次性读完，保留水管，自己控制节奏
        timeout=60,
    )
    resp.raise_for_status()

    # 流式下，工具点单是"碎片"到达的：
    # 第一个碎片给出工具名，后面的碎片每次只带 arguments 的一小段，
    # 必须按 index 把它们拼回去，才能还原成和 ask() 一样的完整结构。
    tool_calls = []
    usage = {}

    for raw in resp.iter_lines():
        if not raw:                    # 空行 = 一条消息结束，跳过
            continue

        line = raw.decode("utf-8")
        if not line.startswith("data: "):
            continue                   # 忽略心跳等非数据行

        data = line[len("data: "):]
        if data == "[DONE]":           # 模型说"我说完了"
            break

        chunk = json.loads(data)

        # 流式模式下 DeepSeek 默认不回 usage，
        # 所以这里的 usage 很可能是空的，成本统计会显示 0——
        # 这是已知限制，想要精确成本需要开启 stream_options。
        if chunk.get("usage"):
            usage = chunk["usage"]

        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}

        # 有正文就立刻交出去——这一行就是"字一个个冒出来"的来源
        if delta.get("content"):
            yield ("content", delta["content"])

        for piece in delta.get("tool_calls") or []:
            index = piece["index"]
            # 碎片可能乱序到达，先补空位保证 index 对得上。
            # type 必须带：下一轮把这份点单当历史回传时，接口要求
            # 每个 tool_call 都有 "type": "function"，缺了直接 422。
            while len(tool_calls) <= index:
                tool_calls.append(
                    {
                        "type": "function",
                        "id": "",
                        "function": {"name": "", "arguments": ""},
                    }
                )
            slot = tool_calls[index]

            if piece.get("id"):
                slot["id"] = piece["id"]

            fn = piece.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                slot["function"]["arguments"] += fn["arguments"]

    if tool_calls:
        yield ("tool_calls", tool_calls)
    yield ("usage", usage)


def run_agent_stream(messages):
    """
    流式版 run_agent：工具照常跑，最终答案边生成边吐。

    产出两类事件：
      ("content", "片段")  —— 直接转发给前端，用户马上能看到
      ("done", {...})      —— 全部结束，带上完整答案和统计

    一个必须知道的现实：
      只有"模型不再需要工具、开始写答案"的那一轮才有字可吐。
      前面几轮模型在"点单"，本来就不产出正文，
      所以用户体感是：先短暂等待（工具在查库），然后开始冒字。

    如果模型在点单那一轮同时说了几句话，那几句话也会被吐出去，
    最终答案可能重复这一小段。实际很少发生，这里不做特殊处理。
    """
    stats = {"rounds": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
    _TOOL_USAGE.clear()        # 同上：入口先清票据盒

    for i in range(MAX_ROUNDS):
        stats["rounds"] = i + 1

        parts = []          # 收集本轮正文，最后拼成完整答案
        tool_calls = []
        usage = {}

        for kind, payload in ask_stream(messages):
            if kind == "content":
                parts.append(payload)
                yield ("content", payload)     # 到手就转发，绝不攒着
            elif kind == "tool_calls":
                tool_calls = payload
            elif kind == "usage":
                usage = payload

        stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
        stats["completion_tokens"] += usage.get("completion_tokens", 0)
        content = "".join(parts)

        # 出口一：这一轮没点工具 → 正文就是最终答案
        if not tool_calls:
            messages.append({"role": "assistant", "content": content})
            stats["cost"] = (
                stats["prompt_tokens"] * INPUT_PRICE
                + stats["completion_tokens"] * OUTPUT_PRICE
            )
            yield ("done", {"answer": content, "stats": stats})
            return

        # 出口分支：这一轮要工具 → 记下点单、执行、把结果喂回去，继续下一轮
        messages.append(
            {
                "role": "assistant",
                "content": content,
                "tool_calls": tool_calls,
            }
        )

        for call in tool_calls:
            result = run_tool(
                call["function"]["name"], call["function"]["arguments"]
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": clip_result(result),
                }
            )

        # 结算工具内部调用模型的用量
        drain_tool_usage(stats)

    # 出口二：跑满轮次
    stats["cost"] = (
        stats["prompt_tokens"] * INPUT_PRICE
        + stats["completion_tokens"] * OUTPUT_PRICE
    )
    yield ("done", {"answer": "轮次太多，先停一下", "stats": stats})


if __name__ == "__main__":
    messages = [
        {"role": "system", "content": "你是招聘助手。回答简洁，只回答被问到的内容，不超过 60 字。"}
    ]
    print("输入 exit 退出")
    while True:
        text = input("你：")
        if text == "exit":
            break
        messages.append({"role": "user", "content": text})
        answer, stats = run_agent(messages)
        print(f"助手：{answer}")
