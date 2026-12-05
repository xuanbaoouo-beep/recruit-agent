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

# 现在有两个岗位：一个实习生岗、一个社招岗。
# 为什么不把 JD 写进代码：
#   招聘要求会改（加一条硬条件、调薪资范围），写进代码意味着改一次就要发一次版；
#   放在 .txt 里，改完文件缓存按 mtime 自动失效，不用重启服务。
# 为什么用"短名 → 文件名"的映射，而不是让模型直接传文件路径：
#   让模型传路径等于把服务器的文件系统暴露给模型，
#   它完全可能传 ../../.env 之类的路径。只给它几个固定的枚举值，
#   传进来的名字先在这张表里查，查不到就报错，安全边界清晰。
JD_FILES = {
    "ai_intern": BASE / "data" / "jd.txt",         # AI 应用开发实习生 · 上海
    "backend": BASE / "data" / "jd_backend.txt",   # 后端开发工程师 · 上海社招
}

# JD 文件缓存。
# 为什么需要它：
#   match_candidate_to_jd 每被调用一次，旧代码就 read_text() 一次。
#   用户问"陈嘉禾符合吗、林知远符合吗"时，同一个文件会被反复读、反复解码。
#   文件只有几百字节，读一次不算贵，但这是纯重复劳动，而且把"读磁盘"
#   和"调模型"混在一起，排查失败时分不清是谁的问题。
#
# 为什么是"每个岗位一个槽位"而不是一个全局槽位：
#   两个 JD 文件不会同时被修改。如果共用一个 mtime，
#   先读 backend 再问 ai_intern 时会发现 mtime 变了又重读一遍，
#   两个文件来回"打架"，缓存等于没有。
#
# 为什么不用 functools.lru_cache：
#   lru_cache 只认参数，不认文件内容。JD 改了以后缓存不会失效，
#   必须重启服务才能生效。这里用"修改时间"当版本号：
#   文件没变 → 直接用缓存；文件变了 → 自动重读。
#
# 为什么是字典而不是两个全局变量：
#   字典的读写是原子的（CPython 里单个 key 的赋值/读取不会被线程切一半），
#   多线程下最坏情况是同时多读一次文件，不会读到"一半新一半旧"的文本。
_JD_CACHE = {}


def load_jd(job="ai_intern"):
    """
    读取某个岗位的描述文件，按修改时间做缓存。

    job: JD_FILES 里的短名（ai_intern / backend）。
         默认 ai_intern，因为主岗位是实习生岗，大多数提问都针对它。

    返回：JD 的完整文本。

    名字不认识时：
      抛 ValueError，并在消息里列出所有可选值。
      这条错误会被 run_tool 的兜底接住，变成 {"error": ...} 回给模型，
      模型看到"可选值只有 ai_intern / backend"就有机会自己改对。
      如果这里静默回退到默认岗位，模型会把"后端岗"的结论当成"实习岗"的，
      用户完全看不出来——错误的结论比报错危险得多。

    文件不存在时：
      同样不捕获 FileNotFoundError，直接往上抛，由 run_tool 变成错误信息。
      在这里吞掉异常反而会让错误原因变模糊。
    """
    path = JD_FILES.get(job)
    if path is None:
        raise ValueError(
            "未知岗位 {!r}，可选值：{}".format(job, ", ".join(sorted(JD_FILES)))
        )

    mtime = path.stat().st_mtime
    cached = _JD_CACHE.get(job)

    # 只有修改时间变了才重读。
    # 注意：不同文件系统的 mtime 精度不同，但对"人手改一次 JD"这个场景足够。
    if cached is None or cached["mtime"] != mtime:
        _JD_CACHE[job] = {
            "mtime": mtime,
            "text": path.read_text(encoding="utf-8"),
        }

    return _JD_CACHE[job]["text"]


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_candidate",
            # description 把"能查到哪些字段"写清楚：
            #   不写的话，模型问"她哪个学校毕业的"时会以为查不到，
            #   转而凭常识编一个学校——这正是 c26 那类题要拦的编造。
            "description": (
                "按候选人姓名查询简历基本信息，返回城市、学历、院校、专业、毕业年份、"
                "工作年限、求职状态、期望岗位、每周可实习天数、可实习月数、技能列表、"
                "工作与项目经历、投递时间"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名，例如：陈嘉禾"}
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
            # description 要说清"返回了什么"，否则模型拿到一大坨 JSON 不知道该引用哪几项，
            # 更可能只把 match 抄给用户、把 score / 缺失项全丢掉。
            "description": (
                "判断某位候选人是否符合某个岗位的要求，返回：是否匹配、0-100 综合评分、"
                "硬条件逐项核验结果（哪条过了、哪条没过、简历里的实际值）、"
                "技能分项得分与简历原文证据、缺失项。"
                "默认按主招岗位「AI 应用开发实习生（上海）」判断；"
                "如果问的是后端社招岗，把 job 填成 backend。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名，例如：陈嘉禾"},
                    # 可选参数：不填就按默认岗位判断。
                    # 为什么要用 enum 而不是自由文本：
                    #   模型很容易把"后端岗"写成"后端开发工程师""java后端"十几种说法，
                    #   自由文本根本对不上代码里的文件名；enum 把它限制在两个值上，
                    #   填错时模型也能从报错里看到候选值。
                    "job": {
                        "type": "string",
                        "enum": ["ai_intern", "backend"],
                        "description": (
                            "岗位代号：ai_intern=AI 应用开发实习生（默认），"
                            "backend=后端开发工程师（社招）"
                        ),
                    },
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
            #      检索是"关键词 + 向量"混合的，向量能兜住"换个说法"，
            #      但关键词那一路仍然要求用户原话里的"几轮""几天"被改写：
            #      文档里写的是"共四轮"，口语词不改成"轮次"就少一路精确命中。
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


def _city_variants(city):
    """
    把模型/用户给的城市名，扩展成数据库里可能出现的几种写法。

    为什么需要它：
      数据库里存的是"北京"，而模型完全可能把用户原话"北京市"原样传进来。
      旧代码用 address = %s 精确匹配，结果就是明明有 2 个北京候选人，
      却回答"没有找到"。这类错误很隐蔽：SQL 没报错，只是查不到。

    做法：
      ① 去掉首尾空白（用户输入经常带空格）
      ② 如果以"市"结尾，同时尝试去掉"市"的版本（北京市 → 北京）
      ③ 如果没带"市"，同时尝试补上"市"的版本（北京 → 北京市）
      这样 "北京" 和 "北京市" 都能命中同一批数据。

    为什么不用 LIKE '%城市%'：
      LIKE 会把"上海路""上海花园"这类地址误判成上海，
      而且前置通配符用不上普通索引，数据一多就退化成全表扫描。
      "精确值 + 有限的几种标准写法"更可控，也能吃到 (city, years) 索引。

    返回：排好序的列表。排序是为了让同样的输入永远生成同样的 SQL 参数，
      调试时不会因为集合顺序变化而以为"结果不稳定"。
    """
    city = (city or "").strip()
    if not city:
        return [""]

    variants = {city}
    if city.endswith("市"):
        # 去掉最后一个"市"。len > 1 是防御：避免把单个"市"字切成空串。
        if len(city) > 1:
            variants.add(city[:-1])
    else:
        variants.add(city + "市")

    return sorted(variants)


def get_candidate(name):
    rows = query("SELECT * FROM candidates WHERE name = %s", (name,))
    if rows:
        return rows[0]
    return {"error": f"没有找到候选人 {name}"}


def list_candidates_by_city(city):
    # ANY(%s::text[])：把 Python 列表当成 Postgres 数组传进去，
    # 等价于 city IN ('北京', '北京市')。
    # ::text[] 是显式类型声明，避免驱动在某些版本下把列表当成别的类型。
    variants = _city_variants(city)
    rows = query(
        "SELECT name FROM candidates WHERE city = ANY(%s::text[])",
        (variants,),
    )
    return {"city": city, "names": [r["name"] for r in rows]}


def filter_candidates(city, min_years):
    # 城市用"多种写法"匹配，年限仍然走 >= 的数值比较。
    # 这条 SQL 正好能吃到 init_db.py 里建的 (city, years) 复合索引：
    # 先用 city 定位到某个城市，再在结果里按 years 过滤。
    variants = _city_variants(city)
    rows = query(
        "SELECT name FROM candidates "
        "WHERE city = ANY(%s::text[]) AND years >= %s",
        (variants, min_years),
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

    失败时怎么办：
      这里不做重试，直接把 requests / JSON 的异常抛出去。
      调用方是 match_candidate_to_jd，而它又被 run_tool 包着，
      异常最终会变成 {"error": ...} 回给模型，由模型决定"换个候选人再试"
      还是"告诉用户判断服务暂时不可用"。
      如果在这里自己重试 3 次，用户要等更久，而且失败原因会被重重包裹，
      反而不如把决定权交给最外层。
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


# ============================================================================
# 匹配评分卡：硬条件走规则，软条件才交给模型
# ============================================================================
#
# 旧版是"整份 JD + 整份简历丢给模型，让它回 true/false"。三个问题：
#   ① 不可复现：同一份简历今天判符合、明天判不符合，HR 没法拿它当依据；
#   ② 不可解释：只给一个布尔值，HR 问"卡在哪一条"时答不上来；
#   ③ 不会算分：一批候选人都"符合"时，没法排序（先面谁？）。
#
# 新版把判断拆成两半：
#   硬条件（学历/专业/城市/到岗天数/实习月数/在校身份/工作年限）——纯数字与集合比较，
#     用下面的纯函数算，结果 100% 可复现，而且不花一分钱；
#   软条件（技能熟不熟、项目深不深）——必须读文本，才交给模型打分，
#     并且强制它逐字摘抄简历原文当证据，把"我觉得他会 Python"变成"简历里写了什么"。
#
# 为什么不把规则直接写进 match_candidate_to_jd 里：
#   规则是纯函数，单元测试不连库、不调模型就能验（见 tests/test_match_scorecard.py）。
#   混进那个要查库、要发请求的函数里，就只能靠跑真实调用去验证，又慢又贵。
#
# 为什么硬条件要否决、软条件只打分：
#   招聘的常识是"硬门槛过了才有得谈"。硬条件不过还给个 70 分，
#   会让人误以为"分挺高，可以面"，反而制造错误预期。
#   所以这里规定：任一硬条件不过 → match=false、score=0，直接短路，不再调模型。
JD_SPEC_FILE = BASE / "data" / "jd_specs.json"

# 规格文件缓存，思路和 _JD_CACHE 一样（按 mtime 失效）。
# 区别：jd.txt 是"给模型读的原文"，jd_specs.json 是"给代码用的规则"，
# 两份文件分开存，改文案不会误改规则，改阈值也不会动到模型看到的 JD。
_JD_SPEC_CACHE = {}

# 学历是有序的，不能拿字符串直接比大小（"硕士" > "本科" 在字符串比较里不成立）。
# 这里显式给出等级：数字越大越高。别名（专科/学士/研究生）是给简历里各种写法兜底的。
DEGREE_RANK = {
    "大专": 1,
    "专科": 1,
    "本科": 2,
    "学士": 2,
    "硕士": 3,
    "研究生": 3,
    "博士": 4,
}

# 单条证据最多留多少字。
# 为什么要截：工具结果最终会被 clip_result 按 2000 字符硬切，
# 一份评分卡有 5~6 个评分项，每项证据都抄一大段，JSON 会被切成半截，
# 模型看到的就是坏 JSON——比没有证据更糟。40 字足够定位到简历里的那句话。
EVIDENCE_LIMIT = 40


def load_jd_spec(job="ai_intern"):
    """
    读取某个岗位的"结构化规则"（硬条件阈值 + 软条件评分项）。

    job: JD_FILES 里的短名。先用 JD_FILES 校验名字，保证"有 JD 文本"和
         "有评分规则"是同一批岗位，不会出现模型能选、代码却读不到规则的情况。

    返回：该岗位的 dict，形如
        {"title": ..., "hard": {...}, "soft": [{"key", "label", "weight"}, ...]}

    为什么缓存整个文件而不是单个岗位：
      jd_specs.json 就几百字节，两个岗位也永远在同一个文件里。
      整文件缓存一次，按 job 取 key 即可，比给每个岗位各存一份更省事，
      也不会有"两个岗位的 mtime 互相打架"的问题。
    """
    if job not in JD_FILES:
        raise ValueError(
            "未知岗位 {!r}，可选值：{}".format(job, ", ".join(sorted(JD_FILES)))
        )

    mtime = JD_SPEC_FILE.stat().st_mtime
    cached = _JD_SPEC_CACHE.get("file")
    if cached is None or cached["mtime"] != mtime:
        _JD_SPEC_CACHE["file"] = {
            "mtime": mtime,
            "data": json.loads(JD_SPEC_FILE.read_text(encoding="utf-8")),
        }

    specs = _JD_SPEC_CACHE["file"]["data"]
    if job not in specs:
        # 只加 jd.txt 不加规则，会让匹配工具在运行时突然报错。
        # 这里把"缺哪个岗位"写清楚，改的时候一眼知道补哪段。
        raise ValueError(
            "岗位 {!r} 缺少结构化规则，{} 里只有：{}".format(
                job, JD_SPEC_FILE.name, ", ".join(sorted(specs))
            )
        )
    return specs[job]


def _shorten(text, limit=EVIDENCE_LIMIT):
    """把一段话压成一行、并限长。换行会让工具结果里出现大量 \\n，模型读起来更费劲。"""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def _check(item, required, actual, passed, note=""):
    """
    一条硬条件的核验结果。

    四个字段是刻意设计的，正好回答 HR 会问的四件事：
      item     哪一条（学历 / 城市 / 工作年限 …）
      required 岗位要求什么（本科及以上）
      actual   简历里实际是什么（大专）—— 这是"证据"里最硬的一种：字段原文
      pass     过没过
      note     没过时的人话原因（大专 低于 本科）
    """
    return {
        "item": item,
        "required": required,
        "actual": actual,
        "pass": bool(passed),
        "note": note,
    }


def check_hard_conditions(candidate, spec):
    """
    按 jd_specs.json 的 hard 段，逐条核验候选人。

    candidate: 数据库查出来的候选人字典（不是简历文本）
    spec:      load_jd_spec 返回的岗位规则

    返回：按"学历 → 专业 → 城市 → 到岗 → 时长 → 身份 → 年限"顺序排好的列表。
      顺序固定是有意的：同样的输入永远得到同样的输出，
      无论是人看报告还是 diff 两次评测，都不会因为字典顺序变化而误判"结论变了"。

    这里不做任何模型调用——纯函数，所以能被 pytest 直接覆盖。
    """
    hard = spec.get("hard") or {}
    checks = []

    # ---- ① 学历：等级比较 ----
    need_degree = hard.get("degree_min")
    if need_degree:
        have = (candidate.get("degree") or "").strip()
        need_rank = DEGREE_RANK.get(need_degree)
        have_rank = DEGREE_RANK.get(have)
        if have_rank is None:
            # 学历缺失/写法不认识 → 判不通过。
            # 为什么和下面"专业缺失就放行"不一样：学历是招聘里最硬的否决项，
            # 系统没法核验就不该替 HR 放行；而专业是一组模糊的"相关专业"，
            # 缺字段时按"需人工确认"处理更合理（见下一条）。
            checks.append(
                _check("学历", f"{need_degree}及以上", have or "未填写", False,
                       "简历里没有可核验的学历")
            )
        else:
            ok = have_rank >= need_rank
            checks.append(
                _check("学历", f"{need_degree}及以上", have, ok,
                       "" if ok else f"{have} 低于 {need_degree}")
            )

    # ---- ② 专业：关键词白名单 ----
    keywords = hard.get("major_keywords")
    if keywords:
        major = (candidate.get("major") or "").strip()
        if not major:
            # 专业没写不算否决：JD 只说"相关专业"，没给可机械核验的清单，
            # 缺字段时刷掉一个人风险大于收益，标成"需人工确认"交给 HR。
            checks.append(
                _check("专业", "相关专业", "未填写", True, "需人工确认专业是否相关")
            )
        else:
            ok = any(k in major for k in keywords)
            checks.append(
                _check("专业", "相关专业（" + " / ".join(keywords) + "）", major, ok,
                       "" if ok else f"{major} 不在相关专业清单内")
            )

    # ---- ③ 城市 ----
    # 用 _city_variants 兼容"上海 / 上海市"两种写法，理由见该函数注释。
    city = hard.get("city")
    if city:
        have = (candidate.get("city") or "").strip()
        ok = bool(have) and bool(set(_city_variants(have)) & set(_city_variants(city)))
        checks.append(
            _check("城市", city, have or "未填写", ok,
                   # 后端岗的 JD 写的是"上海，或可在 1 个月内到岗上海"，
                   # 但简历数据里没有"可到岗城市/到岗时间"字段。
                   # 这里按当前城市判断，并在备注里说明需要 HR 确认调动意愿；
                   # 不假装知道简历没写的事，也不悄悄放宽成"全国都算过"。
                   "" if ok else f"当前在{have or '未知城市'}，简历未标注能否到岗{city}")
        )

    # ---- ④ 每周到岗天数 ----
    need_days = hard.get("min_days_per_week")
    if need_days is not None:
        have = candidate.get("available_days")
        ok = isinstance(have, int) and have >= need_days
        checks.append(
            _check("每周到岗", f"≥{need_days} 天", f"{have} 天" if have is not None else "未填写",
                   ok, "" if ok else "每周可到岗天数不足或未填写")
        )

    # ---- ⑤ 可实习月数 ----
    need_months = hard.get("min_months")
    if need_months is not None:
        have = candidate.get("available_months")
        ok = isinstance(have, int) and have >= need_months
        checks.append(
            _check("实习时长", f"≥{need_months} 个月",
                   f"{have} 个月" if have is not None else "未填写",
                   ok, "" if ok else "可实习月数不足或未填写")
        )

    # ---- ⑥ 在校身份 ----
    statuses = hard.get("student_status")
    if statuses:
        status = (candidate.get("job_status") or "").strip()
        year = candidate.get("graduation_year")
        relax_years = hard.get("relax_graduation_years") or []

        if status in statuses:
            checks.append(_check("在校身份", "在校生", status, True))
        elif status == "应届" and year in relax_years:
            # JD 原文是"2027 届优先，2026 届优秀者可放宽"。
            # 放宽年份写成配置而不是硬编码 2026：明年招聘季改 JSON 就行，不用改代码。
            checks.append(
                _check("在校身份", "在校生", f"{status}（{year} 届）", True,
                       f"{year} 届按 JD 放宽条款处理")
            )
        else:
            checks.append(
                _check("在校身份", "在校生", status or "未填写", False,
                       f"当前身份为「{status or '未填写'}」，岗位要求在校生")
            )

    # ---- ⑦ 工作年限 ----
    need_years = hard.get("min_years")
    if need_years is not None:
        have = candidate.get("years")
        ok = isinstance(have, int) and have >= need_years
        checks.append(
            _check("工作年限", f"≥{need_years} 年", f"{have} 年" if have is not None else "未填写",
                   ok, "" if ok else "工作经验年限不足")
        )

    return checks


def _plain(text):
    """
    只保留字母、数字和汉字，去掉一切标点与空白。

    str.isalnum() 对汉字也返回 True，所以这一行同时覆盖中英文，不用额外判断编码范围。
    """
    return "".join(ch for ch in str(text) if ch.isalnum())


def _evidence_in_resume(evidence, candidate):
    """
    粗略校验模型给的证据是不是真的摘自简历。

    为什么值得校验：模型很容易把"他应该会 Redis"写成
    evidence: "熟悉 Redis"——看起来像原文，其实简历里根本没这句。
    这种证据比没有证据更坏，因为它让 HR 以为有据可查。

    做法：两边都只留字母/数字/汉字后做子串匹配。
      为什么不能直接拿 JSON 文本比：技能在简历里存成 ["Go", "Java"]，
      模型摘抄时会写成 "Go,Java"，引号和空格一夹，直接子串匹配必然对不上，
      verified 会被误判成 false——那这个字段就失去意义了。
      去掉标点后两边都是 "GoJava"，匹配才反映"这句话在不在简历里"。

    只做"在不在"的判断，不做语义比对——语义比对要再调一次模型，成本不值得。
    """
    if not evidence:
        return False
    needle = _plain(evidence)
    if not needle:
        return False
    return needle in _plain(json.dumps(candidate, ensure_ascii=False))


def score_soft_conditions(candidate, jd, spec):
    """
    让模型给软条件逐项打分，并附上简历原文证据。

    candidate: 候选人字典
    jd:        JD 原文（让模型看到上下文，而不是只看到干巴巴的评分项）
    spec:      岗位规则，soft 段决定打哪几项、每项权重多少

    返回：
      {"items": [{"key","item","weight","score","evidence","verified"}],
       "missing": ["简历里没体现的要求"],
       "summary": "总体评价",
       "score": 加权总分 0-100}

    为什么权重在代码里算、不让模型直接给总分：
      模型给总分是"拍脑袋"，两次调用能差 15 分，而且无法解释。
      让它只对单个评分项打分，总分由 weight × score 算出来，
      同样的分项永远得到同样的总分，口径也能被 HR 复核。
    """
    items = spec.get("soft") or []
    if not items:
        return {"items": [], "missing": [], "summary": "", "score": 0}

    # 把评分项列成清单塞进 prompt。
    # 为什么要给 key：模型回的是 JSON，key 是代码对回配置的唯一凭据；
    # 只靠中文 label 匹配，模型改一个字（"Python 基础"→"Python 基础语法"）就对不上了。
    menu = "\n".join(
        "- key={}｜{}｜权重 {}".format(it["key"], it["label"], it.get("weight", 1))
        for it in items
    )

    messages = [
        {
            "role": "system",
            "content": (
                "你是招聘评委。硬性条件已由系统单独核验并通过，"
                "这里只评估技能与经验这类软条件，不要用软条件去推翻匹配结论。"
                "每个评分项都要给 0-100 的整数分；evidence 必须逐字摘抄简历原文，"
                "不许改写、不许推测；简历里没提到的项 score 记 0、evidence 留空。"
                '只输出 JSON：{"items": [{"key": "评分项 key", "score": 整数, '
                '"evidence": "原文摘抄"}], "missing": ["简历里完全没体现的要求"], '
                '"summary": "不超过 30 字的总体评价"}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"岗位要求：\n{jd}\n\n"
                f"评分项（必须每项都给分）：\n{menu}\n\n"
                f"候选人简历：\n{json.dumps(candidate, ensure_ascii=False)}"
            ),
        },
    ]

    data = ask_json(messages)
    if not isinstance(data, dict):
        # 模型偶尔会返回数组而不是对象（response_format 只能保证是合法 JSON）。
        # 这里归一成空字典，让下面的"缺项补 0"逻辑自然接住，不抛异常。
        data = {}

    got = {}
    for item in data.get("items") or []:
        if isinstance(item, dict) and item.get("key"):
            got[str(item["key"])] = item

    scored = []
    for it in items:
        raw = got.get(it["key"]) or {}
        try:
            value = int(round(float(raw.get("score", 0))))
        except (TypeError, ValueError):
            # 模型给了"85 分""高"这种非数字：按 0 处理。
            # 宁可让这一项拉低总分，也不要因为格式问题整条匹配失败。
            value = 0
        value = max(0, min(100, value))     # 防止模型给 120 分或负数

        evidence_raw = str(raw.get("evidence") or "").strip()
        # 先校验再截断：截断后带省略号，就不再是原文了，校验必然失败。
        verified = _evidence_in_resume(evidence_raw, candidate)
        scored.append(
            {
                "key": it["key"],
                "item": it["label"],
                "weight": it.get("weight", 1),
                "score": value,
                "evidence": _shorten(evidence_raw),
                "verified": verified,
            }
        )

    total_weight = sum(s["weight"] for s in scored) or 1
    total_score = round(sum(s["score"] * s["weight"] for s in scored) / total_weight)

    # 缺失项两路合并：
    #   ① 模型自己说"简历里没体现"的；
    #   ② 分项低于 40 分的（模型觉得有但不熟，对 HR 来说一样是缺口）。
    #
    # 去重不能只做"完全相等"：模型列的是"FastAPI / Django / Gin 等 Web 框架经验"，
    # 而配置里的 label 是"FastAPI / Django / Gin 等 Web 框架"，差两个字就会被当成两条，
    # 报告里出现两行几乎一样的话。所以用"互相包含"来判重，保留先出现的那条。
    missing = [str(x).strip() for x in (data.get("missing") or []) if str(x).strip()]
    for s in scored:
        if s["score"] < 40 and not any(
            s["item"] in m or m in s["item"] for m in missing
        ):
            missing.append(s["item"])

    return {
        "items": scored,
        "missing": missing,
        "summary": _shorten(data.get("summary") or ""),
        "score": total_score,
    }


def match_candidate_to_jd(name, job="ai_intern"):
    """
    判断某个候选人是否符合某个岗位（JD）要求，输出可解释的评分卡。

    为什么 job 要单独传进来，而不是永远读那一份 JD：
      同一个人的简历，放在两个岗位下结论完全不同：
        江砚白（4 年后端）→ 后端社招岗匹配，实习岗不匹配（已毕业、非在校）；
        林知远（研二在读）→ 实习岗匹配，后端社招岗不匹配（没有 3 年经验）。
      只保留一份 JD 的话，这类"同一人不同岗"的对比根本做不了。

    处理流程（每一步为什么这样做，见对应函数的注释）：
      ① 查人        —— 查无此人直接返回错误，不再往下花钱
      ② 读 JD 原文  —— 给模型的上下文，也是 job 的合法性校验
      ③ 读结构化规则 —— 硬条件阈值 + 软条件评分项
      ④ 硬条件核验  —— 纯函数，逐项 pass/fail
      ⑤ 硬条件有不过 → match=false、score=0，短路返回（不调模型）
      ⑥ 全部通过    → 调模型给软条件打分，按权重合成 score

    返回（给模型看的工具结果）：
      name / job / match / score / hard_checks / hard_failed /
      soft_scores / evidence / missing / reason
    """
    candidate = get_candidate(name)
    if "error" in candidate:
        return candidate          # 查无此人，直接把错误交回去，不用浪费一次模型调用

    # 两份都走缓存：JD 或规则文件改了（mtime 变化）会自动重读，不用重启服务。
    jd = load_jd(job)
    spec = load_jd_spec(job)

    checks = check_hard_conditions(candidate, spec)
    failed = [c for c in checks if not c["pass"]]

    result = {
        "name": name,             # 补上姓名，方便外层模型对上是谁
        "job": job,               # 补上岗位代号，避免两个岗位的结论被混在一起
        "match": not failed,
        "score": 0,
        "hard_checks": checks,
        "hard_failed": [c["item"] for c in failed],
        "soft_scores": [],
        "evidence": [],
        "missing": [],
        "reason": "",
    }

    if failed:
        # 硬条件是否决项，没过就不花模型的钱去打分：
        # 这时给"技能 80 分"没有意义，反而会让模型把"分挺高"说成"可以面试"。
        # 但失败原因要逐条写清楚，HR 才知道卡的是学历、档期还是城市。
        result["missing"] = [
            f"{c['item']}：{c['note'] or c['actual']}" for c in failed
        ]
        result["reason"] = "硬条件未通过：" + "；".join(result["missing"])
        return result

    try:
        soft = score_soft_conditions(candidate, jd, spec)
    except Exception as e:
        # 硬条件已经算出来了，这是确定的事实，不能因为软评分接口挂了就一起丢掉。
        # 所以降级返回：match 有结论、score 留空（None 比 0 诚实）、
        # 错误写进 soft_error，由外层模型如实告诉用户"技能评分暂时不可用"。
        result["score"] = None
        result["soft_error"] = f"{type(e).__name__}: {e}"
        result["reason"] = "硬条件全部满足；技能评分暂时不可用"
        return result

    result["score"] = soft["score"]
    result["soft_scores"] = soft["items"]
    # evidence 单独拎一份出来：这是"结论有据可查"的直接体现，
    # 模型回答时可以直接引用，不用在一堆分项里再翻。
    result["evidence"] = [s["evidence"] for s in soft["items"] if s["evidence"]]
    result["missing"] = soft["missing"]
    result["reason"] = (
        f"硬条件全部满足，技能匹配度 {soft['score']} 分"
        + (f"；缺失：{'、'.join(soft['missing'][:3])}" if soft["missing"] else "")
    )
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
            # job 是可选的：模型没填就用默认的实习岗。
            # 这里用 args.get 而不是 args["job"]，因为 required 里只有 name，
            # 用方括号会在"模型没传 job"时抛 KeyError，把一个正常请求变成错误。
            return match_candidate_to_jd(args["name"], args.get("job", "ai_intern"))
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
            # 408（请求超时）和 429（限流）虽然是 4xx，但属于临时性故障，
            # 和 5xx 一样值得重试。其余 4xx（400 参数错 / 401 key 错 /
            # 402 余额不足 / 403 无权限）重试一百次也是同样结果，立刻失败。
            if 400 <= status < 500 and status not in (408, 429):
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


def _parse_tool_args(raw):
    """
    把模型给的参数（JSON 字符串）解析成字典，解析不了就返回 None。

    为什么不直接把 json.loads 写在 run_agent 里：
      它要处理"解析失败"这个分支，写在主循环里会让主循环多出三行与主线无关的
      try/except，把"调度"和"容错"混在一起。

    为什么解析失败要吞掉异常、返回 None：
      参数不是合法 JSON 时，run_tool 里已经有一层 try/except 会把错误回给模型，
      模型有机会自己改。评测这边只需要知道一个事实——"这次参数没法解析"，
      所以记 None 比抛异常更合适：抛出去会中断整轮对话，代价远大于收益。

    为什么不在这里做类型/必填校验：
      校验规则属于"评测判分"，不属于"运行时"。运行时该做的是让模型看到错误并重试，
      评测该做的是记录事实、事后算分。两件事混在一起，会导致线上为了评测而变慢。
    """
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    # 保险：模型理论上一定返回对象，但真出现过返回数组/字符串的情况。
    # 不是字典就当解析失败处理，免得下游 args.get 崩掉。
    return parsed if isinstance(parsed, dict) else None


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
        # tools 只记了"调了哪个工具"，这里再记一份"带了什么参数"。
        #
        # 为什么需要它：
        #   评测里有一层叫"参数准确率"。工具选对了但 city 填成"上海市"、
        #   min_years 填成字符串 "2年"，结果照样是错的，可光看工具名完全发现不了。
        #   没有参数明细，这一类失败在评测里就是隐形的。
        #
        # 为什么不让 run_tool 顺手记：
        #   run_tool 是业务代码，它的职责是"把工具跑起来"。
        #   为了评测去改它的签名或返回值，会让业务代码背上评测的包袱。
        #   这里只是旁路抄一份（copy），run_tool 一行都不用动。
        #
        # 为什么每一项是 {"name", "args"} 而不是直接存那段 JSON 字符串：
        #   评测要判"必填参数有没有给、类型对不对"，必须先拿到字典。
        #   字符串留给模型/日志看，字典留给程序判，各司其职。
        "tool_calls": [],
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

            # 旁路抄一份"工具名 + 参数"，只给评测用，不参与业务逻辑。
            # 注意这里刻意**不**复用 run_tool 内部解析出来的 args：
            # 那就得改 run_tool 的返回值（比如多返回一个 args），
            # 而 run_tool 的调用方不止这一处，改签名会牵连一整个链路。
            # 多解析一次 JSON 的成本可以忽略，换来的是业务代码零改动。
            stats["tool_calls"].append(
                {"name": name, "args": _parse_tool_args(call["function"]["arguments"])}
            )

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
