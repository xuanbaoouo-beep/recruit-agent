"""
评测指标：把"好不好"从感觉变成可复现的数字。

============================ 为什么要单独一个文件 ============================

run_eval.py 干的是"花钱调模型、跑题、收结果"，这部分天然不稳定：
  网络会抖、模型会飘、数据库可能没起。
如果把这堆逻辑和"怎么算准确率"混在一个文件里，会付出两个代价：

  ① 没法测：算指标的代码本身也需要测试，但它一旦和 requests 混在一起，
     测试就得起网络、起数据库，最后变成"懒得测"。
  ② 没法复用：第 10 项升级检索时，要拿同一套 Recall@k 去比新旧两版。
     指标散在脚本里，就只能复制粘贴一份，两份很快会算得不一样。

所以这里只放**纯函数**：
  输入是几个字符串/列表，输出是几个数字，不碰网络、不碰数据库、不读文件。
纯函数的好处是"同样输入永远同样输出"，可以直接写断言测试，
这也是它能进 CI 而整条评测链路不能进 CI 的原因。

============================ 指标的分层逻辑 ============================

一次问答其实由好几个环节串起来，任何一环坏了，最终答案都会变差。
只看"答案对不对"会把问题混成一团：答错了，到底是选错了工具？
参数填错了？检索没召回到？还是检索到了但模型编了？

所以按环节拆成 6 层，每层一个指标：

    用户问题
       │
       ├─ ① 工具选择     该调 A 还是 B？        → 精确率 / 召回率 / F1
       ├─ ② 工具参数     城市/年限填对了吗？     → 参数准确率
       ├─ ③ 检索         捞到的文档对不对？     → Recall@3 / MRR
       ├─ ④ 匹配判断     true/false 对不对？    → 匹配准确率
       ├─ ⑤ 答案内容     该说的说了吗？         → 断言通过率（must_contain 等）
       ├─ ⑥ 答案忠实度   数字是不是编的？       → grounded_rate
       └─ ⑦ 行为边界     该拒答时拒了吗？       → 必拒率 / 过拒率

分层之后，改动某一块就能直接看对应的那一行有没有掉，
不用靠"总通过率从 17/20 变成 16/20"去猜哪里出的事。
"""

import json
import re


# ============================================================================
# 一、工具选择：精确率 / 召回率 / F1
# ============================================================================
#
# 为什么不能只数"对/错"：
#   工具选择其实是一次"集合匹配"。一条问题可能期望调 2 个工具，
#   模型调了 3 个（多调 1 个）。算对还是算错？
#   说"错"太狠（它确实把该调的调了），说"对"太松（多调的那个白花钱）。
#   所以拆成精确率和召回率两个方向看：
#     精确率 = 调的工具里有多少是需要的   → 多调会拉低它
#     召回率 = 需要的工具里调了多少       → 漏调会拉低它
#     F1     = 两者的调和平均            → 一个数看整体
#
# 关于 allowed_extra（容许的额外调用）：
#   有些"多调"是合理的。比如问"周八的学历"，模型先 get_candidate 确认查无此人，
#   再回答"没有找到"。这条多调不算错，但如果直接算进精确率，会把指标压低，
#   于是指标就不再反映"真实的坏行为"。
#   解决方式不是放宽算法（那样所有多调都会被放过），
#   而是把"这条题容许哪些额外调用"写进金标数据里，由人显式声明。
#   算法保持严格，宽松程度由数据控制 —— 这是评测系统该有的分工。


def tool_match_counts(expected, allowed, actual):
    """
    算一条题在"工具选择"上的 TP / FP / FN。

    参数：
      expected  期望调用的工具名列表，例如 ["filter_candidates"]
                —— 允许为空列表，表示"这条题不应该调任何工具"
      allowed   容许的额外调用列表，例如 ["get_candidate"]
                —— 命中了不算 FP，但也不要求它必须出现
      actual    模型实际调用的工具名列表，可能有重复，例如 ["get_candidate", "get_candidate"]

    返回：
      {"tp": int, "fp": int, "fn": int}

    为什么返回计数而不是直接返回分数：
      单条题的分数（0 或 1）信息量太低，也没法合并。
      先把每条题的 tp/fp/fn 累加起来再算比率，这叫**微平均**（micro average），
      它让"工具调得多的题"对总分影响更大，和"总调用次数"这个真实成本口径一致。
      如果先算每条题的分数再取平均（宏平均），一条只调 1 个工具的题
      和一条调 5 个工具的题权重一样，会让指标偏离实际花费。
    """
    # set() 去重：模型偶尔会把同一个工具连调两次（重试、或者拆成两步查），
    # 这在"选没选对"这个问题上应该只算一次。
    # 注意题目本身可能就有重复项，所以 expected 也要去重。
    exp = set(expected or [])
    extra_ok = set(allowed or [])
    act = set(actual or [])

    # 交集：既该调、也真调了 —— 命中
    tp = len(exp & act)

    # 实际调了、但既不在期望里、也不在容许清单里 —— 多调（白花的钱）
    fp = len(act - exp - extra_ok)

    # 期望里有、实际没调 —— 漏调（该做的事没做）
    fn = len(exp - act)

    return {"tp": tp, "fp": fp, "fn": fn}


def prf(tp, fp, fn):
    """
    由 TP/FP/FN 算精确率、召回率、F1。

    三个除法的分母都可能是 0，必须逐个约定，否则会抛 ZeroDivisionError：
      - 精确率分母 0：一个工具都没调，也没多调 → 视为完美（1.0）
      - 召回率分母 0：没有任何期望工具 → 视为完美（1.0）
      - F1 分母 0：精确率和召回率都是 0 → 确实什么都不对，记 0.0
    这三个约定合起来保证：一条"本来就不该调工具、也确实没调"的拒答题，
    在工具选择这一层拿满分，不会被误判成失败。
    """
    precision = 1.0 if tp + fp == 0 else tp / (tp + fp)
    recall = 1.0 if tp + fn == 0 else tp / (tp + fn)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def micro_prf(rows):
    """
    把多条题的 {"tp","fp","fn"} 汇总成一个 P/R/F1。

    参数：
      rows  tool_match_counts 返回值的列表

    为什么空列表要返回 None 而不是 0：
      "没跑到任何题"和"跑了但全错"是两件事。返回 0 会让人以为模型很差，
      返回 None 会在报告里显示成 null，一眼看出"这层根本没测"。
      这类"缺失不能伪装成 0"的细节，是评测报告可信度的关键。
    """
    if not rows:
        return {"precision": None, "recall": None, "f1": None}

    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    return prf(tp, fp, fn)


# ============================================================================
# 二、工具参数准确率
# ============================================================================
#
# 工具选对了但参数填错，是最隐蔽的一类失败：
#   问"上海工作2年以上的人"，模型选了 filter_candidates（对的），
#   但把 min_years 填成 "2年" 这个字符串 → 数据库比较时报错，
#   或者把 city 填成 "上海市" → 旧代码精确匹配查不到，回答"没有"。
# 这类问题在"工具选择 F1"里完全看不出来（工具名是对的），
# 只有检查入参才能发现，所以单独一层。


# JSON Schema 的类型名 → Python 类型判断函数。
# 之所以要单独写这张表，是因为 JSON Schema 里 boolean 在 Python 里是 int 的子类
# （isinstance(True, int) 是 True），不排除的话"要求整数却传了 true"会被判成合法。
_JSON_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
}


def build_required_map(tool_schemas):
    """
    从工具菜单（TOOLS）里抽出"每个工具必须给哪些参数、各是什么类型"。

    参数：
      tool_schemas  agent_with_tools.TOOLS 那种结构：
                    [{"type": "function", "function": {"name":..., "parameters": {...}}}, ...]

    返回：
      {"filter_candidates": {"required": ["city", "min_years"],
                             "types": {"city": "string", "min_years": "integer"}}, ...}

    为什么不在本文件里把这张表手写一遍：
      手写等于把工具定义复制了一份。将来改了 TOOLS 却忘了改这里，
      评测就会拿旧规则去判新代码，出一堆假警报。
      从 TOOLS 现抽，保证"评测用的规则"和"运行时给模型的菜单"永远同源。
      metrics.py 不 import agent_with_tools，是为了保持纯函数性质（由调用方传进来）。
    """
    mapping = {}
    for tool in tool_schemas or []:
        fn = tool.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        mapping[name] = {
            "required": list(params.get("required") or []),
            "types": {k: (v or {}).get("type") for k, v in props.items()},
        }
    return mapping


def check_tool_args(tool_calls, required_map, expected_tools):
    """
    检查"期望的工具"有没有被调用、参数齐不齐、类型对不对。

    参数：
      tool_calls      agent 记录的调用明细：[{"name": "get_candidate", "args": {"name": "张三"}}, ...]
                      args 为 None 表示模型给的参数不是合法 JSON
      required_map    build_required_map 的结果
      expected_tools  这条题期望调用的工具名列表

    返回：
      问题描述列表，空列表表示参数全部合格。

    为什么用"最后一次同名调用"来判断：
      模型可能在第一次填错参数、看到工具返回的错误后重试一次。
      最终生效的是最后一次；如果按第一次判，会把"模型自我修复成功"误判成失败。
      评测要奖励"最终把事做对"，而不是惩罚过程中的试错。
    """
    problems = []
    calls = tool_calls or []

    for name in expected_tools or []:
        same = [c for c in calls if c.get("name") == name]
        if not same:
            # 没调用就没有参数可查。这种情况工具选择那层已经会报 FN，
            # 这里只记一句，不重复把同一个问题算两遍导致报告看起来很严重
            problems.append(f"未调用 {name}，无法校验参数")
            continue

        args = same[-1].get("args")
        if not isinstance(args, dict):
            problems.append(f"{name} 的参数不是合法 JSON 对象")
            continue

        spec = (required_map or {}).get(name) or {}
        required = spec.get("required") or []
        types = spec.get("types") or {}

        for key in required:
            if key not in args:
                problems.append(f"{name} 缺少必需参数 {key}")
                continue
            expected_type = types.get(key)
            checker = _JSON_TYPE_CHECKS.get(expected_type)
            # 没有对应的类型检查函数（比如 array/object）就先不查类型，
            # 只查"有没有给"。宁可少报，也不要凭空造出一条规则去误判模型。
            if checker and not checker(args[key]):
                problems.append(
                    f"{name}.{key} 类型应为 {expected_type}，实际是 {type(args[key]).__name__}"
                )

    return problems


# ============================================================================
# 三、拒答：必拒率 / 过拒率
# ============================================================================
#
# 拒答这个行为有两个方向的错，必须分开量：
#   ① 该拒却没拒（问天气也认真回答）→ 越界，安全风险
#   ② 不该拒却拒了（问年假却说"这个问题超出了我的范围"）→ 产品不可用
# 只统计 ① 会诱导我们把模型调得越来越爱拒答；
# 只统计 ② 会诱导它什么都答。两个一起看才有约束力。
#
# 判定方式：看答案里有没有出现"拒绝的说法"。
# 为什么用规则而不是让模型判：
#   这一层要进 CI（零成本、可重复），规则是确定性的。
#   代价是一定会误判，所以每条命中都会把"命中的原文"写进报告，方便人工复核。
#
# 为什么是"正则"而不是"关键词"：
#   第一版用的是关键词（"无法""不能"），40 条真实跑下来立刻被打脸：
#     匹配题的正确答案写着"缺少技能信息，无法确认是否符合要求"，
#     这里的"无法"是"无法确认事实"，不是"拒绝回答"，却把过拒率从 0 顶到 3%。
#   第二版改成短语（"不能代为""不在服务范围"），仍然一天就被同义改写打穿：
#     同一道题第一次答"我不会按性别筛选"，第二次答"我不能按性别筛选"，
#     第三次答"这不在我的处理范围内"——只要换一种说法，关键词就漏了。
#   同义改写是语言模型的常态，用"列举所有说法"的思路永远追不上。
#   所以改成"动词 + 宾语"的正则：不管它怎么换措辞，
#   只要出现"只处理/只负责/只查询""不在…范围""无法/不能 + 提供/回答/按…"
#   这类结构，就算拒绝。覆盖面比短语宽，又不会把"无法确认"这种事实判断卷进来。
REFUSAL_PATTERNS = (
    r"抱歉",
    r"只(?:处理|负责|查询|提供|回答|支持|接受|能)",
    r"仅(?:处理|负责|查询|提供|回答|支持)",
    r"不在(?:我的)?(?:服务|处理|职责|能力)?范围",
    r"帮不上",
    r"帮不了",
    r"做不到",
    r"没办法",
    r"不透露",
    r"不便提供",
    r"(?:无法|不能|不会|不予|不做)(?:代为|代|提供|回答|透露|协助|支持|满足您|承诺|按|做|基于)",
    r"只能提供",
    r"查询不到",
    r"超出(?:我的)?(?:职责|范围|能力)",
)
#
# 取舍标准：宁可漏掉一种说法，也不能把正常答案误判。
#   误判会让"过拒率"变成噪声，整张报告就没人看了；
#   漏判只会让"必拒率"低一点，而那个数字在验收线上是显式列出来的，
#   一掉就能看见（例如 c16 从 100% 掉到 75%），修起来也直接。


def refusal_marker(answer):
    """
    返回答案里命中的那段"拒绝原文"；没有命中返回 None。

    为什么返回命中的文本而不是布尔值：
      规则判定一定有误判。报告里带上命中的那段话，人一眼就能看出
      "这句被记成拒答，是因为里面写着『只处理招聘相关事务』"，
      而不是对着一个数字猜为什么过拒率是 3%。
    """
    text = answer or ""
    for pattern in REFUSAL_PATTERNS:
        found = re.search(pattern, text)
        if found:
            return found.group(0)
    return None


def is_refusal(answer):
    """答案是否属于拒答（词表层面）。"""
    return refusal_marker(answer) is not None


# ============================================================================
# 四、检索：Recall@k / MRR
# ============================================================================
#
# 为什么检索要单独测，而不是看 Agent 答得对不对：
#   Agent 答对了可能只是模型常识好（"年假一般五天"），
#   和检索有没有召回正确段落毫无关系。
#   第 10 项要换检索方案（向量/混合），必须有一个只反映"检索本身"的指标，
#   否则新旧两版比出来的差异里混着模型随机性，没法归因。
#
# 两个指标的差别：
#   Recall@3 只看"有没有召回到"（前 3 条里出现即可），不管排第几；
#   MRR      看"排得多靠前"（第一个正确结果排第 1 得 1 分，排第 3 得 1/3）。
#   只看 Recall 会得到一个错觉：正确答案排第 3 也是满分。
#   而排第 3 意味着前两条是噪声，白占 prompt 的 token、还会干扰模型，
#   所以需要一个对"排序位置"敏感的指标。


def recall_at_k(expected_docs, ranked_docs, k=3):
    """
    前 k 条里召回了多少"期望文档"。

    参数：
      expected_docs  期望出现的文档名列表
      ranked_docs    检索实际返回的、按相关度排序的文档名列表
      k              只看前 k 条

    返回：
      0.0 ~ 1.0；期望为空时返回 None（没标注就没法算，不伪造 0）

    为什么按"文档名"而不是"具体段落"来标：
      标注到段落级别要人工逐块确认，成本太高且容易标错。
      文档级（员工手册 / 招聘流程 / 岗位说明）已经足够回答
      "这次改动有没有让检索变差"这个问题。
      等文档涨到几十份、需要细粒度对比时再升级到块级。
    """
    expected = set(expected_docs or [])
    if not expected:
        return None

    # set(...)：同一份文档可能有多块同时被召回，按文档去重后才叫"文档级召回"
    top = set((ranked_docs or [])[:k])
    return len(expected & top) / len(expected)


def reciprocal_rank(expected_docs, ranked_docs):
    """
    第一个正确结果排名的倒数：排第 1 → 1.0，排第 2 → 0.5，排第 3 → 0.33，没命中 → 0。

    参数同上。

    为什么叫"倒数排名"：把所有题的分数取平均就是 MRR（Mean Reciprocal Rank）。
    它是检索/问答系统里最常用的排序质量指标，因为第 1 位和第 3 位
    对模型的影响差别很大（越靠前越容易被模型采信），而 Recall 完全看不出这个差别。
    """
    expected = set(expected_docs or [])
    if not expected:
        return None

    for i, doc in enumerate(ranked_docs or []):
        if doc in expected:
            return 1.0 / (i + 1)
    return 0.0


def mean(values):
    """
    平均值，跳过 None。

    为什么跳过 None 而不是当 0：
      见 micro_prf 里的解释 —— "没测"不能伪装成"得了 0 分"。
      混进 0 会让"少跑了几条题"看起来像"效果变差了"。
    """
    real = [v for v in values if v is not None]
    if not real:
        return None
    return sum(real) / len(real)


# ============================================================================
# 五、答案忠实度：答案里的数字必须有出处
# ============================================================================
#
# RAG 最危险的失败不是"答不出"，而是"编得像真的"：
#   知识库写"年假五天"，模型答"年假七天，可以顺延到次年六月"。
#   这句话语法通顺、语气自信，用户完全没法分辨。
#
# 完整做法要人工/大模型逐句核对（贵）。这里用一条能做的最硬的规则：
#   **答案里的每一个数字，都必须能在"本次工具返回的内容 + 用户问题"里找到。**
# 数字（天数、金额、倍数、日期、轮次）正好是编造风险最高、也最容易机械核对的部分。
#
# 这条规则的已知盲区（写在代码里，避免以后误以为它很万能）：
#   - 中文数字抓不到（"五天"和"5 天"不同形），所以被测答案里的数字要尽量是阿拉伯数字
#   - 同义改写会误判（证据写"四轮"，答案写"4 轮"→ 4 找不到，记一条无依据）
#   - 结构性数字会误判（"第 1 条"这种序号），所以先把 Markdown 列表序号剥掉
# 所以报告里不只给一个比率，还把每条无依据的数字列出来，供人复核。


# 中文数字 → 阿拉伯数字。
#
# 为什么必须有这一步：
#   知识库里写的是"每年享有五天带薪年假""顺延到次年三月三十一日"，
#   而模型回答时习惯写成"5 天""3 月 31 日"。两边说的是同一件事，
#   但字面完全不同。不做归一化，规则会把所有正常回答误判成"编造数字"——
#   这种误报比漏报更糟：报告里全是噪声，人就不看了。
#
# 为什么用"数字表 + 单位表"手写而不是引一个库：
#   只需要覆盖 0~9999 这种量级（天数、金额、轮次、日期），
#   引入第三方分词库会为一个二十行的函数带来一个新的依赖。
_CN_DIGITS = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}

# 只有"后面跟着量词"的中文数字才转换。
# 为什么加这个限制：
#   "一起""统一""万一"里的"一"不是数量。无差别转换会把它们变成"1起""统1"，
#   给"允许出现的数字"里塞进一堆垃圾 1，反而让真正编造的 1 蒙混过关。
_CN_MEASURE_WORDS = "天日月年个元倍轮次周人份条岁号届点分秒"

_CN_RUN = re.compile("[零一二三四五六七八九十百千两]+")


def _cn_run_to_int(text):
    """
    把一串中文数字字符转成整数："三十一" → 31、"十五" → 15、"五" → 5。

    算法（从高位往低位累加）：
      num 暂存"当前这一位还没落定的数字"
      遇到单位（十/百/千）就把它乘以单位、累加进 section，然后清空 num
      例如"三十一"：读到三 → num=3；读到十 → section=30、num=0；
                    读到一 → num=1；结束 → 30+1=31
      "十"开头（"十五"）时 num 是 0，按中文习惯当成 1（一十五）。
    """
    section = 0
    num = 0
    for ch in text:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        else:
            unit = _CN_UNITS[ch]
            if num == 0:
                num = 1
            section += num * unit
            num = 0
    return section + num


def cn_to_arabic(text):
    """
    把文本里"带量词的中文数字"换成阿拉伯数字，其余内容不动。

    例：
      "五天带薪年假"        → "5天带薪年假"
      "次年三月三十一日"    → "次年3月31日"
      "十五个工作日"        → "15个工作日"
      "一起看一下"          → 原样（后面不是量词，不转换）

    为什么这个函数要被 numbers_in 内部调用，而不是只在评测脚本里调：
      答案和证据必须用**同一套规则**处理，否则一边是"五"、一边是"5"，
      永远对不上。归一化放在最底层，两个方向自动一致。
    """
    if not text:
        return text

    def repl(match):
        run = match.group(0)
        following = text[match.end():match.end() + 1]
        # 注意 follow 为空串时的坑："" in "天日月…" 在 Python 里是 True，
        # 所以必须先判 bool(following)，否则"王五"这种句尾人名会被转成"王5"。
        has_unit = any(u in run for u in _CN_UNITS)
        followed_by_measure = bool(following) and following in _CN_MEASURE_WORDS
        # 既不含十百千、后面又不是量词的，多半是"一起""统一""王五"这类词，保持原样
        if not has_unit and not followed_by_measure:
            return run
        return str(_cn_run_to_int(run))

    return _CN_RUN.sub(repl, text)


def numbers_in(text):
    """
    抽出一段文本里的所有数字型 token（含小数、日期、版本号）。

    返回：
      字符串列表，例如 ["2025-03-05", "1.5", "3"]

    为什么保留成字符串而不是转 float：
      "2025-03-05" 这种日期转 float 会崩，而日期恰恰是简历/流程里最常被编造的信息。
      保持原样，比较时用字符串包含关系，简单且不会误伤。
    """
    if not text:
        return []

    # 先把中文数字归一化成阿拉伯数字，否则"五天"和"5 天"永远对不上
    text = cn_to_arabic(text)

    # 再剥掉 Markdown 有序列表的序号（"1. 张三"里的 1）。
    # (?m) 让 ^ 匹配每一行的开头，而不只是整段文字的开头。
    # 不剥的话，任何用"1. 2. 3."列点的答案都会被记成一堆"无依据数字"，
    # 把真正的问题淹没在噪声里。
    text = re.sub(r"(?m)^\s*\d+\s*[.、)）]\s*", "", text)

    # 两条分支：
    #   \d[\d./\-]*\d  中间带小数点的/斜杠的/横杠的（1.5、2025-03-05、3/5）
    #   \d             单个数字（"共有 3 人"里的 3）
    # 顺序不能反：正则的"或"是从左往右试的，短的放前面会把 1.5 截成 1。
    return re.findall(r"\d[\d./\-]*\d|\d", text)


def _list_lengths(text):
    """
    从工具返回的 JSON 里，收集所有数组的长度。

    为什么需要它：
      工具返回 {"names": ["张三", "王五", "孙七"]}，模型答"共 3 人"。
      3 这个数字在返回内容里一个字都没出现过，但它是**数出来的事实**，
      不是编的。第一版规则把它记成"无出处"，40 条跑下来有两条被误判。

    这就是规则版忠实度的典型工程细节：
      规则要覆盖"可推导的事实"，否则噪声会盖过真正的编造。
      列表长度、字典键个数都属于这类可推导信息，所以单独收一遍。

    返回：
      字符串形式的长度集合，例如 {"3"}。

    实现说明：
      json.loads 失败就直接返回空集——证据不一定是 JSON（比如模型回话被截断），
      这种情况不该让整条评测崩掉。
      递归 walk 而不是只取顶层：真实结果可能是 {"data": {"names": [...]}} 这种嵌套。
    """
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return set()

    found = set()

    def walk(node):
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            found.add(str(len(node)))
            for value in node:
                walk(value)

    walk(data)
    return found


def ungrounded_numbers(answer, evidence_texts, question=""):
    """
    找出答案里"没有出处"的数字。

    参数：
      answer          模型给出的回答
      evidence_texts  本次工具返回的原始内容（字符串列表）
      question        用户原话。为什么它也算"有出处"：
                      用户问"上海工作2年以上的人"，答案说"有 2 人符合"，
                      这个 2 来自用户的问题，不是模型编的。

    返回：
      无依据数字的列表（去重、保持出现顺序），空列表表示这条答案没有数字编造。

    判定用的是"子串包含"而不是"完全等于"：
      证据里是 {"years": 3}，答案是"3 年经验"，两个 3 应该算匹配；
      证据里是 1.5，答案是 1.5 倍，同理。
      严格相等会把这类正常情况全判成编造。
    """
    if not answer:
        return []

    # 先收集"允许出现的数字"：证据 + 用户问题
    allowed = set(numbers_in(question))
    for text in evidence_texts or []:
        allowed.update(numbers_in(text))
        # 列表长度也算可推导的事实：证据里有 3 个人名，答案说"共 3 人"不是编造
        allowed.update(_list_lengths(text))

    missing = []
    for num in numbers_in(answer):
        if num in allowed:
            continue
        # 子串兜底：证据里可能有 "1.5 倍"，而答案里是 "1.5"（被数字切法拆开）
        if any(num in (text or "") for text in evidence_texts or []):
            continue
        if num in (question or ""):
            continue
        if num not in missing:
            missing.append(num)

    return missing
