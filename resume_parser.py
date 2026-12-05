"""
简历解析：把 data/resume_texts/*.md 的"人写的简历"变成 candidates 表里的结构化字段。

================================ 为什么需要这一步 ================================

init_db.py 读的 data/resumes.json 是**人工整理好的金标**：
每个字段都摆得整整齐齐，直接 INSERT 就能用。

但真实招聘里拿到的是 PDF / Word / 招聘网站导出的简历，
格式五花八门（01 是 Markdown 表格、07 是「── 分区 ──」、09 是中英混排、
12 是「----」分隔线）。HR 不可能先手工整理成 JSON 再录入系统。

所以这一步要解决的是"半结构化文本 → 结构化字段"：
    简历原文 → 模型抽取（ask_json）→ 字段归一化 → 入库 / 落盘

================================ 为什么分两段做 ================================

① 模型抽取：读懂"每周可到岗：4 天（周一…）"到底是哪个字段。
   这是语言理解，只有模型能做。

② 字段归一化 + 校验：把"本科/学士/学士学位"统一成"本科"，
   把"上海市浦东新区"压成"上海"，把"每周可到岗 4 天"里的 4 抠出来。
   这是规则，必须由代码做。

为什么不全都交给模型：
  抽取结果直接入库，等于让模型决定数据库里存什么。同一份简历今天写
  "上海市"、明天写"上海"，下游 WHERE city = '上海' 就查不到人，
  而且没有任何报错——这种"脏数据"比解析失败难发现得多。
  规则层是幂等的：同样的模型输出永远得到同样的入库值，能被 pytest 覆盖。
  这和匹配评分卡"硬条件走规则、软条件走模型"是同一个思路。

================================ 三个入口 ================================

  parse_resume(path)     解析一份（测试用 mock 替换 ask_json，不花钱）
  parse_all()            批量解析整个目录
  main()                 命令行：默认解析 + 对比报告，--apply 才写库

为什么默认不写库：
  解析是"读"，入库是"写"，写错会覆盖线上数据。
  先出报告让人看一眼解析准不准，确认没问题再 --apply，是最小风险的顺序。
"""

import argparse
import datetime
import json
import re
import sys
from pathlib import Path

from psycopg.types.json import Jsonb

import agent_with_tools as agent  # 复用 ask_json：一次"只要 JSON"的模型调用
import db

BASE = Path(__file__).parent
RESUME_DIR = BASE / "data" / "resume_texts"
GOLD_FILE = BASE / "data" / "resumes.json"
OUT_FILE = BASE / "data" / "resumes_parsed.json"

# 抽取提示词。
# 写法上有三个刻意的约束，都是为了压住模型的"自由发挥"：
#   ① 字段表逐项写清类型和取值范围（例如 degree 只能是四个值），
#      否则模型会把"学士"原样塞进数据库，下游的学历比较就炸了；
#   ② 明确写"原文没有就填 null，不要推测"——简历解析最危险的错误不是漏字段，
#      而是模型"合理推断"出一个不存在的毕业年份；
#   ③ experiences/projects 的 desc 要求逐字摘抄，
#      因为它会被 match_candidate_to_jd 当成"简历原文证据"引用给 HR。
EXTRACT_PROMPT = """你是简历信息抽取器。只输出 JSON，不要任何解释文字。

按下面的字段表抽取信息：

- name: 姓名（字符串）
- city: 现在所在城市，只填城市名，不要区县。例如"上海市浦东新区"→"上海"，"北京市海淀区"→"北京"
- degree: 最高学历，只能是 大专 / 本科 / 硕士 / 博士 之一
- school: 最高学历对应的学校全称
- major: 最高学历对应的专业
- graduation_year: 最高学历的毕业年份（四位整数，例如 2027）
- years: 工作年限（整数年，只算正式工作，实习不计；在校生和应届生填 0）
  在职简历一定要算：用工作经历的起止时间，把"至今"换成今天，按整年向下取整。
  即使原文没写"X 年经验"也要算出来，不要填 0。
- job_status: 求职状态，只能是 在校 / 应届 / 在职 之一
  判断依据是毕业时间而不是简历里写的字：还没毕业→在校；
  已经毕业且没有正式全职工作→应届；有正式全职工作→在职。
- expected_role: 求职意向或应聘岗位（原文照抄）
  原文没写这一项时，按专业、技能和实习安排判断最合适的岗位方向，例如"AI 应用开发实习生"
- available_days: 每周可到岗天数（整数；社招简历没有这项就填 null）
- available_months: 可连续实习月数（整数；社招简历没有这项就填 null）
- skills: 技术技能名称数组，例如 ["Python", "SQL", "FastAPI"]；不要带"熟练""了解"这类程度词
- profile.experiences: 工作/实习经历数组，每项 {"company", "title", "start", "end", "desc"}
    start/end 保持原文写法（如 "2026.07"、"至今"），desc 摘抄 1-2 句主要工作内容
- profile.projects: 项目经历数组，每项 {"name", "role", "desc"}
- profile.self_intro: 自我评价原文（超过 100 字就截断）
- profile.expected_salary: 期望薪资原文（没有就 null）
- applied_at: 投递日期，格式 YYYY-MM-DD；原文没写就 null
- source: 投递渠道（如"校招官网""员工内推""BOSS 直聘"）；原文没写就 null

规则：
1. 原文里没有的信息一律填 null，绝对不要推测或编造。
   唯一例外是 expected_role：简历没写求职意向时，按专业 + 技能 + 实习安排给出最接近的岗位方向。
2. 数字字段只填数字，不要带单位。
3. 日期原文是 "2023/09–2027/06" 这种写法时，start/end 保持 "2023.09" "2027.06" 的统一样式。
"""

# 学历别名 → 标准值。
# 为什么要归一化：DEGREE_RANK 只认"大专/本科/硕士/博士"这几个标准词，
# 简历里写成"学士学位""硕士研究生"时不归一化，匹配评分卡会判"学历不可核验"→ 直接不通过。
# 键的顺序有讲究：必须先匹配"博士"再匹配"士"，否则"博士研究生"会被"研究生"抢先命中成硕士。
DEGREE_ALIASES = [
    ("博士", "博士"),
    ("硕士", "硕士"),
    ("研究生", "硕士"),
    ("本科", "本科"),
    ("学士", "本科"),
    ("大专", "大专"),
    ("专科", "大专"),
    ("高职", "大专"),
]

# 求职状态别名 → 标准值（和 jd_specs.json 里要求在校生的判断保持一致）。
STATUS_ALIASES = [
    ("在校", "在校"),
    ("在读", "在校"),
    ("应届", "应届"),
    ("在职", "在职"),
    ("离职", "在职"),
    ("待业", "在职"),
]

# 技能名的分隔符。模型偶尔会把一个字符串"Python、SQL"塞进数组，
# 这里再拆一次，避免技能列表里出现"Python、SQL"这种整串。
SKILL_SPLIT = re.compile(r"[、,，/;；|]+")


def norm_degree(value):
    """学历归一化：'学士学位' → '本科'；认不出来返回 None（宁可空着，也不要猜）。"""
    if not value:
        return None
    text = str(value)
    for alias, standard in DEGREE_ALIASES:
        if alias in text:
            return standard
    return None


def norm_status(value, graduation_year=None, today=None):
    """
    求职状态归一化：'在校生，2027 年 6 月毕业' → '在校'。

    为什么还要看毕业年份：
      简历是人写的，经常毕业了还写着"在校"（沈亦舟 2026.06 毕业，
      现在是 2026 年 12 月，早就是应届生了）。
      而 job_status 会进硬条件判断（实习岗要求在校生），
      留着"在校"会让一个已经毕业的人通过在校身份这一关，属于实质性误判。

    规则：毕业年份已经过了（<= 今年）就按"应届"算。
      只看年份不看月份，是因为很多简历只写年份，精确到月反而更容易错。
    """
    status = None
    if value:
        text = str(value)
        for alias, standard in STATUS_ALIASES:
            if alias in text:
                status = standard
                break

    if status == "在校" and graduation_year:
        year = (today or datetime.date.today()).year
        if graduation_year <= year:
            return "应届"
    return status


def _parse_month(text):
    """'2026.07' / '2023/09' / '2020-07' → (2026, 7)；认不出来返回 None。"""
    if not text:
        return None
    match = re.search(r"(\d{4})\D{0,2}(\d{1,2})", str(text))
    if not match:
        return None
    month = int(match.group(2))
    return (int(match.group(1)), month if 1 <= month <= 12 else 1)


def _is_current(text):
    """这段经历是不是"还在做"：'至今' / 'present' 这类写法。"""
    return bool(text) and bool(re.search(r"至今|现在|目前|present|current|now", str(text), re.I))


def estimate_years(experiences, today=None):
    """
    按经历的起止时间估算工作年限（所有经历月数相加后向下取整）。

    什么时候用：在职候选人的年限一律用它复核一遍（normalize_record 里取 max）。
      简历里没写"X 年经验"时，模型倾向于照抄"没写"；写了时它的年份算术也不稳。
      年限是后端岗的硬条件（3 年以上），少算 1 年就可能漏掉一个合格候选人，
      所以这里补一层确定性的计算，而不是再赌一次模型的判断。
    """
    today = today or datetime.date.today()
    months = 0
    for item in experiences or []:
        if not isinstance(item, dict):
            continue
        start = _parse_month(item.get("start"))
        end = _parse_month(item.get("end"))
        if end is None and _is_current(item.get("end")):
            end = (today.year, today.month)
        # end > start 的比较用的是元组：先比年、再比月，字典序正好等价于时间先后
        if start and end and end > start:
            months += (end[0] - start[0]) * 12 + (end[1] - start[1])
    return months // 12


def norm_city(value):
    """
    城市归一化：'上海市浦东新区' → '上海'，'上海（徐汇区）' → '上海'。

    为什么不直接把模型给的字符串存进库：
      candidates.city 是 filter_candidates / list_candidates_by_city 的等值查询条件，
      "上海市"和"上海"在数据库里是两个不同的值。不归一化，就会出现
      "明明有 6 个上海候选人，按上海筛只出来 4 个"这种静默错误。
    """
    if not value:
        return None

    text = str(value).strip()
    # 先砍掉括号里的区县补充说明：上海（徐汇区）
    text = re.split(r"[（(]", text)[0].strip()
    if not text:
        return None

    # 再找"XX市"：北京市海淀区 → 北京市 → 北京
    match = re.search(r"([\u4e00-\u9fa5]{2,6}?)市", text)
    if match:
        return match.group(1)

    # 没有"市"字：可能本来就是"杭州"，也可能带上了"区/县"
    text = re.split(r"[区县]", text)[0]
    return text.strip() or None


def norm_int(value, default=None):
    """
    数字归一化：4 / '4' / '每周 4 天' → 4；空值或没有数字 → default。

    为什么允许从字符串里抠数字：
      模型大多数时候会听话返回整数，但只要提示词里某处让它"照抄原文"，
      它就可能返回"每周可到岗 4 天"。入库前统一抠一次，比在 SQL 里
      对 TEXT 列做正则强得多。
    """
    if value is None or value == "" or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else default


def norm_skills(value):
    """
    技能归一化：去重、去程度词、去空值。

    为什么去重：模型经常把"Python（熟练）"和"Python"各列一次，
    存进 TEXT[] 后，"会 Python 的人"这种查询本身不受影响，
    但展示给 HR 的技能列表会出现重复项，看着很不专业。
    """
    if not value:
        return []

    items = [value] if isinstance(value, str) else list(value)
    skills = []
    for item in items:
        # 每一项都再按分隔符拆一次：模型偶尔会把"SQL、Git"当成一个元素塞进数组
        for piece in SKILL_SPLIT.split(str(item)):
            # 去掉"（熟练）""（了解）"这类补充说明，只留技能名
            name = re.sub(r"[（(].*?[）)]", "", piece).strip()
            if name and name not in skills:
                skills.append(name)
    return skills


def _text(value):
    """把任意值变成去空白的字符串或 None；用来统一 desc/title 这类展示字段。"""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def norm_profile(raw):
    """
    profile 归一化：只保留 candidates.profile 里约定的四类内容。

    为什么要挑字段而不是原样存：
      profile 是 JSONB，什么都往里塞也能存。但它的下游是 match_candidate_to_jd
      的证据摘抄——多塞进去的"性别/政治面貌"只会占 token，还会让
      "证据必须能在简历里找到"的校验更难做。
    """
    raw = raw if isinstance(raw, dict) else {}

    experiences = []
    for item in raw.get("experiences") or []:
        if not isinstance(item, dict):
            continue
        experiences.append({
            "company": _text(item.get("company")),
            "title": _text(item.get("title")),
            "start": _text(item.get("start")),
            "end": _text(item.get("end")),
            "desc": _text(item.get("desc")),
        })

    projects = []
    for item in raw.get("projects") or []:
        if not isinstance(item, dict):
            continue
        projects.append({
            "name": _text(item.get("name")),
            "role": _text(item.get("role")),
            "desc": _text(item.get("desc")),
        })

    return {
        "experiences": experiences,
        "projects": projects,
        "self_intro": _text(raw.get("self_intro")),
        "expected_salary": _text(raw.get("expected_salary")),
    }


def normalize_record(raw, resume_file, fallback_name=None):
    """
    把模型返回的原始 JSON 变成 candidates 表能直接用的记录。

    raw:          模型输出的 dict（字段可能缺失、类型可能不对）
    resume_file:  相对 data/ 的路径，写进返回值便于追溯"这条数据来自哪份简历"
    fallback_name: 从文件名里取的名字，模型没抽出姓名时兜底

    返回的 dict 键和 init_db.py 的 INSERT 列一一对应；
    唯一例外是 error：解析失败时带着原因，调用方据此跳过入库。
    """
    raw = raw if isinstance(raw, dict) else {}

    graduation_year = norm_int(raw.get("graduation_year"))
    profile = norm_profile(raw.get("profile"))
    status = norm_status(raw.get("job_status"), graduation_year)
    years = norm_int(raw.get("years"), 0)

    # 在职候选人的年限用"经历起止时间"再算一遍，取两者较大值。
    # 为什么不让模型说了算：模型的年份算术很不稳（同一份简历两次分别给 3 和 2，
    # 实际是 2023.07 到 2026.12，3 年 5 个月）。年限是后端岗的硬条件（3 年以上），
    # 少算 1 年就可能把一个合格的人判成不合格。经历上的日期是简历原文，
    # 按它算出来的数可复现，也更接近 HR 的算法。
    # 取 max 而不是直接替换：经历列表可能只写了最近一段，模型综合全文给的数更大时不能丢。
    if status == "在职":
        years = max(years, estimate_years(profile["experiences"]))

    record = {
        "name": _text(raw.get("name")) or _text(fallback_name),
        "city": norm_city(raw.get("city")),
        "degree": norm_degree(raw.get("degree")),
        "school": _text(raw.get("school")),
        "major": _text(raw.get("major")),
        "graduation_year": graduation_year,
        # 年限/天数/月数缺失时用 0 而不是 None：
        # candidates 表的 years 是 NOT NULL DEFAULT 0，
        # 而"没有实习安排"的社招简历，天数/月数在评分卡里本来就该按 0 处理。
        "years": years,
        "job_status": status,
        "expected_role": _text(raw.get("expected_role")),
        "available_days": norm_int(raw.get("available_days"), 0),
        "available_months": norm_int(raw.get("available_months"), 0),
        "skills": norm_skills(raw.get("skills")),
        "profile": profile,
        "applied_at": _text(raw.get("applied_at")),
        "source": _text(raw.get("source")),
        "resume_file": resume_file,
    }

    # 姓名和城市是后续所有查询的入口（get_candidate 按姓名查、
    # filter_candidates 按城市筛），缺任何一个这条记录都没有使用价值。
    missing = [key for key in ("name", "city") if not record[key]]
    if missing:
        record["error"] = "缺少关键字段：" + "、".join(missing)
    return record


def _name_from_filename(path):
    """'01_陈嘉禾.md' → '陈嘉禾'；文件名不符合约定时退化成整个 stem。"""
    stem = Path(path).stem
    return stem.split("_", 1)[1] if "_" in stem else stem


def _resume_file(path):
    """
    简历文件相对 data/ 的路径，写进记录里当"出处"。

    为什么不全用绝对路径：绝对路径会带用户自己的目录结构（E:\\...\\），
    换台机器就失效。用相对路径既能定位文件，也不会泄露本机路径。

    为什么套 try：测试会把简历写到临时目录（不一定是 data/ 的子目录），
    relative_to 对不在同一棵树下的路径会抛 ValueError。
    测试用的临时文件就退回文件名，生产路径仍是相对路径。
    """
    try:
        return str(Path(path).relative_to(BASE / "data")).replace("\\", "/")
    except ValueError:
        return Path(path).name


def parse_resume(path, ask=agent.ask_json):
    """
    解析单份简历文本。

    ask 参数是为了测试：默认用 agent.ask_json，
    pytest 里传一个返回假 JSON / 直接抛异常的假函数，
    就能验证归一化和失败降级，而不用真的调模型花钱。
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")

    try:
        raw = ask([
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": text},
        ])
    except Exception as exc:
        # 不在这里重试：批量解析 12 份时，某一份失败最合理的处理是
        # "记下这份失败，继续解析下一份"，而不是让整批卡在同一份简历上。
        # 所以把异常收成 error 字段，由调用方决定跳过还是终止。
        return {
            "resume_file": _resume_file(path),
            "name": _name_from_filename(path),
            "error": f"模型解析失败：{exc}",
        }

    return normalize_record(
        raw,
        resume_file=_resume_file(path),
        fallback_name=_name_from_filename(path),
    )


def parse_all(ask=agent.ask_json):
    """解析整个目录，返回 (成功记录列表, 失败记录列表)。"""
    ok, failed = [], []
    for path in sorted(RESUME_DIR.glob("*.md")):
        record = parse_resume(path, ask=ask)
        (failed if record.get("error") else ok).append(record)
        print(f"  {'✗' if record.get('error') else '✓'} {path.name}")
    return ok, failed


# ============================================================================
# 与金标对比：解析得准不准，要有数字，不能靠"看着差不多"
# ============================================================================
#
# 金标 data/resumes.json 是人手工整理的，正好可以当"标准答案"。
# 但有三类字段不能按"字面相等"比：
#   skills        金标是人工挑的核心技能，模型可能多列几个（Git、Linux），
#                 多列不算错，**漏掉金标的技能**才算错 → 用"金标覆盖率"衡量
#   years         简历里"4 年后端"和按起止时间算出的 3.4 年都对，
#                 人工标注本身有 ±1 的模糊空间 → 容差 1 年
#   expected_role 金标写"数据分析 / AI 应用开发实习生"，简历原文可能只写"AI 应用开发实习生"
#                 → 互相包含就算对
#
# applied_at / source 不参与打分：12 份简历里只有 01 号写了投递渠道，
# 其余 11 份正文里根本没有这两个信息。拿"模型抽不出来"当解析错误，
# 只会让准确率看起来很差，却说明不了任何问题。

COMPARE_FIELDS = [
    "name", "city", "degree", "school", "major", "graduation_year",
    "years", "job_status", "expected_role", "available_days",
    "available_months", "skills",
]

# 金标技能被覆盖到这个比例就算过。
# 0.7 而不是 1.0：金标里"REST API""大模型 API"这类复合写法，
# 模型常常拆成"REST""大模型"两条，意思没丢，但字面对不上。
SKILL_COVERAGE = 0.7

# 同一项技能的不同写法。
# 为什么需要：顾清越的简历是英文的，模型抽出来的是 "LLM API integration""pgvector"，
# 金标写的是"大模型 API""向量数据库"。意思完全一样，字面却一个字都对不上。
# 比较时把它们归到同一组，比"逼模型输出中文"更合理——
# 解析要忠于原文，归一化是同义词问题，该在比较这一层解决。
SKILL_GROUPS = [
    {"向量数据库", "vectordatabase", "vectorstore", "pgvector", "faiss"},
    {"大模型api", "llmapi", "llmapiintegration", "大模型接口", "chatcompletions"},
    {"rag", "检索增强", "retrievalaugmentedgeneration"},
]


def _skill_key(name):
    """
    技能名 → 比较用的 key：去符号、转小写，同义词映射成同一个组号。

    组号用 "group0""group1" 这种字符串，是为了和普通技能名一样能直接放进集合比较。
    """
    key = re.sub(r"[^0-9a-z\u4e00-\u9fa5]", "", str(name).lower())
    for index, group in enumerate(SKILL_GROUPS):
        if key in group:
            return f"group{index}"
    return key


def _norm_text(value):
    """比较用的文本归一化：去空白、去常见分隔符、转小写。"""
    if value is None:
        return ""
    return re.sub(r"[\s/、,，·|]+", "", str(value)).lower()


def _same_value(field, got, want):
    """
    单个字段是否"算对"。返回 (是否通过, 说明文字)。

    说明文字只在没通过时非空——报告里只列有问题的项，一眼能看出改哪里。
    """
    if field == "skills":
        want_skills = [s for s in (want or [])]
        if not want_skills:
            return True, ""
        got_keys = {_skill_key(s) for s in (got or [])}
        hit = sum(
            1 for w in want_skills
            # 双向包含：金标"REST API"，模型给"REST"，也算覆盖到
            if any(
                _skill_key(w) == g or _skill_key(w) in g or g in _skill_key(w)
                for g in got_keys
            )
        )
        coverage = hit / len(want_skills)
        if coverage >= SKILL_COVERAGE:
            return True, ""
        return False, f"技能覆盖率 {coverage:.0%}（金标 {len(want_skills)} 项，命中 {hit} 项）"

    if field == "years":
        got_v, want_v = norm_int(got, 0), norm_int(want, 0)
        # 容差 1 年：简历上"4 年经验"和按月份算的 3.4 年，人工标注会四舍五入
        if abs(got_v - want_v) <= 1:
            return True, ""
        return False, f"解析 {got_v} 年 / 金标 {want_v} 年"

    if field == "expected_role":
        got_s, want_s = _norm_text(got), _norm_text(want)
        if got_s and want_s and (got_s in want_s or want_s in got_s):
            return True, ""
        return False, f"解析 {got!r} / 金标 {want!r}"

    if field in ("graduation_year", "available_days", "available_months"):
        got_v, want_v = norm_int(got), norm_int(want)
        if got_v == want_v:
            return True, ""
        return False, f"解析 {got_v} / 金标 {want_v}"

    if field == "degree":
        if norm_degree(got) == norm_degree(want):
            return True, ""
        return False, f"解析 {got!r} / 金标 {want!r}"

    if _norm_text(got) == _norm_text(want):
        return True, ""
    return False, f"解析 {got!r} / 金标 {want!r}"


def compare_with_gold(records, gold=None):
    """
    逐人逐字段对比，返回可以直接打印的报告 dict。

    报告结构：
      rows           每人一行：解析出的字段数 / 对的字段数 / 不一致明细
      field_accuracy 每个字段的准确率（找出"哪个字段总抽错"）
      accuracy       总体字段准确率
    """
    if gold is None:
        gold = json.loads(GOLD_FILE.read_text(encoding="utf-8"))
    gold_by_name = {r["name"]: r for r in gold}

    rows = []
    field_hit = {f: 0 for f in COMPARE_FIELDS}
    field_total = {f: 0 for f in COMPARE_FIELDS}
    total_hit = total_fields = 0

    for record in records:
        if record.get("error"):
            rows.append({"name": record["name"], "error": record["error"]})
            continue

        want = gold_by_name.get(record["name"])
        if want is None:
            rows.append({"name": record["name"], "error": "金标里没有这个人"})
            continue

        mismatches = []
        for field in COMPARE_FIELDS:
            ok, note = _same_value(field, record.get(field), want.get(field))
            field_total[field] += 1
            total_fields += 1
            if ok:
                field_hit[field] += 1
                total_hit += 1
            else:
                mismatches.append({"field": field, "note": note})

        rows.append({
            "name": record["name"],
            "hit": len(COMPARE_FIELDS) - len(mismatches),
            "total": len(COMPARE_FIELDS),
            "mismatches": mismatches,
        })

    return {
        "rows": rows,
        "field_accuracy": {
            f: (field_hit[f] / field_total[f] if field_total[f] else None)
            for f in COMPARE_FIELDS
        },
        "accuracy": (total_hit / total_fields) if total_fields else 0.0,
    }


def print_report(report):
    """把报告打印成一张能直接读的表。"""
    print("\n解析结果 vs 金标：")
    for row in report["rows"]:
        if row.get("error"):
            print(f"  {row['name']:<5} 解析失败：{row['error']}")
            continue
        detail = "；".join(f"{m['field']}({m['note']})" for m in row["mismatches"])
        print(f"  {row['name']:<5} {row['hit']}/{row['total']}  {detail or '全部一致'}")

    print("\n各字段准确率：")
    for field, acc in report["field_accuracy"].items():
        if acc is not None:
            print(f"  {field:<16} {acc:.0%}")
    print(f"\n总体字段准确率：{report['accuracy']:.1%}")


# ============================================================================
# 入库
# ============================================================================
#
# 用 ON CONFLICT (name) DO UPDATE 而不是 DELETE + INSERT：
#   候选人可能在解析期间被 HR 改过状态（比如"已约面"）。
#   整表清空再灌一遍会把这类人工修改冲掉。
#   按姓名冲突更新，只覆盖"简历里能解析出来"的字段，是更安全的写法。
#
# 注意：没有重新建表。表结构以 init_db.py 为准——
#   两个脚本各自建表，迟早会出现"字段对不上"的问题。
#
# 为什么要 COALESCE(EXCLUDED.x, candidates.x)：
#   解析结果里"没抽到"的字段是 NULL。直接覆盖会把数据库里已有的值擦成空，
#   而这次解析没抽到，不代表之前人工录入的值是错的。
#   典型例子是 applied_at / source：12 份简历里只有 01 号正文写了投递渠道，
#   直接覆盖会让另外 11 个人的投递时间和渠道全部丢失。
UPSERT_SQL = """
INSERT INTO candidates (
    name, city, degree, school, major, graduation_year, years,
    job_status, expected_role, available_days, available_months,
    skills, profile, applied_at, source
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (name) DO UPDATE SET
    city = EXCLUDED.city,
    degree = EXCLUDED.degree,
    school = COALESCE(EXCLUDED.school, candidates.school),
    major = COALESCE(EXCLUDED.major, candidates.major),
    graduation_year = COALESCE(EXCLUDED.graduation_year, candidates.graduation_year),
    years = EXCLUDED.years,
    job_status = COALESCE(EXCLUDED.job_status, candidates.job_status),
    expected_role = COALESCE(EXCLUDED.expected_role, candidates.expected_role),
    available_days = EXCLUDED.available_days,
    available_months = EXCLUDED.available_months,
    skills = EXCLUDED.skills,
    profile = EXCLUDED.profile,
    applied_at = COALESCE(EXCLUDED.applied_at, candidates.applied_at),
    source = COALESCE(EXCLUDED.source, candidates.source)
"""


def apply_records(records):
    """把解析结果写进 candidates 表，返回写成功的条数。"""
    written = 0
    for r in records:
        if r.get("error"):
            continue
        db.execute(
            UPSERT_SQL,
            (
                r["name"], r["city"], r["degree"], r["school"], r["major"],
                r["graduation_year"], r["years"], r["job_status"],
                r["expected_role"], r["available_days"], r["available_months"],
                r["skills"], Jsonb(r["profile"]), r["applied_at"], r["source"],
            ),
        )
        written += 1
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description="简历解析：文本 → 结构化字段")
    parser.add_argument("--file", help="只解析某一份，例如 01_陈嘉禾.md")
    parser.add_argument("--apply", action="store_true", help="解析后写入 candidates 表")
    parser.add_argument("--no-gold", action="store_true", help="不加载金标（解析的是新简历时用）")
    args = parser.parse_args(argv)

    if args.file:
        records = [parse_resume(RESUME_DIR / args.file)]
        failed = [r for r in records if r.get("error")]
        ok = [r for r in records if not r.get("error")]
    else:
        ok, failed = parse_all()

    # 落盘：解析结果要能被人打开检查，也要能被别的脚本（比如批量筛简历）复用，
    # 所以写文件而不是只留在内存里。
    OUT_FILE.write_text(
        json.dumps(ok + failed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n已写入 {OUT_FILE.relative_to(BASE)}（{len(ok)} 条成功，{len(failed)} 条失败）")

    if not args.no_gold and ok:
        print_report(compare_with_gold(ok))

    if args.apply:
        if failed:
            print("\n有解析失败的简历，已跳过；其余照常入库。")
        print(f"已写入 candidates 表：{apply_records(ok)} 条")

    # 退出码：有任何一份失败就返回 1，方便 CI / 定时任务发现问题。
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
