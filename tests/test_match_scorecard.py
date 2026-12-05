"""
匹配评分卡的测试。

为什么这个文件值得单独存在：
  第 7 项把"匹配判断"拆成了两半——硬条件走规则、软条件走模型。
  硬条件那一半是**纯函数**，不查库、不调接口，所以可以被 pytest 完整覆盖；
  软条件那一半要真调模型，只能放进 evals/run_eval.py 花钱跑。
  这里守的是最容易悄悄错的那一半：阈值比错了、岗位串了、分数算错权重。

所有用例都只读 data/ 下的本地文件（resumes.json / jd_specs.json / jd.txt），
不连 Postgres，所以能进 CI。
"""

import json
from pathlib import Path

import pytest

import agent_with_tools
from agent_with_tools import (
    JD_FILES,
    check_hard_conditions,
    load_jd_spec,
    match_candidate_to_jd,
    score_soft_conditions,
)

BASE = Path(__file__).resolve().parent.parent
RESUMES = json.loads((BASE / "data" / "resumes.json").read_text(encoding="utf-8"))


def candidate(name):
    """按姓名从真实数据里取一个人，避免测试里手抄字段抄出不一致。"""
    return next(r for r in RESUMES if r["name"] == name)


# ============================================================================
# 一、规格文件本身
# ============================================================================


def test_spec_covers_every_job():
    """
    有 JD 文本的岗位，必须有结构化规则。

    为什么这条要单独测：
      JD_FILES 和 jd_specs.json 是两份手写的配置。新增一个岗位时只加了 .txt、
      忘了加 JSON，代码要到线上第一次匹配才报错。这条断言把这个错误提前到 pytest。
    """
    for job in JD_FILES:
        spec = load_jd_spec(job)
        assert spec["hard"]["degree_min"], f"{job} 缺学历门槛"
        assert spec["soft"], f"{job} 缺软条件评分项"


def test_spec_soft_items_are_well_formed():
    """
    评分项必须能被代码机械地拼回总分。

    三个字段缺一不可：
      key    —— 模型回 JSON 时用来对号入座（中文 label 改个字就对不上了）
      label  —— 给人看的名字
      weight —— 加权用，必须 > 0，否则某一项等于白评
    """
    for job in JD_FILES:
        keys = [item["key"] for item in load_jd_spec(job)["soft"]]
        assert len(keys) == len(set(keys)), f"{job} 的评分 key 有重复"
        for item in load_jd_spec(job)["soft"]:
            assert item["label"]
            assert item["weight"] > 0


def test_load_jd_spec_rejects_unknown_job():
    """和 load_jd 一致：不认识的岗位要报错并列出可选值，不许静默回退。"""
    with pytest.raises(ValueError) as exc:
        load_jd_spec("frontend")

    assert "ai_intern" in str(exc.value)
    assert "backend" in str(exc.value)


# ============================================================================
# 二、硬条件规则
# ============================================================================


def check_map(name, job):
    """把 [{'item': ...}] 转成 {item: 是否通过}，断言时更好读。"""
    checks = check_hard_conditions(candidate(name), load_jd_spec(job))
    return {c["item"]: c["pass"] for c in checks}


def test_ai_intern_all_hard_conditions_pass():
    """陈嘉禾：本科 / 计算机 / 上海 / 每周 4 天 / 6 个月 / 2027 届在校 —— 全过。"""
    result = check_map("陈嘉禾", "ai_intern")

    assert result and all(result.values()), result


def test_ai_intern_rejects_schedule():
    """
    周雨桐：学历城市专业都满足，但每周 3 天（<4）、可实习 4 个月（<6）。

    这条专门守"只看学历城市"的偷懒实现：那样会把她判成符合。
    """
    result = check_map("周雨桐", "ai_intern")

    assert result["每周到岗"] is False
    assert result["实习时长"] is False
    # 其余条件仍然是通过的，说明是"局部不合格"而不是整体误判
    assert result["学历"] and result["城市"] and result["在校身份"]


def test_ai_intern_rejects_graduate():
    """江砚白 2023 年毕业、已工作 4 年：不是在校生，实习岗硬条件不通过。"""
    result = check_map("江砚白", "ai_intern")

    assert result["在校身份"] is False
    assert result["每周到岗"] is False


def test_backend_accepts_experienced_developer():
    """同一个江砚白，换到后端社招岗：本科 + 4 年 + 上海，三条硬条件全过。"""
    result = check_map("江砚白", "backend")

    assert result and all(result.values()), result


def test_backend_rejects_three_failures():
    """
    许明轩：大专、2 年、深圳。
    三条硬条件全不满足，要一条不漏地报出来（HR 需要知道全部差距，不是只看到第一条）。
    """
    result = check_map("许明轩", "backend")

    assert result["学历"] is False
    assert result["工作年限"] is False
    assert result["城市"] is False


def test_missing_major_is_not_a_veto():
    """
    专业没填 → 不否决，但要留一句"需人工确认"。

    为什么和学历的处理相反：
      JD 只写"相关专业"，没有封闭清单，机械判断本就不可靠；
      而学历是有序数值，没法核验就不该替 HR 放行。
    """
    data = candidate("陈嘉禾")
    data = {**data, "major": None}

    checks = check_hard_conditions(data, load_jd_spec("ai_intern"))
    major = next(c for c in checks if c["item"] == "专业")

    assert major["pass"] is True
    assert "人工确认" in major["note"]


def test_missing_degree_is_a_veto():
    """学历缺失或写法不认识 → 不通过（硬门槛不能靠猜）。"""
    data = {**candidate("陈嘉禾"), "degree": "MBA 研修班"}

    checks = check_hard_conditions(data, load_jd_spec("ai_intern"))
    degree = next(c for c in checks if c["item"] == "学历")

    assert degree["pass"] is False
    assert "可核验" in degree["note"]


def test_city_variants_match():
    """简历写"上海市"、JD 写"上海"，也要算同一个城市（复用 _city_variants 的写法兼容）。"""
    data = {**candidate("陈嘉禾"), "city": "上海市"}

    checks = check_hard_conditions(data, load_jd_spec("ai_intern"))
    city = next(c for c in checks if c["item"] == "城市")

    assert city["pass"] is True


# ============================================================================
# 三、软条件评分
# ============================================================================


@pytest.fixture
def fake_soft_response(monkeypatch):
    """
    把模型调用换成一段固定 JSON。

    为什么要喂假数据而不是真调：
      软评分的结果本来就带随机性（同一份简历每次分数会飘）。
      测试要验的是"拿到模型输出之后，加权、截断、证据校验对不对"，
      这部分是确定的；真实模型表现由 evals 去测。
    """
    answer = {
        "items": [
            {"key": "python", "score": 90, "evidence": "熟练使用 Python 处理数据"},
            # 这句是简历原文，应该被校验为 verified=True
            {"key": "http_api", "score": 80, "evidence": "能独立读接口文档"},
            {"key": "llm_api", "score": 70, "evidence": "接入过大模型 API"},
            {"key": "sql", "score": 60, "evidence": "会写 SQL"},
            # 故意给 120，验证分数会被夹到 100
            {"key": "git", "score": 120, "evidence": "用 Git 管理代码"},
        ],
        "missing": ["Docker"],
        "summary": "基础扎实，缺少容器经验",
    }

    calls = {"n": 0}

    def fake_ask_json(messages):
        calls["n"] += 1
        return answer

    monkeypatch.setattr(agent_with_tools, "ask_json", fake_ask_json)
    return calls


def test_soft_score_is_weighted_not_model_sum(fake_soft_response):
    """
    总分必须由代码按权重算，不能直接采信模型。

    期望：(90*3 + 80*2 + 70*2 + 60*1 + 100*1) / 9 = 730 / 9 ≈ 81
    其中 100 是把 git 的 120 夹到 100 之后的值。
    """
    soft = score_soft_conditions(
        candidate("陈嘉禾"), agent_with_tools.load_jd("ai_intern"),
        load_jd_spec("ai_intern"),
    )

    assert soft["score"] == 81
    assert [s["key"] for s in soft["items"]] == [
        "python", "http_api", "llm_api", "sql", "git"
    ]
    assert soft["items"][-1]["score"] == 100


def test_evidence_is_verified_against_resume(fake_soft_response):
    """
    证据要能对回简历原文。

    假数据里只有 http_api 那句是简历里真有的（陈嘉禾的自我介绍写了
    "能独立读接口文档"），其余是编的，必须被标成 verified=False。
    这不是为了判模型作弊，而是让 HR 一眼看出哪条证据经得起核对。
    """
    soft = score_soft_conditions(
        candidate("陈嘉禾"), agent_with_tools.load_jd("ai_intern"),
        load_jd_spec("ai_intern"),
    )
    by_key = {s["key"]: s for s in soft["items"]}

    assert by_key["http_api"]["verified"] is True
    assert by_key["python"]["verified"] is False


def test_evidence_from_skill_list_is_verified():
    """
    技能列表里的证据也要能验过。

    简历里 skills 存成 ["Go", "Java", "MySQL"]，模型摘抄时会写成
    "Go,Java,MySQL"——如果直接拿 JSON 文本做子串匹配，中间的引号会让它永远对不上。
    校验逻辑因此改成"只比较字母/数字/汉字"，这条用例锁住这个行为。
    """
    evidence = "Go,Java,MySQL"

    assert agent_with_tools._evidence_in_resume(evidence, candidate("苏若棠")) is True
    # 反过来，简历里没有的组合不能因为去掉标点就误判成有
    assert agent_with_tools._evidence_in_resume("Rust,Kotlin", candidate("苏若棠")) is False


def test_soft_missing_merges_model_and_low_scores(monkeypatch):
    """
    缺失项要合并两路信号：
      ① 模型自己列的（Docker）
      ② 分项低于 40 的（这里把 docker 那项给了 10 分）
    并且同一个词不能重复出现。
    """
    monkeypatch.setattr(
        agent_with_tools,
        "ask_json",
        lambda messages: {
            "items": [
                {"key": "python", "score": 85, "evidence": "熟练使用 Python 处理数据"},
                {"key": "docker", "score": 10, "evidence": ""},
            ],
            "missing": ["Docker"],
            "summary": "",
        },
    )

    soft = score_soft_conditions(
        candidate("陈嘉禾"), agent_with_tools.load_jd("ai_intern"),
        load_jd_spec("ai_intern"),
    )

    assert "Docker" in soft["missing"]
    assert soft["missing"].count("Docker") == 1
    # 模型没返回的评分项按 0 分计入，不会被当成"没这项"而漏掉权重
    assert len(soft["items"]) == len(load_jd_spec("ai_intern")["soft"])


def test_soft_missing_dedupes_partial_overlap(monkeypatch):
    """
    缺失项去重要按"互相包含"判，不能只比完全相等。

    真实跑的时候出现过：模型列的是"FastAPI / Django / Gin 等 Web 框架经验"，
    配置里的 label 是"FastAPI / Django / Gin 等 Web 框架"，只差"经验"两个字，
    于是同一件事被列成两条，报告读起来像系统重复报了缺口。
    """
    label = "Python 基础与数据处理（pandas / csv）"
    monkeypatch.setattr(
        agent_with_tools,
        "ask_json",
        lambda messages: {
            "items": [{"key": "python", "score": 10, "evidence": ""}],
            "missing": [label + "经验"],
            "summary": "",
        },
    )

    soft = score_soft_conditions(
        candidate("陈嘉禾"), agent_with_tools.load_jd("ai_intern"),
        load_jd_spec("ai_intern"),
    )

    assert sum(1 for m in soft["missing"] if "Python" in m) == 1


# ============================================================================
# 四、整体匹配：短路与降级
# ============================================================================


def test_hard_fail_short_circuits_without_model_call(monkeypatch):
    """
    硬条件不过时不许调模型。

    两个理由：
      ① 钱：一次匹配就一次请求，这批候选人里一半在硬条件就挂了，全是白花的；
      ② 语义：硬条件是否决项，再给一个"技能 80 分"只会让人误以为"其实还行"。
    这条用例用"ask_json 一被调用就让测试失败"来证明短路真的生效了。
    """
    data = candidate("周雨桐")
    monkeypatch.setattr(agent_with_tools, "get_candidate", lambda name: data)

    def boom(messages):
        raise AssertionError("硬条件未通过时不该调用模型")

    monkeypatch.setattr(agent_with_tools, "ask_json", boom)

    result = match_candidate_to_jd("周雨桐", "ai_intern")

    assert result["match"] is False
    assert result["score"] == 0
    assert result["soft_scores"] == []
    assert "硬条件未通过" in result["reason"]
    # 失败项要逐条列出来，HR 才知道差在哪
    assert any("每周到岗" in item for item in result["missing"])


def test_pass_path_returns_full_scorecard(fake_soft_response, monkeypatch):
    """
    硬条件全过 → 返回完整评分卡：match / score / 分项 / 证据 / 缺失项。

    用假候选人和假模型输出，把"组装结果"这一段单独钉住；
    真实判断质量由 evals 的匹配层去跑。
    """
    monkeypatch.setattr(agent_with_tools, "get_candidate", lambda name: candidate("陈嘉禾"))

    result = match_candidate_to_jd("陈嘉禾", "ai_intern")

    assert result["match"] is True
    assert result["score"] == 81
    assert len(result["hard_checks"]) == 6
    assert result["hard_failed"] == []
    assert len(result["soft_scores"]) == 5
    assert result["evidence"]
    assert "Docker" in result["missing"]
    assert "81" in result["reason"]
