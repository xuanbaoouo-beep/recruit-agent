"""
简历解析器的测试。

守三件事：
  ① 归一化规则：模型给的脏值（"学士学位""每周 4 天""Python（熟练）"）
     必须变成数据库能用的标准值；
  ② 失败降级：模型调不通时返回带 error 的记录，不能把整批解析带崩；
  ③ 金标对比：容差规则不能把"差 1 年""多列两个技能"误判成错误，
     也不能把真正漏掉的字段放过去。

这些用例全部用假 ask（返回固定 dict 或直接抛异常），
不连模型、不花钱，所以在 CI 里可以放心跑。
"""

import pytest

import resume_parser as rp


def test_norm_degree_aliases():
    assert rp.norm_degree("学士学位") == "本科"
    assert rp.norm_degree("硕士研究生") == "硕士"
    # "博士研究生"必须先命中"博士"：顺序错了会被"研究生"判成硕士
    assert rp.norm_degree("博士研究生") == "博士"
    assert rp.norm_degree("专科") == "大专"
    # 认不出来就空着，绝不猜
    assert rp.norm_degree("高中") is None
    assert rp.norm_degree(None) is None


def test_norm_city_strips_district():
    assert rp.norm_city("上海市浦东新区") == "上海"
    assert rp.norm_city("上海（徐汇区）") == "上海"
    assert rp.norm_city("北京市海淀区") == "北京"
    # 本来就没带"市"的城市保持原样
    assert rp.norm_city("深圳") == "深圳"
    assert rp.norm_city("") is None


def test_norm_int_accepts_text_with_unit():
    assert rp.norm_int("每周可到岗 4 天") == 4
    assert rp.norm_int(6) == 6
    assert rp.norm_int(None, 0) == 0
    # 没有数字时用默认值，而不是报错
    assert rp.norm_int("随时", 0) == 0


def test_norm_skills_dedup_and_strip_level():
    # "Python（熟练）"和"Python"是同一条；"SQL、Git"要拆开
    assert rp.norm_skills(["Python（熟练）", "Python", "SQL、Git"]) == [
        "Python", "SQL", "Git",
    ]
    assert rp.norm_skills(None) == []


def test_norm_status_uses_graduation_year():
    """毕业了还写"在校"的，要按毕业时间纠正成"应届"。"""
    today = rp.datetime.date(2026, 12, 5)

    # 2026.06 毕业，现在 2026 年 12 月 → 应届
    assert rp.norm_status("在校", 2026, today=today) == "应届"
    # 2027 年才毕业 → 仍是在校
    assert rp.norm_status("在校，2027 年 6 月毕业", 2027, today=today) == "在校"
    # 在职不会因为毕业年份被改写
    assert rp.norm_status("在职，看机会", 2023, today=today) == "在职"
    assert rp.norm_status(None) is None


def test_estimate_years_from_experiences():
    today = rp.datetime.date(2026, 12, 5)

    # 2025.07 - 至今 ≈ 1 年 5 个月 → 向下取整 1 年
    experiences = [{"start": "2025.07", "end": "至今"}]
    assert rp.estimate_years(experiences, today=today) == 1

    # 两段经历要相加：2020.07-2023.05 + 2023.06-至今 ≈ 6 年 5 个月 → 6
    experiences = [
        {"start": "2020.07", "end": "2023.05"},
        {"start": "2023.06", "end": "至今"},
    ]
    assert rp.estimate_years(experiences, today=today) == 6

    # 起止缺失或写反，不能被算成负数
    assert rp.estimate_years([{"start": "2026.01", "end": "2025.01"}], today=today) == 0
    assert rp.estimate_years([], today=today) == 0


def test_normalize_record_fills_years_for_employed():
    """在职候选人的年限用经历复核，模型少算时以经历为准。"""
    raw = {
        "name": "许明轩",
        "city": "深圳",
        "degree": "大专",
        "years": 0,
        "job_status": "在职",
        "profile": {"experiences": [
            {"company": "某公司", "title": "Python 开发", "start": "2025.07", "end": "至今"},
        ]},
    }
    assert rp.normalize_record(raw, "11_许明轩.md")["years"] >= 1

    # 模型给 2，但经历是 2023.07 - 至今（约 3 年 5 个月）→ 取经历算出来的 3
    raw["years"] = 2
    raw["profile"]["experiences"][0].update({"start": "2023.07"})
    assert rp.normalize_record(raw, "05_江砚白.md")["years"] == 3

    # 经历缺失时保留模型给的数，不能被"算不出来"抹成 0
    raw["profile"]["experiences"] = []
    assert rp.normalize_record(raw, "05_江砚白.md")["years"] == 2


def test_normalize_record_defaults_for_missing_fields():
    record = rp.normalize_record({}, "01_张三.md", fallback_name="张三")

    assert record["name"] == "张三"
    assert record["years"] == 0
    assert record["available_days"] == 0
    assert record["available_months"] == 0
    assert record["skills"] == []
    assert record["profile"]["experiences"] == []
    # 城市缺失是硬伤：下游按城市筛人，这条记录不能入库
    assert record["city"] is None
    assert "city" in record["error"]


def test_normalize_record_applies_all_rules():
    raw = {
        "name": "陈嘉禾",
        "city": "上海市徐汇区",
        "degree": "学士",
        "school": "上海大学",
        "major": "计算机科学与技术",
        "graduation_year": "2027 年",
        "years": 0,
        "job_status": "在校，2027 年 6 月毕业",
        "expected_role": "AI 应用开发实习生",
        "available_days": "每周 4 天",
        "available_months": "6",
        "skills": ["Python（熟练）", "Git"],
        "profile": {
            "experiences": [{"company": "某公司", "title": "实习生", "start": "2026.07",
                             "end": "2026.09", "desc": "用 pandas 清洗数据"}],
            # 非 dict 元素要丢掉，不能一路传到 JSONB 里
            "projects": ["不是字典"],
            "self_intro": "  大三在读  ",
            "expected_salary": "",
        },
        "applied_at": None,
        "source": None,
    }

    record = rp.normalize_record(raw, "resume_texts/01_陈嘉禾.md")

    assert record["city"] == "上海"
    assert record["degree"] == "本科"
    assert record["graduation_year"] == 2027
    assert record["job_status"] == "在校"
    assert record["available_days"] == 4
    assert record["available_months"] == 6
    assert record["skills"] == ["Python", "Git"]
    assert record["profile"]["projects"] == []
    assert record["profile"]["self_intro"] == "大三在读"
    assert record["profile"]["expected_salary"] is None
    assert "error" not in record


def test_parse_resume_uses_mock_model(tmp_path):
    """模型返回正常 JSON 时，parse_resume 只做归一化，不改内容。"""
    resume = tmp_path / "05_江砚白.md"
    resume.write_text("江砚白 上海 后端开发工程师", encoding="utf-8")

    def fake_ask(messages):
        # 断言调用方确实把简历原文塞进了 user 消息
        assert "江砚白" in messages[-1]["content"]
        return {
            "name": "江砚白",
            "city": "上海",
            "degree": "本科",
            "years": 4,
            "job_status": "在职",
            "skills": ["Python", "Redis"],
        }

    record = rp.parse_resume(resume, ask=fake_ask)

    assert "error" not in record
    assert record["name"] == "江砚白"
    assert record["years"] == 4
    assert record["resume_file"] == "05_江砚白.md"


def test_parse_resume_returns_error_when_model_fails(tmp_path):
    """模型调用失败时，返回带 error 的记录，异常不能继续往上抛。"""
    resume = tmp_path / "01_陈嘉禾.md"
    resume.write_text("陈嘉禾", encoding="utf-8")

    def failing_ask(messages):
        raise RuntimeError("网络超时")

    record = rp.parse_resume(resume, ask=failing_ask)

    assert record["name"] == "陈嘉禾"
    assert "模型解析失败" in record["error"]
    assert "网络超时" in record["error"]


@pytest.mark.parametrize(
    "field,got,want,ok",
    [
        # 年限容差 1 年：人工标注会四舍五入
        ("years", 3, 4, True),
        ("years", 1, 4, False),
        # 期望岗位：互相包含就算对
        ("expected_role", "AI 应用开发实习生", "数据分析 / AI 应用开发实习生", True),
        ("expected_role", "后端开发工程师", "AI 应用开发实习生", False),
        # 空值要能被判错，而不是被当成"相同"
        ("graduation_year", None, 2027, False),
    ],
)
def test_same_value_rules(field, got, want, ok):
    passed, note = rp._same_value(field, got, want)
    assert passed is ok
    assert (note == "") is ok


def test_same_value_skills_coverage():
    """金标技能被覆盖 70% 以上就算过：多列技能不算错，漏掉才算。"""
    gold = ["Python", "SQL", "Git", "REST API", "大模型 API"]

    # 4/5 = 80%：多列了 Linux，但金标技能都在 → 过
    ok, _ = rp._same_value("skills", ["Python", "SQL", "Git", "REST API", "Linux"], gold)
    assert ok

    # 2/5 = 40%：漏掉了 Git / REST API / 大模型 API → 不过，并且报告里要写清覆盖率
    bad, note = rp._same_value("skills", ["Python", "Excel"], gold)
    assert not bad
    assert "覆盖率" in note


def test_same_value_skills_synonyms():
    """英文简历抽出的技能名和金标的中文写法，意思相同就该算命中。"""
    gold = ["Python", "PyTorch", "RAG", "大模型 API", "向量数据库", "LangChain"]
    got = ["Python", "PyTorch", "LangChain", "RAG", "pgvector", "FAISS",
           "LLM API integration"]

    ok, note = rp._same_value("skills", got, gold)
    assert ok, note


def test_compare_with_gold_flags_only_real_mismatches():
    records = [
        {
            "name": "陈嘉禾", "city": "上海", "degree": "本科", "school": "上海大学",
            "major": "计算机科学与技术", "graduation_year": 2027, "years": 0,
            "job_status": "在校", "expected_role": "AI 应用开发实习生",
            "available_days": 4, "available_months": 6,
            "skills": ["Python", "SQL", "Git", "pandas", "REST API", "大模型 API"],
        },
        {
            "name": "江砚白", "city": "上海", "degree": "本科", "school": "东华大学",
            "major": "计算机科学与技术", "graduation_year": 2023, "years": 3,
            "job_status": "在职", "expected_role": "后端开发工程师",
            "available_days": 0, "available_months": 0,
            "skills": ["Python", "Go", "FastAPI", "PostgreSQL", "Redis", "Docker"],
        },
        {"name": "不存在的人", "error": "模型解析失败：超时"},
    ]
    gold = [
        {
            "name": "陈嘉禾", "city": "上海", "degree": "本科", "school": "上海大学",
            "major": "计算机科学与技术", "graduation_year": 2027, "years": 0,
            "job_status": "在校", "expected_role": "AI 应用开发实习生",
            "available_days": 4, "available_months": 6,
            "skills": ["Python", "SQL", "Git", "pandas", "REST API", "大模型 API"],
        },
        {
            "name": "江砚白", "city": "上海", "degree": "本科", "school": "东华大学",
            "major": "计算机科学与技术", "graduation_year": 2023, "years": 4,
            "job_status": "在职", "expected_role": "后端开发工程师",
            "available_days": 0, "available_months": 0,
            # 金标多了 Kubernetes，模型没抽到 → 覆盖率 6/7 仍算过
            "skills": ["Python", "Go", "FastAPI", "PostgreSQL", "Redis", "Docker", "Kubernetes"],
        },
    ]

    report = rp.compare_with_gold(records[:2], gold)

    assert report["rows"][0]["mismatches"] == []
    assert report["rows"][1]["mismatches"] == []
    assert report["accuracy"] == 1.0

    # 解析失败的记录不能混进准确率统计，要单独标出来
    report = rp.compare_with_gold(records, gold)
    assert report["rows"][-1]["error"].startswith("模型解析失败")
    assert report["accuracy"] == 1.0
