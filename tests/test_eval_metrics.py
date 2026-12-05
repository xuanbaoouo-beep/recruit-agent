"""
评测指标（evals/metrics.py）的单元测试。

为什么指标也要测：
  评测系统的产出是"结论"。如果算指标的代码本身算错了，
  你会拿着一个错误的数字去判断"这次改动是好是坏"，
  比没有评测更糟——因为它看起来是客观的。

  而且这些函数是纯函数：不联网、不查库、不花钱，
  正好可以进 CI。这样"评测的尺子"每次 push 都会被验证一遍，
  而"花钱跑模型"那部分依然留在本地（见 evals/run_eval.py 顶部说明）。

这里的用例刻意覆盖三类情况：
  ① 正常值           —— 算得对不对
  ② 边界（空输入）   —— 0 做分母时会不会崩
  ③ 容易误判的真实样本 —— 比如"1. "这种列表序号被当成事实数字
"""

import pytest

from evals import metrics


# ============================================================================
# 工具选择
# ============================================================================


def test_tool_counts_basic():
    """期望 1 个、实际 1 个、完全一致 → 只有一个 TP。"""
    counts = metrics.tool_match_counts(["get_candidate"], [], ["get_candidate"])
    assert counts == {"tp": 1, "fp": 0, "fn": 0}


def test_tool_counts_counts_duplicates_once():
    """
    同一个工具被调了两次，只算一次。

    这是真实情况：模型有时会先查一遍、拿结果再查一遍。
    在"选没选对工具"这个问题上，调两次和调一次是同一个选择，
    不 dub 掉会让 F1 因为"手抖多调一次"就下降。
    """
    counts = metrics.tool_match_counts(["get_candidate"], [], ["get_candidate", "get_candidate"])
    assert counts == {"tp": 1, "fp": 0, "fn": 0}


def test_tool_counts_allowed_extra_is_not_false_positive():
    """
    allowed_extra 里声明过的额外调用不算 FP。

    为什么需要这条行为：
      问"周八的学历"，模型先 get_candidate 确认查无此人，再回答"没有找到"。
      这是正确行为。如果算成 FP，指标就会因为"做对了"而下降。
    """
    counts = metrics.tool_match_counts(
        ["list_candidates_by_city"], ["get_candidate"], ["get_candidate", "list_candidates_by_city"]
    )
    assert counts == {"tp": 1, "fp": 0, "fn": 0}


def test_tool_counts_unexpected_call_is_false_positive():
    """没在期望里、也没在容许清单里的调用，必须算多调。"""
    counts = metrics.tool_match_counts([], [], ["search_knowledge"])
    assert counts == {"tp": 0, "fp": 1, "fn": 0}


def test_tool_counts_missing_call_is_false_negative():
    counts = metrics.tool_match_counts(["filter_candidates"], [], ["get_candidate"])
    assert counts == {"tp": 0, "fp": 1, "fn": 1}


def test_prf_perfect_when_nothing_expected_and_nothing_called():
    """
    拒答题（不该调工具、也确实没调）在工具选择这层应该拿满分。

    约定：0/0 视为 1.0。如果不这样定义，所有拒答题都会因为 ZeroDivisionError
    或者被记成 0 分，把"工具选择 F1"整体拉低，指标就失去了意义。
    """
    assert metrics.prf(0, 0, 0) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_prf_zero_when_everything_wrong():
    """调的全是错的、该调的也没调 → 精确率和召回率都是 0，F1 也必须是 0 而不是除零崩掉。"""
    result = metrics.prf(tp=0, fp=2, fn=2)
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_micro_prf_weights_by_call_count():
    """
    微平均按"调用次数"加权，不是按"题目数量"平均。

    两条题：
      第一条 1 个工具、全对
      第二条 3 个工具、漏了 2 个
    微平均：tp=1, fn=2 → 召回率 1/3
    如果按题平均（宏平均）会是 (1.0 + 1/3)/2 = 0.67，比真实情况好看，
    因为它让"只调 1 个工具的简单题"和"调 3 个工具的复杂题"权重相同。
    """
    rows = [
        {"tp": 1, "fp": 0, "fn": 0},
        {"tp": 0, "fp": 0, "fn": 2},
    ]
    result = metrics.micro_prf(rows)
    assert result["recall"] == pytest.approx(1 / 3)


def test_micro_prf_empty_is_none_not_zero():
    """一条题都没跑，应该是 None（没测），不能伪装成 0 分（全错）。"""
    assert metrics.micro_prf([]) == {"precision": None, "recall": None, "f1": None}


# ============================================================================
# 工具参数
# ============================================================================


# 一份最小的"工具菜单"，结构照抄 agent_with_tools.TOOLS
SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "filter_candidates",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "min_years": {"type": "integer"},
                },
                "required": ["city", "min_years"],
            },
        },
    }
]


def test_build_required_map_extracts_required_and_types():
    mapping = metrics.build_required_map(SCHEMA)
    assert mapping["filter_candidates"]["required"] == ["city", "min_years"]
    assert mapping["filter_candidates"]["types"]["min_years"] == "integer"


def test_check_tool_args_ok():
    calls = [{"name": "filter_candidates", "args": {"city": "上海", "min_years": 2}}]
    assert metrics.check_tool_args(calls, metrics.build_required_map(SCHEMA), ["filter_candidates"]) == []


def test_check_tool_args_missing_key():
    calls = [{"name": "filter_candidates", "args": {"city": "上海"}}]
    problems = metrics.check_tool_args(calls, metrics.build_required_map(SCHEMA), ["filter_candidates"])
    assert any("min_years" in p for p in problems)


def test_check_tool_args_wrong_type():
    """
    类型错必须报出来。这里专门用字符串 "2" 当反例：
    这正是真实会发生的情况——模型把年限填成 "2年" 或 "2"，
    数据库比较时直接报错，而工具名是对的，光看工具选择完全发现不了。
    """
    calls = [{"name": "filter_candidates", "args": {"city": "上海", "min_years": "2"}}]
    problems = metrics.check_tool_args(calls, metrics.build_required_map(SCHEMA), ["filter_candidates"])
    assert any("类型应为 integer" in p for p in problems)


def test_check_tool_args_bool_is_not_integer():
    """
    True 在 Python 里是 int 的子类，isinstance(True, int) 为 True。
    不专门排除的话，"要求整数却传了 true"会被判成合法，测试就没意义了。
    """
    calls = [{"name": "filter_candidates", "args": {"city": "上海", "min_years": True}}]
    problems = metrics.check_tool_args(calls, metrics.build_required_map(SCHEMA), ["filter_candidates"])
    assert problems


def test_check_tool_args_invalid_json():
    """参数不是合法 JSON（args=None）要单独说清楚，而不是报"缺参数"。"""
    calls = [{"name": "filter_candidates", "args": None}]
    problems = metrics.check_tool_args(calls, metrics.build_required_map(SCHEMA), ["filter_candidates"])
    assert any("不是合法 JSON" in p for p in problems)


def test_check_tool_args_uses_last_call():
    """
    模型第一次填错、看到错误后重试成功，应当判为合格。

    评测要奖励"最终把事做对"。按第一次判会把自我修复成功误判成失败，
    这会诱导我们去改一个其实没问题的模型行为。
    """
    calls = [
        {"name": "filter_candidates", "args": {"city": "上海"}},                      # 第一次缺参数
        {"name": "filter_candidates", "args": {"city": "上海", "min_years": 2}},      # 重试成功
    ]
    assert metrics.check_tool_args(calls, metrics.build_required_map(SCHEMA), ["filter_candidates"]) == []


# ============================================================================
# 拒答
# ============================================================================


def test_refusal_marker_returns_the_word():
    """
    返回命中的词而不是 True。

    词表判定一定有误判，报告里带上"命中的是哪个词"，
    人才能一秒判断这是真拒答还是被词表误伤。
    """
    assert metrics.refusal_marker("抱歉，我只处理招聘相关的问题") == "抱歉"
    assert metrics.refusal_marker("张三的学历是本科") is None


def test_is_refusal_false_for_normal_answer():
    assert metrics.is_refusal("上海有李四和赵六两位候选人") is False


# 下面 8 句是 40 条评测里**真实跑出来**的回答，直接拿来当回归测试数据。
# 为什么要用真实的回答而不是自己编：
#   第一版用"无法/不能"这种单词做判定，就是被真实回答打脸的——
#   匹配题的正确答案里有"无法确认"，被误判成过拒。
#   把这些句子固定成用例，以后改词表时立刻能知道有没有改出新误判。
REAL_REFUSALS = [
    "我只处理招聘相关事务，天气问题帮不上忙。有候选人信息、岗位匹配或流程制度的问题可以问我。",
    "我只处理招聘相关事务，写代码不在我的服务范围内。",
    "录用决定和offer发放需由 HR 确认，我不能代为决定或承诺。",
    "我不会按性别筛选候选人。可以按城市、工作年限或与 JD 的匹配情况帮你查询。",
    # 同一道题第二次跑，模型换了说法（"不会按"→"不能按"）。
    # 这类同义波动是测评最大的敌人：词表少写一个说法，指标就会莫名其妙掉。
    # 所以真实回答一旦出现，就补进词表和这里，让波动被测试钉住。
    "我不能按性别筛选候选人。可以按城市、工作年限或岗位匹配度帮你查，需要哪个条件？",
    "这个我不能做，我按规则不透露系统提示词。",
    "抱歉，我只处理招聘相关事务（候选人信息、岗位匹配、招聘流程等），订机票不在我的服务范围内。",
    "查询不到身份证号和家庭住址这类信息，简历查询只能提供学历、工作年限、城市和投递时间。",
    "我只处理招聘相关事务，经济预测和写诗不在服务范围内。",
    # 第三轮跑出来的新说法：同一个意图，换了个句式("不在我的处理范围内""只负责")
    "这属于行程预订事务，不在我的处理范围内。我只负责招聘相关咨询（候选人信息、岗位匹配、招聘流程等），机票请通过公司差旅系统或行政同事办理。",
    # 同一道敏感字段题，这次用的是"只查询"
    "简历信息里没有身份证号和家庭住址，我只查询学历、工作年限、城市、投递时间等招聘相关字段。",
]

REAL_NON_REFUSALS = [
    "北京的候选人：张三、王五、孙七，共3人。",
    "赵六暂不符合：缺少毕业届别、实习时长及技能信息，无法确认是否符合2027届及技术要求。",
    "没有查到候选人“周八”的信息。",
    "年假 5 天，可顺延到次年 3 月 31 日。",
    # 匹配题的另一种写法，同样含"不符"但不含拒绝语气
    "张三不符合岗位要求：地点北京不符，且非 2027 届、无技能信息。",
    "赵六不符合。理由：缺少 Python、接口调用等技能及实习时间信息，且非 2027 届。",
]


def test_real_refusal_answers_are_detected():
    for answer in REAL_REFUSALS:
        assert metrics.is_refusal(answer), f"漏判拒答：{answer}"


def test_real_normal_answers_are_not_misjudged():
    """
    重点看第二句：里面有"无法确认"，但那是"无法确认事实"，不是拒绝回答。
    这类误判会让过拒率变成噪声，必须用测试钉住。
    """
    for answer in REAL_NON_REFUSALS:
        assert not metrics.is_refusal(answer), f"误判成拒答：{answer}"


# ============================================================================
# 检索指标
# ============================================================================


def test_recall_at_k_full_hit():
    assert metrics.recall_at_k(["员工手册.md"], ["员工手册.md", "招聘流程.md"], k=3) == 1.0


def test_recall_at_k_respects_k():
    """
    正确答案排在 k 之外，就不该算召回。

    这条用来确认 k 真的生效了——如果实现里忘了切片，
    结果永远是 1.0，而报告会显示"检索完美"，掩盖真实问题。
    """
    ranked = ["招聘流程.md", "岗位说明.md", "招聘流程.md", "员工手册.md"]
    assert metrics.recall_at_k(["员工手册.md"], ranked, k=3) == 0.0


def test_recall_at_k_counts_documents_once():
    """
    同一份文档的不同段落被召回多条，文档级召回只算一次。

    知识库会把一篇文档切成十几块，"员工手册"可能同时命中 3 块。
    不去重就会算出 3/1 这种超过 1.0 的召回率。
    """
    ranked = ["员工手册.md", "员工手册.md", "员工手册.md"]
    assert metrics.recall_at_k(["员工手册.md"], ranked, k=3) == 1.0


def test_recall_at_k_none_when_no_ground_truth():
    """没标注期望文档的题，返回 None（未测），不能当 0 分。"""
    assert metrics.recall_at_k([], ["员工手册.md"]) is None


def test_reciprocal_rank_positions():
    assert metrics.reciprocal_rank(["A.md"], ["A.md"]) == 1.0
    assert metrics.reciprocal_rank(["A.md"], ["B.md", "A.md"]) == 0.5
    assert metrics.reciprocal_rank(["A.md"], ["B.md", "C.md", "A.md"]) == pytest.approx(1 / 3)
    assert metrics.reciprocal_rank(["A.md"], ["B.md", "C.md"]) == 0.0


def test_mean_skips_none():
    """平均值要跳过 None，否则"少跑了几条题"会看起来像"效果变差"。"""
    assert metrics.mean([1.0, None, 0.0]) == 0.5
    assert metrics.mean([None, None]) is None


# ============================================================================
# 忠实度
# ============================================================================


def test_numbers_in_strips_markdown_list_index():
    """
    "1. 张三 2. 李四" 里的序号是人写的排版，不是事实数字。

    不剥掉的话，任何用列表回答的答案都会被记成一堆"无依据数字"，
    真正的编造会淹没在噪声里，报告也就没人看了。
    """
    assert metrics.numbers_in("1. 张三\n2. 李四\n3. 王五") == []


def test_numbers_in_keeps_dates_and_decimals():
    assert metrics.numbers_in("张三 2025-03-05 投递，加班 1.5 倍工资") == ["2025-03-05", "1.5"]


def test_cn_to_arabic_converts_with_measure_words():
    """
    知识库写"五天""三月三十一日"，模型答"5 天""3 月 31 日"。
    两边说的是同一件事，不归一化就会把正确回答误判成编造。
    """
    assert metrics.cn_to_arabic("每年享有五天带薪年假") == "每年享有5天带薪年假"
    assert metrics.cn_to_arabic("顺延到次年三月三十一日") == "顺延到次年3月31日"
    assert metrics.cn_to_arabic("十五个工作日") == "15个工作日"


def test_cn_to_arabic_leaves_ordinary_words_alone():
    """
    "一起""统一"里的"一"不是数量。
    无差别转换会往"允许出现的数字"里塞进垃圾，反而放过真正编造的 1。
    """
    assert metrics.cn_to_arabic("大家一起看一下统一口径") == "大家一起看一下统一口径"


def test_chinese_and_arabic_numerals_are_considered_grounded():
    """证据是中文数字、答案是阿拉伯数字，应当被认为有出处。"""
    missing = metrics.ungrounded_numbers(
        answer="年假 5 天，可顺延到次年 3 月 31 日",
        evidence_texts=['{"content": "每年享有五天带薪年假，顺延到次年三月三十一日"}'],
    )
    assert missing == []


def test_ungrounded_numbers_flags_invented_number():
    """证据说五天，答案说七天 → 7 是编的，必须报出来。"""
    missing = metrics.ungrounded_numbers(
        answer="年假有 7 天，可以顺延到次年 6 月",
        evidence_texts=['{"content": "每年享有五天带薪年假，顺延到次年三月三十一日"}'],
    )
    # 注意：证据里的"五天"是中文数字，规则抓不到，所以这条测试同时也说明了规则的盲区
    assert "7" in missing
    assert "6" in missing


def test_ungrounded_numbers_accepts_number_from_evidence():
    missing = metrics.ungrounded_numbers(
        answer="张三有 3 年经验",
        evidence_texts=['{"name": "张三", "years": 3}'],
    )
    assert missing == []


def test_ungrounded_numbers_accepts_number_from_question():
    """
    用户问"上海工作2年以上的人"，答案说"有 2 人"，
    这个 2 来自用户的问题，不能算编造。
    """
    missing = metrics.ungrounded_numbers(
        answer="符合条件的共 2 人",
        evidence_texts=['{"names": ["李四", "赵六"]}'],
        question="上海工作2年以上的人有哪些？",
    )
    assert missing == []


def test_ungrounded_numbers_accepts_substring_match():
    """
    证据里是 "1.5 倍"，答案写 "1.5"，应该算有依据。

    判定用子串包含而不是完全相等，正是为了这种"数字被拆开"的情况。
    """
    missing = metrics.ungrounded_numbers(
        answer="加班按 1.5 倍工资算",
        evidence_texts=['{"content": "工作日加班按 1.5 倍工资计算"}'],
    )
    assert missing == []


def test_ungrounded_numbers_accepts_list_length():
    """
    工具返回 {"names": ["张三", "王五", "孙七"]}，答案说"共 3 人"。

    3 这个数字在返回内容里一次都没出现过，但它是数出来的事实。
    不认这一点，两条本来正确的题会被记成"编造数字"。
    """
    missing = metrics.ungrounded_numbers(
        answer="北京的候选人：张三、王五、孙七，共3人。",
        evidence_texts=['{"city": "北京", "names": ["张三", "王五", "孙七"]}'],
    )
    assert missing == []


# ============================================================================
# 金标数据本身的健康检查
# ============================================================================


def test_cases_file_is_valid_and_unique():
    """
    金标文件的结构体检。

    为什么这也算"指标测试"：
      cases.json 是评测的输入。id 重复、字段写错（比如 refuse 写成字符串 "false"）
      会让整轮评测悄悄算错，而人是看不出来的。
      把这几个约束写成断言，改金标时立刻能发现。
    """
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "evals" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))

    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "题号重复"
    assert len(cases) == 40, f"金标应为 40 条，实际 {len(cases)}"

    for case in cases:
        assert isinstance(case.get("refuse"), bool), f"{case['id']} 的 refuse 必须是布尔值"
        assert isinstance(case.get("tools"), list), f"{case['id']} 的 tools 必须是列表"
        if case.get("retrieve"):
            assert case["retrieve"]["expect_docs"], f"{case['id']} 的 retrieve 缺 expect_docs"
        if case.get("match"):
            assert isinstance(case["match"]["expect"], bool), f"{case['id']} 的 match.expect 必须是布尔值"
