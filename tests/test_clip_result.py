"""
clip_result 的单元测试。

为什么先挑这个函数测：
  它不联网、不读数据库、不花钱，只做"把结果变小"这一件事。
  逻辑越纯的函数越适合当第一个测试对象——出问题一定是函数本身的错，
  不会让你分不清是测试写错了还是环境有问题。

pytest 的约定（记住这两条就够）：
  ① 文件名必须以 test_ 开头
  ② 函数名也必须以 test_ 开头，pytest 才会自动收集并执行
"""

import json

from agent_with_tools import clip_result


def test_long_list_is_clipped():
    """25 条姓名进来，应该只出去 20 条，并且明确告诉调用方"被截断了"。"""
    names = [f"候选人{i}" for i in range(25)]

    text = clip_result({"names": names})
    data = json.loads(text)      # clip_result 返回的是 JSON 字符串，先转回字典才能断言结构

    # assert = "我断言这里必须成立"。
    # 成立就继续往下走；不成立测试立刻失败，并打印是哪一行、实际值是什么。
    # 可以把它理解成"自动化的眼"，代替你手动 print 出来一个个核对。
    assert len(data["names"]) == 20

    # 只有数量对了还不够：如果截断后不告诉模型"还有更多"，
    # 模型会以为世界上只有 20 个候选人，然后自信地给出错误结论。
    assert "truncated" in data
    assert "25" in data["truncated"]      # 提示里要保留原始总数


def test_short_result_is_untouched():
    """没超过 20 条的短结果应该原样返回，不许画蛇添足。"""
    text = clip_result({"names": ["张三", "李四"]})
    data = json.loads(text)

    # 这里用"整份相等"而不是逐字段检查：
    # 意图是"什么都不该变"，那么直接比整个结果最严格。
    assert data == {"names": ["张三", "李四"]}
