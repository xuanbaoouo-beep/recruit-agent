"""
知识库工具（search_knowledge）的测试。

守两条规则：
  ① 问"年假"能真的检索到员工手册里那一段
  ② 检索不到时，返回里必须带"没查到"的提示——这是防止模型瞎编的最后一道闸

关于环境：
  这些用例需要真的 Postgres，而且 kb.py 已经跑过（doc_chunks 表里有数据）。
  条件不满足就 skip 而不是报错：CI 里没有 Postgres，
  强行让它们失败只会让"红的"变成常态，最后没人看测试结果。
"""

import pytest

import agent_with_tools as a
import db


@pytest.fixture
def kb_ready():
    """确认数据库可达、知识库表里有数据，否则跳过。"""
    try:
        n = db.query("SELECT count(*) AS n FROM doc_chunks")[0]["n"]
    except Exception:
        pytest.skip("本机没有可用的知识库（缺 Postgres 或没跑过 kb.py）")

    if n == 0:
        pytest.skip("doc_chunks 表是空的，先运行 python kb.py")


def test_finds_annual_leave(kb_ready):
    """关键词能命中员工手册里关于年假的那一段。"""
    result = a.search_knowledge("年假 天数")

    assert result["count"] >= 1

    # 命中的内容里必须真的出现"年假"两个字。
    # 只断言 count 不够：万一检索把不相关的段落也捞回来了，那也是"有结果"。
    contents = " ".join(item["content"] for item in result["results"])
    assert "年假" in contents


def test_returns_source(kb_ready):
    """每条结果都要带出处，否则模型没法告诉用户"依据哪份文件"。"""
    result = a.search_knowledge("报销 标准")

    assert result["count"] >= 1
    for item in result["results"]:
        assert item["source"]          # 文件名非空
        assert item["content"]         # 原文非空


def test_miss_returns_hint(kb_ready):
    """
    查不到时，必须明确写"没查到，不要推测"。

    这条用例守的是 RAG 最危险的失败模式：
      检索为空 → 模型不好意思说不知道 → 凭空编一段听起来很专业的回答。
    """
    result = a.search_knowledge("火箭 发射 燃料")

    assert result["count"] == 0
    assert result["results"] == []
    assert "没有查到" in result["hint"]
