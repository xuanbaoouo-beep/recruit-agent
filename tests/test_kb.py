"""
知识库工具（search_knowledge）的测试。

守两条规则：
  ① 问"年假"能真的检索到员工手册里那一段
  ② 检索不到时，返回里必须带"没查到"的提示——这是防止模型瞎编的最后一道闸

关于环境：
  这些用例需要真的 Postgres，而且 kb.py 已经跑过（doc_chunks 表里有数据）。
  本地没起 Postgres 时会 skip，而不是报错——否则没装数据库的机器上
  pytest 一片红，让人误以为是代码坏了。
  CI 里会先跑 init_db.py + kb.py，所以这些用例在那里是真实执行的，
  不再出现"全部 skip、测试却显示通过"的假绿。
"""

import pytest

import agent_with_tools as a
import db
import kb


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


# ============================================================================
# 混合检索：RRF 融合 + 降级
# ============================================================================
#
# 这几条是纯逻辑/纯降级测试，不依赖真实向量模型的那部分用假数据，
# 保证"没装模型的环境"里 CI 也能验证融合算法本身是对的。


def _row(row_id, name, hits=0, source="keyword"):
    return {
        "id": row_id, "doc_name": name, "content": f"第 {row_id} 块",
        "hits": hits, "_source": source,
    }


def test_rrf_fuse_prefers_document_matched_by_both_sides():
    """两路都命中的段落要排在最前面——这就是"共识"比单路第一更可信。"""
    keyword = [_row(1, "a", hits=3), _row(2, "b", hits=1)]
    vector = [_row(2, "b", source="vector"), _row(3, "c", source="vector")]

    fused = kb.rrf_fuse([keyword, vector], k=3)

    assert fused[0]["id"] == 2
    assert fused[0]["score"] > fused[1]["score"]
    assert fused[0]["matched_by"] == ["keyword", "vector"]


def test_rrf_fuse_dedups_same_chunk():
    """同一块被两路召回时只能出现一次，否则模型会看到两段一模一样的原文。"""
    keyword = [_row(1, "a"), _row(2, "b")]
    vector = [_row(1, "a", source="vector"), _row(2, "b", source="vector")]

    fused = kb.rrf_fuse([keyword, vector], k=5)

    assert [r["id"] for r in fused].count(1) == 1
    assert len(fused) == 2


def test_rrf_fuse_with_empty_vector_side_keeps_keyword_order():
    keyword = [_row(3, "a"), _row(1, "b"), _row(2, "c")]

    fused = kb.rrf_fuse([keyword, []], k=2)

    # 关键词那一路的原始顺序就是名次顺序，融合后不能被打乱
    assert [r["id"] for r in fused] == [3, 1]


def test_search_falls_back_to_keyword_when_model_unavailable(kb_ready, monkeypatch):
    """向量模型不可用时，必须退回关键词检索，返回结构不变。"""
    monkeypatch.setattr(kb, "embed", lambda texts: None)

    hits = kb.search("年假 天数")

    assert hits
    assert all(h["doc_name"] == "员工手册.md" for h in hits)


def test_embed_disabled_by_env(monkeypatch):
    """EMBED_DISABLED=1 时不加载模型（CI 用），要返回 None 而不是抛异常。"""
    monkeypatch.setenv("EMBED_DISABLED", "1")
    # 清掉可能已经加载的模型，保证测的是开关而不是缓存
    monkeypatch.setattr(kb, "_embedder", None)
    monkeypatch.setattr(kb, "_embedder_error", None)

    assert kb.embed(["年假 天数"]) is None


def test_search_uses_vector_when_keywords_miss(kb_ready):
    """"面几轮"和原文没有任何共同字组，关键词检索为空，靠向量召回。"""
    if kb.embed(["测试"]) is None:
        pytest.skip("本机没有可用的向量模型")

    with_vectors = db.query(
        "SELECT count(*) AS n FROM doc_chunks WHERE embedding IS NOT NULL"
    )[0]["n"]
    if not with_vectors:
        pytest.skip("doc_chunks 里还没有向量，先跑 python kb.py")

    hits = kb.search("面几轮")

    assert hits
    assert hits[0]["doc_name"] == "招聘流程.md"
