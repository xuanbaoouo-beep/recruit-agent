"""
run_tool 的测试。

为什么重点测"出错"而不是"正常查询"：
  正常路径你随手问一句模型就能验；而出错路径（模型给坏 JSON、
  漏参数、点了菜单外的工具）平时很难手动复现。
  这些分支恰恰是最容易写错、也最容易在线上悄悄炸的地方。
"""

import sqlite3

import pytest

import agent_with_tools
from agent_with_tools import run_tool


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """
    给每个用到它的用例准备一份"一次性"数据库。

    为什么必须这样：
      data/recruit.db 在 .gitignore 里，GitHub 上没有这个文件。
      CI 里如果测试直接查真库，表都不存在，必然失败。
      测试自己造数据、自己用临时目录，才能在哪台机器上都得到同样结果
      —— 这就是"测试要自包含"的含义。

    tmp_path：pytest 自动给每个用例一个独立临时目录，跑完自动清理。
    monkeypatch：临时把 agent_with_tools 模块里的 DB_FILE 换成这份临时库，
                 用例结束自动还原，不会污染其他用例。
    """
    db = tmp_path / "test.db"
    conn = sqlite3.connect(db)
    # 表结构和 init_db.py 保持一致，否则"测试过了、真实环境炸了"
    conn.execute(
        """
        CREATE TABLE candidates (
            name TEXT PRIMARY KEY,
            degree TEXT,
            years INTEGER,
            address TEXT,
            applied_at TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO candidates VALUES ('张三', '本科', 3, '北京', '2026-01-01')"
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(agent_with_tools, "DB_FILE", db)
    return db


def test_unknown_tool_returns_error():
    """模型幻觉出一个不存在的工具名时，应该返回 error，而不是抛异常。"""
    result = run_tool("no_such_tool", "{}")

    # 只断言"有没有 error 字段"，不去比整份字典：
    # 错误文案以后可能会改，写死整份内容会让测试变得又脆又难维护。
    # 测试要验的是"行为"（不炸、给出 error），不是"文案"。
    assert "error" in result


def test_bad_json_returns_error():
    """模型把参数写成半截 JSON 时，应该被拦住并告知原因。"""
    result = run_tool("get_candidate", "{这不是合法json")
    assert "error" in result


def test_missing_param_returns_error():
    """filter_candidates 要求 city + min_years，只给 city 应该明确说缺哪个。"""
    result = run_tool("filter_candidates", '{"city": "上海"}')

    assert "error" in result
    # 光说"出错了"没用，模型得知道补哪个参数才能自我纠正，
    # 所以这里进一步断言错误信息里点名了 min_years。
    assert "min_years" in result["error"]


def test_get_candidate_returns_record(temp_db):
    """正常路径也留一个：证明上面那些错误处理没有把好路径一起弄坏。

    参数里写 temp_db，pytest 看到这个名字就会先执行上面的 fixture，
    把临时库准备好再进这个函数——不需要手动调用。
    """
    result = run_tool("get_candidate", '{"name": "张三"}')

    assert result["name"] == "张三"
    assert result["address"] == "北京"
