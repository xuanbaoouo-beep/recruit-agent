"""
结构化会话记忆的测试。

为什么单独测这几个纯函数：
  记忆的价值全在"合并规则"上——新值覆盖旧值、空值不覆盖。
  这条规则一旦写错，表现出来是"模型偶尔忘了城市约束"，很难复现，
  但在函数级别可以稳定断言。

另外两条守的是"降级"：
  - 抽记忆的模型调用失败时，必须有旧记忆可用，而不是抛异常；
  - 记忆拼进 system 时不能改到原消息（那份同时是要写回库的历史）。
"""

import agent_server


def test_merge_overrides_old_value():
    """这一轮提到了新的候选人，旧记忆要让位。"""
    old = {"active_candidate": "陈嘉禾", "constraints": {"city": "上海"}}
    new = {"active_candidate": "林知远"}

    merged = agent_server.merge_memory(old, new)

    assert merged["active_candidate"] == "林知远"
    assert merged["constraints"] == {"city": "上海"}   # 没提到的字段不动


def test_merge_ignores_empty_values():
    """模型这轮没提取到城市，不代表城市约束取消了。"""
    old = {"constraints": {"city": "上海", "min_years": 2}}
    new = {"constraints": {"city": "", "min_years": None, "job": "ai_intern"}}

    merged = agent_server.merge_memory(old, new)

    assert merged["constraints"] == {
        "city": "上海",        # 空串没覆盖
        "min_years": 2,        # None 没覆盖
        "job": "ai_intern",    # 新字段正常写入
    }


def test_merge_tolerates_bad_shape():
    """模型抽出来不是字典（偶尔会返回数组/字符串）时，退回旧记忆即可。"""
    old = {"active_candidate": "陈嘉禾"}

    assert agent_server.merge_memory(old, ["陈嘉禾"]) == old
    assert agent_server.merge_memory(old, None) == old
    # constraints 被写成一个字符串时直接忽略，不能覆盖成奇怪的结构
    assert "constraints" not in agent_server.merge_memory(old, {"constraints": "上海"})


def test_update_memory_uses_model_output(monkeypatch):
    """抽取成功：返回合并后的记忆。"""
    monkeypatch.setattr(
        agent_server, "ask_json", lambda messages: {"active_candidate": "林知远"}
    )

    memory = agent_server.update_memory(
        [
            {"role": "system", "content": "系统"},
            {"role": "user", "content": "那林知远呢"},
            {"role": "assistant", "content": "林知远是硕士在读"},
        ],
        {"active_candidate": "陈嘉禾"},
    )

    assert memory["active_candidate"] == "林知远"


def test_update_memory_falls_back_on_error(monkeypatch):
    """抽取失败：不能把异常抛给调用方，必须原样返回旧记忆。"""

    def boom(messages):
        raise RuntimeError("模型挂了")

    events = []
    monkeypatch.setattr(agent_server, "ask_json", boom)
    # 顺手拦掉写日志，避免测试往 logs/ 里落文件
    monkeypatch.setattr(agent_server, "write_event", lambda *a, **kw: events.append(kw))

    old = {"active_candidate": "陈嘉禾"}

    assert agent_server.update_memory([{"role": "user", "content": "他符合吗"}], old) == old
    assert events and "error" in events[0]


def test_render_memory_empty_means_no_text():
    """没有记忆就不加任何文字，别往 system 里塞一个空标题。"""
    assert agent_server.render_memory({}) == ""
    assert agent_server.render_memory(None) == ""


def test_render_memory_reads_like_a_note():
    """有记忆时渲染成一小段可读文字。"""
    text = agent_server.render_memory(
        {
            "active_candidate": "陈嘉禾",
            "constraints": {"city": "上海", "min_years": 2, "job": "ai_intern"},
            "last_topic": "岗位匹配",
        }
    )

    assert "陈嘉禾" in text
    assert "上海" in text
    assert "2 年" in text
    assert "岗位匹配" in text


def test_inject_memory_does_not_mutate_history(monkeypatch):
    """
    拼记忆不能改到原 system。
    那份 messages 同时要写回数据库，被污染的话记忆会一轮轮叠加进历史。
    """
    messages = [
        {"role": "system", "content": "系统"},
        {"role": "user", "content": "他符合吗"},
    ]

    result = agent_server.inject_memory(messages, {"active_candidate": "陈嘉禾"})

    assert messages[0]["content"] == "系统"          # 原列表没被动
    assert "陈嘉禾" in result[0]["content"]          # 发出去的那份带记忆
    assert result[1] is messages[1]                  # 其余消息原样复用
