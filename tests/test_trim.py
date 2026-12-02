"""
trim_messages 的测试。

它是 C1 里"上下文太长要裁剪"的守门员，规则有三条：
  ① 永远保留第一条 system
  ② 只取最近 limit 条
  ③ 窗口第一条如果是 tool（孤儿消息），必须丢掉

为什么必须测第 ③ 条：
  它对应的是一个真实线上故障——切点落在"点单"和"上菜"中间，
  接口返回 400 "messages with role 'tool' must be a response to a
  preceding message with 'tool_calls'"。
  这种 bug 手动很难复现，但测试可以稳定地把它钉住。
"""

from agent_server import trim_messages


def _msg(role, content):
    """造一条消息的小帮手，省得每个用例都手写三遍字典。"""
    return {"role": role, "content": content}


def test_keeps_system_and_last_n():
    """超过 limit 时，只留 system + 最近 limit 条。"""
    messages = [_msg("system", "系统")]
    messages += [_msg("user", f"问题{i}") for i in range(20)]

    result = trim_messages(messages, 3)

    assert result[0] == _msg("system", "系统")   # system 永远在第一位
    assert len(result) == 4                      # system + 3 条
    assert result[-1]["content"] == "问题19"      # 留下的确实是最新的


def test_drops_orphan_tool_at_head():
    """切点落在 tool 上时，这条 tool 必须被丢掉。"""
    messages = [
        _msg("system", "系统"),
        _msg("user", "问题1"),
        _msg("assistant", "点单"),
        _msg("tool", "上菜"),
        _msg("user", "问题2"),
    ]

    # limit=2 会先切出最后两条：tool「上菜」、user「问题2」
    # 第一条是 tool，属于没有点单对应的"上菜"，必须丢
    result = trim_messages(messages, 2)

    assert [m["role"] for m in result] == ["system", "user"]
    assert result[-1]["content"] == "问题2"


def test_no_trim_when_short():
    """没超长就原样返回，不要无意义地改动。"""
    messages = [_msg("system", "系统"), _msg("user", "你好")]

    result = trim_messages(messages, 8)

    assert result == messages
