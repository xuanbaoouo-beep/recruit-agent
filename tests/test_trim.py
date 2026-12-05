"""
trim_messages 的测试。

它是 C1 里"上下文太长要裁剪"的守门员，规则现在有四条：
  ① 永远保留第一条 system，且只出现一次
  ② 按"轮"裁剪：一轮 = user +（assistant 点单 → tool 上菜）* + assistant 答案
  ③ 再按字符预算从最旧的整轮开始丢，最后一轮必须留下
  ④ 没超限就原样返回，不做无意义改动

为什么必须测 ②：
  它对应的是一个真实线上故障——切点落在"点单"和"上菜"中间，
  接口返回 400 "messages with role 'tool' must be a response to a
  preceding message with 'tool_calls'"。
  这种 bug 手动很难复现，但测试可以稳定地把它钉住。

为什么从"最近 N 条"改成"最近 N 轮"：
  条数会被工具消息挤占。同样留 8 条，一次工具调用占 3 条，
  真正剩给对话的只有两三轮，"他""那林知远呢"这类指代就断了。
"""

from agent_server import trim_messages


def _msg(role, content):
    """造一条消息的小帮手，省得每个用例都手写三遍字典。"""
    return {"role": role, "content": content}


def _turn(index):
    """造一轮普通对话：user 提问 + assistant 回答。"""
    return [_msg("user", f"问题{index}"), _msg("assistant", f"答案{index}")]


def _tool_turn(index):
    """造一轮"带工具调用"的对话，形状和线上真实历史一致。"""
    return [
        _msg("user", f"问题{index}"),
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "function": {"name": "get_candidate"}}],
        },
        {"role": "tool", "content": f"工具结果{index}", "tool_call_id": "call_1"},
        _msg("assistant", f"答案{index}"),
    ]


def test_keeps_system_and_last_n_turns():
    """超过轮数上限时，只留 system + 最近 N 轮。"""
    messages = [_msg("system", "系统")]
    for i in range(20):
        messages += _turn(i)

    result = trim_messages(messages, max_turns=3, max_chars=10_000)

    assert result[0] == _msg("system", "系统")   # system 永远在第一位
    assert len(result) == 7                      # system + 3 轮 × 2 条
    assert result[-1]["content"] == "答案19"      # 留下的确实是最新的


def test_tool_messages_stay_paired():
    """一轮里的工具调用必须整组留下，不能在 tool 处被切断。"""
    messages = [_msg("system", "系统")]
    messages += _turn(1)
    messages += _tool_turn(2)

    result = trim_messages(messages, max_turns=1, max_chars=10_000)

    # 只留最后一轮：user → assistant(点单) → tool(上菜) → assistant(答案)
    assert [m["role"] for m in result] == ["system", "user", "assistant", "tool", "assistant"]
    assert result[2].get("tool_calls")            # 点单还在
    assert result[3]["tool_call_id"] == "call_1"  # 上菜能对上号


def test_drops_orphan_tool_at_head():
    """历史上如果开头就是孤立的 tool（早被裁过），必须丢掉。"""
    messages = [
        _msg("system", "系统"),
        {"role": "tool", "content": "孤儿上菜", "tool_call_id": "call_x"},
        _msg("user", "问题2"),
        _msg("assistant", "答案2"),
    ]

    result = trim_messages(messages, max_turns=1, max_chars=10_000)

    assert [m["role"] for m in result] == ["system", "user", "assistant"]


def test_char_budget_drops_oldest_turns():
    """轮数没超但字符超了：从最旧的一整轮开始丢，直到不超预算。"""
    messages = [
        _msg("system", "系统"),
        _msg("user", "旧问题" * 100),        # 300 字
        _msg("assistant", "旧答案" * 100),   # 300 字
        _msg("user", "新问题"),
        _msg("assistant", "新答案"),
    ]

    # 预算 200：旧的那一轮 800 字装不下，应该整轮丢掉，而不是只丢一条
    result = trim_messages(messages, max_turns=5, max_chars=200)

    assert [m["content"] for m in result] == ["系统", "新问题", "新答案"]


def test_last_turn_always_kept():
    """最后一轮就算自己就超预算，也必须留下——那是用户刚问的这句话。"""
    messages = [
        _msg("system", "系统"),
        _msg("user", "问题"),
        _msg("assistant", "答案" * 1000),
    ]

    result = trim_messages(messages, max_turns=3, max_chars=10)

    assert result[-1]["content"].startswith("答案")
    assert len(result) == 3


def test_system_not_duplicated():
    """裁剪后 system 只出现一次（拼两次会多花钱，有些接口还会拒收）。"""
    messages = [_msg("system", "系统")]
    for i in range(5):
        messages += _turn(i)

    result = trim_messages(messages, max_turns=2, max_chars=10_000)

    assert sum(1 for m in result if m["role"] == "system") == 1


def test_no_trim_when_short():
    """没超长就原样返回，不要无意义地改动。"""
    messages = [_msg("system", "系统"), _msg("user", "你好")]

    result = trim_messages(messages, max_turns=8, max_chars=6000)

    assert result == messages
