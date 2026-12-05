"""
check_rate_limit 的测试：验证 Redis + Lua 版本的滑动窗口。

三条要守住的规则：
  ① 60 秒内第 11 次必须返回 429
  ② 不同会话各记各的账，互不占用额度
  ③ 并发下也不能超发——这条正是 Lua 存在的理由

关于环境：这些用例需要真的 Redis。没起就跳过，而不是报错。
否则在没装 Redis 的机器上跑 pytest 会一片红，让人误以为是代码坏了。
"""

import concurrent.futures as cf
import uuid

import pytest
from fastapi import HTTPException

import agent_server as a


@pytest.fixture
def redis_client():
    """确认 Redis 活着，然后把连接交给用例用。"""
    client = a._get_redis()
    try:
        client.ping()
    except Exception:
        pytest.skip("本机没有可用的 Redis，跳过限流测试")
    return client


@pytest.fixture
def session_id(redis_client):
    """
    每个用例用一个全新的会话名，结束后把它的 key 删掉。

    为什么要随机：如果固定写 "test"，本地连跑两次时，
    上一次留下的 10 条记录还在 60 秒窗口里，第二次一上来就被限流，
    测试会莫名其妙失败。随机名让每个用例都从干净状态开始。
    """
    sid = f"test-{uuid.uuid4().hex}"
    yield sid
    # 用生产同一个函数拼 key，避免测试清理的 key 和限流实际用的 key 对不上。
    redis_client.delete(a.rate_limit_key(sid))


def test_blocks_after_limit(session_id):
    """连续打满额度后，下一次必须被拦住，且状态码是 429。"""
    for _ in range(a.RATE_LIMIT):
        a.check_rate_limit(session_id)      # 前 10 次不该抛异常

    # pytest.raises 的意思是"我期望这里抛出这个异常"。
    # 如果没抛，测试失败；抛的类型不对，也失败。
    with pytest.raises(HTTPException) as err:
        a.check_rate_limit(session_id)

    assert err.value.status_code == 429


def test_sessions_do_not_share_quota(session_id):
    """把 A 会话的额度刷满，B 会话不受影响。"""
    for _ in range(a.RATE_LIMIT):
        a.check_rate_limit(session_id)

    other = f"test-{uuid.uuid4().hex}"
    try:
        # 这里如果抛了 429，说明 key 没按会话隔离，账记串了
        a.check_rate_limit(other)
    finally:
        a._get_redis().delete(a.rate_limit_key(other))


def test_concurrent_requests_never_exceed_limit(session_id):
    """
    20 个线程同时抢 40 次请求，必须正好放行 10 次。

    这条用例的价值：
      如果限流是"查 → 判断 → 记"分三条命令发的，并发时会有多个线程
      同时数到 9、同时判断"没超"，最终放行数超过 10。
      Lua 把整段合成原子操作，这个数字才稳定等于 RATE_LIMIT。
    """
    def hit(_):
        try:
            a.check_rate_limit(session_id)
            return True
        except HTTPException:
            return False

    with cf.ThreadPoolExecutor(max_workers=20) as ex:
        results = list(ex.map(hit, range(a.RATE_LIMIT * 4)))

    assert sum(results) == a.RATE_LIMIT
