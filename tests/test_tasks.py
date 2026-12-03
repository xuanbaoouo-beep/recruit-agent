"""
任务队列的测试。

不调模型、不联网：真正干活的部分换成一个两行的替身函数 double()。
要守住的三条规则：
  ① 入队的任务，API 那条 Redis 连接能原样读回来
  ② worker 真能把任务执行完，结果能查到
  ③ 查不存在的 id 要返回 404，而不是 500

关于环境：需要真的 Redis。没起就跳过，而不是报错，
否则没装 Redis 的机器上跑 pytest 会一片红，让人误以为是代码坏了。
"""

import uuid

import pytest
from fastapi import HTTPException
from rq import Queue, SimpleWorker
from rq.job import Job

import agent_server as a


def double(n):
    """替身任务：worker 会真的调用它，但它不联网、不花钱。"""
    return n * 2


@pytest.fixture
def conn():
    """确认 Redis 活着，然后把 RQ 专用连接交给用例用。"""
    client = a._get_rq_redis()
    try:
        client.ping()
    except Exception:
        pytest.skip("本机没有可用的 Redis，跳过任务队列测试")
    return client


@pytest.fixture
def queue(conn):
    """
    每个用例用一条独立的随机队列，用完删掉。

    为什么不直接用生产的 default 队列：
      你本地很可能正开着 worker。测试往 default 里塞任务，
      会被它当真活干（替身函数没事，但队列会被搅乱），
      而且两条用例之间还可能互相抢单。
    """
    q = Queue(f"test-{uuid.uuid4().hex}", connection=conn)
    yield q
    q.delete()
    # 队列删掉了，但每个 job 自己的 key 还在（默认 500 秒后过期）。
    # 用过的 job 随它过期即可，不值得为测试再写一堆清理代码。


def test_job_survives_roundtrip(queue, conn):
    """
    入队后立刻用 API 那条连接读回来。

    这条用例是"zlib 坑"的守门员：RQ 会把任务数据压缩后存进 Redis，
    如果用开了 decode_responses=True 的连接去读，会抛 UnicodeDecodeError，
    接口那边就伪装成 404。这条用例能第一时间发现它。
    """
    job = queue.enqueue("tests.test_tasks.double", 21)

    fetched = Job.fetch(job.id, connection=conn)

    assert fetched.id == job.id
    assert fetched.get_status() == "queued"


def test_worker_executes_and_stores_result(queue, conn):
    """worker 跑完后，状态变 finished，结果能从 Redis 读回来。"""
    job = queue.enqueue("tests.test_tasks.double", 21)

    # burst=True：把这批任务干完就退出，不会挂着等新任务。
    # 测试里必须用 SimpleWorker——Windows 上没有 fork()，默认的 Worker 起不来。
    SimpleWorker([queue], connection=conn).work(burst=True)

    # worker 是在别的"进程"里改的状态，本地的 job 对象还是旧的，要重新读一次
    job.refresh()

    assert job.get_status() == "finished"
    assert job.return_value() == 42


def test_unknown_task_id_returns_404(monkeypatch):
    """查一个不存在的（但格式合法的）id，必须是 404。"""
    monkeypatch.setenv("SERVICE_TOKEN", "test-token")

    with pytest.raises(HTTPException) as err:
        a.get_task("no-such-job", "Bearer test-token")

    assert err.value.status_code == 404


def test_malformed_task_id_returns_404(monkeypatch):
    """
    id 里带中文/空格这类非法字符时，也要是 404 而不是 500。

    这条守的是"别让错误信息泄漏成 500"：对调用方来说，
    "这个格式根本不可能是我们的 id" 和 "查不到" 是一回事。
    """
    monkeypatch.setenv("SERVICE_TOKEN", "test-token")

    with pytest.raises(HTTPException) as err:
        a.get_task("带中文的id", "Bearer test-token")

    assert err.value.status_code == 404
