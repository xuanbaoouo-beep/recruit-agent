"""
数据库访问层：Postgres 连接池 + 两个查询小工具。

为什么单独一个文件：
  候选人和会话都存在同一个库里。如果每个模块各写一套连接代码，
  将来换密码、换地址就得改好几处，总有漏掉的地方。
  统一在这里进口，改一处全生效。

和 SQLite 版本的三个差别（都是换库必须知道的）：
  ① 不再自己拼文件路径，而是用"连接串"告诉驱动去哪台机器的哪个库
  ② 占位符从 ? 变成 %s
  ③ 连接要复用（连接池），不能每次查询都新建一个
"""

import atexit
import os

from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

load_dotenv()

# 连接串格式：postgresql://用户名:密码@主机:端口/库名
# 注意端口是 5433，不是默认的 5432：
# 你本机还装着一个 PostgreSQL 18 服务，它占着 5432，
# 所以容器改成"宿主机 5433 → 容器 5432"（docker run 里的 -p 5433:5432）
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:devpass@localhost:5433/recruit",
)

# 池子先不建。原因：模块被 import 时不代表就要用数据库，
# 比如 CI 里跑单元测试，根本没起 Postgres，提前建池会一路报警告。
_pool = None


def _get_pool():
    """第一次真正要查库时才建池，之后一直复用这个池子。"""
    global _pool
    if _pool is None:
        # min_size=1：先备 1 条连接；max_size=5：最多同时借出 5 条，超了排队
        _pool = ConnectionPool(
            DATABASE_URL,
            min_size=1,
            max_size=5,
            timeout=10,      # 借不到连接最多等 10 秒，避免请求永久挂住
            open=False,
        )
        _pool.open()
        # 程序退出时把池子关掉。
        # 不关的话，池子里的后台线程会一直活着，Python 退出时会等它们 5 秒，
        # 然后打印一串 "couldn't stop thread 'pool-1-worker'"，看着像报错，其实是没收尾。
        atexit.register(_pool.close)
    return _pool


def query(sql, params=()):
    """
    查询，返回 [{'列名': 值}, ...]。

    with 的两个作用：
      pool.connection()  → 用完自动把连接还回池子（不是关掉）
      conn.cursor()      → 用完自动关闭游标
    少写任何一个，连接就会泄漏，池子很快被借空。
    """
    with _get_pool().connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return cur.fetchall()


def execute(sql, params=()):
    """
    写入（INSERT / UPDATE / DELETE），返回影响的行数。

    Postgres 默认不会自动提交，不 commit 的话这行数据在别人眼里等于不存在，
    连接断开时还会被回滚掉。
    """
    with _get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            conn.commit()
            return cur.rowcount
