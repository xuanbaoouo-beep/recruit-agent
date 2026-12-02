"""
会话存储：把每个 session_id 的 messages 存进 SQLite。

为什么需要这个东西：
  之前的 SESSIONS = {} 存在进程内存里，
    - uvicorn 一重启，所有对话清零
    - 将来开两个进程/两台机器，彼此看不到对方的会话
  上线服务不能这样，历史必须落盘。

设计取舍：为什么不把每条 message 拆成一行？
  拆表的话要建 messages 表（session_id, role, content, tool_calls, ...），
  字段会越来越复杂，而且每次都要"按顺序读回来"。
  这里直接把整个 messages 列表序列化成一个 JSON 字符串，存在一列里：
    - 读写简单：一次一行，json.loads / json.dumps 就完事
    - 缺点：无法按内容查询（比如"找出所有问过张三的会话"）
  企业里两种都用：会话整体读写用 JSON 列，需要分析时另外做同步到数仓。
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_FILE = Path(__file__).parent / "data" / "recruit.db"


def _connect():
    """打开连接。单独抽出来，是为了三个函数用同一套配置，改一处就够。"""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row      # 让查询结果能按列名取值 r["messages"]
    return conn


def init_db():
    """
    建表。用 IF NOT EXISTS，所以可以每次启动都调一次，重复调用不会报错。
    这叫"幂等"——同一个操作执行多次，结果和执行一次一样。
    """
    conn = _connect()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,   -- 会话号，一个会话一行
            messages   TEXT NOT NULL,      -- 整个 messages 列表的 JSON 字符串
            updated_at TEXT NOT NULL       -- 最后更新时间，方便排查"这条会话多久没动了"
        )
        """
    )
    conn.commit()
    conn.close()


def load(session_id, default_messages):
    """
    读取会话历史。
    没找到（第一次来）就返回 default_messages，由调用方决定新会话长什么样。
    """
    conn = _connect()
    row = conn.execute(
        "SELECT messages FROM sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    conn.close()

    if row is None:
        return default_messages
    return json.loads(row["messages"])


def save(session_id, messages):
    """
    保存会话历史（整段覆盖）。

    为什么用 INSERT OR REPLACE 而不是 UPDATE：
      第一次来的会话还没有行，UPDATE 会改 0 行、什么也没存下。
      INSERT OR REPLACE = "有就整行替换，没有就插入"，两种场景一句话搞定。
      （它等于先 DELETE 再 INSERT，所以自增 id 会变，这里我们不用自增 id，没影响。）
    """
    conn = _connect()
    conn.execute(
        "INSERT OR REPLACE INTO sessions (session_id, messages, updated_at) VALUES (?, ?, ?)",
        (
            session_id,
            json.dumps(messages, ensure_ascii=False),   # ensure_ascii=False 保证中文可读
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()       # 不 commit 等于没写
    conn.close()
