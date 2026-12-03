"""
会话存储：把每个 session_id 的 messages 存进 Postgres。

设计取舍没变：整个 messages 列表序列化成一个 JSON 字符串存一列。
  - 读写简单：一次一行，json.loads / json.dumps 就完事
  - 缺点：无法按内容查询（比如"找出所有问过张三的会话"）

从 SQLite 迁过来的两个改动：
  ① 连接改走 db.py 的连接池，占位符 ? → %s
  ② INSERT OR REPLACE → INSERT ... ON CONFLICT DO UPDATE
"""

import json
from datetime import datetime

from db import execute, query


def init_db():
    """
    建表。IF NOT EXISTS 保证服务每次启动都能安全调用。
    类型说明：全部用 TEXT，updated_at 存 ISO 字符串，方便人直接看。
    """
    execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            messages   TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def load(session_id, default_messages):
    """读取会话历史；第一次来的会话没有行，就返回调用方给的默认 messages。"""
    rows = query(
        "SELECT messages FROM sessions WHERE session_id = %s", (session_id,)
    )
    if not rows:
        return default_messages
    return json.loads(rows[0]["messages"])


def save(session_id, messages):
    """
    保存会话历史（整段覆盖）。

    ON CONFLICT (session_id)：撞主键冲突时走 DO UPDATE，否则正常插入。
      - 第一次来的会话：没有冲突，直接 INSERT
      - 老会话：冲突，改 messages 和 updated_at
    EXCLUDED 是 Postgres 的特殊名字，代表"这次本来要插入的那一行"，
    所以 EXCLUDED.messages 就是本次要写入的新内容。

    为什么不用 SQLite 那种 INSERT OR REPLACE：
      它等于先 DELETE 再 INSERT，行会被重建；一旦以后有别的表引用这个会话，
      引用就断了。ON CONFLICT 是原地更新，不会断引用。
    """
    execute(
        """
        INSERT INTO sessions (session_id, messages, updated_at)
        VALUES (%s, %s, %s)
        ON CONFLICT (session_id) DO UPDATE
        SET messages = EXCLUDED.messages,
            updated_at = EXCLUDED.updated_at
        """,
        (
            session_id,
            json.dumps(messages, ensure_ascii=False),
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
