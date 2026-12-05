"""
会话存储：把「某个用户 + 某个会话」的历史存进 Postgres。

============================== 为什么主键要加 user_id ==============================

旧版本里 session_id 完全由客户端提供，服务端拿到就直接读写：

    load("u001")   → 返回 u001 这个会话的全部消息
    save("u001")   → 覆盖写回

这意味着：任何人只要猜到别人的 session_id，就能读到别人的完整对话。
token 只能证明「你有权调用接口」，不能证明「这个会话属于你」——
这是两个不同的问题，旧代码把它们混在一起了。

改法：把主键从 session_id 变成 (user_id, session_id)，所有读写都必须同时给出两个值。
即使用户猜到别人的 session_id，user_id 对不上，数据库里也查不到那一行。

============================== 老表怎么平滑升级 ==============================

旧表是 sessions(session_id PRIMARY KEY, ...)，可能已经存了数据。
init_db() 每次启动都会执行下面四步，保证新库、老库都能用：

  ① CREATE TABLE IF NOT EXISTS
     新库直接建出带 user_id 的表；老库这一步是空操作。
  ② ALTER TABLE ... ADD COLUMN IF NOT EXISTS
     老库补上 user_id 列；旧数据自动落到默认值 'demo'，不会因为加列而失败。
  ③ ALTER TABLE ... DROP CONSTRAINT IF EXISTS sessions_pkey
     去掉旧的「session_id 单列主键」，否则同一个 session_id 不能属于两个用户。
  ④ CREATE UNIQUE INDEX IF NOT EXISTS
     换成 (user_id, session_id) 唯一索引。

为什么第 ④ 步用唯一索引，而不是 ADD PRIMARY KEY：
  Postgres 没有 "ADD CONSTRAINT IF NOT EXISTS" 语法，
  如果每次启动都 ADD PRIMARY KEY，第二次就会报「约束已存在」。
  唯一索引本身就带唯一约束，ON CONFLICT 也认它，效果等价且可以重复执行。

============================== 存储格式没变 ==============================

整个 messages 列表序列化成一个 JSON 字符串存一列。
  - 优点：读写简单，一次一行，json.loads / json.dumps 就完事
  - 缺点：无法按内容查询（比如"找出所有问过张三的会话"）
如果以后要做会话质检，就应该拆出 messages 明细表，而不是继续往 JSON 里塞。

============================== 多出来的 memory 列 ==============================

除了逐字的 messages，还存一列 memory（当前候选人 / 城市、年限等筛选条件）。
它和 messages 是两回事：
  - messages 是"说过什么"，会随着裁剪被丢掉；
  - memory 是"记住什么"，几轮之后依然在，用来理解「他」「那个候选人」这类指代。
memory 由会话层之外的小模型调用产出，形态是 JSON 字符串，同样整段覆盖写。
"""

import json
from datetime import datetime

from db import execute, query


def init_db():
    """
    建表 + 迁移。幂等：服务每次启动都可以安全调用。

    五步为什么是现在这个顺序：
      - 先建表：新环境从零开始时，后面几步才有表可改。
      - 再补列：老环境必须先把 user_id 和 memory 补上，唯一索引才能建。
      - 再删旧主键：旧主键会阻止"同一个 session_id 属于两个用户"，
        必须在建新索引之前删掉。
      - 最后建唯一索引：给 ON CONFLICT (user_id, session_id) 提供落点。

    每一步都带 IF EXISTS / IF NOT EXISTS，
    所以重复启动不会报错，也不会重复加锁——第二次执行时数据库直接跳过。
    """
    execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            user_id    TEXT NOT NULL DEFAULT 'demo',
            session_id TEXT NOT NULL,
            messages   TEXT NOT NULL,
            memory     TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL
        )
        """
    )

    # 老库补列。DEFAULT 'demo' 不只是给新行用的：
    # 加列时 Postgres 会把已有行都填成 'demo'，旧会话因此仍然读得出来。
    execute(
        "ALTER TABLE sessions "
        "ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT 'demo'"
    )

    # 结构化记忆（当前候选人 / 筛选条件）。
    # 不单开一张表：它和会话是一对一、永远整段一起读写，
    # 拆表只会多一次 join，换不来任何好处。
    # DEFAULT '{}' 让老库里的行直接有一份"空记忆"，读的时候不用判空。
    execute(
        "ALTER TABLE sessions "
        "ADD COLUMN IF NOT EXISTS memory TEXT NOT NULL DEFAULT '{}'"
    )

    # 去掉旧的单列主键。约束名是 Postgres 默认生成的 sessions_pkey。
    execute("ALTER TABLE sessions DROP CONSTRAINT IF EXISTS sessions_pkey")

    # 新的唯一约束。注意列的顺序就是索引顺序：
    # 查询条件永远是 "user_id = ? AND session_id = ?"，
    # 所以 user_id 放前面，能让索引直接定位到某个用户的全部会话。
    execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS sessions_user_session_uidx
        ON sessions (user_id, session_id)
        """
    )


def load(user_id, session_id, default_messages):
    """
    读取某个用户的某个会话，返回 (messages, memory)。

    没有这个会话时返回 (调用方给的默认 messages, {})——
    空字典表示"还没有任何记忆"，调用方据此决定要不要往 system 里拼。

    为什么两个值一起返回、而不是开两个函数：
      它们在同一行里，多开一个函数就是多一次查库；
      而且"历史 + 记忆"本来就要成套使用，分开查容易忘记同步。

    参数顺序刻意把 user_id 放第一位：
      调用方写 load(user_id, session_id, ...) 时，两个身份参数必须同时出现，
      不容易出现"只传了 session_id"的漏写——漏写会直接 TypeError，而不是静默越权。

    为什么 WHERE 要带 user_id：
      这是本次修复的核心。SQL 里多一个条件，就越权读不到别人的行；
      只靠应用层 if 判断容易在某个分支漏掉，放在 SQL 里是最后一道闸。
    """
    rows = query(
        "SELECT messages, memory FROM sessions WHERE user_id = %s AND session_id = %s",
        (user_id, session_id),
    )
    if not rows:
        return default_messages, {}

    row = rows[0]
    # memory 列有 DEFAULT '{}'，但老库迁移前写过的行理论上可能是空串，
    # 所以这里 `or "{}"` 兜一下，避免 json.loads("") 直接抛异常把历史也一起读废。
    memory = json.loads(row.get("memory") or "{}")
    return json.loads(row["messages"]), memory


def save(user_id, session_id, messages):
    """
    保存某个用户的某个会话（整段覆盖）。

    ON CONFLICT (user_id, session_id)：撞唯一索引时走 DO UPDATE，否则正常插入。
      - 第一次来的会话：没有冲突，直接 INSERT
      - 老会话：冲突，改 messages 和 updated_at
    EXCLUDED 是 Postgres 的特殊名字，代表"这次本来要插入的那一行"，
    所以 EXCLUDED.messages 就是本次要写入的新内容。

    为什么不用 SQLite 那种 INSERT OR REPLACE：
      它等于先 DELETE 再 INSERT，行会被重建；一旦以后有别的表引用这个会话，
      引用就断了。ON CONFLICT 是原地更新，不会断引用。

    注意：冲突目标必须写 (user_id, session_id)，
    不能只写 (session_id)——否则两个用户可以互相覆盖对方的会话。

    注意：这里只写 messages，不碰 memory。
      记忆是另一条独立的写入路径（save_memory），因为它的更新是"尽力而为"的：
      抽记忆失败时这一轮对话照样要存下来，两条路径分开才能互不牵连。
      插入新行时 memory 走列默认值 '{}'，不会因为"没给记忆"而违反 NOT NULL。
    """
    execute(
        """
        INSERT INTO sessions (user_id, session_id, messages, updated_at)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (user_id, session_id) DO UPDATE
        SET messages = EXCLUDED.messages,
            updated_at = EXCLUDED.updated_at
        """,
        (
            user_id,
            session_id,
            json.dumps(messages, ensure_ascii=False),
            datetime.now().isoformat(timespec="seconds"),
        ),
    )


def save_memory(user_id, session_id, memory):
    """
    单独写这一轮抽出来的结构化记忆。

    为什么整段覆盖、不在 SQL 里做增量更新：
      合并逻辑在应用层（新值覆盖旧值、空值不覆盖），这里只负责存结果。
      让 SQL 也参与合并，规则就分散在两处，查一个 bug 得看两个地方。

    为什么用 UPDATE 而不是 INSERT ... ON CONFLICT：
      记忆永远依附于某个已存在的会话（调用方是先 save 历史、再 save 记忆）。
      如果这行不存在，说明本轮连历史都没存下来（比如客户端流式中途断开），
      这时插一行只有记忆、没有 messages 的空会话反而更糟——
      下次 load 会读到空历史，连 system 都丢了。
      更新到 0 行就当作"本轮记忆没写成"，不影响任何其他数据。
    """
    execute(
        "UPDATE sessions SET memory = %s, updated_at = %s "
        "WHERE user_id = %s AND session_id = %s",
        (
            json.dumps(memory, ensure_ascii=False),
            datetime.now().isoformat(timespec="seconds"),
            user_id,
            session_id,
        ),
    )
