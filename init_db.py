"""
把 data/resumes.json 导入 Postgres 的 candidates 表。

和 SQLite 版 init_db.py 的区别：
  ① 不再连文件，改走 db.py 的连接池
  ② 占位符从 ? 换成 %s
  ③ 建表语句用 IF NOT EXISTS，脚本可以反复跑（幂等）
"""

import json
from pathlib import Path

from db import execute, query

BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "resumes.json"

# 字段类型说明：
#   TEXT 能存不定长字符串（姓名、学历、城市、日期都当文本存，日期不做运算就不必用 DATE）
#   INTEGER 存整数年限
execute(
    """
    CREATE TABLE IF NOT EXISTS candidates (
        name       TEXT PRIMARY KEY,
        degree     TEXT,
        years      INTEGER,
        address    TEXT,
        applied_at TEXT
    )
    """
)

# 先清空再导入：保证脚本跑多少次，表里都是"当前这份简历数据"，不会翻倍
execute("DELETE FROM candidates")

resumes = json.loads(DATA_FILE.read_text(encoding="utf-8"))
for r in resumes:
    execute(
        """
        INSERT INTO candidates (name, degree, years, address, applied_at)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (r["name"], r["degree"], r["years"], r["address"], r["applied_at"]),
    )

# 写完立刻读回来确认：不确认的话，你可能对着一个空表调试半小时
print("候选人数量：", query("SELECT count(*) AS n FROM candidates")[0]["n"])
print(
    "上海 2 年以上：",
    [row["name"] for row in query(
        "SELECT name FROM candidates WHERE address = %s AND years >= %s",
        ("上海", 2),
    )],
)
