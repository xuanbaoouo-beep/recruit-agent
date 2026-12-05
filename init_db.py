"""
把 data/resumes.json 导入 Postgres 的 candidates 表。

和 SQLite 版 init_db.py 的区别：
  ① 不再连文件，改走 db.py 的连接池
  ② 占位符从 ? 换成 %s
  ③ 建表语句用 IF NOT EXISTS（此处改为先 DROP 再建，理由见下）
  ④ skills 用 TEXT[]、profile 用 JSONB：简历里的"技能列表""经历列表"
     本来就不是单个值，硬塞进一个字符串只会让后面每次查询都要自己 split

为什么这一版要 DROP 再 CREATE：
  上一版表结构只有 name/degree/years/address/applied_at 五列。
  候选人数据这一轮从 5 条假的换成 12 条接近真实的，
  新增了 school / major / graduation_year / job_status / skills / profile 等列。
  CREATE TABLE IF NOT EXISTS 遇到"表已存在"会直接跳过，
  旧表不会自动长出这些列，后面 INSERT 就会报"column does not exist"。
  而这张表的数据源就是 data/resumes.json（在版本库里），
  每次跑这个脚本都会整套重新导入，所以直接删表重建是安全的、也是幂等的。
  注意：只删 candidates，不动 sessions / tasks 这些运行时数据表。
"""

import json
from pathlib import Path

from psycopg.types.json import Jsonb

from db import execute, query

BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "resumes.json"

# 先删后建，保证脚本跑多少次，表结构都和本文件一致（幂等）
execute("DROP TABLE IF EXISTS candidates")

# 字段类型说明（每一项都对应"线上真的要回答什么问题"）：
#   TEXT      不定长字符串。日期也当文本存：简历里的时间是"2026.07""至今"
#             这种非标准格式，转 DATE 要先清洗，反而把脏数据挡在门外
#   INTEGER   整数年限 / 天数 / 月数，能直接做 >= 比较
#   TEXT[]    Postgres 数组。技能是天然的多值字段，
#             用数组才能写"包含 Python"这种查询（skills @> ARRAY['Python']），
#             换成逗号分隔字符串就只能 LIKE，既慢又容易误匹配
#   JSONB     JSON 二进制存储，可建索引、可用 -> 取值。
#             工作经历、项目、自我介绍这些"结构不固定"的内容放这里，
#             将来简历格式变（加一个"获奖经历"）不用改表结构
execute(
    """
    CREATE TABLE candidates (
        name             TEXT PRIMARY KEY,
        city             TEXT NOT NULL,
        degree           TEXT NOT NULL,
        school           TEXT,
        major            TEXT,
        graduation_year  INTEGER,
        years            INTEGER NOT NULL DEFAULT 0,
        job_status       TEXT,
        expected_role    TEXT,
        available_days   INTEGER,
        available_months INTEGER,
        skills           TEXT[],
        profile          JSONB,
        applied_at       TEXT,
        source           TEXT
    )
    """
)

# ---------------- 给筛选查询建索引 ----------------
# filter_candidates 的 SQL 是：
#     WHERE city = ANY(...) AND years >= ?
# 没有索引时，Postgres 只能把整张表逐行读一遍（全表扫描）。
# 现在只有 12 条数据感觉不出来，但"按城市 + 年限筛人"是招聘系统最常用的查询，
# 数据涨到几万条后，全表扫描会从毫秒级变成肉眼可见的卡顿。
#
# 为什么是 (city, years) 这个顺序：
#   复合索引按"第一列 → 第二列"的顺序生效。
#   city 是等值条件（= 某几个城市），放在前面能先把范围缩到某个城市；
#   years 是范围条件（>=），放在后面继续在结果里过滤。
#   如果反过来写成 (years, city)，范围条件会让后面的列很难用上。
execute(
    "CREATE INDEX IF NOT EXISTS idx_candidates_city_years "
    "ON candidates (city, years)"
)

# 技能是"是否包含某个值"的查询（skills @> ARRAY['Python']）。
# B-tree 索引对数组包含判断无效，必须用 GIN。
# 这是"按技能找人"能不能从全表扫描变成索引命中的关键。
execute(
    "CREATE INDEX IF NOT EXISTS idx_candidates_skills "
    "ON candidates USING GIN (skills)"
)

# 先清空再导入：保证脚本跑多少次，表里都是"当前这份简历数据"，不会翻倍。
# 上面已经 DROP 过整张表，这一句在逻辑上是冗余的；
# 保留它是为了"哪天改成不删表只清数据"时，不用回来补这一步。
execute("DELETE FROM candidates")

resumes = json.loads(DATA_FILE.read_text(encoding="utf-8"))
for r in resumes:
    execute(
        """
        INSERT INTO candidates (
            name, city, degree, school, major, graduation_year, years,
            job_status, expected_role, available_days, available_months,
            skills, profile, applied_at, source
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            r["name"],
            r["city"],
            r["degree"],
            r["school"],
            r["major"],
            r["graduation_year"],
            r["years"],
            r["job_status"],
            r["expected_role"],
            r["available_days"],
            r["available_months"],
            r["skills"],
            # 字典不能直接塞进 JSONB 占位符：psycopg 会把它当成"行"去适配.
            # Jsonb(...) 才是明确告诉驱动"请序列化成 JSON".
            Jsonb(r["profile"]),
            r["applied_at"],
            r["source"],
        ),
    )

# 写完立刻读回来确认：不确认的话，你可能对着一个空表调试半小时
print("候选人数量：", query("SELECT count(*) AS n FROM candidates")[0]["n"])
print(
    "上海 3 年以上：",
    [
        row["name"]
        for row in query(
            "SELECT name FROM candidates WHERE city = %s AND years >= %s",
            ("上海", 3),
        )
    ],
)
print(
    "会 Python 的人：",
    [
        row["name"]
        for row in query(
            "SELECT name FROM candidates WHERE skills @> ARRAY['Python']::text[]"
        )
    ],
)
