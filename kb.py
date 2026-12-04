"""
知识库（RAG 的"R"）：文档 → 切块 → 建索引 → 存 Postgres → 按关键词检索。

================================ 这个文件在干什么 ================================

RAG = Retrieval-Augmented Generation（检索增强生成）。
一句话：让模型"先翻书，再回答"，而不是把整本书背下来塞进提示词。

为什么需要它：
  现在 match_candidate_to_jd 是"把整份 JD 塞进 prompt"。资料一长就三个问题：
    ① 塞不下（模型有上下文上限）
    ② 很贵（每塞一次都按 token 付钱）
    ③ 重点被淹没（资料越多，模型越容易忽略真正相关的那段）

RAG 的做法是：先把资料切碎存好，用户提问时只捞出最相关的几段，
只把这几段塞进提示词。

完整链路（本文件只负责前两步 + 检索，第三步在下一步做）：

    离线（提前做一次）              在线（每次提问）
    ┌──────────────┐              ┌──────────────┐
    │ kb 文档 .md  │              │  用户的问题   │
    └──────┬───────┘              └──────┬───────┘
           │ 切块 split_chunks            │ 同样切成"二元字组"
           ▼                              ▼
    ┌──────────────┐              ┌──────────────┐
    │ doc_chunks 表│◄── 检索 ─────│  search()    │
    │ 含 tsv 索引  │              └──────┬───────┘
    └──────────────┘                     │ 最相关的 3 段原文
                                         ▼
                                  ┌──────────────┐
                                  │ 塞进 prompt  │
                                  │ 模型据此回答 │
                                  └──────────────┘

================================ 三个必须先懂的概念 ================================

1) 切块（chunk）
   文档太长不能整篇塞。要切成小段，每段单独存、单独检索。
   切得好不好直接决定检索质量：切在句子中间，这段自己都读不懂，
   检出来也没用。

2) 索引（index）
   数据量大时，"按内容找段落"如果每行都要读一遍原文，会很慢。
   索引是提前建好的"词 → 有哪些段落包含它"的目录，查目录比翻全书快得多。
   本项目用的是 Postgres 的全文检索索引（GIN），不是向量索引。

3) 二元字组（bigram）
   中文没有空格，而 Postgres 的全文检索是按空格/标点切词的。
   直接塞中文进去，一整句只会被当成「一个词」（实测：'员工每年享有五天年假':1），
   用户搜"年假"永远命中不了。
   解决办法：自己先把中文按"每两个字一组"切开，用空格连起来再交给 Postgres。
     "员工每年享有五天年假" → "员工 工每 每年 年享 享有 有五 五天 天年 年假"
   这样"年假"这个词就真的出现在索引里了。
   代价是切得粗、会有"工每""年享"这种没意义的组合，但检索是"先召回、再排序"，
   噪声会被后面的打分压下去。

================================ 本文件的两个入口函数 ================================

  build()  一次性执行：把 data/kb/*.md 全部切块、建索引、写进数据库
  search() 每次提问时执行：给一个问题，返回最相关的几段原文

把它包成工具交给模型（下一步），RAG 就闭环了。
"""

import re                 # 正则：用来做文本切分和匹配
from pathlib import Path  # 面向对象的路径操作，比字符串拼路径安全

import db                 # 项目自己的数据库层：db.query() 查、db.execute() 写

# ---------------- 配置 ----------------
# Path(__file__) 是"本文件自己的路径"；.parent 取它所在目录；
# 用 "/" 拼子目录，Path 在 Windows 上会自动转成反斜杠，不用手写 \\
# 写成"绝对路径"而不是 "data/kb" 的原因：相对路径取决于"你在哪个目录敲命令"，
# 换个目录运行就找不到了。
KB_DIR = Path(__file__).parent / "data" / "kb"

# 每次检索取几段。
#   取太少 → 可能漏掉关键信息；
#   取太多 → 等于没检索（噪声全塞给模型，还多花钱）。
# 3 是这个规模下的经验值。
TOP_K = 3

# 每块最多多少字。
#   太短 → 一句半句，缺上下文；
#   太长 → 一段里混了好几个主题，检索时区分度下降。
CHUNK_SIZE = 240


def bigrams(text):
    """
    把文本变成「二元字组」串：员工每年 → 员工 工每 每年

    为什么必须有这一步（再强调一次，这是整个方案的地基）：
      Postgres 的全文检索按"词"建索引，而它不认识中文词边界。
      不做这一步，中文整句只会变成一个词，检索直接失效。

    参数：
      text  原始文本（一段话或一个问题）

    返回：
      字符串，形如 "员工 工每 每年"，词与词之间用**单个空格**分隔。
      为什么必须是空格：Postgres 的 'simple' 分词配置正是按空白/标点切词，
      用空格隔开，它才能把这些字组分别收进索引。

    注意：这个函数同时用于「建索引」和「用户提问」两边。
      两边必须用同一套切法，否则切出来的词对不上，检索必然失败——
      这是搜索引擎里"索引端与查询端必须一致"的最小体现。
    """
    # ① 去掉所有空白（空格、换行、制表符）。
    #    \s 表示任意空白字符，+ 表示连续一个或多个，re.sub 把它们替换成空串。
    #    为什么去掉：空白不携带语义，留在里面只会切出一堆含空格的废字组。
    text = re.sub(r"\s+", "", text)

    # ② 中文：每两个字取一组。
    #    这是一个列表推导式，等价于下面几行普通循环，只是写得更紧凑：
    #        grams = []
    #        for i in range(len(text) - 1):
    #            if re.fullmatch(...): grams.append(text[i:i+2])
    #
    #    逐个看里面的零件：
    #      text[i:i+2]        ← 切片：从第 i 个字符开始，取 2 个字符
    #      range(len(text)-1) ← 为什么减 1：最后一个字没有"后一个字"配成对，
    #                           不减就会切出只有一个字的残片
    #      re.fullmatch(...)  ← 要求整个两字串都匹配才算数（只要有一个字是标点就丢）
    #      [\u4e00-\u9fa5]    ← 汉字在 Unicode 里的常用区间（基本汉字区）
    #      {2}                ← 连续两个这样的字符
    grams = [
        text[i:i + 2]
        for i in range(len(text) - 1)
        if re.fullmatch(r"[\u4e00-\u9fa5]{2}", text[i:i + 2])
    ]

    # ③ 英文和数字：整段原样保留。
    #    为什么不也切成两半：英文单词本身就有空格分隔，
    #    "deepseek" 切成 "de ep pe..." 反而会破坏语义。
    #    [A-Za-z0-9]+ 表示"连续的字母或数字"。
    #    grams += ... 是把新列表追加到原列表后面（列表的原地扩展）。
    grams += re.findall(r"[A-Za-z0-9]+", text)

    # ④ 用单个空格拼成字符串。
    #    " ".join(列表) 的意思是：用空格作为胶水，把列表里的每个元素粘起来。
    #    这正好是 Postgres 'simple' 分词器切词的依据。
    return " ".join(grams)


def split_chunks(text, size=CHUNK_SIZE):
    """
    把一篇文章切成若干块。策略：先按空行分段，段太长再按句号切短。

    为什么按段落切，而不是每 240 字硬切一刀：
      段落是作者自己划的"一个意思"。硬切很容易切在句子中间，
      检出来的片段自己都不完整，模型看了更糊涂。
      这条原则叫"语义完整优先于长度整齐"。

    参数：
      text  整篇文档的文本
      size  单块上限（默认取上面的 CHUNK_SIZE）

    返回：
      字符串列表，每个元素是一块内容
    """
    # re.split(r"\n\s*\n", text)：按"空行"切。
    #   \n\s*\n 的意思是：一个换行 + 中间可能有空白 + 又一个换行，
    #   也就是 Markdown 里两段之间的那个空行。
    # p.strip() 去掉每段首尾的空白字符。
    # if p.strip() 过滤掉切出来的空串（连续多个空行时会切出空串）。
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks = []
    for part in parts:
        # while 而不是 if：一段可能要切成好几块，所以反复切直到它够短。
        while len(part) > size:
            # rfind("。", 0, size)：在"前 size 个字符"范围内，从右往左找最后一个句号。
            # 从右往左找，是为了让切下来的那块尽量长（切得少、块更完整）。
            # 如果这一段前 size 个字符里根本没有句号，rfind 会返回 -1。
            cut = part.rfind("。", 0, size)

            # 三元表达式：找到句号就切在句号后面（+1 把句号本身留在前一块里），
            # 一个句号都没有就只能硬切在 size 处。
            # 注意判断的是 cut > 0 而不是 cut >= 0：
            #   -1 表示"没找到"，但 0 表示"句号在开头"，那种情况切出来是空串，一样要排除。
            cut = cut + 1 if cut > 0 else size

            # part[:cut] 取前 cut 个字符，作为一块
            chunks.append(part[:cut])

            # part[cut:] 取剩下的部分，继续下一轮 while
            part = part[cut:]

        # 循环结束后剩下的尾巴（长度已经不超过 size）单独成一块。
        # if part 是防止空串被塞进结果。
        if part:
            chunks.append(part)

    return chunks


def _doc_title(text):
    """
    取出文档第一行的一级标题（Markdown 里以 # 开头的那行），返回纯文字。

    为什么需要它：
      标题就是整篇文档的"主题词"。但在按段落切块时，
      "# 招聘流程说明" 这一行通常自成一段（或者被当成空行前的杂行丢掉），
      结果正文的每一块里都不包含"流程"两个字。
      用户问"面试流程"时，明明文档就叫《招聘流程说明》，却检索不到。

    返回空串表示这份文档没有标题，调用方自己决定怎么处理。
    """
    stripped = text.strip()
    if not stripped:
        return ""

    first_line = stripped.splitlines()[0]
    if first_line.startswith("#"):
        # lstrip("#") 去掉开头所有的 #，再 strip() 去掉两边的空格
        return first_line.lstrip("#").strip()
    return ""


def build():
    """
    重建整张索引表：建表 → 建索引 → 清空 → 逐文档切块写入。

    什么时候跑：文档有改动时手动跑一次即可（python kb.py）。
    不需要每次请求都跑——索引是"离线准备好的东西"，这正是 RAG 能便宜的原因。

    为什么每次都清空重建（全量）：
      知识库只有几十块，全量重建几十毫秒，比写"增量更新"逻辑简单得多。
      如果将来涨到几万块，就要改成"按文档增量"：只重算改过的那份文件。
      这是一个典型的"先用简单方案，等规模上来了再优化"的取舍。
    """
    # ---- 建表 ----
    # CREATE TABLE IF NOT EXISTS：表不存在才创建，已存在就跳过（可重复执行）。
    #
    # 字段含义：
    #   id        SERIAL PRIMARY KEY
    #             SERIAL = 自增整数，插入时不用给值，数据库自动 +1；
    #             PRIMARY KEY = 主键，唯一且不为空，用来区分每一行。
    #   doc_name  这份文档的文件名（员工手册.md），检索结果要能告诉用户"出处"
    #   seq       这是文档里的第几块，便于把同一文档的块按原顺序展示
    #   content   块的原文。注意存的是**原文**，不是 bigram 串——
    #             给模型看、给用户看的必须是能读懂的原文。
    #   tsv       专门给检索用的索引列，存的是 bigram 之后的"词 + 位置"结构。
    #             数据库里 tsvector 类型就是干这个的，查询时不用自己解析。
    db.execute("""
        CREATE TABLE IF NOT EXISTS doc_chunks (
            id       SERIAL PRIMARY KEY,
            doc_name TEXT NOT NULL,
            seq      INT  NOT NULL,
            content  TEXT NOT NULL,
            tsv      tsvector NOT NULL
        )
    """)

    # ---- 建索引 ----
    # GIN 是 Postgres 里专门给"一个值里包含多个元素"的列用的索引类型，
    # tsvector 正好是这种（一行里装着几十个词）。
    # 不建它，每次检索都要把全表每一行都算一遍，表一大就慢得不能用。
    # IF NOT EXISTS：重复执行不会报错。
    db.execute("CREATE INDEX IF NOT EXISTS idx_doc_chunks_tsv ON doc_chunks USING GIN (tsv)")

    # ---- 清空旧数据 ----
    # 不带 WHERE 的 DELETE 就是清空整表。
    # 必须清空，否则重复运行会把同样的内容插两遍，检索结果里全是重复块。
    db.execute("DELETE FROM doc_chunks")

    # ---- 逐份文档切块入库 ----
    total = 0

    # KB_DIR.glob("*.md")：列出目录下所有 .md 文件。
    # sorted(...)：排序。为什么排序？让每次运行的处理顺序一致，
    # 否则 id 每次都可能不同，调试时对不上号。
    for path in sorted(KB_DIR.glob("*.md")):
        # read_text(encoding="utf-8")：按 UTF-8 读文本。
        # 一定要显式写编码：Windows 默认可能是 GBK，中文会乱码或直接报错。
        text = path.read_text(encoding="utf-8")

        # 把标题单独取出来，正文部分去掉标题那一行再切块。
        # 为什么要去掉：标题自成一个"段落"，切出来会变成一块只有六个字的碎片，
        # 检索到它等于什么信息都没给模型。
        lines = text.strip().splitlines()
        if lines and lines[0].startswith("#"):
            title = lines[0].lstrip("#").strip()
            body = "\n".join(lines[1:])
        else:
            title = ""
            body = text

        chunks = split_chunks(body)

        # enumerate(chunks) 同时拿到"下标 i"和"内容 content"，
        # i 就是要存进 seq 字段的顺序号。
        for i, content in enumerate(chunks):
            # 参数化查询：SQL 里写 %s 占位，真实值通过第二个参数传进去。
            # 为什么不用字符串拼接：
            #   ① 拼接会把内容里的单引号当成 SQL 语法，直接报错或者被注入；
            #   ② 用 %s 时驱动会自动做转义，安全。
            #
            # VALUES 里最后一个是 to_tsvector('simple', %s)：
            #   to_tsvector 是 Postgres 的函数，把一段文本转成"词 + 位置"的结构。
            #   'simple' 是分词配置名，含义是：只按空白/标点切，不做词干还原、不去停用词。
            #   我们传进去的已经是 bigram 串（词之间是空格），
            #   所以 'simple' 正好把它切成一个个字组——这就是两边要配合的地方。
            #
            # 注意这里给索引喂的是「标题 + 正文」，而 content 列存的只有正文：
            #   索引决定"能不能被搜到"，正文决定"模型看到什么"。
            #   两件事可以不一样——标题参与召回，但不必重复出现在每一块正文里，
            #   否则模型会看到十几次一样的标题，白花 token。
            db.execute(
                "INSERT INTO doc_chunks (doc_name, seq, content, tsv) "
                "VALUES (%s, %s, %s, to_tsvector('simple', %s))",
                (path.name, i, content, bigrams(f"{title} {content}")),
            )

        total += len(chunks)
        print(f"  {path.name}: {len(chunks)} 块")

    print(f"共 {total} 块，已建索引")


def search(question, k=TOP_K):
    """
    检索：给一个问题，返回最相关的 k 段。

    参数：
      question  用户的原始问题（自然语言，比如"年假有几天"）
      k         取几段（默认 TOP_K = 3）

    返回：
      [{'doc_name': ..., 'content': ..., 'score': ..., 'hits': ...}, ...]
      —— db.query 用的是 dict_row，所以每一行是"列名 → 值"的字典，不是元组。

    整条链路：
      问题 → bigrams()（和建索引时同一套切法）→ 拼成 tsquery → SQL 匹配 + 排序 → 取前 k 段
    """
    # ① 把问题也切成二元字组。
    #    .split() 按空格拆回列表，因为我们后面要逐个字组用。
    #    注意：这里必须和 bigrams() 在建索引时用的是同一个函数，
    #    "索引端和查询端切法一致"是检索能命中的前提。
    grams = bigrams(question).split()

    # ② 切完一个词都没有（比如用户只发了个标点），直接返回空，不用查库。
    if not grams:
        return []

    # ③ 拼 tsquery 字符串，形如：'年假' | '假有' | '有几' | '几天'
    #    - 每个字组要用单引号包起来，这是 to_tsquery 的语法要求；
    #    - 用 | 连接表示"或"（OR）：命中任意一个就算候选。
    #
    #    为什么用 OR 而不是 AND：
    #      一句话能切出十几个字组，要求它们同时出现在同一段里几乎不可能，
    #      用 AND 会一条都搜不到。
    #      OR 先"召回"一批候选，再用打分"排序"，这才是检索系统的正常做法
    #      （业界叫"召回 + 排序"两阶段）。
    #
    #    为什么这里拼字符串是安全的：
    #      grams 里的元素只可能是汉字或字母数字（bigrams 里已经过滤掉了标点和空白），
    #      不可能出现单引号，所以不会把查询串拼坏。
    tsquery_text = " | ".join(f"'{g}'" for g in grams)

    # ④ 执行查询。下面这段 SQL 逐行解释：
    #
    #   SELECT doc_name, content,              ← 要返回的列（原文，给模型看）
    #          ts_rank(tsv, q) AS score,       ← 词频打分，起个名字叫 score
    #          (SELECT count(*) ...) AS hits   ← 括号里是一个子查询：数这一块命中了几个查询词
    #   FROM doc_chunks, to_tsquery('simple', %s) AS q
    #          ↑ 两个来源：数据表 + 把查询串变成 tsquery 对象（命名成 q 方便引用）
    #   WHERE tsv @@ q                          ← @@ 是"全文检索匹配"操作符：
    #                                             左边这行的索引里有右边这些词吗
    #   ORDER BY hits DESC, score DESC, id ASC
    #          ↑ 先按命中词数从多到少，再按词频分从高到低，
    #            最后按 id 从小到大——这一列纯粹是"兜底"。
    #            原因：命中数和分数完全相同的几条，数据库返回顺序是**不确定**的，
    #            同一次代码两次运行可能给出不同顺序，调试时会以为"结果变了"。
    #            加一个唯一且稳定的列兜底，同样的输入就永远得到同样的输出（可复现）。
    #   LIMIT %s                                ← 只要前 k 条
    #
    # 关于 ORDER BY 里的两列：
    #   ts_rank 只看词频、没有 IDF，不知道"面试"这种到处出现的词其实没什么区分度。
    #   实测"面试一共几轮"会把正确答案压到第三位。
    #   所以先把"命中几种不同的查询词"（hits）作为主排序依据——命中越多越相关，
    #   这正是 BM25 思想里最朴素的一条。score 只在 hits 相同时用来分先后。
    #
    # 关于子查询里的 unnest(%s::text[])：    
    #   %s 传进来的是 Python 的 list，驱动会转成 Postgres 数组；
    #   ::text[] 是显式声明"这是个文本数组"；
    #   unnest 把数组"摊平"成多行，于是就能一行一行数：有几个字组出现在这行的 tsv 里。
    return db.query(
        """
        SELECT doc_name, content,
               ts_rank(tsv, q) AS score,
               (SELECT count(*) FROM unnest(%s::text[]) AS g
                 WHERE tsv @@ to_tsquery('simple', g)) AS hits
        FROM doc_chunks, to_tsquery('simple', %s) AS q
        WHERE tsv @@ q
        ORDER BY hits DESC, score DESC, id ASC
        LIMIT %s
        """,
        (grams, tsquery_text, k),
    )


# ---------------- 手动运行时的演示 ----------------
# if __name__ == "__main__" 的意思是：只有"直接运行 python kb.py"才执行下面这段；
# 被别的文件 import 时不执行（否则一 import 就会重建索引、打印一堆东西）。
if __name__ == "__main__":
    print("重建知识库索引：")
    build()

    # 四条演示问题，覆盖三种情况：
    #   能准确命中的（年假）、多关键词同现的（加班算钱）、
    #   语义跨度大的（面试几轮——预期排序不佳，用来暴露关键词检索的上限）
    for q in ["年假有几天", "加班怎么算钱", "面试一共几轮", "试用期多久"]:
        print(f"\n问题：{q}")
        hits = search(q)
        if not hits:
            print("  （没有命中）")
        for r in hits:
            # {r['score']:.4f} 的意思是：取 score 这个值，保留 4 位小数。
            # content[:38] 只截前 38 个字，纯粹是为了终端里看着整齐。
            print(f"  {r['score']:.4f}  [{r['doc_name']}] {r['content'][:38]}...")

    # ---- 对比：同一个问题，被模型改写成关键词之后 ----
    # 上面几条是"用户原话直接去检索"，口语词（几轮、几天、怎么算）
    # 在文档里根本不存在，所以排名很差甚至查不到。
    # 工具描述里要求模型先改写，改写后是这样：
    print("\n--- 对比：问题被改写成关键词之后 ---")
    for q in ["面试 轮次", "年假 天数"]:
        print(f"\n关键词：{q}")
        for r in search(q):
            print(f"  {r['score']:.4f}  [{r['doc_name']}] {r['content'][:38]}...")
