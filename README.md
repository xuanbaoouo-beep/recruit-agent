# 招聘自动化 Agent

用大模型 API 把招聘里重复性的活自动化：读简历、按 JD 判断是否匹配、按城市/年限筛人，并把能力包装成带鉴权、限流、流式输出、异步任务的 HTTP 服务。

## 功能

| 功能 | 入口 | 说明 |
|---|---|---|
| 工具调用 Agent | `agent_with_tools.py` | 模型自己决定调哪个工具（查候选人、列城市候选人、按条件筛选、匹配 JD 评分卡），工具内部查 Postgres |
| 知识库检索（RAG） | `kb.py` + 工具 `search_knowledge` | 文档切块 + 中文二元字组索引 + 本地 embedding，关键词与语义两路召回后按 RRF 融合 |
| 简历解析 | `resume_parser.py` | 模型从排版各异的简历文本抽取字段，代码做归一化（学历/城市/天数/年限）后入库，并与金标做字段级对比 |
| 简历批量筛选 | `screening_agent.py` | 并发判断是否匹配 JD，输出 JSON + CSV，含分级重试与成本统计 |
| HTTP 服务 | `agent_server.py` | `/ask`、`/ask/stream`、`/tasks`，带鉴权、限流、会话落库、request_id 日志 |
| 异步任务 | `POST /tasks` + `GET /tasks/{id}` | 提交后立刻返回任务号，由独立 worker 进程执行，再轮询结果 |
| 流式输出 | `POST /ask/stream` | SSE，答案逐字返回，首字延迟大幅缩短 |
| 网页聊天 | `web/chat.html` | 打开 `/chat?token=...` 即可对话，会话号存在浏览器本地 |
| 单元测试 | `tests/` | 100 个用例：裁剪、工具分派、截断、匹配硬条件与评分卡、简历解析归一化、限流并发、任务队列、知识库与混合检索 |
| 模型评测 | `evals/` | 40 条金标：工具选择、拒绝与安全、边界情况、检索问答、匹配判定 |
| 持续集成 | `.github/workflows/test.yml` | 每次 push 在干净环境跑 pytest（含 Redis service） |
| 容器编排 | `docker-compose.yml` | 一条命令起齐 postgres / redis / init / api / worker |

## 技术栈

- Python 3.12 + venv
- DeepSeek `deepseek-chat`（OpenAI 兼容协议）
- FastAPI + uvicorn + pydantic
- PostgreSQL 16 + psycopg 连接池
- Redis 6 + RQ（任务队列、滑动窗口限流）
- 知识库检索：Postgres 全文检索（`tsvector` + GIN 索引）+ pgvector 向量索引（HNSW），中文按二元字组切分
- 本地 embedding：fastembed + `BAAI/bge-small-zh-v1.5`（512 维，CPU 推理，无需额外 API 密钥）
- 原生 HTML / CSS / JavaScript（`fetch` + ReadableStream，无框架）
- pytest + GitHub Actions
- Docker / Docker Compose

## 目录结构

```
recruit-agent/
├── data/
│   ├── resumes.json          # 12 条候选人结构化数据（init_db.py 导入 Postgres）
│   ├── resume_texts/         # 每人一份原始简历文本（简历解析的输入）
│   ├── resumes_parsed.json   # 简历解析产物（resume_parser.py 生成，可重复生成）
│   ├── kb/                   # 知识库原文（员工手册 / 招聘流程 / 岗位说明）
│   ├── jd.txt                # 岗位描述：AI 应用开发实习生（上海）
│   ├── jd_backend.txt        # 岗位描述：后端开发工程师（上海社招）
│   └── jd_specs.json         # 岗位结构化规则：硬条件阈值 + 软条件评分项与权重
├── output/                   # 筛选产物（JSON / CSV，不进仓库）
├── logs/                     # 每天一个 JSON 日志文件（不进仓库）
├── evals/
│   ├── cases.json            # 40 条评测用例（5 类）
│   ├── metrics.py            # 纯函数指标（由 pytest 覆盖）
│   └── run_eval.py           # 判卷脚本
├── tests/
│   ├── test_clip_result.py   # 工具结果截断
│   ├── test_run_tool.py      # 工具分派与容错
│   ├── test_trim.py          # 上下文裁剪
│   ├── test_rate_limit.py    # 限流：429、会话隔离、并发不超发
│   ├── test_tasks.py         # 任务队列：入队回读、worker 执行、404
│   ├── test_kb.py            # 知识库：能命中、带出处、查不到时有提示、RRF 融合与降级
│   ├── test_resume_parser.py # 简历解析：归一化、模型异常降级、金标对比容差
│   └── test_match_scorecard.py # 匹配评分卡：硬条件规则、加权、证据校验
├── web/
│   └── chat.html             # 网页聊天（流式渲染）
├── agent_with_tools.py       # 工具菜单、Agent 循环、重试、截断、成本、流式
├── agent_server.py           # 服务：鉴权、限流、异步任务、SSE、日志
├── tasks.py                  # 队列任务体（由 worker 执行）
├── kb.py                     # 知识库：切块、关键词 + 向量索引、混合检索
├── resume_parser.py          # 简历解析：模型抽取 → 字段归一化 → 入库 / 对比金标
├── db.py                     # Postgres 连接池
├── session_store.py          # 会话落库（建表 / 读 / 写）
├── screening_agent.py        # 简历筛选：并发、分级重试、结构化日志
├── init_db.py                # 建表并导入候选人数据（幂等）
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 快速开始

### 方式一：Docker Compose（推荐，一条命令起齐）

```powershell
docker compose up --build
```

启动后访问 `http://localhost:8080/chat?token=demo-token-2026`。

Compose 会起五个服务：

| 服务 | 作用 |
|---|---|
| `postgres` | 数据库，数据放命名卷 `pgdata` |
| `redis` | 任务队列 + 限流账本 |
| `init` | 一次性：建表、导入数据、建知识库索引，跑完退出 |

`init` 会顺带把知识库索引建好（表 + 关键词 + 向量），所以起完就能问制度类问题。
embedding 模型缓存在命名卷 `hf_cache` 里，只有第一次启动会下载约 90MB；
容器内默认走 `HF_ENDPOINT=https://hf-mirror.com`（见 `docker-compose.yml`，能直连可删）。
| `api` | uvicorn，对外 8080 |
| `worker` | RQ worker，取任务执行 |

停止：`docker compose down`（数据保留）。连数据一起删：`docker compose down -v`。

### 方式二：本地开发

1. 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. 起依赖服务

```powershell
# 必须用带 pgvector 的镜像：知识库要建 vector 列和向量索引，原版 postgres:16 没有这个扩展
docker run -d --name recruit-pg -p 5434:5432 `
  -e POSTGRES_PASSWORD=devpass -e POSTGRES_DB=recruit pgvector/pgvector:pg16
docker run -d --name recruit-redis -p 6379:6379 redis:6-alpine
```

> 容器未设置开机自启，电脑重启后需要 `docker start recruit-pg recruit-redis`。

3. 配置 `.env`（已在 `.gitignore` 中，不会提交）

```
DEEPSEEK_API_KEY=你的key
SERVICE_TOKEN=demo-token-2026
# 可选：多调用方 token → 用户 映射（会话、限流、任务按用户隔离）
# SERVICE_TOKENS=alice-token:alice,bob-token:bob
# 只配 SERVICE_TOKEN 时，所有调用方统一记为 SERVICE_USER（默认 demo）
# SERVICE_USER=demo
MODEL=deepseek-chat
MAX_ROUNDS=5
# 上下文：保留最近几轮对话 / 再按字符封顶（见「上下文控制」）
HISTORY_TURNS=3
HISTORY_CHARS=6000
RATE_LIMIT=10
# 简历批量筛选的并发路数（screening_agent.py）
SCREEN_CONCURRENCY=4
INPUT_PRICE=2
OUTPUT_PRICE=8
DATABASE_URL=postgresql://postgres:devpass@localhost:5434/recruit
REDIS_URL=redis://localhost:6379/0
# 可选：换 embedding 模型 / 调向量召回的距离上限（默认值见 kb.py）
# EMBED_MODEL=BAAI/bge-small-zh-v1.5
# EMBED_DIM=512
# VECTOR_MAX_DISTANCE=0.55
# 完全关掉向量检索（CI / 无网络环境）：1 表示只建关键词索引
# EMBED_DISABLED=1
# 国内网络访问 huggingface.co 会被拦，首次下载模型时走镜像
# HF_ENDPOINT=https://hf-mirror.com
```

4. 初始化数据库

```powershell
.\.venv\Scripts\python.exe init_db.py
.\.venv\Scripts\python.exe kb.py     # 建知识库索引（RAG 检索用，文档改了要重跑）
```

> `kb.py` 第一次运行会下载约 90MB 的中文 embedding 模型（缓存在本机，之后离线可用）。
> 下载不到也不会失败：`kb.py` 会打印一行提示并只建关键词索引，检索自动退回纯关键词模式；
> 国内网络可以先设 `HF_ENDPOINT=https://hf-mirror.com`。
>
> 想用真实简历测试解析链路：`python resume_parser.py`（解析 12 份并和金标对比），
> 加 `--apply` 才会写库。

5. 启动服务（两个终端）

```powershell
# 终端 1：API
.\.venv\Scripts\python.exe -m uvicorn agent_server:app --port 8080

# 终端 2：worker（异步任务靠它执行）
.\.venv\Scripts\rq.exe worker default -u redis://localhost:6379/0 -w rq.SimpleWorker -P .
```

> Windows 上没有 `fork()`，worker 必须加 `-w rq.SimpleWorker`。

- 网页聊天：`http://localhost:8080/chat?token=demo-token-2026`
- 交互式文档：`http://localhost:8080/docs`

> 改完 `.env` 必须手动重启服务：`--reload` 只监听 `.py` 文件，不监听 `.env`。

## 接口

所有接口都要带请求头：

```
Authorization: Bearer <SERVICE_TOKEN>
```

鉴权不只是"放行 / 拦下"，还要确定"你是谁"：

- 配了 `SERVICE_TOKENS`（格式 `token:user,token:user`）时，每个调用方是独立用户；
- 只配 `SERVICE_TOKEN` 时，统一记为 `SERVICE_USER`（默认 `demo`）；
- 两个都没配时直接 500，不会默认放行。

会话、限流、异步任务都按 `user_id` 隔离：会话主键是 `(user_id, session_id)`，
任务 owner 记在 RQ 的 `job.meta` 里。猜到别人的 `session_id` 或 `task_id` 也读不到。

| 接口 | 说明 | 返回 |
|---|---|---|
| `POST /ask` | 同步问答 | `200` + `{answer, session_id, cost, request_id}` |
| `POST /tasks` | 提交异步任务 | `202` + `{task_id, status}` |
| `GET /tasks/{id}` | 查询任务 | `200` + `{task_id, status, result}` |
| `POST /ask/stream` | SSE 流式问答 | `text/event-stream` |
| `GET /chat` | 网页界面 | HTML |

请求体：

```json
{"session_id": "u001", "question": "上海两年以上的有谁？"}
```

`session_id` 可省略（默认 `default`）；同一个值接着上一次对话，换一个值就是新会话。会话存在 Postgres 里，**服务重启不丢**。会话按 `(user_id, session_id)` 读写，不同调用方即使撞了同一个 `session_id` 也互不可见。

调用示例（PowerShell）：

```powershell
$body = @{ session_id = "u001"; question = "陈嘉禾几年经验？" } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8080/ask -Method Post `
  -Headers @{ Authorization = "Bearer demo-token-2026" } `
  -ContentType "application/json" -Body $body
```

流式接口直接访问网页 `http://localhost:8080/chat?token=demo-token-2026` 即可看到逐字输出。

任务状态有四种：`pending`（排队中）、`running`（执行中）、`done`（完成）、`error`（失败）。

状态码约定：

| 码 | 含义 |
|---|---|
| 200 | 正常 |
| 202 | 任务已入队，稍后轮询 |
| 401 | 令牌缺失或错误 |
| 404 | 任务不存在 |
| 422 | 请求参数不合规（框架自动校验） |
| 429 | 请求太频繁（默认每会话每分钟 10 次） |
| 500 | 服务内部异常（细节写日志，对外只给提示语） |
| 503 | 队列不可用，任务未能入队 |

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

需要本机有 Redis 和 Postgres（用 pgvector 镜像）；没有时相关用例会被 `skip` 而不是报错。
知识库的向量用例还要求本机已下载 embedding 模型，否则同样 `skip`（其余检索用例照常跑）。

```powershell
# 模型行为评测（会真实调用模型、产生费用，不放进 CI）
.\.venv\Scripts\python.exe evals\run_eval.py
```

## 设计要点

- **工具调用**：菜单写在 `TOOLS`，模型返回 `tool_calls` 后由 `run_tool` 执行，结果以 `role=tool` 回传，循环直到模型不再要工具；`MAX_ROUNDS` 防死循环。
- **匹配评分卡**：JD 先结构化成 `data/jd_specs.json` 里的硬条件（学历/专业/城市/到岗天数/实习月数/在校身份/工作年限）和软条件评分项。硬条件由纯函数逐项核验、可复现；任一不过直接 `match=false`、`score=0` 并跳过模型调用。全部通过才让模型按评分项打分，每项必须摘抄简历原文作证据（代码侧做子串校验，标 `verified`），总分由代码按权重合成，同时输出分项、证据与缺失项。
- **失败隔离**：工具内部异常一律转成 `{"error": ...}` 回给模型，让它自己改参数重试，不炸整个请求。
- **分级重试**：除 408/429 外的 4xx 立刻失败（重试无意义），408/429、超时、连接错、5xx 按 1s、2s、4s 退避，最多 3 次。
- **结果截断**：列表超 20 条按条截、整体超 2000 字符按字符截，并附 `truncated` 提示，避免撑爆上下文。
- **上下文控制**：`trim_messages` 按「轮」裁剪——保留最近 `HISTORY_TURNS` 轮（一轮 = user + 中间的 `tool_calls`/`tool` + 最终答案），再按 `HISTORY_CHARS` 字符预算从最旧的整轮开始丢，最后一轮永远保留。按轮而不是按条，是因为工具消息会挤占条数额度（一次工具调用占 3 条），条数裁法会让真实对话只剩两三轮；整轮裁也顺带保证了 `tool_calls` 与 `tool` 的配对不被切断。
- **会话记忆**：每轮回答后用一次 `ask_json` 从最近几条消息里抽 `{active_candidate, constraints{city,min_years,job}, last_topic}` 存进 `sessions.memory`，下一轮渲染成一小段「会话记忆」拼在 system 后面。裁剪会把逐字历史丢掉，记忆用来兜住「他」「那林知远呢」这类跨轮指代。合并规则是「新值覆盖旧值、空值不覆盖」，抽取失败只记日志并沿用旧记忆（记忆是加分项，不能因为它把用户请求搞成 500）。抽字段而不是自由文本摘要，是为了能写单测、合并规则确定。
- **成本核算**：累计 `prompt_tokens` / `completion_tokens`，按 `.env` 里的单价折算。流式请求通过 `stream_options.include_usage` 拿到用量；工具内部调用产生的用量单独归集，不污染对话上下文。
- **会话落库**：`sessions` 表主键 `(user_id, session_id)`，整段 `messages` 序列化成 JSON 存一列，另有一列 `memory` 存结构化会话记忆；两条写入路径分开（`save` 写历史、`save_memory` 写记忆），记忆写失败不影响这一轮对话落库。`INSERT ... ON CONFLICT (user_id, session_id) DO UPDATE`，读写走连接池。启动时幂等迁移旧表：补 `user_id` / `memory`、去掉旧的单列主键、建 `(user_id, session_id)` 唯一索引。
- **鉴权**：`SERVICE_TOKENS`（多用户）或 `SERVICE_TOKEN`（单用户兜底）从 `.env` 读，缺失时直接 500 而不是默认放行；用 `hmac.compare_digest` 比较，校验失败 401。`user_id` 由服务端从 token 解析，不信任客户端传入的身份。
- **任务归属**：入队时把 `user_id` 写进 `job.meta`，查询任务时校验；不匹配统一返回 404，避免用 403 泄漏"任务是否存在"。
- **限流**：Redis 有序集合做 60 秒滑动窗口，分数存时间戳；"剪旧 → 计数 → 判断 → 记账"包进 Lua 脚本保证原子，多进程共享同一份额度。Redis 故障时 fail-open 并记日志。
- **异步任务**：`POST /tasks` 只入队并返回 task_id，worker 独立进程执行；任务状态存 Redis，进程重启不丢、多副本可见。入队失败返回 503（fail-closed）。
- **知识库检索（RAG）**：`kb.py` 把 `data/kb/*.md` 按段落切块，两套索引一起建：`doc_chunks.tsv`（中文二元字组的 `tsvector` + GIN）和 `doc_chunks.embedding`（本地 bge-small-zh 的 512 维向量 + HNSW）。检索时两路各召回 20 条，用 RRF（`1/(60+名次)` 相加）按名次融合再取前 3——两路的分数（`ts_rank` 与余弦距离）量纲不同，不能直接相加。向量那路带距离阈值（默认 0.55），否则"问火箭燃料"也会硬凑 3 段无关原文，把"查不到就说没查到"这条底线破坏掉。模型或扩展不可用时自动退回纯关键词检索，接口不变。
- **简历解析**：`resume_parser.py` 用一次 `ask_json` 把简历抽成固定字段，再由代码做归一化——学历别名（学士→本科）、城市（上海市浦东新区→上海）、数字（"每周 4 天"→4）、在职年限（按经历起止时间复核，模型算错时不采信）。归一化是纯函数、有单测，因为脏值入库是静默错误：`city='上海市'` 会让按上海筛人直接漏掉这个人。解析结果先写 `data/resumes_parsed.json` 并与金标逐字段对比（技能按覆盖率、年限容差 1 年），确认后再 `--apply` 入库。
- **可观测**：每个请求生成 `request_id`，日志一行一个 JSON（`ts` / `event` / `req_id` / 耗时 / token / 费用 / 答案长度）。
- **流式**：`stream=True` 逐块解析 SSE，前端用 `ReadableStream` 边收边渲染。

## 已知限制

- 鉴权是静态 token：虽然支持多调用方映射，但 token 不能在线吊销、没有有效期，改配置要重启服务；网页把 token 放在 URL 里，仅适合演示，正式产品应改为登录态 + 短期凭证。
- 任务结果存在 Redis 中，默认 500 秒后过期；需要长期可查得把结果落库。
- 限流按 `(user_id, session_id)` 计数，换 `session_id` 仍可绕过；对外需要再按 IP / 用户总额度 / 全局总额度限一层。
- 评测集靠关键词判卷，覆盖不了语义正确性；可引入 LLM-as-judge 补充。
- 建表靠 `init_db.py` 与应用启动时的幂等建表，没有迁移工具；生产环境应引入 Alembic 管理 schema 版本。
- 未做公网部署（域名 / HTTPS / 常驻进程管理）。
- 知识库的向量模型是 90MB 级的小模型：换个说法能召回，但遇到需要推理、多跳或很长上下文的问法仍会失准；距离阈值 0.55 是针对这个模型标定的，换模型必须重新标定。
- 只有召回没有重排（rerank）：候选片段按 RRF 名次融合后就交给模型，没有 cross-encoder 那一层精排。
- embedding 每次 `kb.py` 全量重算（几十块几百毫秒），没有做"文档没变就跳过"的增量更新。
- 简历解析依赖模型抽取，字段口径靠提示词约束；换模型后需要用 `resume_parser.py` 与金标重新对比一次（脚本会直接给出字段级准确率）。
- 会话记忆是"每轮多一次小模型调用"换来的：抽取结果只覆盖 `active_candidate / constraints / last_topic` 三个字段，问"第三轮那个上海的候选人叫什么"这类依赖更早细节的指代仍会失效。真要做长会话，得换成带检索的历史摘要（把旧轮次压成摘要存库，按需召回），代价是要处理摘要本身的漂移和成本。
