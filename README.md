# 招聘自动化 Agent

用大模型 API 把招聘里重复性的活自动化：读简历、按 JD 判断是否匹配、按城市/年限筛人，并把能力包装成带鉴权、限流、流式输出、异步任务的 HTTP 服务。

## 功能

| 功能 | 入口 | 说明 |
|---|---|---|
| 工具调用 Agent | `agent_with_tools.py` | 模型自己决定调哪个工具（查候选人、列城市候选人、按条件筛选、匹配 JD），工具内部查 Postgres |
| 知识库检索（RAG） | `kb.py` + 工具 `search_knowledge` | 文档切块 + 中文二元字组索引，按关键词检索原文片段，回答可带上出处 |
| 简历批量筛选 | `screening_agent.py` | 逐份判断是否匹配 JD，输出 JSON + CSV，含重试与成本统计 |
| HTTP 服务 | `agent_server.py` | `/ask`、`/ask/stream`、`/tasks`，带鉴权、限流、会话落库、request_id 日志 |
| 异步任务 | `POST /tasks` + `GET /tasks/{id}` | 提交后立刻返回任务号，由独立 worker 进程执行，再轮询结果 |
| 流式输出 | `POST /ask/stream` | SSE，答案逐字返回，首字延迟大幅缩短 |
| 网页聊天 | `web/chat.html` | 打开 `/chat?token=...` 即可对话，会话号存在浏览器本地 |
| 单元测试 | `tests/` | 19 个用例：裁剪、工具分派、截断、限流并发、任务队列、知识库检索 |
| 模型评测 | `evals/` | 20 条用例：工具选择、拒绝与安全、边界情况 |
| 持续集成 | `.github/workflows/test.yml` | 每次 push 在干净环境跑 pytest（含 Redis service） |
| 容器编排 | `docker-compose.yml` | 一条命令起齐 postgres / redis / init / api / worker |

## 技术栈

- Python 3.12 + venv
- DeepSeek `deepseek-chat`（OpenAI 兼容协议）
- FastAPI + uvicorn + pydantic
- PostgreSQL 16 + psycopg 连接池
- Redis 6 + RQ（任务队列、滑动窗口限流）
- 知识库检索：Postgres 全文检索（`tsvector` + GIN 索引），中文按二元字组切分
- 原生 HTML / CSS / JavaScript（`fetch` + ReadableStream，无框架）
- pytest + GitHub Actions
- Docker / Docker Compose

## 目录结构

```
recruit-agent/
├── data/
│   ├── candidates.csv        # 候选人数据
│   ├── kb/                   # 知识库原文（员工手册 / 招聘流程 / 岗位说明）
│   └── jd.txt                # 岗位描述
├── output/                   # 筛选产物（JSON / CSV，不进仓库）
├── logs/                     # 每天一个 JSON 日志文件（不进仓库）
├── evals/
│   ├── cases.json            # 20 条评测用例
│   └── run_eval.py           # 判卷脚本
├── tests/
│   ├── test_clip_result.py   # 工具结果截断
│   ├── test_run_tool.py      # 工具分派与容错
│   ├── test_trim.py          # 上下文裁剪
│   ├── test_rate_limit.py    # 限流：429、会话隔离、并发不超发
│   ├── test_tasks.py         # 任务队列：入队回读、worker 执行、404
│   └── test_kb.py            # 知识库：能命中、带出处、查不到时有提示
├── web/
│   └── chat.html             # 网页聊天（流式渲染）
├── agent_with_tools.py       # 工具菜单、Agent 循环、重试、截断、成本、流式
├── agent_server.py           # 服务：鉴权、限流、异步任务、SSE、日志
├── tasks.py                  # 队列任务体（由 worker 执行）
├── kb.py                     # 知识库：切块、建索引、检索
├── db.py                     # Postgres 连接池
├── session_store.py          # 会话落库（建表 / 读 / 写）
├── screening_agent.py        # 简历筛选 + 结构化日志
├── init_db.py                # 建表并导入候选人数据（幂等）
├── Dockerfile
├── docker-compose.yml
├── 项目实现与面试讲解.md      # 逐功能的实现原理、设计取舍与面试问答
├── AI应用开发-模板与方法论.md  # 开发方法论、可复用模板、踩坑记录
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
| `init` | 一次性：建表、导入数据，跑完退出 |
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
docker run -d --name recruit-pg -p 5433:5432 `
  -e POSTGRES_PASSWORD=devpass -e POSTGRES_DB=recruit postgres:16
docker run -d --name recruit-redis -p 6379:6379 redis:6-alpine
```

> 容器未设置开机自启，电脑重启后需要 `docker start recruit-pg recruit-redis`。

3. 配置 `.env`（已在 `.gitignore` 中，不会提交）

```
DEEPSEEK_API_KEY=你的key
SERVICE_TOKEN=demo-token-2026
MODEL=deepseek-chat
MAX_ROUNDS=5
HISTORY_LIMIT=8
RATE_LIMIT=10
INPUT_PRICE=2
OUTPUT_PRICE=8
DATABASE_URL=postgresql://postgres:devpass@localhost:5433/recruit
REDIS_URL=redis://localhost:6379/0
```

4. 初始化数据库

```powershell
.\.venv\Scripts\python.exe init_db.py
.\.venv\Scripts\python.exe kb.py     # 建知识库索引（RAG 检索用，文档改了要重跑）
```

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

`session_id` 可省略（默认 `default`）；同一个值接着上一次对话，换一个值就是新会话。会话存在 Postgres 里，**服务重启不丢**。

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

需要本机有 Redis；没有时相关用例会被 `skip` 而不是报错。

```powershell
# 模型行为评测（会真实调用模型、产生费用，不放进 CI）
.\.venv\Scripts\python.exe evals\run_eval.py
```

## 设计要点

- **工具调用**：菜单写在 `TOOLS`，模型返回 `tool_calls` 后由 `run_tool` 执行，结果以 `role=tool` 回传，循环直到模型不再要工具；`MAX_ROUNDS` 防死循环。
- **失败隔离**：工具内部异常一律转成 `{"error": ...}` 回给模型，让它自己改参数重试，不炸整个请求。
- **分级重试**：4xx 立刻失败（重试无意义），超时/连接错/5xx 按 1s、2s、4s 退避，最多 3 次。
- **结果截断**：列表超 20 条按条截、整体超 2000 字符按字符截，并附 `truncated` 提示，避免撑爆上下文。
- **上下文控制**：`trim_messages` 取最近 `HISTORY_LIMIT` 条，并丢掉开头孤立的 `tool` 消息，保证 `tool_calls` 与 `tool` 配对不被切断。
- **成本核算**：累计 `prompt_tokens` / `completion_tokens`，按 `.env` 里的单价折算。流式请求通过 `stream_options.include_usage` 拿到用量；工具内部调用产生的用量单独归集，不污染对话上下文。
- **会话落库**：`sessions` 表按 `session_id` 存整段 `messages` JSON，`INSERT ... ON CONFLICT DO UPDATE`，读写走连接池。
- **鉴权**：`SERVICE_TOKEN` 从 `.env` 读，缺失时直接 500 而不是默认放行；校验失败 401。
- **限流**：Redis 有序集合做 60 秒滑动窗口，分数存时间戳；"剪旧 → 计数 → 判断 → 记账"包进 Lua 脚本保证原子，多进程共享同一份额度。Redis 故障时 fail-open 并记日志。
- **异步任务**：`POST /tasks` 只入队并返回 task_id，worker 独立进程执行；任务状态存 Redis，进程重启不丢、多副本可见。入队失败返回 503（fail-closed）。
- **知识库检索（RAG）**：`kb.py` 把 `data/kb/*.md` 按段落切块，中文按二元字组（bigram）切分后写入 `doc_chunks.tsv`（`tsvector` + GIN 索引）。检索按「命中关键词数 → ts_rank」两级排序；工具描述里要求模型先把问句改写成关键词（query rewriting），因为口语词（"几轮"）在文档里并不存在。查不到时返回值里显式带"不要推测"的提示，避免模型凭空编造。
- **可观测**：每个请求生成 `request_id`，日志一行一个 JSON（`ts` / `event` / `req_id` / 耗时 / token / 费用 / 答案长度）。
- **流式**：`stream=True` 逐块解析 SSE，前端用 `ReadableStream` 边收边渲染。

## 已知限制

- 鉴权是固定 token，不区分调用方、不能单独吊销；网页把 token 放在 URL 里，仅适合演示，正式产品应改为登录态 + 短期凭证。
- 任务结果存在 Redis 中，默认 500 秒后过期；需要长期可查得把结果落库。
- 限流只按会话维度，换 `session_id` 即可绕过；对外需要再按 IP / 用户 / 全局总额度限一层。
- 评测集靠关键词判卷，覆盖不了语义正确性；可引入 LLM-as-judge 补充。
- 建表靠 `init_db.py` 与应用启动时的幂等建表，没有迁移工具；生产环境应引入 Alembic 管理 schema 版本。
- 未做公网部署（域名 / HTTPS / 常驻进程管理）。
- 知识库检索是**关键词匹配**，不是语义匹配：中文按二元字组切分，靠工具描述让模型把问句改写成关键词来弥补语义鸿沟。遇到"几轮 vs 四轮"这类跨度大的问法仍可能检索失败；根治方案是 embedding + 向量检索。
- 未接入向量检索，也没有重排（rerank）；候选片段只按命中词数和词频排序。
