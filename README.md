# 招聘自动化 Agent

用大模型 API 把招聘里重复性的活自动化：读简历、按 JD 判断是否匹配、按城市/年限筛人，并把能力包装成带鉴权、限流、流式输出的 HTTP 服务和网页界面。

## 功能

| 功能 | 入口 | 说明 |
|---|---|---|
| 简历批量筛选 | `screening_agent.py` | 逐份判断是否匹配 JD，输出 JSON + CSV，含重试与成本统计 |
| 工具调用 Agent | `agent_with_tools.py` | 模型自己决定调哪个工具（查简历、列城市候选人、按条件筛选、匹配 JD），工具内部查 SQLite |
| HTTP 服务 | `agent_server.py` | `/ask`、`/tasks`、`/ask/stream`，带鉴权、限流、会话落库、request_id 日志 |
| 异步任务 | `POST /tasks` + `GET /tasks/{id}` | 提交后立刻返回任务号，再轮询结果 |
| 流式输出 | `POST /ask/stream` | SSE，答案逐字返回，首字延迟大幅缩短 |
| 网页聊天 | `web/chat.html` | 打开 `/chat?token=...` 即可对话，会话号存在浏览器本地 |
| 容器化 | `Dockerfile` | 一条命令打包成镜像，换机器也能跑 |

## 技术栈

- Python 3.12+ + venv
- DeepSeek `deepseek-chat`（OpenAI 兼容协议，用 `requests` 直接发 POST）
- FastAPI + uvicorn + pydantic
- SQLite（Python 内置 `sqlite3`）：候选人表 + 会话表
- 原生 HTML / CSS / JavaScript（`fetch` + ReadableStream，无框架）
- pytest（9 个用例）
- Docker

## 目录结构

```
recruit-agent/
├── data/
│   ├── resumes.json          # 候选人数据（原始）
│   ├── recruit.db            # SQLite：candidates + sessions（不进仓库）
│   └── jd.txt                # 岗位描述
├── output/                   # 筛选产物（JSON / CSV，不进仓库）
├── logs/                     # 每天一个 JSON 日志文件（不进仓库）
├── tests/
│   ├── test_clip_result.py   # 工具结果截断
│   ├── test_run_tool.py      # 工具分派与容错
│   └── test_trim.py          # 上下文裁剪
├── web/
│   └── chat.html             # 网页聊天（流式渲染）
├── agent_with_tools.py       # 工具菜单、Agent 循环、重试、截断、成本、流式
├── agent_server.py           # 服务：鉴权、限流、异步任务、SSE、日志
├── session_store.py          # 会话落库（建表 / 读 / 写）
├── view_db.py                # 命令行查看数据库
├── screening_agent.py        # 简历筛选 + write_log
├── init_db.py                # 把 resumes.json 导入 SQLite
├── call_api.py               # 调用 /ask 的客户端示例
├── Dockerfile
├── .dockerignore
├── AI应用开发-模板与方法论.md  # 开发方法论、可复用模板、踩坑记录
├── 学习路线图.md              # 阶段清单与验收标准
└── requirements.txt
```

## 快速开始

1. 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. 配置 `.env`（已在 `.gitignore` 中，不会提交）

```
DEEPSEEK_API_KEY=你的key
SERVICE_TOKEN=demo-token-2026
MODEL=deepseek-chat
MAX_ROUNDS=5
HISTORY_LIMIT=8
RATE_LIMIT=10
INPUT_PRICE=2
OUTPUT_PRICE=8
```

3. 初始化数据库（简历进 SQLite）

```powershell
.\.venv\Scripts\python.exe init_db.py
```

4. 启动服务（在 `recruit-agent` 目录下）

```powershell
# 本机访问
.\.venv\Scripts\python.exe -m uvicorn agent_server:app --port 8080

# 局域网可访问（手机同 WiFi 也能用）
.\.venv\Scripts\python.exe -m uvicorn agent_server:app --host 0.0.0.0 --port 8080
```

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

`session_id` 可省略（默认 `default`）；同一个值接着上一次对话，换一个值就是新会话。会话存在 SQLite 里，**服务重启不丢**。

状态码约定：

| 码 | 含义 |
|---|---|
| 200 | 正常 |
| 202 | 任务已接收，稍后轮询 |
| 401 | 令牌缺失或错误 |
| 404 | 任务不存在 |
| 422 | 请求参数不合规（框架自动校验） |
| 429 | 请求太频繁（默认每会话每分钟 10 次） |
| 500 | 服务内部异常（细节写日志，对外只给提示语） |

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Docker

```powershell
docker build -t recruit-agent .
docker run -d --name recruit-agent -p 8081:8080 `
  --env-file .env -e DEEPSEEK_API_KEY=$env:DEEPSEEK_API_KEY `
  -v "${PWD}\data:/app/data" recruit-agent
```

- `-p 8081:8080`：宿主机 8081 → 容器内 8080
- 密钥运行时注入，`.env` 不进镜像（见 `.dockerignore`）
- `-v` 挂载把数据库留在宿主机，删容器不丢会话

## 设计要点

- **工具调用**：菜单写在 `TOOLS`，模型返回 `tool_calls` 后由 `run_tool` 执行，结果以 `role=tool` 回传，循环直到模型不再要工具；`MAX_ROUNDS` 防死循环。
- **失败隔离**：工具内部异常一律转成 `{"error": ...}` 回给模型，让它自己改参数重试，不炸整个请求。
- **分级重试**：4xx 立刻失败（重试无意义），超时/连接错/5xx 按 1s、2s、4s 退避，最多 3 次。
- **结果截断**：列表超 20 条按条截、整体超 2000 字符按字符截，并附 `truncated` 提示，避免撑爆上下文。
- **成本核算**：累计 `prompt_tokens` / `completion_tokens`，按 `.env` 里的单价折算，每次请求写日志并返回 `cost`。
- **上下文控制**：`trim_messages` 取最近 `HISTORY_LIMIT` 条，并丢掉开头孤立的 `tool` 消息，保证 `tool_calls` 与 `tool` 配对不被切断。
- **会话落库**：`sessions` 表按 `session_id` 存整段 `messages` JSON，`INSERT OR REPLACE`，重启后接着聊。
- **鉴权**：`SERVICE_TOKEN` 从 `.env` 读，缺失时直接 500 而不是默认放行；校验失败 401。
- **限流**：按会话做 60 秒滑动窗口，超限返回 429。
- **可观测**：每个请求生成 `request_id`，日志一行一个 JSON（`ts` / `event` / `req_id` / 耗时 / token / 费用）。
- **流式**：`stream=True` 逐块解析 SSE，前端用 `ReadableStream` 边收边渲染。

## 已知限制

- 任务表存在进程内存里，重启丢失；多实例不共享。
- 限流也为内存实现，重启清零，只适合单实例。
- 鉴权是固定 token，不区分调用方、不能单独吊销；网页把 token 放在 URL 里，仅适合演示。
- 流式模式下模型默认不返回 token 用量，日志里的 `cost` 为 0。
- `match_candidate_to_jd` 内部还会调一次模型，这部分 token 未计入统计。
- 未做公网部署（域名 / HTTPS / 常驻进程管理）。
- 仅按文本与结构化字段筛选，未接入向量检索。
