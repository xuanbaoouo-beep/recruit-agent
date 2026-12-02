# AI 应用开发：模板与方法论总结（第 1–14 周）

> 项目：`recruit-agent`（简历筛选 + 面试题生成 + 工具调用 Agent + HTTP 服务 + 网页聊天 + 鉴权限流 + 异步任务 + 流式输出 + Docker 部署）
> 适用：调用大模型 API 做业务自动化。所有模板都来自你自己写过的代码，可直接复制改造。

---

## 一、能力地图（你现在会的东西）

| 能力 | 在项目里用在哪 | 对应文件 |
|---|---|---|
| 变量、list、dict、if、函数 | 所有逻辑 | 全部 |
| 读文件 / 写文件 / JSON 互转 | 读简历、写结果 | `screening_agent.py` |
| try / except + 重试 | 接口失败兜底 | `screening_agent.py` |
| requests 发 HTTP 请求 | 调 DeepSeek | `agent_with_tools.py` |
| venv + 依赖锁版本 | 环境隔离 | `requirements.txt` |
| sorted(key=lambda) | 匹配的排前面 | `screening_agent.py` |
| 列表推导、join | 文本拼接 | 多个文件 |
| 自己写模块 + import | 服务层复用工具层 | `agent_server.py` ← `agent_with_tools.py` |
| datetime + 追加写日志 | 运行记录 | `screening_agent.py` |
| messages 多轮对话 + 上下文裁剪 | 招聘助手追问 | `agent_server.py` |
| 参数默认值 | 模型名、轮数、价格都有兜底 | `agent_with_tools.py` |
| 切片 `[-N:]` | 控制上下文长度 | `agent_server.py` |
| 工具调用（`tools` / `tool_calls`） | 模型自己选工具查数据 | `agent_with_tools.py` |
| Agent 循环 + 跨轮共享历史 | 追问式招聘助手 | `agent_with_tools.py` |
| FastAPI 起服务 + 自动文档 | 让别人调你的接口 | `agent_server.py` |
| BaseModel 请求校验（422） | 不合规请求自动拦截 | `agent_server.py` |
| 接口异常处理 + 耗时日志 | 上线后能排障 | `agent_server.py` |
| git 提交 + SSH 推送到 GitHub | 代码进仓库 | `.git/config`、`README.md` |
| 服务端会话记忆（`session_id` + dict） | 接口能记住上下文 | `agent_server.py` |
| 服务端历史裁剪 | 控制 token 与超长 | `agent_server.py` |
| SQLite 建库 + 参数化查询 | 简历查询换成查表 | `init_db.py`、`agent_with_tools.py` |
| HTML / CSS / JS + `fetch` | 网页对话框 | `web/chat.html` |
| `localStorage` 存会话号 | 每人一条独立对话 | `web/chat.html` |
| `--host 0.0.0.0` 局域网访问 | 手机调你的服务 | 启动命令 |
| 分级重试（4xx 不重试 / 5xx 退避） | 模型接口容错 | `ask` |
| 工具结果两层截断 | 防止撑爆上下文 | `clip_result` |
| pytest 单元测试 | 9 个用例锁住行为 | `tests/` |
| 会话落库（SQLite 存 messages） | 重启不丢历史 | `session_store.py` |
| 配置外置到 `.env` | 改参数不用改代码 | 全局 |
| request_id + 结构化 JSON 日志 | 并发时能追到"这一次" | `agent_server.py` |
| Bearer 鉴权 + 滑动窗口限流 | 防裸接口被刷 | `agent_server.py` |
| 异步任务 + 轮询 | 长任务不占着连接 | `/tasks` |
| SSE 流式输出 | 首字延迟决定体验 | `/ask/stream` |
| Docker 镜像 + 容器 | 换台机器也能跑 | `Dockerfile` |

---

## 二、总方法论：调大模型永远是这五步

不管需求是筛选、出题、问答、分类、摘要，代码骨架都是同一个：

```
1. 准备输入      → 把业务数据拼成字符串
2. 组装 messages → system 放规则，user 放数据
3. 发 POST       → requests.post(URL, headers=带key, json=body)
4. 取结果        → data["choices"][0]["message"]["content"]
5. 解析 + 落地   → json.loads(...) → 写文件 / 判断 / 继续下一步
```

**一句话记住：规则放 system，数据放 user，结果从 `choices` 里挖。**

`ask()`、`ask_json()`、`screening_agent.py` 里的筛选用的是同一段骨架，只换了 prompt 和 JSON 格式。

---

## 三、可复用模板

### 模板 1：最小调用（所有项目的起点）

```python
import os
import requests
from dotenv import load_dotenv

load_dotenv()
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"


def ask(question):
    key = os.getenv("DEEPSEEK_API_KEY")
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "你是助手，回答不超过 50 字。"},
            {"role": "user", "content": question},
        ],
    }
    resp = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]
```

要点：
- key 只从 `.env` 读，绝不写死在代码里，`.env` 进 `.gitignore`
- `timeout=60` 必写，否则网络卡住程序永远不返回
- `raise_for_status()` 让 4xx/5xx 变成异常，才能被 try/except 抓到

### 模板 2：结构化输出（要程序能用，就要 JSON）

```python
body = {
    "model": MODEL,
    "response_format": {"type": "json_object"},   # 强制只返回 JSON 对象
    "messages": [
        {"role": "system", "content": '只输出 JSON，格式：{"match": true 或 false, "reason": "一句理由"}'},
        {"role": "user", "content": f"岗位要求：{jd}\n\n候选人简历：\n{resume_text}"},
    ],
}
result = json.loads(resp.json()["choices"][0]["message"]["content"])
```

三条铁律：
1. `response_format` 开 JSON 模式
2. prompt 里**明确写出字段名和类型**，最好给一个示例
3. 一定 `json.loads`，不要用字符串切分去猜

### 模板 3：失败重试 + 兜底（不重试的脚本不能上线）

```python
def screen_with_retry(r, jd):
    for i in range(3):
        try:
            return screen(r, jd)
        except Exception as e:
            print(f"  第 {i + 1} 次失败：{e}")
    return {"match": False, "reason": "重试 3 次仍失败"}, {"prompt_tokens": 0, "completion_tokens": 0}
```

原则：**失败要给一个"能继续往下走"的默认值**，不能让一个人失败就整批停掉。

### 模板 4：成本核算（每个调用都要算钱）

```python
INPUT_PRICE = 2 / 1_000_000     # 元 / token
OUTPUT_PRICE = 8 / 1_000_000
usage = data["usage"]
cost = usage["prompt_tokens"] * INPUT_PRICE + usage["completion_tokens"] * OUTPUT_PRICE
```

批量任务里累加 `total_input / total_output`，跑完打印总成本。**知道一次跑多少钱，才敢放开跑。**

### 模板 5：批量处理（遍历 + 收集 + 排序）

```python
results = []
for r in resumes:
    result, usage = screen_with_retry(r, jd)
    total_input += usage["prompt_tokens"]
    total_output += usage["completion_tokens"]
    results.append({"name": r["name"], "match": result["match"], "reason": result["reason"]})

results.sort(key=lambda x: x["match"], reverse=True)   # 匹配的排前面
```

### 模板 6：结果落地（JSON + CSV 双份）

```python
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

with open(CSV_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["姓名", "是否匹配", "理由"])
    for item in results:
        writer.writerow([item["name"], item["match"], item["reason"]])
```

- JSON 给程序读，CSV 给 HR 用 Excel 打开
- CSV 必须 `utf-8-sig`，否则 Excel 中文乱码

### 模板 7：多轮对话（历史就是一个不断变长的列表）

```python
messages = [{"role": "system", "content": system_text}]
while True:
    text = input("你：")
    if text == "exit":
        break
    messages.append({"role": "user", "content": text})
    answer = ask(messages)
    print(f"助手：{answer}")
    messages.append({"role": "assistant", "content": answer})
```

**模型自己零记忆**：每次请求都把整个 `messages` 重新发一遍，它才"记得"。

### 模板 8：上下文裁剪（控制成本与长度）

```python
HISTORY_LIMIT = 6
answer = ask([messages[0]] + messages[-HISTORY_LIMIT:])   # system 永远保留 + 最近 6 条
```

- `messages[0]` 是 system，单独拼回来，否则被切掉模型就失忆成通用机器人
- 结论：**关键背景放 system（永不裁），闲聊放对话（可裁）**

### 模板 9：背景资料注入（RAG 雏形）

```python
background = RESULT_FILE.read_text(encoding="utf-8") if RESULT_FILE.exists() else ""
system_text = "你是招聘助手。以下是最近的筛选结果，回答以它为准：\n" + background
```

先找资料 → 塞进 prompt → 让模型基于资料答。这就是最小版 RAG。

### 模板 10：运行日志（追加写，一天一个文件）

```python
def write_log(text):
    now = datetime.now()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"{now.strftime('%Y-%m-%d')}.log"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{now.strftime('%H:%M:%S')}] {text}\n")
```

- `"a"` 追加，`"w"` 覆盖 —— 日志必须用 `"a"`
- 终端会关，日志不会

### 模板 11：入口兜底（整程序级 try/except）

```python
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        write_log(f"程序异常退出：{e}")
        print(f"出错了：{e}")
        sys.exit(1)
```

`sys.exit(1)` 告诉外部"这次失败"，将来放服务器定时跑时靠它报警。

### 模板 12：文件读写四件套

| 场景 | 写法 |
|---|---|
| 读纯文本 | `Path(...).read_text(encoding="utf-8")` |
| 写纯文本 | `Path(...).write_text(s, encoding="utf-8")` |
| 读 JSON 文件 | `with open(...) as f: json.load(f)` |
| 写 JSON 文件 | `with open(...) as f: json.dump(x, f, ensure_ascii=False)` |
| 数据和字符串互转 | `json.dumps(x)` / `json.loads(s)` |

记忆：**带 s 的处理字符串，不带 s 的处理文件。**

### 模板 13：复用自己写的代码（模块拆分）

```python
from interview_questions import make_questions
```

- 文件名去掉 `.py` 就是模块名
- 被 import 时只执行顶层代码，`if __name__ == "__main__"` 下面的 `main()` 不会跑
- 一个文件既"能单独运行"又"能被别人调用"，靠的就是这行判断

### 模板 14：工具菜单（`tools` 参数）

```python
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_candidate",
        "description": "按姓名查候选人简历，返回学历、年限、城市、投递时间",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "候选人姓名，例如：张三"}
            },
            "required": ["name"],
        },
    },
}]

body = {"model": MODEL, "messages": messages, "tools": TOOLS}
```

三条铁律：
1. `description` 不是注释，**是给模型的说明书**，写歪了它就选错工具
2. `required` 里的参数模型必须填；没填它就不敢调（所以"先查名单再按名字查"只能分两轮）
3. 类型写准：`string` / `integer`，别全写成 string

### 模板 15：执行点单并回传（`role=tool`）

```python
def run_tool(name, arguments):
    if name == "get_candidate":
        args = json.loads(arguments)      # 坑：arguments 是字符串，不是 dict
        return get_candidate(args["name"])
    return {"error": f"未知工具 {name}"}

messages.append({                          # ① 模型那份点单，原样入历史
    "role": "assistant",
    "content": message.get("content") or "",
    "tool_calls": message["tool_calls"],
})
for call in message["tool_calls"]:         # ② 一轮可能要多个工具，必须 for
    result = run_tool(call["function"]["name"], call["function"]["arguments"])
    messages.append({
        "role": "tool",                    # ③ 新角色，专放工具结果
        "tool_call_id": call["id"],        # ④ 对号，一次多个调用时靠它分清
        "content": json.dumps(result, ensure_ascii=False),
    })
```

模型**从不执行你的代码**，它只输出"我要调什么、参数填什么"，真正干活的是 `run_tool`。

### 模板 16：Agent 循环（跑到模型不要工具为止）

```python
MAX_ROUNDS = 5

def run_agent(messages):
    for _ in range(MAX_ROUNDS):
        message = ask(messages)
        if "tool_calls" not in message:                    # 唯一的正常出口
            messages.append({"role": "assistant", "content": message["content"]})
            return message["content"]
        # 点单入历史 → 逐个执行 → 结果入历史（同模板 15）
    return "轮次太多，先停一下"                             # 保险丝
```

- 内层 `for` 转完 ≠ 结束，它只干完"这一轮的活"
- 跳出条件不是你说 exit，是**模型自己说"我够了"**
- `MAX_ROUNDS` 防死循环烧钱，别省

### 模板 17：FastAPI 最小服务

```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/")                       # GET：浏览器地址栏能直接打开
def home():
    return {"message": "服务已启动"}

@app.post("/ask")                   # POST：必须带请求体，地址栏打不开（405）
def ask_agent(payload: AskRequest):
    ...
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn agent_server:app --reload --port 8000
```

- `agent_server:app` = 文件里的 `app` 变量，所以**必须在项目目录下启动**
- `/docs` 自带交互式文档，同事不用你写说明书
- 返回 dict 自动变 JSON，不用 `json.dumps`
- 服务是**无状态**的：每次请求都是新人，多轮对话要靠 `session_id` 自己存

### 模板 18：请求校验（BaseModel + 422）

```python
from pydantic import BaseModel

class AskRequest(BaseModel):
    question: str
```

| 状态码 | 谁的错 | 谁产生 |
|---|---|---|
| 200 | 正常 | 你的函数 |
| 422 | **调用方**传错/少传 | FastAPI 自动，一行 if 都不用写 |
| 500 | **你的程序**崩了 | 你的 except 主动 raise |

### 模板 19：接口日志 + 异常处理

```python
try:
    answer = run_agent(messages)
except Exception as e:
    write_log(f"/ask 失败：{e}")                  # 细节记给自己
    raise HTTPException(status_code=500, detail="服务内部错误，请稍后再试")

write_log(f"/ask 问题：{payload.question}｜耗时 {used:.1f} 秒")
```

**对用户说人话，对自己留证据。** 异常原文里可能有文件路径、key 片段，绝不能直接返回给调用方。

### 模板 20：服务端会话记忆（`session_id` + 柜子）

```python
SESSIONS = {}                                  # 储物柜：键=会话号，值=messages

class AskRequest(BaseModel):
    session_id: str = "default"                # 默认值 = 不传也能跑（会产生串台风险）
    question: str

messages = SESSIONS.setdefault(
    payload.session_id,
    [{"role": "system", "content": SYSTEM_TEXT}],
)                                              # 有抽屉就取出，没有就新建并放回
messages.append({"role": "user", "content": payload.question})
```

- 模型**看不到** `session_id`，它只看到 `messages`
- 键里放什么由你定：放用户 id = 一人一线；放会话 id = 一人多线
- **存在内存里**：uvicorn 一重启全清空，多进程也互不可见 → 真上线要换 Redis/数据库

### 模板 21：服务端裁剪（存全量，发窗口）

```python
HISTORY_LIMIT = 8

to_send = [messages[0]] + messages[-HISTORY_LIMIT:]   # 新列表：system + 最近 8 条
answer = run_agent(to_send)
messages.append({"role": "assistant", "content": answer})   # 必须自己存回柜子
```

**关键坑**：`run_agent` 内部的 `append` 只落在你传进去的 `to_send` 上，用完就扔。不自已补这一行，柜子里就只有 user 没有 assistant，下一轮模型会看到"问了没人答"。

好处：工具调用中间消息（`tool_calls`、`role=tool`）也一起被丢掉，柜子只留人话，省 token。

### 模板 22：SQLite 建库 + 参数化查询

```python
import sqlite3

conn = sqlite3.connect(DB_FILE)
cur = conn.cursor()
cur.execute("""
CREATE TABLE IF NOT EXISTS candidates (
    name TEXT PRIMARY KEY,
    degree TEXT,
    years INTEGER,
    address TEXT,
    applied_at TEXT
)
""")
cur.execute("DELETE FROM candidates")          # 让脚本可重复跑
rows = [(r["name"], r["degree"], r["years"], r["address"], r["applied_at"]) for r in resumes]
cur.executemany("INSERT INTO candidates VALUES (?, ?, ?, ?, ?)", rows)
conn.commit()
conn.close()
```

```python
def query(sql, params=()):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row             # 不加这行，结果只能 r[0] 不能 r["name"]
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]

cur.execute("SELECT name FROM candidates WHERE address = ? AND years >= ?", ("上海", 2))
```

- `?` 占位符防 SQL 注入，也免去引号转义，**永远别用字符串拼接 SQL**
- 单元素元组必须带逗号：`(name,)`
- 写入必须 `commit()`
- `*.db` 进 `.gitignore`：数据库可再生产，仓库里放生成它的代码

### 模板 23：网页聊天（HTML + `fetch`）

```javascript
async function askAgent(text) {
  const resp = await fetch("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sid, question: text }),
  });
  if (!resp.ok) return "服务出错了，状态码 " + resp.status;
  const data = await resp.json();
  return data.answer;
}
```

| JavaScript | Python 对应物 |
|---|---|
| `fetch(url, {...})` | `requests.post(url, ...)` |
| `JSON.stringify(x)` | `json.dumps(x)` |
| `await resp.json()` | `resp.json()` |
| `async` / `await` | "这里要等网络"，**必须成对出现** |
| `document.getElementById("id")` | 按 id 抓住页面元素 |
| `el.textContent = s` | 塞纯文本（**别用 innerHTML，会执行 HTML，XSS 来源**） |

```javascript
let sid = localStorage.getItem("sid");
if (!sid) { sid = "web-" + Math.random().toString(36).slice(2, 8); localStorage.setItem("sid", sid); }
```

- `localStorage` 存在浏览器里，关掉再开还在，只能存字符串
- "新对话"按钮 = 换个新 `sid` + 清空消息区，服务端那头历史自然断掉
- 前端传来的 `sid` 用户能改，**不能当登录凭证用**

### 模板 24：让别的设备访问（局域网）

```powershell
.\.venv\Scripts\python.exe -m uvicorn agent_server:app --reload --host 0.0.0.0 --port 8000
```

- `127.0.0.1` 只有本机能连；`0.0.0.0` 网卡上的所有地址都听
- 手机连同一 WiFi，访问 `http://<本机IP>:8000/chat`
- 查本机 IP：`Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceAlias, IPAddress`
- 打不开先看防火墙入站规则，再看是不是校园网的"客户端隔离"

### 模板 25：分级重试（不是所有失败都值得重试）

```python
RETRY_TIMES = 3       # 最多尝试 3 次（含第一次）
RETRY_BASE = 2        # 退避基数：1s → 2s → 4s

for attempt in range(1, RETRY_TIMES + 1):
    try:
        resp = requests.post(URL, headers=..., json=body, timeout=60)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"], resp.json().get("usage", {})
    except requests.HTTPError as e:
        status = e.response.status_code if e.response is not None else 0
        if 400 <= status < 500:
            raise                       # 400/401/402：自己的错，重试纯烧钱
    except (requests.Timeout, requests.ConnectionError):
        pass                            # 超时、断网：临时故障，值得再试
    if attempt < RETRY_TIMES:
        time.sleep(RETRY_BASE ** (attempt - 1))
raise RuntimeError(f"模型接口连续 {RETRY_TIMES} 次失败")
```

三条铁律：
1. **4xx 立刻失败**（参数错、key 错、余额不足，重试一万次也一样）
2. 超时 / 连接错 / 5xx / 429 才重试，间隔指数增长
3. 重试次数必须有上限，最后抛一个明确的异常交给上层

### 模板 26：工具结果两层截断

```python
LIST_LIMIT = 20             # 列表最多回传几条
TOOL_RESULT_LIMIT = 2000    # 整个结果最多多少字符

def clip_result(result):
    if isinstance(result, dict):
        for key, value in result.items():
            if isinstance(value, list) and len(value) > LIST_LIMIT:
                result = {**result, key: value[:LIST_LIMIT],
                          "truncated": f"{key} 共 {len(value)} 条，只返回前 {LIST_LIMIT} 条"}
                break
    text = json.dumps(result, ensure_ascii=False)
    if len(text) <= TOOL_RESULT_LIMIT:
        return text
    return text[:TOOL_RESULT_LIMIT] + f"……（已截断，原始共 {len(text)} 字符）"
```

要点：**按条截 + 按字符兜底**两层；截完必须用 `truncated` 告诉模型"还有更多"，否则它会把"只有 20 个"当成事实回答。

### 模板 27：pytest 单元测试

```python
# tests/test_clip_result.py
import json
from agent_with_tools import clip_result


def test_long_list_is_clipped():
    names = [f"候选人{i}" for i in range(25)]
    data = json.loads(clip_result({"names": names}))
    assert len(data["names"]) == 20
    assert "truncated" in data
```

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

要点：
- 文件名和函数名都以 `test_` 开头，pytest 才会自动发现
- `assert 条件` 不成立就当场失败，并打印实际值
- 用 `-m pytest` 启动，才会把当前目录加进搜索路径，`from agent_with_tools import ...` 才找得到
- 断言"行为"（截到 20 条、有提示字段），而不是断言一句可能改文案的字符串

### 模板 28：会话落库（SQLite 存 messages）

```python
def init_db():
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            messages   TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""")
    conn.commit()
    conn.close()


def load(session_id, default_messages):
    rows = query("SELECT messages FROM sessions WHERE session_id = ?", (session_id,))
    return default_messages if not rows else json.loads(rows[0]["messages"])


def save(session_id, messages):
    conn = _connect()
    conn.execute(
        "INSERT OR REPLACE INTO sessions (session_id, messages, updated_at) VALUES (?, ?, ?)",
        (session_id, json.dumps(messages, ensure_ascii=False),
         datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()
```

取舍：把整个 `messages` 存成一列 JSON，读写最简单；代价是没法按内容查询、单条更新。需要做分析时再同步到数仓。

### 模板 29：鉴权 + 限流

```python
def check_token(authorization: str = Header(default="")):
    expected = os.getenv("SERVICE_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=500, detail="服务端未配置 SERVICE_TOKEN")
    if authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="无效或缺失的访问令牌")


_hits = {}          # 每个会话最近一分钟的请求时间

def check_rate_limit(session_id):
    now = time.time()
    hits = [t for t in _hits.get(session_id, []) if now - t < 60]   # 滑动窗口
    if len(hits) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="请求太频繁，请稍后再试")
    hits.append(now)
    _hits[session_id] = hits
```

四条铁律：
1. 没配置 token 时**拒绝服务**，绝不能"默认放行"
2. 校验失败用 401，太频繁用 429，别混
3. 限流用滑动窗口（只看最近 60 秒），不要用整点清零
4. 内存记账重启清零、多进程不共享，正式环境换 Redis

### 模板 30：异步任务 + 轮询

```python
TASKS = {}

@app.post("/tasks", status_code=202)
def create_task(payload: AskRequest, background_tasks: BackgroundTasks):
    task_id = uuid.uuid4().hex[:8]
    TASKS[task_id] = {"status": "pending", "result": None}
    background_tasks.add_task(_run_agent_task, task_id, payload)   # 丢到后台
    return {"task_id": task_id, "status": "pending"}               # 立刻返回


@app.get("/tasks/{task_id}")
def get_task(task_id: str):
    task = TASKS.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"task_id": task_id, **task}
```

要点：
- **202 Accepted** = 已收下、未完成，不是 200
- 客户端拿任务号，隔 1 秒轮询一次，直到 `done` / `error`
- 任务表在内存，重启就丢；正式环境换队列 + 数据库

### 模板 31：SSE 流式输出

后端：

```python
def ask_stream(messages):
    resp = requests.post(
        URL,
        headers={"Authorization": f"Bearer {key}"},
        json={"model": MODEL, "messages": messages, "tools": TOOLS, "stream": True},
        stream=True,        # 不一次性读完，来一段收一段
        timeout=60,
    )
    resp.raise_for_status()
    for raw in resp.iter_lines():
        line = raw.decode("utf-8")
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        delta = json.loads(data)["choices"][0]["delta"]
        if delta.get("content"):
            yield delta["content"]          # 吐一段，前端立刻收到


@app.post("/ask/stream")
def ask_stream_endpoint(payload: AskRequest):
    def gen():
        for text in ask_stream(to_send):
            yield f"data: {json.dumps({'type': 'content', 'text': text}, ensure_ascii=False)}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
```

前端：

```javascript
const reader = resp.body.getReader();
const decoder = new TextDecoder("utf-8");
let buffer = "";
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  buffer += decoder.decode(value, { stream: true });   // 半个汉字先攒着
  const parts = buffer.split("\n\n");                  // SSE 用空行分隔
  buffer = parts.pop();                                // 最后一段可能不完整
  for (const part of parts) {
    if (!part.startsWith("data: ")) continue;
    const evt = JSON.parse(part.slice(6));
    if (evt.type === "content") bubble.textContent += evt.text;   // 追加，不是覆盖
  }
}
```

坑：流式下 `tool_calls` 是**碎片**（名字一段、参数一段），必须按 `index` 拼回完整对象，并且每个元素都要补 `"type": "function"`，否则下一轮回传历史直接 422。

### 模板 32：Docker 打包

```dockerfile
FROM python:3.12-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY . .
EXPOSE 8080
CMD ["uvicorn", "agent_server:app", "--host", "0.0.0.0", "--port", "8080"]
```

```powershell
docker build -t recruit-agent .
docker run -d --name recruit-agent -p 8081:8080 --env-file .env -e DEEPSEEK_API_KEY=$env:DEEPSEEK_API_KEY recruit-agent
docker logs recruit-agent --tail 50
```

五条铁律：
1. `.env` 必须写进 `.dockerignore`——**密钥不进镜像**
2. 依赖先装、代码后拷，改代码时不用重装依赖
3. 容器里必须 `--host 0.0.0.0`，写 `127.0.0.1` 外面永远连不上
4. `-p 宿主机:容器`，容器内部端口不变
5. 容器删了数据就没了，要留存就 `-v "${PWD}\data:/app/data"`

---

## 四、方法论：拿到一个新需求，按这 6 步做

```
① 定输入输出    输入是什么（文本/JSON/表格）？输出要什么字段？（先写在纸上）
② 写 prompt     规则放 system，数据放 user；要求 JSON 就给示例
③ 单条跑通      先用 1 条数据跑，肉眼确认结果对不对
④ 代码落地      解析 JSON → 判断/汇总 → 写文件
⑤ 加防护        重试 + 兜底 + 入口 try/except + 日志
⑥ 加成本        统计 token 和费用，确认能承受再批量跑
```

顺序不能反：**先用一条数据把质量调对，再谈批量和性能。** 反过来做会浪费钱。

**什么时候该上工具调用，而不是把数据塞进 prompt？** 满足任意一条就值得：

1. 数据量超过 prompt 能舒服装下的量（几百份简历、几万行表）
2. 数据会变、要查实时值（数据库、别人的接口、今天的库存）
3. 参数依赖上一步结果（先查有哪些人，再逐个查详情）
4. 要精确计算或精确查找（数数、求和、按 id 取记录）

反例：只有一段几百字的固定背景，直接塞 system 就行，别为工具而工具。

---

## 五、踩过的坑（都是真实踩过的）

| 坑 | 现象 | 解法 |
|---|---|---|
| 没锁定依赖版本 | 换机器就报错 | `requirements.txt` 写死版本号 |
| key 写进代码 | 提交到 GitHub 泄露 | 放 `.env` + `.gitignore` |
| 没写 timeout | 网络卡住永远不返回 | `timeout=60` |
| 中文乱码（编辑器） | VS Code 显示鬼画符 | 右下角 → Reopen with Encoding → UTF-8 |
| 中文乱码（终端） | `Get-Content` 输出鬼画符 | `Get-Content ... -Encoding UTF8` |
| Excel 打开 CSV 乱码 | 中文变问号 | `encoding="utf-8-sig"` |
| 日志用 `"w"` | 每次运行覆盖历史 | 用 `"a"` |
| 上下文无限增长 | 越聊越贵，最终超长报错 | 裁剪 `[-N:]`，背景放 system |
| 直接 `read_text` 不判存在 | 文件缺失直接崩 | 先 `.exists()` |
| 一次讲一堆新语法 | 学不动 | 一次只加一个新概念 |
| `arguments` 当 dict 用 | `TypeError` / 切片乱码 | 它返回的是**字符串**，先 `json.loads` |
| 只把工具结果入历史，忘了 assistant 点单 | 第二次请求报错或模型发懵 | 两条都要 append，缺一不可 |
| 一轮要多个工具却只执行一个 | 答案只覆盖一半人 | `for call in message["tool_calls"]` |
| 没设 `MAX_ROUNDS` | 模型反复要工具，死循环烧钱 | 设上限，到顶返回兜底话术 |
| 浏览器直接打开 POST 接口 | `405 Method Not Allowed` | 地址栏只会 GET，用 `/docs` 或写客户端 |
| 接口报 500 就把异常原文返回 | 泄露路径/key 片段 | `except` 里记日志，对外只说人话 |
| import 自己的模块时主逻辑被执行 | 一启动服务就卡住等输入 | 主逻辑包在 `if __name__ == "__main__"` |
| GitHub HTTPS 推送 `Connection was reset` | 永远推不上去 | 远程改 SSH 走 443：`ssh://git@ssh.github.com:443/...` |
| 公钥加了却仍 `Permission denied` | 钥匙不是这台机器的/加到了别的账号 | 比对指纹；Key type 必须是 Authentication Key |
| 所有人共用一个 `session_id` | 别人的对话串进来 | 前端按浏览器生成独立 id，存 `localStorage` |
| 以为会话存在服务器上 | uvicorn 一重启全失忆 | 内存柜子只适合演示，上线换 Redis/数据库 |
| 裁剪时忘了把回答存回柜子 | 下一轮模型看到"问了没人答" | 发出去用 `to_send`，存回去用 `messages` |
| SQL 用 f-string 拼条件 | 注入风险 + 引号报错 | 一律 `?` 占位符传参 |
| 单元素元组漏逗号 `(name)` | `Incorrect number of bindings` | 写成 `(name,)` |
| 用 `addEventListener` 却起 `127.0.0.1` | 手机连不上 | 启动加 `--host 0.0.0.0` + 放行防火墙 |
| JS 写了 `async` 忘 `await` | 拿到的是 Promise 对象不是结果 | 两者必须成对出现 |
| 用 `innerHTML` 插入用户输入 | 脚本被当代码执行（XSS） | 用 `textContent` |
| `os.getenv` 读出来直接当数字用 | `range("5")` 报 TypeError | 套 `int()` / `float()` |
| 改完 `.env` 以为会自动生效 | 配置没变 | `--reload` 只监听 `.py`，改 `.env` 必须重启 |
| 每次新会话多花一份 system token | 测试没红之前谁也发现不了 | `trim_messages` 先判断"装得下就原样返回" |
| 流式拼回的 `tool_calls` 缺 `type` | 下一轮 422 `missing field 'type'` | 拼接时固定补 `"type": "function"` |
| PowerShell 5 发中文给接口 | 模型收到一堆 `?` | 用网页或 Python `requests(json=...)` 测 |
| PowerShell 5 收中文 JSON | 显示 `æ¨å¥½` 乱码 | 是解码问题不是数据坏，用 Python/浏览器看 |
| `docker build` 拉镜像报 `text/html` | 基础镜像拉不下来 | 用本地已有镜像，或配置镜像加速器 |
| 容器删了会话全没 | 数据只存在容器内部 | 运行时 `-v "${PWD}\data:/app/data"` 挂载 |

---

## 六、项目文件地图

```
recruit-agent/
├── .env                  # API key / SERVICE_TOKEN / 模型与价格（不进仓库）
├── .dockerignore         # 打包时排除 .env / .venv / logs 等
├── .gitignore            # 忽略 .venv/ .env output/ logs/ *.db
├── requirements.txt      # 依赖锁版本
├── data/
│   ├── resumes.json      # 5 份简历（原始数据）
│   ├── recruit.db        # SQLite：candidates + sessions（不进仓库）
│   └── jd.txt            # 岗位要求
├── output/               # 运行产物（不进仓库）
│   ├── screening_result.json / .csv
│   └── interview_questions_日期.json
├── logs/                 # 每天一个日志文件（不进仓库）
├── tests/
│   ├── test_clip_result.py      # 截断逻辑
│   ├── test_run_tool.py         # 工具分派与容错
│   └── test_trim_messages.py    # 上下文裁剪
├── screening_agent.py    # 项目1：筛选 + 重试 + 成本 + 日志 + write_log
├── agent_with_tools.py   # 核心：工具菜单 + 循环 + 重试 + 截断 + 成本 + 流式
├── agent_server.py       # 服务：/ask、/tasks、/ask/stream、鉴权、限流、日志
├── session_store.py      # 会话落库（SQLite 建表 / 读 / 写）
├── view_db.py            # 命令行查看数据库内容
├── call_api.py           # 调用接口的客户端示例
├── init_db.py            # 第9周：把 JSON 导入 SQLite
├── web/
│   └── chat.html         # 网页聊天（流式渲染 + localStorage + 新对话）
├── Dockerfile            # 镜像构建
├── 学习路线图.md          # 阶段 0–E 的清单与验收标准
├── AI应用开发-模板与方法论.md
└── README.md             # 怎么跑、设计取舍、已知限制
```

---

## 七、下一步

第 1–14 周已完成：会调模型 → 会结构化输出 → 会多轮 → 会工具调用 → 会包服务 → 会写 README 并推 GitHub → 会话落库 → 配置外置 → 单元测试 → 可观测日志 → 鉴权限流 → 异步任务 → 流式输出 → Docker 容器化。

还差的（按性价比排序）：

1. **公网部署**：VPS → `git clone` → Docker 常驻 → Nginx + 域名 + HTTPS
2. **会话与任务外置**：内存任务表换 Redis，SQLite 换 Postgres（多进程、多实例可用）
3. **多租户鉴权**：一个调用方一把 key，可吊销、绑定额度
4. **评测集**：20 条标准问答，改 prompt 前后自动跑分，防止"感觉变好了其实变差了"
5. **可观测升级**：接入 OpenTelemetry / Prometheus，看 QPS、P95 延迟、错误率

---

## 八、自查清单（每次写完新功能，问自己）

1. key 是从 `.env` 读的吗？
2. 有 `timeout` 吗？有重试吗？失败有兜底值吗？
3. 输出要 JSON 吗？字段写清楚了吗？`json.loads` 了吗？
4. 关键背景放 system 了吗？对话会被裁剪吗？
5. 写文件都带 `encoding="utf-8"` 了吗？CSV 是 `utf-8-sig` 吗？
6. 记日志了吗？记了 token 和成本吗？
7. 文件不存在会崩吗？
8. 代码能换一份数据、换一个 JD 直接跑吗？
9. 工具的 `description` 写成"模型能看懂的一句话"了吗？必填参数标进 `required` 了吗？
10. `arguments` 有 `json.loads` 吗？循环有 `MAX_ROUNDS` 吗？
11. 接口出错时，对外只说人话、细节进日志了吗？422 和 500 分得清吗？
12. 会话历史有上限吗？裁剪后有没有把回答存回柜子？
13. 查数据库用了 `?` 占位符吗？改了库之后跑过 `init_db.py` 吗？
14. 前端是 `textContent` 还是 `innerHTML`？`async` 和 `await` 成对了吗？
15. 只能在你自己电脑上访问，还是别的设备也能用？
16. 配置项（模型、轮数、价格、限额）是写死在代码里，还是在 `.env` 里？读出来有转 `int` / `float` 吗？
17. 会话存在内存还是数据库？服务重启后还在吗？
18. 这次改动跑过 `pytest` 吗？新增的分支有测试覆盖吗？
19. 日志能按 `request_id` 把一次请求的全过程串起来吗？是结构化 JSON 吗？
20. 接口有鉴权吗？没配置 token 时是拒绝还是放行？有请求频率上限吗？
21. 长任务走了一次 HTTP 还是异步任务 + 轮询？等待时前端有反馈吗？
22. 镜像里有没有混进 `.env`、`.venv`、`logs`？容器删了数据会丢吗？
