"""
简历批量筛选：逐份判断是否匹配 JD，输出 JSON + CSV，并统计 token 与费用。

============================== 这次修了三个硬伤 ==============================

① 模型名和单价写死在文件里
   旧代码：MODEL = "deepseek-chat"、INPUT_PRICE = 2 / 1_000_000
   后果：换模型 / 调价必须改代码，而且和 agent_with_tools.py 里的配置各说各话。
   现在：直接从 agent_with_tools 导入 MODEL、INPUT_PRICE、OUTPUT_PRICE。
         这两个模块读的是同一份 .env，不会出现"Agent 按新价算、筛选按旧价算"。

② 4xx 也重试 3 次
   旧代码：except Exception 一把抓，400 参数错、401 key 错、402 余额不足
           都会重试，纯属浪费时间和钱。
   现在：按状态码分级——
         408 / 429 / 5xx、超时、连接错误：值得重试，按 1s、2s、4s 退避；
         其他 4xx：请求本身有问题，立刻放弃，不再重试。

③ 串行调用，一份一份等
   旧代码：for 循环里一份简历等一次模型，10 份就是 10 个串行的 60 秒上限。
   现在：ThreadPoolExecutor 并发，默认 4 路（SCREEN_CONCURRENCY 可调）。
         结果是"先完成的先处理"，但最终会按原简历顺序整理，输出顺序稳定。

============================== 为什么日志要加锁 ==============================

write_log 是"打开文件 → 追加一行 → 关闭"。
单线程时没问题；多线程同时追加时，两个线程的写入可能交错，
一行日志被另一行截断，后续 grep / 解析都会拿到坏数据。
加一把模块级锁，把"打开 + 写 + 关闭"包成临界区，保证一行是一条完整记录。

锁只保护"写日志"这一小段，不包住网络请求——
否则并发就退化成串行了，等于白改。
"""

import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

# 复用 Agent 的配置，而不是再抄一份。
# 这三个值在 agent_with_tools.py 里已经从 .env 读好并换算成"元 / token"，
# 这里直接拿现成的，换模型 / 调价只需要改 .env 一处。
from agent_with_tools import INPUT_PRICE, MODEL, OUTPUT_PRICE, load_jd

load_dotenv()

URL = "https://api.deepseek.com/chat/completions"

# 重试次数（含第一次）。和 Agent 那边保持同样的语义：
# 3 表示"最多试 3 次，中间等 1s、2s"。
RETRY_TIMES = max(1, int(os.getenv("SCREEN_RETRY_TIMES", "3")))

# 退避基数：等待 1s → 2s → 4s。
# 不用固定间隔，是因为接口限流 / 短暂故障往往需要一点"冷下来"的时间；
# 也不宜指数涨得太快，否则一份简历要等半分钟。
RETRY_BASE = 2

# 并发路数。为什么默认 4：
#   太少（1）等于没改；太多会同时打满接口的并发限制，反而更容易触发 429。
#   4 是一个"明显变快、又不容易惹事"的保守值，可以按账号额度调。
# max(1, ...) 是防御：如果有人把环境变量写成 0，
# ThreadPoolExecutor 会直接抛 ValueError，整个脚本还没开始就挂了。
CONCURRENCY = max(1, int(os.getenv("SCREEN_CONCURRENCY", "4")))

BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "resumes.json"
OUTPUT_FILE = BASE / "output" / "screening_result.json"
CSV_FILE = BASE / "output" / "screening_result.csv"
LOG_DIR = BASE / "logs"

# 写日志的锁。见文件头"为什么日志要加锁"。
_LOG_LOCK = threading.Lock()


def write_log(text):
    """
    往当天的日志文件追加一行纯文本，供人直接阅读。

    为什么要加锁：
      多个线程会同时调用它。文件追加本身不保证"一整行原子写入"，
      没有锁时两行可能交错成一行，日志就废了。

    为什么每次重新 open：
      简单、不会忘记 flush；日志量很小，这点开销可以忽略。
      如果将来日志量很大，再换成常驻文件句柄 + 定时 flush。
    """
    now = datetime.now()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"{now.strftime('%Y-%m-%d')}.log"

    # with 会在异常时也自动关闭文件，不会泄漏句柄。
    with _LOG_LOCK:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"[{now.strftime('%H:%M:%S')}] {text}\n")


def write_event(event, **fields):
    """
    写一条结构化日志：一行一个 JSON。

    和 write_log 的区别：
      write_log 写的是"给人看的句子"，想统计得写正则去抠；
      这里每行是一个完整的 JSON 对象，字段固定，机器可以直接读。
      比如统计今天平均耗时：逐行解析、取 seconds 求平均，不用猜格式。

    **fields 的写法叫"收集关键字参数"：
      write_event("ask_ok", req_id="a1", cost=0.01)
      会自动把 req_id、cost 打包成一个字典 {"req_id": "a1", "cost": 0.01}。
      好处是以后每加一个指标，只多写一个 key=value，不用改函数签名。

    event 单独当第一个参数，是因为它回答"这条日志是什么事"，
    是读日志时最先要找的信息。
    """
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "event": event,
        **fields,
    }
    write_log(json.dumps(record, ensure_ascii=False))


def resume_to_text(r):
    """
    把一条简历字典拼成给模型看的纯文本。

    为什么不直接 json.dumps(r)：
      JSON 有大量括号、引号、键名，模型要花 token 去解析结构，
      而它只需要读"姓名、学历、院校、年限、城市、到岗档期"这几个值。
      用固定格式的纯文本，既省 token，又让模型更容易对齐字段。

    为什么要把 available_days / available_months 写进来：
      实习岗的 JD 里有"每周 4 天、连续 6 个月"这种硬条件。
      不喂给模型，它只能用学历和城市判断，
      于是"每周只能来 3 天"的人也会被判成匹配——这是假的匹配。

    profile 里的经历 / 项目只取标题和一句描述：
      全量塞进去会让每份简历的 prompt 从 200 字涨到 800 字，
      批量筛选 12 份的成本直接翻四倍，而筛选阶段只需要判断"方向对不对"。
    """
    profile = r.get("profile") or {}
    experiences = profile.get("experiences") or []
    exp_brief = "；".join(
        f"{e.get('company', '')} {e.get('title', '')}（{e.get('start', '')}-{e.get('end', '')}）"
        for e in experiences
    ) or "无"

    skills = r.get("skills") or []

    return (
        f"姓名：{r['name']}\n"
        f"学历：{r['degree']}（{r.get('school') or '院校未填'}，"
        f"{r.get('major') or '专业未填'}，{r.get('graduation_year') or '毕业年份未填'} 年毕业）\n"
        f"工作年限：{r['years']} 年\n"
        f"城市：{r['city']}\n"
        f"求职状态：{r.get('job_status') or '未填'}\n"
        f"期望岗位：{r.get('expected_role') or '未填'}\n"
        f"到岗安排：每周 {r.get('available_days') or 0} 天，可实习 "
        f"{r.get('available_months') or 0} 个月\n"
        f"技能：{'、'.join(skills) if skills else '未填'}\n"
        f"经历概要：{exp_brief}\n"
        f"投递时间：{r['applied_at']}"
    )


def screen(r, jd):
    """
    判断一份简历是否匹配 JD，返回 (结果字典, token 用量)。

    结果字典形如：
        {"match": true, "reason": "本科、3 年经验，符合岗位要求"}
    用量字典形如：
        {"prompt_tokens": 320, "completion_tokens": 28}

    为什么用 response_format={"type": "json_object"}：
      模型默认可能输出"好的，我认为..."这种自然语言。
      强制 JSON 后，程序可以直接 json.loads，不用写正则去抠 true/false。

    为什么这里不重试：
      重试策略放在 screen_with_retry 里。
      一个函数只做一件事：这里负责"发一次请求并解析"，
      失败就抛异常，由调用方决定这次失败值不值得重试。
    """
    key = os.getenv("DEEPSEEK_API_KEY")
    body = {
        "model": MODEL,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是招聘筛选助手。根据岗位要求判断候选人是否合适。"
                    "只输出一个 JSON 对象，不要任何其他文字，"
                    '格式：{"match": true 或 false, "reason": "一句理由"}。'
                ),
            },
            {
                "role": "user",
                "content": f"岗位要求：{jd}\n\n候选人简历：\n{resume_to_text(r)}",
            },
        ],
    }
    resp = requests.post(
        URL,
        headers={"Authorization": f"Bearer {key}"},
        json=body,
        timeout=60,
    )

    # 4xx/5xx 在这里变成 HTTPError，交给 screen_with_retry 分类处理。
    resp.raise_for_status()

    data = resp.json()
    usage = data["usage"]

    # 模型偶尔会返回空 content 或半截 JSON。
    # 这里不 try/except：让 json.loads 的异常抛出去，
    # 由 screen_with_retry 判断"要不要再试一次"。
    return json.loads(data["choices"][0]["message"]["content"]), usage


def screen_with_retry(r, jd):
    """
    带分级重试的 screen。

    哪些失败值得重试：
      ① 408（请求超时）、429（限流）、5xx（服务端故障）——临时性问题
      ② requests.Timeout / ConnectionError——网络抖动、DNS 失败
      ③ JSON 解析失败 / 缺少字段——模型这次输出格式坏了，重试通常能恢复

    哪些失败不重试：
      其他 4xx（400 参数错、401 key 错、402 余额不足、403 无权限）。
      这些是"请求本身有问题"，重试一百次也是同样的结果，
      只会多等几秒、多写几条日志。

    为什么重试次数用 RETRY_TIMES 而不是写死 3：
      不同账号的限流额度不同，可能需要调成 2 或 5。
      放进 .env 就不用改代码。

    返回：
      (结果字典, 用量字典)。所有尝试都失败时，返回一个"不匹配"的兜底结果，
      并写日志。这样批量任务不会因为一份坏简历而整体中断。
    """
    last_error = None

    for attempt in range(1, RETRY_TIMES + 1):
        try:
            return screen(r, jd)

        except requests.HTTPError as e:
            # e.response 在极少数情况下可能为 None（比如连接阶段就失败），
            # 用 0 兜底，后面会落到"值得重试"分支。
            status = e.response.status_code if e.response is not None else 0
            last_error = e

            # 408 / 429 虽然是 4xx，但属于"临时性"问题，和 5xx 一样重试。
            if 400 <= status < 500 and status not in (408, 429):
                write_log(
                    f"{r['name']} 第 {attempt} 次失败：HTTP {status}（不重试）"
                )
                break

            write_log(f"{r['name']} 第 {attempt} 次失败：HTTP {status}（稍后重试）")

        except (requests.Timeout, requests.ConnectionError) as e:
            # 超时 / DNS 失败 / 连接被重置，都是网络侧临时问题。
            last_error = e
            write_log(f"{r['name']} 第 {attempt} 次失败：{e}（稍后重试）")

        except (json.JSONDecodeError, KeyError, TypeError) as e:
            # 模型返回的结构不对：不是合法 JSON、缺 choices、缺 usage 等。
            # 这类问题重试一次往往就好了，因为模型每次输出都有随机性。
            last_error = e
            write_log(f"{r['name']} 第 {attempt} 次返回格式异常：{e}（稍后重试）")

        # 还有下一次机会才等待。最后一次失败后直接返回兜底，不白等。
        if attempt < RETRY_TIMES:
            time.sleep(RETRY_BASE ** (attempt - 1))

    write_log(f"{r['name']} 连续 {RETRY_TIMES} 次失败，按不匹配处理：{last_error}")
    return (
        {"match": False, "reason": f"重试 {RETRY_TIMES} 次仍失败"},
        {"prompt_tokens": 0, "completion_tokens": 0},
    )


def main():
    """
    批量筛选入口：读简历 → 并发判断 → 汇总 → 写 JSON / CSV → 打印成本。

    并发怎么写才不会乱：
      ① 提交任务时记下"这份简历原来的下标"；
      ② as_completed 按完成顺序拿结果，但把结果写回 results[原下标]；
      ③ 最后统一排序、统一输出。
      这样既享受了并发，又不会出现"输出顺序每次都不一样"的问题。
    """
    if len(sys.argv) > 1:
        jd = sys.argv[1]
    else:
        # 不写死一段 JD 文本：它和 match_candidate_to_jd 用的是同一个岗位，
        # 两处各写一份，改了一处忘了另一处，就会出现"Agent 按新 JD 判、
        # 批量筛选按旧 JD 判"的分裂。直接复用 agent_with_tools 的 JD 缓存。
        jd = load_jd("ai_intern")

    with open(DATA_FILE, encoding="utf-8") as f:
        resumes = json.load(f)

    write_log(f"开始筛选，共 {len(resumes)} 份简历，并发 {CONCURRENCY}，JD：{jd}")

    total_input = 0
    total_output = 0

    # 先按原顺序占好位置，后面按原下标回填。
    # 不用 append，是因为完成顺序不等于原顺序。
    results = [None] * len(resumes)

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        # future → 原下标。任务函数本身只接收 (简历, JD)，
        # 下标不传给任务，避免污染"任务只需要业务参数"的接口。
        future_to_index = {
            pool.submit(screen_with_retry, r, jd): i
            for i, r in enumerate(resumes)
        }

        for future in as_completed(future_to_index):
            i = future_to_index[future]
            r = resumes[i]

            # screen_with_retry 已经兜住了预期内的异常。
            # 这里再包一层，是防止简历数据本身缺字段（比如没有 name）
            # 导致 KeyError 冒出来，把整个批次带崩。
            try:
                result, usage = future.result()
            except Exception as e:
                result = {"match": False, "reason": f"处理异常：{e}"}
                usage = {"prompt_tokens": 0, "completion_tokens": 0}
                write_log(f"{r.get('name', f'第 {i + 1} 份')} 处理异常：{e}")

            total_input += usage["prompt_tokens"]
            total_output += usage["completion_tokens"]

            label = "匹配" if result["match"] else "不匹配"
            results[i] = {
                "name": r["name"],
                "match": result["match"],
                "reason": result["reason"],
            }
            print(f"{r['name']}：{label}（{result['reason']}）")
            write_log(f"{r['name']}：{label}（{result['reason']}）")

    # 匹配的排前面。sort 是稳定排序，
    # 同一组里仍然保持简历原来的顺序（因为回填时就是按原下标放的）。
    results.sort(key=lambda x: x["match"], reverse=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"已写入：{OUTPUT_FILE}")

    with open(CSV_FILE, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["姓名", "是否匹配", "理由"])
        for item in results:
            writer.writerow([item["name"], item["match"], item["reason"]])
    print(f"已写入：{CSV_FILE}")

    cost = total_input * INPUT_PRICE + total_output * OUTPUT_PRICE
    print(f"[成本] 输入 {total_input} tokens，输出 {total_output} tokens，约 {cost:.6f} 元")
    write_log(f"筛选结束，输入 {total_input} tokens，输出 {total_output} tokens，约 {cost:.6f} 元")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        write_log(f"程序异常退出：{e}")
        print(f"出错了：{e}")
        print(f"详情已写入 {LOG_DIR}")
        sys.exit(1)
