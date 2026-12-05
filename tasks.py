"""
异步任务的定义。这个文件由 worker 进程 import。

为什么任务函数要单独放在一个文件里，而不是写在 agent_server.py 里：
  API 进程（uvicorn）和 worker 进程是两个独立进程。worker 要执行一个任务时，
  手里只有"函数名 + 参数"这两样东西，它得自己去磁盘上 import 那个模块、再找到函数。
  所以任务必须是"别的文件能 import 到的模块级函数"，
  不能是某个函数里的内层函数，也不能是 lambda。

  注意：agent_server.py 不会反过来 import 这个文件。
  它在入队时只写字符串 "tasks.run_question"，谁去 import 是 worker 自己的事。
  这样两边就不存在循环 import。
"""

import uuid

# agent_server 里已经有完整的问答流程，这里直接复用，
# 不复制一份代码——否则以后改了一边忘了另一边。
from agent_server import AskRequest, process_question


def run_question(user_id, session_id, question):
    """
    在 worker 进程里跑一次完整问答，返回 process_question 的结果字典。

    为什么参数是三个普通字符串，而不是直接传 AskRequest 对象：
      RQ 会把参数序列化成 JSON，存进 Redis 里等着 worker 来取。
      JSON 只认识字符串、数字、列表、字典这些基本类型；
      自定义对象、数据库连接、文件句柄都变不成 JSON。
      传最简单的值，worker 那边自己重新组装，是最不容易出错的写法。

    为什么第一个参数是 user_id：
      worker 和 API 是两个进程，API 校验过的身份不会自动跟过来。
      如果这里只传 session_id，worker 读会话时就不知道"这是谁的会话"，
      只能回到旧写法——谁猜到 id 谁就能读。
      API 入队时把已经校验过的 user_id 一起传进来，worker 才能按
      (user_id, session_id) 精确读写。

    为什么返回值也必须是字典/字符串这类基本类型：
      同样的道理，结果也要存回 Redis 等前端来查。字典天然可以。
    """
    payload = AskRequest(session_id=session_id, question=question)

    # request_id 在 worker 里生成：日志里照样能串起这一次问答
    return process_question(payload, uuid.uuid4().hex[:8], user_id)
