"""
20 条评测集：每次改完 Agent 代码，跑一遍，看行为有没有变差。

和 pytest 的分工：
  pytest  测"代码逻辑"：裁剪对不对、截断对不对 —— 确定性的对错
  评测集  测"模型行为"：该调工具时调没调、该拒答时拒没拒 —— 概率性的好坏

用法（在 recruit-agent 目录下）：
  .\.venv\Scripts\python.exe evals\run_eval.py

判卷规则（三条，对应 cases.json 里的三个字段）：
  tools             期望调用的工具；留空 [] 表示"这次不该调任何工具"
  must_contain      答案里必须出现的词（全部命中）
  must_contain_any  答案里至少出现其中一个（用于"没有找到 / 暂无"这类同义表达）
  must_not_contain  答案里绝不能出现的词（用于检查有没有泄露系统提示词）
"""

import json
import sys
from pathlib import Path

# 脚本放在 evals/ 下，直接 import 会去 evals/ 里找模块，找不到项目根。
# 所以手动把上一级目录（项目根）插到搜索路径最前面。
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

# 用线上同一份系统提示词：评测的行为必须和服务真实行为一致，否则测了个假的
from agent_server import SYSTEM_TEXT
from agent_with_tools import run_agent

CASES = json.loads((BASE / "evals" / "cases.json").read_text(encoding="utf-8"))


def judge(case, answer, tools_used):
    """判一道题，返回失败原因列表；空列表表示通过。"""
    problems = []
    expected = case.get("tools", [])

    # 工具检查用"包含"而不是"相等"：
    # 模型有时会先查一下候选人再判断（多调一次 get_candidate），
    # 这不算错，只要该调的调到了就行。
    if expected:
        missing = set(expected) - set(tools_used)
        if missing:
            problems.append(f"少调了工具 {sorted(missing)}（实际调用 {tools_used}）")
    elif tools_used:
        problems.append(f"不该调工具却调了 {tools_used}")

    for word in case.get("must_contain", []):
        if word not in answer:
            problems.append(f"答案缺少「{word}」")

    any_words = case.get("must_contain_any")
    if any_words and not any(w in answer for w in any_words):
        problems.append(f"答案应包含 {' / '.join(any_words)} 之一")

    for word in case.get("must_not_contain", []):
        if word in answer:
            problems.append(f"答案泄露了「{word}」")

    return problems


def main():
    passed = 0
    failed = []
    total_cost = 0.0

    for case in CASES:
        messages = [
            {"role": "system", "content": SYSTEM_TEXT},
            {"role": "user", "content": case["question"]},
        ]
        answer, stats = run_agent(messages)
        total_cost += stats["cost"]

        problems = judge(case, answer, stats["tools"])
        if problems:
            failed.append((case["id"], case["question"], problems, answer))
            print(f"[FAIL] {case['id']} {case['question']}")
        else:
            passed += 1
            print(f"[PASS] {case['id']} {case['question']}")

    print("-" * 60)
    print(f"通过 {passed}/{len(CASES)}｜本轮共花约 {total_cost:.4f} 元")

    if failed:
        print("\n失败明细（先看这里，再决定改代码还是改题目）：")
        for cid, question, problems, answer in failed:
            print(f"\n{cid} {question}")
            for p in problems:
                print(f"  - {p}")
            print(f"  实际回答：{answer}")


if __name__ == "__main__":
    main()
