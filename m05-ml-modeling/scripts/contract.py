# -*- coding: utf-8 -*-
"""运行状态与停止信号。只用标准库，保证依赖缺失时也能导入。"""

EXIT_CODES = {"completed": 0, "error": 1, "invalid_config": 2, "needs_input": 3}


class Stop(Exception):
    """有明确原因的停止。脚本据此输出 JSON，而不是报错堆栈。"""

    def __init__(self, status, message, questions=None):
        super(Stop, self).__init__(message)
        self.status = status
        self.message = message
        self.questions = questions or []


def question(id, text, options, reason, how):
    """需要用户确认的一件事。how 告诉 agent 得到答案后怎样重跑。"""
    return {"id": id, "question": text, "options": options, "reason": reason, "how": how}


def short(value, digits=4):
    """命令行输出只保留几位有效数字，完整数值在结果文件中。"""
    if isinstance(value, float):
        return float("{0:.{1}g}".format(value, digits))
    if isinstance(value, dict):
        return {k: short(v, digits) for k, v in value.items()}
    return [short(v, digits) for v in value] if isinstance(value, (list, tuple)) else value


def invalid(message):
    return Stop("invalid_config", message)


def ask(message, *questions):
    return Stop("needs_input", message, list(questions))
