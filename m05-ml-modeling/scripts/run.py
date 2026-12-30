# -*- coding: utf-8 -*-
"""统一入口。标准输出只打印一个 JSON 对象，日志全部写入标准错误。

本文件不使用新版语法，也不在顶层导入第三方库，
这样 Python 版本过低或依赖缺失时仍能给出可读的提示。
"""
from __future__ import print_function

import argparse
import json
import os
import re
import sys
import traceback

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"  # 子进程同样不在 Skill 目录留缓存

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:  # 以隔离模式（python -I）运行时需要
    sys.path.insert(0, HERE)

from contract import EXIT_CODES, Stop, invalid  # noqa: E402

SKILL_DIR = os.path.dirname(HERE)
MIN_PYTHON = (3, 12)


class Parser(argparse.ArgumentParser):
    """参数写错时也走 JSON 输出，而不是直接退出。"""

    def error(self, message):
        raise invalid(u"命令参数有误：{0}。用 --help 查看用法。".format(message))


def build_parser():
    parser = Parser(prog="run.py", description=u"表格数据一键建模")
    commands = parser.add_subparsers(dest="command", metavar="{inspect,train,predict}")

    t = commands.add_parser("train", help=u"用同一份 train 训练几个模型，在同一份 test 上比较")
    t.add_argument("--data", required=True, help=u"整理好的表，CSV 或 XLSX")
    t.add_argument("--target", help=u"要预测的列")
    t.add_argument("--split", default="split", metavar="COL", help=u"划分列，每行填 train 或 test，默认为 split")
    t.add_argument("--group", help=u"不能拆到两边的列，如配方或批次")
    t.add_argument("--source", help=u"来源列，如文献，只用来说明误差来自哪里")
    t.add_argument("--time", help=u"时间列，用过去预测后来，test 必须全部晚于 train")
    t.add_argument("--id", help=u"样品编号列")
    t.add_argument("--exclude", nargs="+", action="extend", default=[], metavar="COL", help=u"不能当作输入的列")
    t.add_argument("--categorical", nargs="+", action="extend", default=[], metavar="COL",
                   help=u"看起来像数字、实际是类别的列，如牌号")
    t.add_argument("--confirm-features", nargs="+", action="extend", default=[], metavar="COL",
                   help=u"用户已确认可以使用的可疑列")
    t.add_argument("--models", nargs="+", action="extend", default=[], metavar="NAME",
                   help=u"指定算法，默认 auto：数值预测比较 svm、random_forest、gpr、mlp，类别预测比较 svm、random_forest、mlp。all 为全部")
    t.add_argument("--task", choices=["auto", "regression", "classification"], default="auto")
    t.add_argument("--unit", default="", help=u"目标的单位，用于报告")
    t.add_argument("--high", type=float, metavar="VALUE", help=u"目标达到多少算高，默认取 train 中最高的四分之一")
    t.add_argument("--time-budget", type=float, default=600, metavar="SECONDS", help=u"训练时间上限，默认 600 秒")
    t.add_argument("--confirm-scale", nargs="+", action="extend", default=[], metavar="COL",
                   help=u"数值大小和上次差很多，已经由用户确认过的列")
    t.add_argument("--raw", nargs="+", action="extend", default=[], metavar="PATH",
                   help=u"原始数据文件或文件夹，用于记录来源和识别同类数据")
    t.add_argument("--prep-dir", help=u"整理目录，会复制到结果中。训练成功后在里面记下设置和划分，供下次沿用")
    t.add_argument("--output-dir", default="runs", help=u"结果目录，默认为当前目录下的 runs")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--jobs", type=int, default=0, help=u"并行进程数，默认自动")

    i = commands.add_parser("inspect", help=u"查看原始数据，并找出能沿用的整理代码")
    i.add_argument("paths", nargs="+", metavar="PATH", help=u"数据文件、文件夹或 ZIP 压缩包，可以给多个")
    i.add_argument("--unpack-dir", default="unpacked", help=u"压缩包解到哪里，默认为当前目录下的 unpacked")
    i.add_argument("--prep-root", default="prep", help=u"在哪里找以前的整理代码，默认为当前目录下的 prep")

    n = commands.add_parser("predict", help=u"用训练好的模型预测新样品")
    n.add_argument("--run", metavar="DIR", help=u"训练结果文件夹，如 runs/20261230-120000-ab12")
    n.add_argument("--data", required=True, help=u"新样品的表，CSV 或 XLSX，列名和训练时一致")
    n.add_argument("--id", help=u"用来称呼新样品的列，不填时自动找")
    n.add_argument("--model", metavar="NAME", help=u"改用这次训练中的另一个模型，默认用推荐模型")
    n.add_argument("--confirm-scale", nargs="+", action="extend", default=[], metavar="COL",
                   help=u"数值大小和已有数据差很多，已经由用户确认过的列")
    n.add_argument("--trust-model", action="store_true", help=u"模型不在当前目录的 runs 里，但用户已确认来源可信")
    n.add_argument("--output-dir", default="predictions", help=u"结果目录，默认为当前目录下的 predictions")
    return parser


def _version(text):
    return tuple(int(n) for n in re.findall(r"\d+", text)[:3])


def check_environment():
    """对照 requirements.txt 检查依赖，不自行安装。"""
    from importlib import metadata

    path = os.path.join(SKILL_DIR, "requirements.txt")
    missing = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^([A-Za-z0-9_.-]+)>=([\d.]+),<([\d.]+)", line.strip())
            if not m:
                continue
            name, low, high = m.groups()
            try:
                have = metadata.version(name)
            except metadata.PackageNotFoundError:
                missing.append(u"{0}（未安装）".format(name))
                continue
            if not _version(low) <= _version(have) < _version(high):
                missing.append(u"{0}（现有 {1}，需要 {2} 以上、{3} 以下）".format(name, have, low, high))
    if missing:
        raise invalid(
            u"缺少依赖：{0}。请先征得用户同意，再运行：\"{1}\" -m pip install -r \"{2}\"".format(
                u"、".join(missing), sys.executable, path))


def dispatch(argv):
    if sys.version_info < MIN_PYTHON:
        raise invalid(u"需要 Python {0}.{1} 或更高版本，当前是 {2}.{3}。".format(
            MIN_PYTHON[0], MIN_PYTHON[1], sys.version_info[0], sys.version_info[1]))
    args = build_parser().parse_args(argv)
    if args.command is None:
        raise invalid(u"没有指定命令。可用的命令是 inspect、train 和 predict。")
    check_environment()
    if args.command == "inspect":
        import reuse
        return reuse.inspect(args, SKILL_DIR)
    if args.command == "predict":
        import predict
        return predict.run(args, argv, SKILL_DIR)
    import train
    return train.run(args, argv, SKILL_DIR)


def to_json(value, indent=0, width=300):
    """短的内容写在一行，长的才展开，方便阅读也节省篇幅。"""
    line = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, (dict, list)) or not value or (indent and len(line) + indent <= width):
        return line
    if isinstance(value, list) and not any(isinstance(v, (dict, list)) for v in value) and max(len(str(v)) for v in value) <= 40:
        return line
    pad = u" " * (indent + 2)
    if isinstance(value, dict):
        items = [u"{0}: {1}".format(json.dumps(str(k), ensure_ascii=False), to_json(v, indent + 2, width)) for k, v in value.items()]
    else:
        items = [to_json(v, indent + 2, width) for v in value]
    ends = u"{}" if isinstance(value, dict) else u"[]"
    return ends[0] + u"\n" + u",\n".join(pad + i for i in items) + u"\n" + u" " * indent + ends[1]


def main(argv):
    out = sys.stdout
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if not any(a in ("-h", "--help") for a in argv):
        sys.stdout = sys.stderr  # 第三方库的打印不会混进 JSON

    result = {"status": "error", "run_id": None, "output_dir": None, "message": "", "questions": []}
    try:
        result.update(dispatch(argv))
    except Stop as stop:
        result.update(status=stop.status, message=stop.message, questions=stop.questions)
        result.update(getattr(stop, "run", {}))
    except KeyboardInterrupt:
        result.update(message=u"运行被中断。")
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        result.update(message=u"运行出错：{0}: {1}".format(type(exc).__name__, exc))
        result.update(getattr(exc, "run", {}))
    out.write(to_json(result) + u"\n")
    out.flush()
    return EXIT_CODES[result["status"]]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
