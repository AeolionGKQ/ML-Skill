import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "m05-ml-modeling"
sys.path[:0] = [str(SKILL / "scripts"), str(ROOT / "tests")]
sys.dont_write_bytecode = True

from make_data import with_split  # noqa: E402

AFTER_TEST = ["硬度", "是否合格", "性能等级", "抗拉强度"]


class Result(dict):
    code = None
    log = ""

    @property
    def folder(self):
        return Path(self["output_dir"])


def call(*args, cwd, python=sys.executable):
    """像 agent 一样从命令行调用，并确认标准输出只有一个 JSON 对象。"""
    done = subprocess.run([python, str(SKILL / "scripts" / "run.py"), *map(str, args)],
                          cwd=cwd, capture_output=True, timeout=300)
    text = done.stdout.decode("utf-8")
    result = Result(json.loads(text))
    result.code, result.log = done.returncode, done.stderr.decode("utf-8", "replace")
    assert {"status", "run_id", "output_dir", "message", "questions"} <= set(result)
    return result


def others(target):
    """测试之后才知道的列，除目标外都要排除。"""
    return [c for c in AFTER_TEST if c != target]


@pytest.fixture
def cli(tmp_path):
    def run(*args, cwd=tmp_path, python=sys.executable):
        return call(*args, cwd=cwd, python=python)
    return run


@pytest.fixture
def save(tmp_path):
    def write(df, name="clean.csv", split=True):
        if split and "split" not in df and "样品编号" in df:
            df = with_split(df)
        path = tmp_path / name
        if name.endswith(".xlsx"):
            df.to_excel(path, index=False)
        else:
            df.to_csv(path, index=False, encoding="utf-8-sig")
        return path
    return write


@pytest.fixture
def problem(save):
    """不经过命令行，直接得到通过检查的问题对象。"""
    import guards
    import run

    def build(df, *extra):
        args = run.build_parser().parse_args(["train", "--data", str(save(df)), *map(str, extra)])
        return guards.build_problem(args)
    return build
