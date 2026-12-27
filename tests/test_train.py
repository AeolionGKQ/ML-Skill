"""从命令行跑完整流程：A1、A2、A3、A10、A11、A12、A13、A14。"""
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import SKILL, others
from make_data import make_history
from sklearn.metrics import f1_score

REGRESSION = {"ridge", "pls", "tree", "knn", "svm", "random_forest", "gbdt", "gpr", "mlp"}
CLASSIFICATION = {"logistic", "tree", "knn", "svm", "random_forest", "gbdt", "mlp"}


def together(*calls):
    """互不依赖的几次运行同时进行。"""
    with ThreadPoolExecutor(len(calls)) as pool:
        return [f.result() for f in [pool.submit(c) for c in calls]]


def board(result):
    return pd.read_csv(result.folder / "leaderboard.csv")


def metrics(result):
    return json.loads((result.folder / "metrics.json").read_text(encoding="utf-8"))


def train(cli, path, target, *extra, group="批次"):
    options = ["--group", group] if group else []
    return cli("train", "--data", path, "--target", target, "--id", "样品编号",
               "--exclude", *others(target), "--jobs", 4, *options, *extra)


def test_a1_regression_runs_everything(cli, save):
    r = train(cli, save(make_history()), "抗拉强度", "--unit", "MPa")
    assert r.code == 0, r["message"]
    b = board(r)
    assert set(b["algorithm"]) == REGRESSION | {"baseline"}
    assert (b["status"] == "完成").all()
    assert b["selected"].sum() == 1
    for name in ("report.html", "metrics.json", "evaluation.csv", "splits.csv", "model/pipeline.joblib",
                 "model/manifest.json", "reproduce/run.json", "reproduce/requirements.lock"):
        assert (r.folder / name).stat().st_size > 0


@pytest.mark.parametrize("target", ["是否合格", "性能等级"])
def test_a2_classification_runs_everything(cli, save, target):
    r = train(cli, save(make_history()), target)
    assert r.code == 0, r["message"]
    b = board(r)
    assert set(b["algorithm"]) == CLASSIFICATION | {"baseline"}
    assert (b["status"] == "完成").all()


def test_a3_only_requested_algorithms(cli, save):
    path = save(make_history())
    two, mixed, unfit, unknown = together(*(
        lambda names=names: train(cli, path, "抗拉强度", "--jobs", 1, "--models", *names)
        for names in (["ridge", "DecisionTreeRegressor"], ["岭回归,logistic"], ["logistic"], ["xgboost"])))
    assert set(board(two)["algorithm"]) == {"ridge", "tree", "baseline"}
    assert set(board(mixed)["algorithm"]) == {"ridge", "baseline"}
    assert any("逻辑回归" in n for n in mixed["summary"]["notes"])
    assert unfit["status"] == "invalid_config" and "逻辑回归" in unfit["message"]
    assert unknown["status"] == "invalid_config" and "xgboost" in unknown["message"]


def test_a10_scores_can_be_recomputed(cli, save):
    path = save(make_history())
    r, c = together(lambda: train(cli, path, "抗拉强度", "--models", "ridge", "tree", "--jobs", 1),
                    lambda: train(cli, path, "性能等级", "--models", "logistic", "--jobs", 1))
    e = pd.read_csv(r.folder / "evaluation.csv")
    mae = (e["actual"] - e["predicted"]).abs().mean()
    assert metrics(r)["final"]["mae"] == pytest.approx(mae)
    worst = (e["actual"] - e["predicted"]).abs().groupby(e["group"]).mean().max()
    assert metrics(r)["groups"][0]["mae"] == pytest.approx(worst)
    assert len(e) == 160 and e["row_id"].is_unique

    r = c
    e = pd.read_csv(r.folder / "evaluation.csv")
    assert metrics(r)["final"]["macro_f1"] == pytest.approx(f1_score(e["actual"], e["predicted"], average="macro"))
    html = (r.folder / "report.html").read_text(encoding="utf-8")
    assert f"正确率 {(e['actual'] == e['predicted']).mean() * 100:.0f}%" in html


def test_a11_same_seed_same_result(cli, save):
    path = save(make_history())
    a, b = together(*(lambda jobs=jobs: train(cli, path, "抗拉强度", "--jobs", jobs) for jobs in (4, 3)))
    assert a["summary"]["algorithm"] == b["summary"]["algorithm"]
    x, y = (pd.read_csv(r.folder / "evaluation.csv")["predicted"] for r in (a, b))
    np.testing.assert_allclose(x, y, rtol=1e-9)
    p, q = (joblib.load(r.folder / "model/pipeline.joblib").predict(
        make_history(seed=5)[["材料体系", "碳含量", "温度", "保温时间", "冷却方式"]].astype({"材料体系": object, "冷却方式": object}))
        for r in (a, b))
    np.testing.assert_allclose(p, q, rtol=1e-9)


def test_a12_time_budget_keeps_finished_algorithms(cli, save):
    r = train(cli, save(make_history()), "抗拉强度", "--time-budget", "0.01")
    assert r.code == 0, r["message"]
    b = board(r).set_index("algorithm")
    assert b.loc["ridge", "status"] == "完成"
    late = b[b["status"] == "超时"]
    assert len(late) == 8 and late["note"].str.contains("上限").all()


def test_a12_one_failure_does_not_stop_others(monkeypatch, save, tmp_path):
    import models
    import run
    import train as trainer
    build = models.build

    def broken(name, *args):
        if name == "tree":
            raise ValueError("故意出错")
        return build(name, *args)

    monkeypatch.setattr(models, "build", broken)
    argv = ["train", "--data", str(save(make_history())), "--target", "抗拉强度", "--group", "批次", "--id", "样品编号",
            "--exclude", *others("抗拉强度"), "--models", "ridge", "tree", "--jobs", "1", "--output-dir", str(tmp_path / "out")]
    r = trainer.run(run.build_parser().parse_args(argv), argv, str(SKILL))
    assert r["status"] == "completed"
    assert [u["algorithm"] for u in r["summary"]["unfinished"]] == ["决策树"]
    assert "故意出错" in r["summary"]["unfinished"][0]["reason"]


def test_falls_back_when_parallel_is_forbidden(monkeypatch, problem):
    """DSH 的 Windows 沙箱不允许开并行进程，应自动改为逐个执行。"""
    import train as trainer
    p = problem(make_history(), "--target", "抗拉强度", "--id", "样品编号", "--exclude", *others("抗拉强度"))

    def forbidden(*args, **kwargs):
        raise PermissionError(5, "拒绝访问")

    monkeypatch.setattr(trainer.joblib, "Parallel", forbidden)
    runner = trainer.Runner(4)
    half = np.arange(len(p.y)) < 80
    (value, error, _), = runner([("ridge", p, p.y, {"alpha": 1.0}, 0, np.flatnonzero(half), np.flatnonzero(~half))])
    assert error is None and np.isfinite(value) and runner.jobs == 1


def test_a13_other_folder_with_chinese_and_spaces(cli, save, tmp_path):
    before = {p: p.stat().st_mtime_ns for p in SKILL.rglob("*")}
    work = tmp_path / "我的 实验 数据"
    prep = work / "prep" / "拉伸"
    prep.mkdir(parents=True)
    (prep / "prep.py").write_text("# 整理代码\n", encoding="utf-8")
    raw = work / "原始 数据.csv"
    raw.write_text("a\n1\n", encoding="utf-8")
    make_history().to_csv(prep / "整理后.csv", index=False, encoding="gb18030")
    r = cli("train", "--data", "prep/拉伸/整理后.csv", "--target", "抗拉强度", "--id", "样品编号", "--group", "批次",
            "--exclude", *others("抗拉强度"), "--models", "ridge", "--jobs", "1", "--raw", "原始 数据.csv", "--prep-dir", "prep/拉伸", cwd=work)
    assert r.code == 0, r["message"]
    assert r.folder.parent == work / "runs"
    assert (r.folder / "reproduce/prep/prep.py").exists()
    assert "抗拉强度" in r["message"] and "抗拉强度" in (r.folder / "report.html").read_text(encoding="utf-8")
    assert json.loads((r.folder / "reproduce/run.json").read_text(encoding="utf-8"))["raw"][0]["sha256"]
    assert {p: p.stat().st_mtime_ns for p in SKILL.rglob("*")} == before


@pytest.mark.parametrize("mode", [[], ["-I"]])
def test_a13_leaves_no_cache_in_skill_folder(save, tmp_path, mode):
    skill = tmp_path / "skill"
    shutil.copytree(SKILL, skill, ignore=shutil.ignore_patterns("__pycache__"))
    before = sorted(skill.rglob("*"))
    done = subprocess.run([sys.executable, *mode, str(skill / "scripts/run.py"), "train", "--data", str(save(make_history())),
                           "--target", "抗拉强度", "--id", "样品编号", "--exclude", *others("抗拉强度"),
                           "--models", "ridge", "pls", "--jobs", "2"], cwd=tmp_path, capture_output=True, timeout=300)
    assert done.returncode == 0 and "无法并行" not in done.stderr.decode("utf-8", "replace")
    assert sorted(skill.rglob("*")) == before


def test_a13_refuses_to_write_into_skill_folder(cli, save):
    r = train(cli, save(make_history()), "抗拉强度", "--output-dir", SKILL / "runs")
    assert r["status"] == "invalid_config" and not (SKILL / "runs").exists()


def test_a13_prep_dir_must_not_contain_results(cli, save, tmp_path):
    r = train(cli, save(make_history()), "抗拉强度", "--prep-dir", tmp_path)
    assert r["status"] == "invalid_config" and not (tmp_path / "runs").exists()


def test_a14_statuses_and_exit_codes(cli, save):
    path = save(make_history())
    results = together(
        lambda: train(cli, path, "抗拉强度", "--models", "ridge", "--jobs", 1), lambda: cli("predict"), lambda: cli("inspect"),
        lambda: cli("train", "--data", "没有这个文件.csv", "--target", "x"), lambda: cli("train", "--no-such-option"),
        lambda: cli(), lambda: cli("train", "--data", path))
    ask = results[-1]
    expected = [("completed", 0), ("error", 1), ("error", 1), ("invalid_config", 2), ("invalid_config", 2),
                ("invalid_config", 2), ("needs_input", 3)]
    for r, (status, code) in zip(results, expected):
        assert (r["status"], r.code) == (status, code)
        assert r["message"]
    assert "抗拉强度" in ask["questions"][0]["options"]


def test_a14_missing_dependencies(cli, save, tmp_path):
    """用一个没装依赖的 Python 运行，应给出安装命令而不是报错堆栈。"""
    import venv
    venv.create(tmp_path / "bare", with_pip=False)
    python = next((tmp_path / "bare").glob("[SBb]*/python*"))
    r = cli("train", "--data", save(make_history()), "--target", "抗拉强度", python=str(python))
    assert r["status"] == "invalid_config"
    assert "scikit-learn" in r["message"] and "pip install" in r["message"] and "用户同意" in r["message"]


def test_report_escapes_text_from_data(cli, save):
    df = make_history().rename(columns={"碳含量": "<script>alert(1)</script>"})
    df["批次"] = df["批次"].replace("B01", "<img src=x onerror=alert(2)>")
    r = train(cli, save(df), "抗拉强度", "--models", "ridge")
    html = (r.folder / "report.html").read_text(encoding="utf-8")
    assert "<script>alert(1)" not in html and "<img src=x" not in html
    assert "&lt;img src=x" in html
