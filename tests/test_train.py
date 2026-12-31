"""从命令行跑完整流程：A1 至 A3、A11 至 A14，B1、B3、B4、B5、B9、B10。"""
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
from make_data import make_history, with_split
from sklearn.metrics import f1_score

import report

REGRESSION = {"ridge", "pls", "tree", "knn", "svm", "random_forest", "gbdt", "gpr", "mlp"}
CLASSIFICATION = {"logistic", "tree", "knn", "svm", "random_forest", "gbdt", "mlp"}


def together(*calls):
    """互不依赖的几次运行同时进行。"""
    with ThreadPoolExecutor(len(calls)) as pool:
        return [f.result() for f in [pool.submit(c) for c in calls]]


def board(result):
    return pd.read_csv(result.folder / "leaderboard.csv")


def read(result, name="comparison.json"):
    return json.loads((result.folder / name).read_text(encoding="utf-8"))


def records(result):
    return pd.read_csv(result.folder / "test_predictions.csv")


def train(cli, path, target, *extra):
    return cli("train", "--data", path, "--target", target, "--id", "样品编号",
               "--exclude", *others(target), "--jobs", 4, *extra)


def test_a1_default_models_and_files(cli, save):
    r = train(cli, save(make_history()), "抗拉强度", "--unit", "MPa")
    assert r.code == 0, r["message"]
    b = board(r)
    assert set(b["algorithm"]) == {"svm", "random_forest", "gpr", "mlp", "baseline"}
    assert (b["status"] == "完成").all() and b["recommended"].sum() == 1
    for name in ("report.html", "comparison.json", "selection.json", "test_predictions.csv", "splits.csv",
                 "models/svm.joblib", "models/random_forest.joblib", "models/gpr.joblib", "models/mlp.joblib",
                 "models/baseline.joblib",
                 "models/manifest.json", "reproduce/run.json", "reproduce/requirements.lock"):
        assert (r.folder / name).stat().st_size > 0


def test_a1_every_algorithm_still_works(cli, save):
    path = save(make_history())
    number, two, three = together(*(lambda t=t: train(cli, path, t, "--models", "all", "--jobs", 2)
                                    for t in ("抗拉强度", "是否合格", "性能等级")))
    for r, names in ((number, REGRESSION), (two, CLASSIFICATION), (three, CLASSIFICATION)):
        assert r.code == 0, r["message"]
        assert set(board(r)["algorithm"]) == names | {"baseline"} and (board(r)["status"] == "完成").all()


def test_a1_convergence_note_only_looks_at_the_chosen_params():
    """没有收敛的提醒只看被选中的那组参数，不受淘汰掉的参数牵连。"""
    import models, train
    from types import SimpleNamespace
    algo = models.Algorithm("fake", "假模型", "只用来测试", ({"a": 1}, {"a": 2}))
    p = SimpleNamespace(y=np.arange(3.0))
    folds = [(np.array([0, 1]), np.array([2])), (np.array([1, 2]), np.array([0]))]

    def runner_where(rough):
        """rough 是没收敛的那组参数；它的损失由 loss 决定。"""
        def runner(jobs):
            return [(1.0 if job[3]["a"] != rough else loss, None, job[3]["a"] == rough, np.zeros(len(job[6])))
                    for job in jobs]
        return runner

    loss = 2.0          # 没收敛的那组更差，不会被选中
    chosen = train.tune(algo, p, folds, 0, runner_where(2), None)
    assert chosen["params"] == {"a": 1} and chosen["unsettled"] == 0.0
    loss = 0.5          # 没收敛的那组反而更好，这时才该提醒
    chosen = train.tune(algo, p, folds, 0, runner_where(2), None)
    assert chosen["params"] == {"a": 2} and chosen["unsettled"] == 1.0


def test_a1_neural_network_is_two_layers_and_adapts_to_size():
    """第四种方法是两层神经网络：网格都是两层；行数多时只用 adam，并让它提前停止。"""
    import models
    from types import SimpleNamespace
    assert "mlp" in models.DEFAULT["regression"] and "mlp" in models.DEFAULT["classification"]
    for pool in (models.REGRESSION, models.CLASSIFICATION):
        algo = next(a for a in pool if a.name == "mlp")
        assert algo.label == "两层神经网络"
        assert all(len(c["hidden_layer_sizes"]) == 2 for c in algo.params)
        assert {c["solver"] for c in algo.params} == {"lbfgs", "adam"}
        assert models.grid(algo, SimpleNamespace(y=np.zeros(500))) == algo.params
        big = models.grid(algo, SimpleNamespace(y=np.zeros(50000)))
        assert big and {c["solver"] for c in big} == {"adam"}
    params = {"hidden_layer_sizes": (32, 16), "alpha": 1.0, "solver": "adam"}
    assert models._estimator("mlp", "regression", params, 42, 500).regressor.early_stopping is False
    assert models._estimator("mlp", "regression", params, 42, 50000).regressor.early_stopping is True
    assert models._estimator("mlp", "classification", params, 42, 50000).early_stopping is True


@pytest.mark.parametrize("target", ["是否合格", "性能等级"])
def test_a2_classification(cli, save, target):
    r = train(cli, save(make_history(n_batches=12)), target)
    assert r.code == 0, r["message"]
    assert set(board(r)["algorithm"]) == {"svm", "random_forest", "mlp", "baseline"}
    e, f = records(r), read(r)
    for m in f["models"]:
        assert m["test"]["macro_f1"] == pytest.approx(f1_score(e["实测值"], e[f"{m['label']} 预测值"], average="macro", zero_division=0))
        assert ((e["实测值"] == e[f"{m['label']} 预测值"]) == (e[f"{m['label']} 是否正确"] == "是")).all()
    html = (r.folder / "report.html").read_text(encoding="utf-8")
    assert "容易认错哪些类别" in html and "被低估" not in html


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


def test_b1_bad_splits_are_refused(cli, save):
    good = with_split(make_history())
    first = good["样品编号"].iloc[0]
    other = "train" if good["split"].iloc[0] == "test" else "test"
    cases = {"没有这一列": (make_history(), "没有划分列“split”"),
             "拆开": (good.assign(split=good["split"].where(good.index != 0, other)), first),
             "写错": (good.assign(split=good["split"].where(good.index != 3, "验证")), "第 5 行是“验证”"),
             "漏划": (good.assign(split=good["split"].where(good.index != 3)), "第 5 行"),
             "只有一边": (good.assign(split="train"), "两边都要有数据")}
    for name, (df, expected) in cases.items():
        r = train(cli, save(df, f"{name}.csv", split=False), "抗拉强度")
        assert r["status"] == "invalid_config" and r.code == 2 and expected in r["message"], (name, r["message"])
    r = cli("train", "--data", save(good.assign(split=good["split"].where(good.index != 0, other)), "分组.csv"), "--target", "抗拉强度",
            "--group", "样品编号", "--exclude", *others("抗拉强度"))
    assert r["status"] == "invalid_config" and f"“样品编号”同时出现在 train 和 test 里：{first}" in r["message"]


def test_b1_rows_without_target_may_be_left_out(cli, save):
    df = with_split(make_history())
    df.loc[:9, ["抗拉强度", "split"]] = None
    r = train(cli, save(df), "抗拉强度", "--models", "ridge", "--jobs", 1)
    assert r.code == 0 and any("10 行缺少" in n for n in r["summary"]["notes"])


def test_b3_b4_b5_everything_can_be_recomputed(cli, save):
    """训练行相同；成绩能从逐条结果重算；重新加载的模型给出同样的预测。"""
    df = with_split(make_history(n_batches=20, seed=4))
    path = save(df)
    r = cli("train", "--data", path, "--target", "抗拉强度", "--group", "样品编号", "--source", "批次",
            "--exclude", *others("抗拉强度"), "--unit", "MPa", "--jobs", 4)
    assert r.code == 0, r["message"]
    f, e, chosen, rows = read(r), records(r), read(r, "selection.json"), pd.read_csv(r.folder / "splits.csv")
    test = df[df["split"] == "test"]
    assert list(e["row_id"]) == list(test["row_id"]) and set(e["样品编号"]) == set(test["样品编号"])
    assert not set(rows["样品编号"][rows["split"] == "train"]) & set(rows["样品编号"][rows["split"] == "test"])
    assert ((rows["split"] == "test") == (rows["train 内的折"] == 0)).all()

    assert chosen["train_rows"] == (df["split"] == "train").sum() and set(chosen["models"]) == {"svm", "random_forest", "gpr", "mlp", "baseline"}
    limit = df.loc[df["split"] == "train", "抗拉强度"].quantile(0.75)
    assert f["high"]["threshold"] == pytest.approx(limit)
    top = e["实测值"] >= limit
    assert ((e["是否高强度"] == "是") == top).all()
    label = {m["name"]: m["label"] for m in f["models"]}
    assert e["猜中位数 预测值"].iloc[0] == pytest.approx(df.loc[df["split"] == "train", "抗拉强度"].median())
    for m in f["models"]:
        error = e[f"{m['label']} 误差"]
        np.testing.assert_allclose(error, e[f"{m['label']} 预测值"] - e["实测值"], atol=1e-6)
        assert m["test"]["mae"] == pytest.approx(error.abs().mean(), rel=1e-4)
        assert m["test"]["abs_error_p90"] == pytest.approx(error.abs().quantile(0.9), rel=1e-4)
        assert f["high"]["models"][m["name"]]["bias"] == pytest.approx(error[top].mean(), rel=1e-3, abs=1e-3)
        assert f["high"]["models"][m["name"]]["under"] == pytest.approx((error[top] < 0).mean())
        inputs = test[f["features"]].astype({c: object for c in ("材料体系", "冷却方式")})
        again = joblib.load(r.folder / f"models/{m['name']}.joblib").predict(inputs)
        np.testing.assert_allclose(again, e[f"{m['label']} 预测值"], rtol=1e-5)
    mae = {n: e[f"{label[n]} 误差"].abs().mean() for n in label}
    for n, gap in f["judgement"]["rivals"].items():
        assert gap["gap"] == pytest.approx(mae[n] - mae[f["recommended"]], rel=1e-2, abs=1e-3)
        assert gap["low"] <= gap["gap"] <= gap["high"]
    cv = {n: m["cv_loss"] for n, m in chosen["models"].items() if n != "baseline"}
    assert chosen["recommended"] == f["recommended"] == min(cv, key=cv.get)
    html = (r.folder / "report.html").read_text(encoding="utf-8")
    assert f["conclusion"]["title"] in html and all(f'<span class="name">{v}</span>' in html for v in label.values())


def test_b9_homepage_wording(cli, save):
    """用一次真实结果改写判断，核对每种情况下首页说的话，并且只说比较过的事。"""
    r = train(cli, save(make_history(n_batches=12)), "抗拉强度", "--unit", "MPa")
    f = read(r)
    main = f["recommended"]
    rivals = [m["name"] for m in f["models"] if m["name"] not in (main, "baseline")]
    near, far = rivals[0], rivals[-1]
    label = {m["name"]: m["label"] for m in f["models"]}
    LOSES = (20, 11, 30)   # 明显不如推荐模型

    def says(kind, *gaps, runner=near):
        spread = {n: dict(zip(("gap", "low", "high"), v)) for n, v in zip(rivals, gaps)}
        f["judgement"] = {"kind": kind, "rivals": spread, "runner": runner, "resolution": 5.0,
                          "tied": [n for n, v in spread.items() if v["low"] <= 0 <= v["high"]],
                          "behind": [n for n, v in spread.items() if v["low"] > 0],
                          "ahead": [n for n, v in spread.items() if v["high"] < 0]}
        c = report.conclusion(f)
        return c["title"].replace(" ", ""), "".join(c["paras"]).replace(" ", "")

    me, close, last = (label[n].replace(" ", "") for n in (main, near, far))
    rest = [LOSES] * (len(rivals) - 1)
    title, text = says("clear", (8, 3, 13), *rest)
    assert title == f"{me}更适合预测同类的新样品" and f"比{close}低8.00MPa" in text and "3.00MPa至13.0MPa" in text
    title, text = says("tie", (2, -3, 7), *rest)
    assert title == f"{me}和{close}差距很小，分不出高下" and f"{me}明显好于" in text and last in text and "它们都" not in text
    title, text = says("tie", (-2, -7, 3), *[(4, -1, 9)] * (len(rivals) - 1))
    assert title.startswith(f"{len(rivals) + 1}个模型差距很小") and f"比{close}高2.00MPa" in text and "可能低3.00MPa，也可能高7.00MPa" in text
    title, text = says("conflict", (-8, -13, -3), *rest)
    assert title.startswith("train和test的结论相反") and f"{close}的平均误差低8.00MPa（范围3.00MPa至13.0MPa）" in text
    next(m for m in f["models"] if m["recommended"])["versus_baseline"]["verdict"] = "none"
    title, _ = says("unusable", (2, -3, 7), *[(4, -1, 9)] * (len(rivals) - 1))
    assert title == "暂不建议用来预测同类的新样品"


def test_b10_reused_test_and_changed_split_are_reported(cli, save):
    df = make_history(n_batches=12)
    run = lambda seed: cli("train", "--data", save(with_split(df, seed=seed), f"{seed}.csv"), "--target", "抗拉强度", "--id", "样品编号",
                           "--exclude", *others("抗拉强度"), "--models", "ridge", "--jobs", 1)
    first, second, changed = run(0), run(0), run(1)
    assert first["summary"]["split"]["used_before"] == 0 and not any("次使用" in n for n in first["summary"]["notes"])
    assert any("第 2 次使用" in n for n in second["summary"]["notes"])
    assert changed["summary"]["split"]["other_splits"] == 2 and "另一种 train/test 划分跑过 2 次" in changed["message"]


def test_b10_small_test_is_exploratory(cli, save):
    r = train(cli, save(make_history(4, 10)), "抗拉强度", "--models", "ridge", "tree", "--jobs", 1)
    assert r["summary"]["judgement"] == "exploratory" and "数据太少" in r["message"]


def test_a11_same_seed_same_result(cli, save):
    path = save(make_history())
    a, b = together(*(lambda jobs=jobs: train(cli, path, "抗拉强度", "--jobs", jobs) for jobs in (4, 3)))
    assert a["summary"]["recommended"] == b["summary"]["recommended"]
    x, y = (records(r).select_dtypes("number") for r in (a, b))
    np.testing.assert_allclose(x, y, rtol=1e-9)


def test_a12_time_budget_keeps_finished_algorithms(cli, save):
    r = train(cli, save(make_history()), "抗拉强度", "--models", "all", "--time-budget", "0.01")
    assert r.code == 0, r["message"]
    b = board(r).set_index("algorithm")
    assert b.loc["ridge", "status"] == b.loc["baseline", "status"] == "完成"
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
    argv = ["train", "--data", str(save(make_history())), "--target", "抗拉强度", "--id", "样品编号",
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
    (value, error, _, guess), = runner([("ridge", p, p.y, {"alpha": 1.0}, 0, np.flatnonzero(half), np.flatnonzero(~half))])
    assert error is None and np.isfinite(value) and runner.jobs == 1 and len(guess) == int((~half).sum())


def test_a13_other_folder_with_chinese_and_spaces(cli, save, tmp_path):
    before = {p: p.stat().st_mtime_ns for p in SKILL.rglob("*")}
    work = tmp_path / "我的 实验 数据"
    prep = work / "prep" / "拉伸"
    prep.mkdir(parents=True)
    (prep / "prep.py").write_text("# 整理代码\n", encoding="utf-8")
    raw = work / "原始 数据.csv"
    raw.write_text("a\n1\n", encoding="utf-8")
    with_split(make_history()).to_csv(prep / "整理后.csv", index=False, encoding="gb18030")
    r = cli("train", "--data", "prep/拉伸/整理后.csv", "--target", "抗拉强度", "--id", "样品编号",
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
        lambda: train(cli, path, "抗拉强度", "--models", "ridge", "--jobs", 1),
        # 只要了偏最小二乘，它又因输入不足两列用不上，于是没有模型能训练
        lambda: cli("train", "--data", save(make_history()[["row_id", "样品编号", "碳含量", "抗拉强度"]], "one.csv"),
                    "--target", "抗拉强度", "--id", "样品编号", "--models", "pls"),
        lambda: cli("inspect"),
        lambda: cli("train", "--data", "没有这个文件.csv", "--target", "x"), lambda: cli("train", "--no-such-option"),
        lambda: cli(), lambda: cli("train", "--data", path))
    ask = results[-1]
    expected = [("completed", 0), ("error", 1), ("invalid_config", 2), ("invalid_config", 2), ("invalid_config", 2),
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
    df["样品编号"] = df["样品编号"].map(lambda v: f"<img src=x onerror=alert('{v}')>")
    r = train(cli, save(df), "抗拉强度", "--models", "ridge")
    html = (r.folder / "report.html").read_text(encoding="utf-8")
    assert "<script>alert(1)" not in html and "<img src=x" not in html
    # 文字出现在网页正文里要转义，出现在图表数据里要写成 JSON 转义，都不会变成标签
    assert "&lt;script&gt;alert(1)" in html and "\\u003cimg src=x" in html
    assert "<img src=x" in (r.folder / "report.md").read_text(encoding="utf-8")
