"""train 内的验证，以及 test 有没有影响训练：A5、A6、A7、A8、B2、B10。"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import others
from contract import Stop
from make_data import make_history, noise_floor, with_split

import evaluate
import models
import train as trainer
import validation

GROUP = ["--group", "批次"]


def options(target="抗拉强度", *extra):
    return ["--target", target, "--id", "样品编号", "--exclude", *others(target), *extra]


def train_part(problem, df, *args):
    p = problem(df, *args)
    return p.part(~p.test)


@pytest.mark.parametrize("target", ["抗拉强度", "性能等级"])
@pytest.mark.parametrize("batches", [4, 8, 60])
@pytest.mark.parametrize("group", [GROUP, []])
def test_a5_nothing_shared_between_folds(problem, target, batches, group):
    df = make_history(batches, seed=3)
    df.loc[1, "批次"] = "B02"  # 同一样品误记到两个批次，这两个批次应当作一组
    df = with_split(df, by="样品编号") if not group else df.assign(split=np.where(df["批次"].isin(["B03"]), "test", "train"))
    p = train_part(problem, df, *options(target, *group))
    for seed in range(5):
        try:
            folds = validation.train_folds(p, seed)
        except Stop as s:
            assert target == "性能等级" and s.status == "needs_input"
            continue
        checked = np.concatenate([b for _, b in folds])
        assert len(np.unique(checked)) == len(checked)
        for a, b in folds:
            assert not set(p.units[a]) & set(p.units[b])
            assert not set(p.blocks[a]) & set(p.blocks[b])


def test_time_validates_on_later_data(problem):
    df = make_history()
    df["日期"] = pd.Timestamp("2026-01-05") + pd.to_timedelta(np.arange(len(df)) // 4, unit="D")
    df["split"] = np.where(np.arange(len(df)) >= 128, "test", "train")
    p = problem(df.sample(frac=1, random_state=1), *options("抗拉强度", "--time", "日期"))
    assert p.time[~p.test].max() < p.time[p.test].min()
    part = p.part(~p.test)
    folds = validation.train_folds(part, 0)
    assert len(folds) >= 2 and all(part.time[a].max() < part.time[b].min() for a, b in folds)


def test_time_needs_enough_points(problem):
    df = make_history().assign(日期=lambda d: np.minimum(np.arange(len(d)) // 32, 4))
    df["split"] = np.where(df["日期"] == 4, "test", "train")
    with pytest.raises(Stop, match="时间点"):
        validation.train_folds(train_part(problem, df, *options("抗拉强度", "--time", "日期")), 0)


def test_one_group_left_in_train_is_refused(problem):
    df = make_history(2, 20).assign(split=lambda d: np.where(d["批次"] == "B01", "train", "test"))
    with pytest.raises(Stop, match="没法在 train 内验证"):
        validation.train_folds(train_part(problem, df, *options("抗拉强度", *GROUP)), 0)


@pytest.mark.parametrize("samples,exploratory", [(19, True), (20, False)])
def test_b10_few_test_groups_are_exploratory(problem, samples, exploratory):
    df = make_history(8, 10)
    chosen = df["样品编号"].unique()[:samples]
    p = problem(df.assign(split=np.where(df["样品编号"].isin(chosen), "test", "train")), *options())
    assert validation.describe(p)["exploratory"] is exploratory


def test_b2_test_values_never_reach_training(cli, save, tmp_path):
    """把 test 的输入和实测值全部改掉，参数、推荐模型和训练好的模型都不变。"""
    df = with_split(make_history())
    df.loc[df.index % 7 == 0, "温度"] = np.nan
    spoiled, test = df.copy(), df["split"] == "test"
    spoiled.loc[test, "温度"] = 1e6
    spoiled.loc[test, "碳含量"] = 0.5
    spoiled.loc[test, "冷却方式"] = "没见过的方式"
    spoiled.loc[test, "抗拉强度"] = np.arange(test.sum()) * 1000.0
    a, b = (cli("train", "--data", save(d, f"{i}.csv"), *options(), "--jobs", 2) for i, d in enumerate((df, spoiled)))
    assert a.code == b.code == 0, (a["message"], b["message"])
    x, y = (json.loads((r.folder / "selection.json").read_text(encoding="utf-8")) for r in (a, b))
    keep = lambda s: (s["recommended"], s["train_rows_sha256"], {n: (m["params"], m["cv_loss"]) for n, m in s["models"].items()})
    assert keep(x) == keep(y)
    new = make_history(seed=5).astype(object).astype({"碳含量": float, "温度": float, "保温时间": float})
    for name in x["models"]:
        p, q = (joblib.load(r.folder / f"models/{name}.joblib").predict(new) for r in (a, b))
        np.testing.assert_allclose(p, q, rtol=1e-9)


def random_target(kind, seed):
    rng = np.random.default_rng(seed)
    df = make_history(n_batches=15, repeats=1, seed=seed)
    n = len(df)
    return with_split(df.assign(随机={"数值": rng.normal(100, 15, n), "两类": rng.choice(["甲", "乙"], n),
                                   "三类": rng.choice(["甲", "乙", "丙"], n)}[kind]), seed=seed)


RANDOM = ["--target", "随机", "--id", "样品编号", "--exclude", "硬度", "是否合格", "性能等级", "抗拉强度", "批次"]


@pytest.mark.parametrize("kind", ["数值", "两类", "三类"])
def test_a7_random_target_is_rarely_called_useful(problem, kind):
    """判断标准允许约 5% 碰巧，所以看多次运行中误判了几次，而不是只看一次。"""
    wrong = 0
    for seed in range(12):
        p = problem(random_target(kind, seed), *RANDOM)
        train, test = p.part(~p.test), p.part(p.test)
        folds = validation.train_folds(train, 0)
        best = min((trainer.tune(a, train, folds, 0, trainer.Runner(1), None) | {"name": a.name}
                    for a in models.available(p.task) if a.name in ("ridge", "logistic", "tree", "knn")),
                   key=lambda r: r["folds"].mean())
        pred, base = (np.ravel(models.build(n, train, q, 0).fit(train.X, train.y).predict(test.X)).astype(test.y.dtype)
                      for n, q in ((best["name"], best["params"]), ("baseline", {})))
        wrong += evaluate.versus_baseline(test.y, pred, base, test.units, test.blocks, p.task, 0)["verdict"] != "none"
    assert wrong <= 3  # 误判率为 5% 时，12 次中超过 3 次的概率约 0.2%


def test_a7_useless_model_is_not_recommended(cli, save):
    r = cli("train", "--data", save(random_target("数值", 11)), *RANDOM, "--models", "ridge", "tree", "--jobs", 1)
    assert r["summary"]["judgement"] == "unusable" and "暂不建议" in r["message"]


def test_a8_error_is_close_to_known_noise(cli, save):
    df = with_split(make_history(n_batches=60), by="批次")
    r = cli("train", "--data", save(df), *options("抗拉强度", *GROUP), "--models", "ridge", "svm", "--jobs", 4)
    best = min(m["mae"] for m in r["summary"]["models"])
    assert 0.75 * noise_floor() < best < 1.3 * noise_floor()
