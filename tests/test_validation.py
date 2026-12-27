"""检验方式：A4、A5、A6、A7、A8。"""
import json

import numpy as np
import pandas as pd
import pytest
from conftest import others
from contract import Stop
from make_data import make_history, noise_floor

import models
import validation


def options(target="抗拉强度", *extra):
    return ["--target", target, "--id", "样品编号", "--exclude", *others(target), *extra]


def plan(problem, df, *args, seed=42):
    p = problem(df, *args)
    return p, validation.make_plan(p, seed)


GROUP = ["--group", "批次"]


@pytest.mark.parametrize("batches,per,args,kind,exploratory,outer", [
    (12, 10, GROUP, "holdout", False, 1),
    (10, 10, GROUP, "holdout", False, 1),
    (9, 10, GROUP, "nested", False, 5),
    (4, 10, GROUP, "nested", False, 4),
    (3, 10, GROUP, "exploratory", True, 3),
    (2, 10, GROUP, "exploratory", True, 2),
    (10, 10, [], "holdout", False, 1),
    (9, 11, [], "nested", False, 5),
    (2, 10, [], "nested", False, 5),
    (1, 19, [], "nested", True, 5),
    (1, 10, [], "nested", True, 5),
])
def test_a4_plan_follows_the_table(problem, batches, per, args, kind, exploratory, outer):
    p, made = plan(problem, make_history(batches, per), *options("抗拉强度", *args))
    assert (made.kind, made.exploratory, len(made.outer)) == (kind, exploratory, outer)
    tested = np.concatenate([b for _, b in made.outer])
    if kind == "holdout":
        codes = p.groups if args else p.units
        share = len(np.unique(codes[tested])) / len(np.unique(codes))
        assert 0.1 <= share <= 0.3
    else:
        assert sorted(tested) == list(range(len(p.y)))


def test_a4_single_group_asks(problem):
    with pytest.raises(Stop) as caught:
        plan(problem, make_history(1, 20), *options("抗拉强度", *GROUP))
    assert caught.value.status == "needs_input" and "--group" in caught.value.questions[0]["how"]


def test_a4_time_uses_past_for_future(problem):
    df = make_history()
    df["日期"] = pd.Timestamp("2026-01-05") + pd.to_timedelta(np.arange(len(df)) // 4, unit="D")
    p, made = plan(problem, df.sample(frac=1, random_state=1), *options("抗拉强度", "--time", "日期", *GROUP))
    assert made.kind == "time"
    (train, test), = made.outer
    assert p.time[train].max() < p.time[test].min() and 0.1 < len(test) / len(p.y) < 0.3
    for a, b in made.inner[0]:
        assert p.time[a].max() < p.time[b].min()
        assert not np.intersect1d(b, test).size


def test_a4_time_needs_enough_points(problem):
    df = make_history().assign(日期=lambda d: np.arange(len(d)) % 4)
    with pytest.raises(Stop, match="时间点"):
        plan(problem, df, *options("抗拉强度", "--time", "日期"))


@pytest.mark.parametrize("target", ["抗拉强度", "性能等级"])
@pytest.mark.parametrize("batches", [3, 8, 14])
@pytest.mark.parametrize("group", [GROUP, []])
def test_a5_nothing_shared_between_sides(problem, target, batches, group):
    df = make_history(batches, seed=3)
    df.loc[1, "批次"] = "B02"  # 同一样品误记到两个批次
    p = problem(df, *options(target, *group))
    if group:
        assert len(np.unique(p.groups)) == batches - 1
    for seed in range(5):
        try:
            made = validation.make_plan(p, seed)
        except Stop as s:
            assert target == "性能等级" and s.status == "needs_input"
            continue
        for a, b in [*made.outer, *(f for folds in made.inner or [] for f in folds), *(made.final or [])]:
            assert not set(p.sample_labels[a]) & set(p.sample_labels[b])
            if group:
                assert not set(p.groups[a]) & set(p.groups[b])
        for (train, _), folds in zip(made.outer, made.inner or []):
            for a, b in folds:  # 选算法时完全看不到外层的检验数据
                assert set(a) | set(b) <= set(train)


def test_a6_held_out_extremes_do_not_leak(problem):
    df = make_history()
    df.loc[df.index % 7 == 0, "温度"] = np.nan
    args = options("抗拉强度", *GROUP)
    p, made = plan(problem, df, *args)
    train, test = made.outer[0]
    spoiled = df.copy()
    spoiled.loc[test, "温度"] = 1e6
    q = problem(spoiled, *args)
    for name in ("ridge", "random_forest"):
        params = models.REGRESSION[0].params[0] if name == "ridge" else {"min_samples_leaf": 1, "max_features": 1.0}
        fits = [models.build(name, x, params, 0).fit(x.X.iloc[train], x.y[train]) for x in (p, q)]
        steps = [f["prepare"].named_transformers_["num"] for f in fits]
        np.testing.assert_array_equal(steps[0]["fill"].statistics_, steps[1]["fill"].statistics_)
        np.testing.assert_array_equal(steps[0]["scale"].mean_, steps[1]["scale"].mean_)
        assert steps[0]["fill"].statistics_[1] == p.X["温度"].iloc[train].median()


@pytest.mark.parametrize("kind", ["数值", "两类", "三类"])
def test_a7_random_target_is_not_called_useful(cli, save, kind):
    rng = np.random.default_rng(11)
    df = make_history(repeats=1)
    df["随机"] = {"数值": rng.normal(100, 15, len(df)), "两类": rng.choice(["甲", "乙"], len(df)),
                "三类": rng.choice(["甲", "乙", "丙"], len(df))}[kind]
    r = cli("train", "--data", save(df), "--target", "随机", "--id", "样品编号", "--group", "批次",
            "--exclude", "硬度", "是否合格", "性能等级", "抗拉强度", "--jobs", 4)
    assert r.code == 0, r["message"]
    assert r["summary"]["verdict"] == "没有证据表明有用"


def test_a8_error_is_close_to_known_noise(cli, save):
    r = cli("train", "--data", save(make_history(n_batches=16)), *options("抗拉强度", *GROUP), "--jobs", 4)
    assert r["summary"]["verdict"] == "明显优于基线"
    assert 0.75 * noise_floor() < r["summary"]["final"]["mae"] < 1.3 * noise_floor()
