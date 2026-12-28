"""test 上的比较：B6、B7、B8、B9，以及容易失准的样品。用已知误差的假预测来核对判断是否正确。"""
import dataclasses

import numpy as np
import pandas as pd
import pytest
from make_data import make_history

import evaluate


def world(seed, blocks=80, per=3, sd=(100, 100, 100), shared=60):
    """三个模型的误差：一部分是共有的，一部分各自独立。"""
    rng = np.random.default_rng(seed)
    codes = np.repeat(np.arange(blocks), per)
    y = np.repeat(rng.normal(1000, 300, blocks), per) + rng.normal(0, 20, blocks * per)
    common = np.repeat(rng.normal(0, shared, blocks), per)
    preds = {n: y + common + np.repeat(rng.normal(0, s, blocks), per) + rng.normal(0, s / 3, len(y))
             for n, s in zip("abc", sd)}
    return y, codes, preds


def decide(y, codes, preds, recommended="a", useful=True, exploratory=False, seed=0):
    r = evaluate.Resampler(codes, seed)
    return evaluate.judge({n: evaluate.loss(y, v, "regression") for n, v in preds.items()},
                          {n: r.loss(y, v, "regression") for n, v in preds.items()}, recommended, useful, exploratory)


def test_b6_equal_models_are_rarely_called_better():
    wrong = sum(decide(*world(s))["kind"] == "clear" for s in range(300))
    assert wrong <= 15  # 5%


def test_b7_clearly_better_model_is_recognised():
    found = [decide(*world(s, sd=(60, 150, 150))) for s in range(100)]
    assert sum(j["kind"] == "clear" for j in found) >= 95
    y, codes, preds = world(1, sd=(60, 150, 150))
    j = decide(y, codes, preds)
    real = {n: np.abs(v - y).mean() for n, v in preds.items()}
    assert j["rivals"][j["runner"]]["gap"] == pytest.approx(min(real["b"], real["c"]) - real["a"])


@pytest.mark.parametrize("sd,useful,exploratory,kind", [
    ((60, 150, 150), True, False, "clear"), ((100, 100, 100), True, False, "tie"),
    ((200, 60, 200), True, False, "conflict"), ((60, 150, 150), False, False, "unusable"),
    ((60, 150, 150), True, True, "exploratory")])
def test_b9_every_situation(sd, useful, exploratory, kind):
    assert decide(*world(2, sd=sd), useful=useful, exploratory=exploratory)["kind"] == kind


def test_b9_single_model_and_partial_tie():
    y, codes, preds = world(4, sd=(60, 62, 200))
    assert decide(y, codes, {"a": preds["a"]})["kind"] == "single"
    j = decide(y, codes, preds)
    assert (j["kind"], j["tied"], j["behind"]) == ("tie", ["b"], ["c"])


def high(y, codes, preds):
    limit = float(np.quantile(y, 0.75))
    return evaluate.high_values(y, preds, codes, limit, evaluate.Resampler(codes, 0))


def test_b8_systematic_underestimate_of_high_values():
    y, codes, preds = world(5, sd=(20, 20, 20), shared=5)
    limit = np.quantile(y, 0.75)
    pressed = np.where(preds["a"] > limit, limit + (preds["a"] - limit) * 0.3, preds["a"])  # 高的部分被压低
    result = high(y, codes, {"好": preds["b"], "压低": pressed, "抬高": np.where(y > limit, y + 100, preds["b"])})["models"]
    assert [result[n]["state"] for n in ("好", "压低", "抬高")] == ["unclear", "under", "over"]
    assert result["压低"]["bias"] < 0 < result["压低"]["under"]


def test_b8_too_few_high_values_gives_no_verdict():
    y, codes, preds = world(5, blocks=30)
    assert high(y, codes, {"a": preds["a"] - 500})["models"]["a"]["state"] == "few"


def test_b6_macro_f1_range_matches_a_direct_calculation():
    rng = np.random.default_rng(0)
    codes, y = np.repeat(np.arange(40), 2), rng.choice(["甲", "乙", "丙"], 80)
    pred = np.where(rng.random(80) < 0.7, y, "甲")
    r = evaluate.Resampler(codes, 3)
    drawn = np.random.default_rng(3).multinomial(40, np.full(40, 1 / 40), 200)
    direct = [evaluate.loss(np.repeat(y, w[codes]), np.repeat(pred, w[codes]), "classification") for w in drawn[:50]]
    np.testing.assert_allclose(r.loss(y, pred, "classification")[:50], direct)


def test_time_data_is_resampled_in_segments():
    r = evaluate.Resampler(np.arange(1000), 0, time=np.arange(1000)[::-1])
    assert r.k == evaluate.TIME_BLOCKS and len(np.unique(np.diff(r.codes))) == 2


def test_weak_spots_finds_the_planted_kind(problem):
    df = make_history(n_batches=30, repeats=1).drop(columns=["硬度", "是否合格", "性能等级"])
    df["Cr"] = np.where(np.arange(len(df)) % 3 == 0, 0.1, 0.0)
    df["来源"] = np.where(np.arange(len(df)) % 2 == 0, "甲文", "乙文")
    p = problem(df, "--target", "抗拉强度", "--group", "样品编号", "--source", "来源", "--exclude", "批次")
    train, test = p.part(~p.test), p.part(p.test)
    base = np.random.default_rng(0).uniform(5, 15, len(test.y))
    r = evaluate.Resampler(test.blocks, 0)
    planted, checked = evaluate.weak_spots(test, train, base + 40 * (test.X["Cr"] > 0), r)
    assert planted[0]["label"] == "含 Cr" and planted[0]["sure"] and checked > 5
    assert not [w for w in evaluate.weak_spots(test, train, base, r)[0] if w["sure"]]
    fresh = dataclasses.replace(test, source=np.where(np.arange(len(test.y)) % 2, "新文", "甲文"))
    planted, _ = evaluate.weak_spots(fresh, train, base + 40 * (fresh.source == "新文"), r)
    assert planted[0]["label"] == "“来源”没在 train 中出现过"
    split = evaluate.by_source(fresh, train, {"a": base})
    assert split["fresh"]["rows"] + split["seen"]["rows"] == len(test.y)


def test_repeated_measurements_do_not_shrink_the_range():
    """同一配方测很多次，不等于证据变多。"""
    rng = np.random.default_rng(0)
    err = rng.normal(100, 40, 30)
    once = evaluate.span(evaluate.Resampler(np.arange(30), 0).mean(err))
    many = evaluate.span(evaluate.Resampler(np.repeat(np.arange(30), 20), 0).mean(np.repeat(err, 20)))
    np.testing.assert_allclose(once, many)
    assert pd.Series(once).is_monotonic_increasing
