"""在 test 上比较各个模型：指标、差距范围、高值样品、容易失准的样品和重要因素。"""
import re

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_fscore_support, r2_score, root_mean_squared_error)

# ---- 默认阈值 ----
CLEAR_GAIN = 0.10          # 数值预测：误差至少降低 10% 才算“明显”
CLEAR_GAIN_F1 = 0.05       # 类别预测：宏平均 F1 至少提高 0.05 才算“明显”
CHANCE_LEVEL = 0.05        # 打乱后也能这么好的概率高于它，就认为可能只是碰巧
PERMUTATIONS = 2000
SUSPICIOUS_SCORE = 0.99    # 决定系数或正确率达到它，就提醒核实有没有泄漏答案
DRAWS = 2000               # 估计差距范围时重复抽样的次数
TIME_BLOCKS = 20           # 按时间划分时，把 test 切成这么多段来抽样，相邻数据往往相似
HIGH_SHARE = 0.75          # 没有指定界线时，train 目标值从低到高排到这里以上算高
HIGH_BLOCKS = 10           # 高值样品至少要有这么多个分组，才判断是否系统性低估
HIGH_BIAS = 0.25           # 偏差至少达到平均误差的这个比例，才值得称为系统性
WEAK_ROWS, WEAK_BLOCKS = 10, 5   # 某类样品至少要有这么多记录和分组，才单独比较
WEAK_RATIO = 1.25          # 误差比整体高 25% 以上才算容易失准
MOSTLY_ZERO = 0.2          # 有这么多 0 的列，按“有没有”来分类，如元素含量
EFFECT_FEATURES = 6        # 画出最重要的几个因素怎样影响预测
EFFECT_ROWS = 200          # 画曲线时最多用这么多行求平均
EFFECT_POINTS = 24

VERDICTS = {"clear": "明显优于基线", "slight": "略优于基线", "none": "没有证据表明有用"}
ELEMENT = re.compile(r"^(H|He|Li|Be|B|C|N|O|F|Ne|Na|Mg|Al|Si|P|S|Cl|Ar|K|Ca|Sc|Ti|V|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Rb|Sr|Y|"
                     r"Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|In|Sn|Sb|Te|Cs|Ba|La|Ce|Pr|Nd|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb|Lu|Hf|Ta|W|Re|Os|Ir|Pt|"
                     r"Au|Hg|Tl|Pb|Bi|Th|U)$")


def loss(y_true, y_pred, task):
    """选算法用的损失，越小越好。"""
    if task == "regression":
        return mean_absolute_error(y_true, y_pred)
    return 1 - macro_f1(y_true, y_pred)


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def metrics(y_true, y_pred, task):
    if task == "regression":
        errors = np.abs(y_true - y_pred)
        return {
            "mae": float(errors.mean()),
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.ptp(y_true) > 0 else None,
            "abs_error_p90": float(np.percentile(errors, 90)),
        }
    labels = np.unique(np.concatenate([y_true, y_pred]))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": float(macro_f1(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "classes": [{"class": str(c), "precision": float(a), "recall": float(b), "f1": float(f), "support": int(n)}
                    for c, a, b, f, n in zip(labels, precision, recall, f1, support)],
        "confusion": {"labels": [str(c) for c in labels],
                      "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
    }


def _per_unit(values, codes):
    """每个样品的多次测量先取平均，避免测得多的样品占便宜。"""
    _, inverse = np.unique(codes, return_inverse=True)
    return np.bincount(inverse, values) / np.bincount(inverse)


def _shuffled_scores(y_true, y_pred, units, task, seed):
    """把预测结果按样品打乱后重新算分，得到“纯靠碰巧”的分数分布。

    只在测量次数相同的样品之间互换，保证每次都是一一对应。
    """
    rng = np.random.default_rng(seed)
    order = np.argsort(units, kind="stable")
    _, starts, sizes = np.unique(units[order], return_index=True, return_counts=True)
    blocks = {int(k): order[starts[sizes == k][:, None] + np.arange(k)] for k in np.unique(sizes)}
    scores = np.empty(PERMUTATIONS)
    if task == "classification":
        labels, coded = np.unique(np.concatenate([y_true, y_pred]), return_inverse=True)
        t, q, k = coded[:len(y_true)], coded[len(y_true):], len(labels)
        present = np.bincount(coded, minlength=k) > 0
    for i in range(PERMUTATIONS):
        source = np.empty(len(y_pred), dtype=int)
        for rows in blocks.values():
            source[rows] = rows[rng.permutation(len(rows))]
        if task == "regression":
            scores[i] = np.abs(y_true - y_pred[source]).mean()
        else:
            table = np.bincount(t * k + q[source], minlength=k * k).reshape(k, k)
            total = table.sum(0) + table.sum(1)
            scores[i] = 1 - (2 * np.diag(table)[present] / total[present]).mean()
    return scores


def versus_baseline(y_true, y_pred, y_base, units, blocks, task, seed):
    """某个模型是否真的比基线好。

    类别预测只和“总猜最常见的类别”比并不公平：随机乱猜的宏平均 F1 也常常高过它。
    所以同时和打乱后的平均分比较，取两者中更高的作为门槛。
    """
    model, base = loss(y_true, y_pred, task), loss(y_true, y_base, task)
    shuffled = _shuffled_scores(y_true, y_pred, units, task, seed)
    chance = float((1 + (shuffled <= model + 1e-12).sum()) / (1 + PERMUTATIONS))
    if task == "regression":
        better, worse = np.abs(y_true - y_pred), np.abs(y_true - y_base)
        gain = (base - model) / base if base > 0 else 0.0
        enough = gain >= CLEAR_GAIN
    else:
        better, worse = (y_true != y_pred).astype(float), (y_true != y_base).astype(float)
        gain = min(base, float(shuffled.mean())) - model
        enough = gain >= CLEAR_GAIN_F1

    # 多数分组（没有分组时看样品）是否都比基线好
    a, b = _per_unit(better, blocks), _per_unit(worse, blocks)
    wins, losses = int((a < b - 1e-12).sum()), int((a > b + 1e-12).sum())
    if gain <= 0 or chance > CHANCE_LEVEL:
        verdict = "none"
    elif enough and wins > losses:
        verdict = "clear"
    else:
        verdict = "slight"
    return {"verdict": verdict, "verdict_text": VERDICTS[verdict], "gain": float(gain),
            "chance_probability": chance, "blocks_better": wins, "blocks_worse": losses, "blocks_total": len(a)}


# ---------------------------------------------------------------- 差距的范围

class Resampler:
    """按分组重复抽样，估计“换一批样品，这个数会怎么变”。每次抽到的分组对所有模型都相同，可以直接相减。"""

    def __init__(self, blocks, seed, time=None):
        if time is not None:
            order = np.argsort(time, kind="stable")
            blocks = np.empty(len(time), dtype=int)
            for i, rows in enumerate(np.array_split(order, min(TIME_BLOCKS, len(order)))):
                blocks[rows] = i
        self.codes = np.unique(blocks, return_inverse=True)[1]
        self.k, self.seed = int(self.codes.max()) + 1, seed

    def _draw(self, table):
        rng, share = np.random.default_rng(self.seed), np.full(self.k, 1 / self.k)
        return np.vstack([rng.multinomial(self.k, share, 200) @ table for _ in range(DRAWS // 200)])

    def mean(self, values, mask=None):
        """平均值的抽样结果。mask 只取一部分行时，个别抽样可能一行都没有，记为缺失。"""
        weight = np.ones(len(values)) if mask is None else mask.astype(float)
        drawn = self._draw(np.column_stack([np.bincount(self.codes, values * weight, self.k),
                                            np.bincount(self.codes, weight, self.k)]))
        with np.errstate(invalid="ignore", divide="ignore"):
            return drawn[:, 0] / drawn[:, 1]

    def loss(self, y_true, y_pred, task):
        if task == "regression":
            return self.mean(np.abs(y_true - y_pred))
        labels, coded = np.unique(np.concatenate([y_true, y_pred]), return_inverse=True)
        c, cell = len(labels), coded[:len(y_true)] * len(labels) + coded[len(y_true):]
        table = np.bincount(self.codes * c * c + cell, minlength=self.k * c * c).reshape(self.k, c * c)
        drawn = self._draw(table).reshape(DRAWS, c, c)
        total = drawn.sum(1) + drawn.sum(2)
        hit = 2 * np.diagonal(drawn, axis1=1, axis2=2)
        with np.errstate(invalid="ignore"):
            f1 = np.where(total > 0, hit / total, np.nan)
        return 1 - np.nanmean(f1, axis=1)


def span(drawn):
    return [float(v) for v in np.nanpercentile(drawn, [2.5, 97.5])]


def judge(losses, drawn, recommended, useful, exploratory):
    """根据 test 的结果决定首页怎么说。推荐模型在看 test 之前就已定下，这里只核对，不改选。

    差距为正，表示推荐模型的误差更小。
    """
    rivals = {}
    for name in losses:
        if name != recommended:
            low, high = span(drawn[name] - drawn[recommended])
            rivals[name] = {"gap": float(losses[name] - losses[recommended]), "low": low, "high": high}
    tied = [n for n, r in rivals.items() if r["low"] <= 0 <= r["high"]]
    behind = [n for n, r in rivals.items() if r["low"] > 0]
    ahead = [n for n, r in rivals.items() if r["high"] < 0]
    if exploratory:
        kind = "exploratory"
    elif ahead:
        kind = "conflict"
    elif not useful:
        kind = "unusable"
    elif not rivals:
        kind = "single"
    else:
        kind = "tie" if tied else "clear"
    # 与推荐模型最接近的对手，也就是“第二名”
    runner = min(rivals, key=lambda n: rivals[n]["gap"], default=None)
    return {"kind": kind, "rivals": rivals, "tied": tied, "behind": behind, "ahead": ahead, "runner": runner,
            "resolution": (rivals[runner]["high"] - rivals[runner]["low"]) / 2 if runner else None}


# ---------------------------------------------------------------- 高值样品

def high_values(y, predictions, blocks, threshold, resampler):
    """实测高的样品有没有被低估，以及预测高的样品可不可信。"""
    high = y >= threshold
    count = {"threshold": float(threshold), "rows": int(high.sum()), "blocks": len(np.unique(blocks[high]))}
    models = {}
    for name, pred in predictions.items():
        error, claimed = pred - y, pred >= threshold
        row = {"bias": None, "low": None, "high": None, "under": None, "state": "few",
               "rest_bias": float(error[~high].mean()) if (~high).any() else None,
               "found": float(claimed[high].mean()) if high.any() else None,
               "claimed_rows": int(claimed.sum()),
               "claimed_bias": float(error[claimed].mean()) if claimed.any() else None,
               "claimed_right": float(high[claimed].mean()) if claimed.any() else None}
        if high.any():
            low, top = span(resampler.mean(error, high))
            row.update(bias=float(error[high].mean()), low=low, high=top, under=float((error[high] < 0).mean()))
            if count["blocks"] >= HIGH_BLOCKS:
                big = abs(row["bias"]) >= HIGH_BIAS * np.abs(error).mean()
                row["state"] = "under" if top < 0 and big else "over" if low > 0 and big else "unclear"
        models[name] = row
    return {**count, "models": models}


# ---------------------------------------------------------------- 容易失准的样品

def kinds(test, train):
    """把 test 的样品按输入列分成若干类，界线只由 train 决定。"""
    if test.source is not None:
        fresh = ~np.isin(test.source.astype(str), np.unique(train.source.astype(str)))
        yield f"“{test.source_name}”没在 train 中出现过", fresh
    for c in test.categorical:
        for v in train.X[c].dropna().unique():
            yield f"{c}为“{v}”", (test.X[c] == v).to_numpy()
    for c in test.numeric:
        old, new = train.X[c].dropna(), test.X[c].to_numpy()
        zeros = (old == 0).mean()
        if old.min() >= 0 and MOSTLY_ZERO <= zeros < 1:
            element = ELEMENT.match(c)
            yield f"含 {c}" if element else f"{c} 大于 0", new > 0
            yield f"不含 {c}" if element else f"{c} 为 0", new == 0
            continue
        a, b = np.quantile(old, [1 / 3, 2 / 3])
        gap = " " if c[-1].isascii() else ""
        yield f"{c}{gap}低于 {a:.4g}", new < a
        yield f"{c}{gap}高于 {b:.4g}", new > b


def weak_spots(test, train, errors, resampler, limit=6):
    """推荐模型在哪几类样品上误差明显偏大。返回这几类，以及一共比较了多少类。"""
    overall, found, checked = errors.mean(), [], 0
    for label, mask in kinds(test, train):
        blocks = len(np.unique(test.blocks[mask]))
        if mask.sum() < WEAK_ROWS or blocks < WEAK_BLOCKS or mask.all():
            continue
        checked += 1
        value = errors[mask].mean()
        if overall > 0 and value >= WEAK_RATIO * overall:
            low, high = span(resampler.mean(errors, mask))
            found.append({"label": label, "rows": int(mask.sum()), "blocks": blocks, "value": float(value),
                          "ratio": float(value / overall), "low": low, "high": high,
                          "sure": bool(low > overall), "_mask": mask})
    found.sort(key=lambda r: (not r["sure"], -r["ratio"]))
    kept = []
    for r in found:  # 几乎是同一批样品的，只留一个
        if all((r["_mask"] & k["_mask"]).sum() < 0.7 * (r["_mask"] | k["_mask"]).sum() for k in kept):
            kept.append(r)
    return [{k: v for k, v in r.items() if k != "_mask"} for r in kept[:limit]], checked


def by_source(test, train, errors):
    """来源在 train 中出现过与没出现过的样品，分别算平均误差。"""
    if test.source is None:
        return None
    seen = np.isin(test.source.astype(str), np.unique(train.source.astype(str)))
    row = lambda m: {"rows": int(m.sum()), "errors": {n: float(e[m].mean()) for n, e in errors.items()} if m.any() else None}
    return {"name": test.source_name, "seen": row(seen), "fresh": row(~seen)}


# ---------------------------------------------------------------- 可疑的列与重要因素

def too_good(final, ranking, close, confirmed, task):
    """成绩好得反常，或某列与目标几乎同步时，提醒用户核实这些列在预测时是否已知。"""
    score = final["r2"] if task == "regression" else final["accuracy"]
    top = ranking[0]["importance"] if ranking else 0
    names = [r["feature"] for r in ranking[:3] if top > 0 and r["importance"] >= 0.1 * top]
    names = list(dict.fromkeys([*close, *(names if score >= SUSPICIOUS_SCORE else [])]))
    names = [n for n in names if n not in confirmed]
    if not names:
        return None
    why = "成绩好得反常" if score >= SUSPICIOUS_SCORE else "有的列与目标几乎同步变化"
    return (f"{why}，请核实{'、'.join(f'“{n}”' for n in names)}在预测时是否已经知道。"
            f"如果是和“{{target}}”同时测得或由它算出的，应加 --exclude 排除后重跑。")


def importance(model, p, seed, repeats=10):
    """在 test 上打乱某一列，看成绩变差多少。只说明模型依赖什么，不代表因果。"""
    scoring = "neg_mean_absolute_error" if p.task == "regression" else "f1_macro"
    drops = permutation_importance(model, p.X, p.y, scoring=scoring, n_repeats=repeats, random_state=seed).importances
    rows = [{"feature": c, "importance": float(d.mean()), "std": float(d.std())} for c, d in zip(p.X.columns, drops)]
    return sorted(rows, key=lambda r: -r["importance"])


def effects(model, p, ranking, seed):
    """只改变一个因素、其他保持原样时，模型的平均预测怎样变化。只用 train，说明模型学到了什么，不代表因果。"""
    rows = np.arange(len(p.y))
    if len(rows) > EFFECT_ROWS:
        rows = np.sort(np.random.default_rng(seed).choice(rows, EFFECT_ROWS, replace=False))
    X, found = p.X.iloc[rows], []
    for name in [r["feature"] for r in ranking if r["importance"] > 0][:EFFECT_FEATURES]:
        old = p.X[name].dropna()
        numeric = name in p.numeric
        if numeric:
            low, high = np.quantile(old, [0.02, 0.98])
            values = np.unique(old) if old.nunique() <= EFFECT_POINTS else np.linspace(low, high, EFFECT_POINTS)
        else:
            values = old.value_counts().index[:12].tolist()
        if len(values) < 2:
            continue
        tables = pd.concat([X.assign(**{name: np.full(len(X), v, dtype=X[name].dtype)}) for v in values], ignore_index=True)
        guess = np.ravel(model.predict(tables)).reshape(len(values), len(X))
        entry = {"feature": name, "kind": "numeric" if numeric else "categorical",
                 "x": [float(v) for v in values] if numeric else [str(v) for v in values]}
        if p.task == "regression":
            entry["y"] = [float(v) for v in guess.mean(1)]
        else:
            entry["classes"] = {str(c): [float(v) for v in (guess == c).mean(1)] for c in np.unique(p.y)}
        if numeric:
            entry["marks"] = [float(v) for v in np.quantile(old, np.arange(0.1, 0.95, 0.1))]
        found.append(entry)
    return found
