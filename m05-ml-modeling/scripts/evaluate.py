"""指标、与基线的比较、分组误差和重要因素。"""
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_fscore_support, r2_score, root_mean_squared_error)

# ---- 默认阈值 ----
CLEAR_GAIN = 0.10          # 数值预测：误差至少降低 10% 才算“明显”
CLEAR_GAIN_F1 = 0.05       # 类别预测：宏平均 F1 至少提高 0.05 才算“明显”
CHANCE_LEVEL = 0.05        # 打乱后也能这么好的概率高于它，就认为可能只是碰巧
PERMUTATIONS = 2000
SUSPICIOUS_SCORE = 0.99    # 决定系数或正确率达到它，就提醒核实有没有泄漏答案

VERDICTS = {
    "clear": "明显优于基线",
    "slight": "略优于基线",
    "none": "没有证据表明有用",
    "exploratory": "探索性结果，数据太少，还不能下结论",
}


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


def compare(y_true, y_pred, y_base, units, blocks, task, exploratory, seed):
    """与基线比较并给出判断。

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

    # 多数检验组（没有分组时看样品）是否都比基线好
    a, b = _per_unit(better, blocks), _per_unit(worse, blocks)
    wins, losses = int((a < b - 1e-12).sum()), int((a > b + 1e-12).sum())

    if exploratory:
        verdict = "exploratory"
    elif gain <= 0 or chance > CHANCE_LEVEL:
        verdict = "none"
    elif enough and wins > losses:
        verdict = "clear"
    else:
        verdict = "slight"
    return {"verdict": verdict, "verdict_text": VERDICTS[verdict], "gain": float(gain),
            "chance_probability": chance, "blocks_better": wins, "blocks_worse": losses, "blocks_total": len(a)}


def by_group(y_true, y_pred, y_base, labels, task):
    """每个分组的误差，最差的排在前面。"""
    rows = []
    for g in dict.fromkeys(labels):
        m = labels == g
        if task == "regression":
            rows.append({"group": str(g), "rows": int(m.sum()),
                         "mae": float(np.abs(y_true[m] - y_pred[m]).mean()),
                         "baseline_mae": float(np.abs(y_true[m] - y_base[m]).mean()),
                         "bias": float((y_pred[m] - y_true[m]).mean())})
        else:
            rows.append({"group": str(g), "rows": int(m.sum()),
                         "accuracy": float((y_true[m] == y_pred[m]).mean()),
                         "baseline_accuracy": float((y_true[m] == y_base[m]).mean())})
    key = (lambda r: -r["mae"]) if task == "regression" else (lambda r: r["accuracy"])
    return sorted(rows, key=key)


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


def importance(fitted, p, y, seed, repeats=10):
    """在检验数据上打乱某一列，看成绩变差多少。只说明模型依赖什么，不代表因果。"""
    scoring = "neg_mean_absolute_error" if p.task == "regression" else "f1_macro"
    total = sum(len(test) for _, test in fitted)
    drops = np.zeros((p.X.shape[1], repeats))
    for model, test in fitted:
        result = permutation_importance(model, p.X.iloc[test], y[test], scoring=scoring,
                                        n_repeats=repeats, random_state=seed)
        drops += result.importances * len(test) / total
    rows = [{"feature": c, "importance": float(d.mean()), "std": float(d.std())} for c, d in zip(p.X.columns, drops)]
    return sorted(rows, key=lambda r: -r["importance"])
