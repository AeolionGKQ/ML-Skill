"""给每个预测一个说得清的范围：模型以前在没见过的样品上错多少，就按多少算。

依据是 train 内交叉验证和 test 上的预测，这些样品在被预测时模型都没见过。
"""
import math

import numpy as np

# ---- 默认阈值 ----
LEVEL = 0.9                # 十次里大约有九次落在范围内
NEAR_SHARE = 1 / 3         # 参考预测值最接近的这么多旧样品，高值和低值的误差可以不同
MIN_NEAR = 60              # 至少参考这么多条，太少时范围不稳定
MIN_SAME = 20              # 类别预测：同样情况至少有这么多条，才单独算正确率
FAR = 0.99                 # 旧样品之间的最近距离，从小到大排到这里以上算“不像”
MAX_QUERY = 2000           # 估计旧样品之间的距离时最多抽这么多行
CHUNK = 256


def spans(pred, seen_pred, seen_actual, level=LEVEL):
    """每个预测值的范围。找预测值最接近的一批旧样品，看它们的实测值落在预测值上下多远。"""
    pred = np.asarray(pred, float)
    order = np.argsort(seen_pred, kind="stable")
    base, gap = np.asarray(seen_pred, float)[order], (np.asarray(seen_actual, float) - np.asarray(seen_pred, float))[order]
    n = len(base)
    k = min(n, max(MIN_NEAR, math.ceil(n * NEAR_SHARE)))
    start = np.searchsorted((base[:n - k] + base[k:]) / 2, pred) if n > k else np.zeros(len(pred), int)
    tail = (1 - level) / 2
    lowest, highest = max(0, math.floor((k + 1) * tail) - 1), min(k - 1, math.ceil((k + 1) * (1 - tail)) - 1)
    low, high = np.empty(len(pred)), np.empty(len(pred))
    for s in np.unique(start):
        window, rows = np.sort(gap[s:s + k]), start == s
        low[rows], high[rows] = window[lowest], window[highest]
    # 旧样品几乎都被高估（或低估）时，范围可能不含预测值本身，这里保证包含
    return pred + np.minimum(low, 0), pred + np.maximum(high, 0)


def covered(actual, low, high):
    return float(np.mean((actual >= low) & (actual <= high)))


def reliability(pred, agree, seen_pred, seen_agree, seen_actual):
    """类别预测：以前判断为同一类、且几个模型意见同样一致（或不一致）时，有多少是对的。"""
    right = seen_pred == seen_actual
    share, basis = np.full(len(pred), float(right.mean())), np.full(len(pred), len(right))
    for c in np.unique(pred):
        same = seen_pred == c
        for flag in (True, False):
            rows = (pred == c) & (agree == flag)
            for mask in (same & (seen_agree == flag), same, seen_agree == flag):
                if mask.sum() >= MIN_SAME:
                    share[rows], basis[rows] = right[mask].mean(), int(mask.sum())
                    break
    return share, basis


# ---------------------------------------------------------------- 像不像已有的样品

def _squared(a, b):
    return np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 0)


def nearest(known, new):
    """每个新样品最像哪个旧样品，以及相差多远。known 和 new 都是标准化之后的输入。"""
    index, distance = np.empty(len(new), int), np.empty(len(new))
    for i in range(0, len(new), CHUNK):
        table = _squared(new[i:i + CHUNK], known)
        best = table.argmin(1)
        index[i:i + CHUNK], distance[i:i + CHUNK] = best, np.sqrt(table[np.arange(len(best)), best])
    return index, distance


def usual_distance(known, blocks, seed):
    """旧样品离最像的另一个分组通常有多远。比这更远的新样品，模型没有相近的经验可以参考。"""
    rows = np.arange(len(known))
    if len(rows) > MAX_QUERY:
        rows = np.random.default_rng(seed).choice(rows, MAX_QUERY, replace=False)
    found = []
    for i in range(0, len(rows), CHUNK):
        part = rows[i:i + CHUNK]
        table = _squared(known[part], known)
        table[blocks[part][:, None] == blocks[None]] = np.inf
        found.append(table.min(1))
    values = np.sqrt(np.concatenate(found))
    values = values[np.isfinite(values)]
    return float(np.quantile(values, FAR)) if len(values) else None
