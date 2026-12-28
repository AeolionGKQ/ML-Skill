"""train 内的交叉验证，用来调参和选模型。test 由 agent 事先划好，这里完全不涉及。"""
import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, TimeSeriesSplit

from contract import ask, invalid, question

FOLDS = 5
MIN_TIMES = 5              # 按时间验证至少需要的不同时间点
FEW_BLOCKS = 20            # test 中的独立分组或样品少于它，结果只能算探索性


def train_folds(p, seed):
    """p 只含 train 的行。返回 [(训练行, 验证行)]，同一分组或样品不会拆开。"""
    folds = _by_time(p) if p.time is not None else _by_block(p, seed)
    for a, b in folds:
        if np.intersect1d(p.blocks[a], p.blocks[b]).size:
            raise AssertionError("划分有误：同一分组或样品同时出现在训练和验证两侧")
    if p.task == "classification":
        folds = [(a, b) for a, b in folds if len(np.unique(p.y[a])) >= 2]
        if len(folds) < 2:
            raise ask("train 中的类别分布太集中，分折后有的训练数据只剩一个类别，无法调参。",
                      question("class_coverage", f"各类别集中在少数“{p.group_name or '时间段'}”里，没法可靠地选模型。怎么处理？",
                               ["补充数据，让每个类别分布得更广", "改为只检验同类样品"],
                               "模型必须同时见过不同类别才能学会区分",
                               "改为只检验同类样品时，去掉 --group 或 --time，重新划分后再训练"))
    return folds


def _by_block(p, seed):
    k = min(FOLDS, p.n_blocks)
    if k < 2:
        raise invalid(f"train 中只有 {p.n_blocks} 个“{p.block_name}”，没法在 train 内验证。请重新划分或补充数据。")
    empty = np.zeros(len(p.y))
    if p.task == "classification":
        return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(empty, p.y, p.blocks))
    return list(GroupKFold(k, shuffle=True, random_state=seed).split(empty, groups=p.blocks))


def _by_time(p):
    """总是用较早的数据训练，用紧接着的一段验证。跨越分界的分组只留在验证侧。"""
    times = np.unique(p.time)
    if len(times) < MIN_TIMES:
        raise invalid(f"train 中的“{p.time_name}”只有 {len(times)} 个不同的时间点，至少需要 {MIN_TIMES} 个。")
    folds = []
    for a, b in TimeSeriesSplit(min(FOLDS, len(times) - 1)).split(times):
        late = np.flatnonzero((p.time >= times[b[0]]) & (p.time <= times[b[-1]]))
        early = np.flatnonzero(p.time < times[b[0]])
        early = early[~np.isin(p.blocks[early], p.blocks[late])]
        if len(early) >= 5:
            folds.append((early, late))
    if len(folds) < 2:
        raise invalid(f"按“{p.time_name}”看，train 中较早的数据太少，无法可靠地选模型。建议补充更早的数据。")
    return folds


def describe(p):
    """划分情况和成绩的适用范围，写进报告。"""
    a, b = p.part(~p.test), p.part(p.test)
    name = p.block_name
    if p.time is not None:
        goal, scope = "以后的样品", "用过去的数据预测之后的样品时的表现"
    elif p.group_name:
        goal, scope = f"新{p.group_name}", f"换一个没见过的“{p.group_name}”时的表现"
    else:
        goal, scope = "同类的新样品", "与现有数据同类的样品，不代表换批次或换材料后的表现"
    sides = {}
    for key, q in (("train", a), ("test", b)):
        sides[key] = {"rows": len(q.y), "blocks": q.n_blocks}
        if p.task == "regression":
            sides[key].update(low=float(q.y.min()), median=float(np.median(q.y)), high=float(q.y.max()))
    return {**sides, "block_name": name, "by_time": p.time is not None, "goal": goal, "scope": scope,
            "exploratory": b.n_blocks < FEW_BLOCKS}
