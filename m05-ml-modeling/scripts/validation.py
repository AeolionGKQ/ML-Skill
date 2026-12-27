"""按数据情况自动决定怎么检验。最终成绩只来自没有参与选算法的数据。"""
from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, TimeSeriesSplit

from contract import ask, invalid, question

# ---- 默认阈值 ----
HOLDOUT_GROUPS = 200       # 分组达到这个数，单独留出一部分做最终检验。实测 191 组时单次留出的成绩仍会波动 10%
NESTED_GROUPS = 4          # 达到这个数用嵌套交叉验证，再少就只能算探索性
HOLDOUT_SAMPLES = 1000     # 没有分组时，独立样品达到这个数才单独留出
EXPLORATORY_SAMPLES = 20   # 独立样品少于它，结果标为探索性
MIN_TIMES = 5              # 按时间检验至少需要的不同时间点


@dataclass
class Plan:
    """outer 用来算最终成绩，inner 与 outer 一一对应，用来选算法。

    final 是用全部数据选定最终算法时的折。留出检验没有这一步，直接沿用 inner[0]。
    探索性检验没有 inner，选算法和算成绩用的是同一批折，所以不能当作独立成绩。
    """
    kind: str
    outer: list
    inner: list = None
    final: list = None
    exploratory: bool = False
    title: str = ""
    scope: str = ""
    reasons: list = field(default_factory=list)


def _folds(codes, y, task, n_splits, seed):
    """按编码分折，同一编码不拆开。类别预测尽量保持各类比例。"""
    placeholder = np.zeros(len(codes))
    if task == "classification":
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(placeholder, y, codes))
    splitter = GroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(placeholder, groups=codes))


def _within(index, folds):
    """把子集内的行号换回整张表的行号。"""
    return [(index[a], index[b]) for a, b in folds]


def _usable(folds, y, task):
    """训练部分至少要有两个类别，否则分类算法无法训练。"""
    if task == "regression":
        return folds
    return [(a, b) for a, b in folds if len(np.unique(y[a])) >= 2]


def _check(plan, p):
    """划分后逐折核对：样品和受保护分组都不能同时出现在两侧。"""
    sets = [plan.outer, *(plan.inner or []), plan.final or []]
    for folds in sets:
        for a, b in folds:
            if np.intersect1d(p.units[a], p.units[b]).size:
                raise AssertionError("划分有误：同一样品同时出现在训练和检验两侧")
            if plan.kind != "time" and p.groups is not None and np.intersect1d(p.groups[a], p.groups[b]).size:
                raise AssertionError("划分有误：同一分组同时出现在训练和检验两侧")
    if p.task == "classification":
        broken = any(len(np.unique(p.y[a])) < 2 for a, _ in plan.outer)
        thin = any(len(folds) < 2 for folds in sets[1:-1]) or (plan.final is not None and len(plan.final) < 2)
        if broken or thin:
            raise ask("按现在的方式划分后，有的训练数据只剩一个类别，无法训练。",
                      question("class_coverage", "各类别集中在少数批次或时间段里，没法可靠检验。怎么处理？",
                               ["补充数据，让每个类别分布在更多批次中", "改为只检验同类样品"],
                               "模型必须同时见过不同类别才能学会区分",
                               "改为只检验同类样品时，去掉 --group 或 --time"))
    return plan


def make_plan(p, seed):
    few = p.n_samples < EXPLORATORY_SAMPLES
    if p.time is not None:
        plan = _by_time(p)
    elif p.groups is not None:
        plan = _by_group(p, seed)
    else:
        plan = _by_sample(p, seed)
    if few:
        plan.exploratory = True
        plan.reasons.append(f"独立样品只有 {p.n_samples} 个")
    return _check(plan, p)


def _nested(codes, p, seed, k_outer, k_inner):
    outer = _folds(codes, p.y, p.task, k_outer, seed)
    inner = [_usable(_within(a, _folds(codes[a], p.y[a], p.task, k_inner, seed)), p.y, p.task) for a, _ in outer]
    final = _usable(_folds(codes, p.y, p.task, k_outer, seed + 1), p.y, p.task)
    return dict(kind="nested", outer=outer, inner=inner, final=final)


def _holdout(codes, p, seed):
    dev, test = _folds(codes, p.y, p.task, 5, seed)[0]
    folds = _within(dev, _folds(codes[dev], p.y[dev], p.task, 5, seed))
    return dict(kind="holdout", outer=[(dev, test)], inner=[_usable(folds, p.y, p.task)])


def _by_group(p, seed):
    name, n = p.group_name, len(np.unique(p.groups))
    scope = f"换一个没见过的“{name}”时的表现"
    if n == 1:
        raise ask(
            f"“{name}”实际上只有一组，无法检验换一组后准不准。",
            question("single_group", f"数据只覆盖一个“{name}”。先只看同类样品的预测效果，还是等补充其他“{name}”的数据？",
                     ["先看同类样品的效果", "先补充数据"],
                     f"只有一个“{name}”，看不出换一个之后会差多少",
                     "先看同类样品的效果时，去掉 --group 重跑"))
    if p.task == "classification":
        spread = {c: len(np.unique(p.groups[p.y == c])) for c in np.unique(p.y)}
        single = [str(c) for c, k in spread.items() if k < 2]
        if single:
            raise ask(
                f"类别“{'、'.join(single)}”只出现在一个“{name}”里，无法检验换一组后能不能认出它。",
                question("class_in_one_group", f"“{'、'.join(single)}”只出现在一个“{name}”里。怎么处理？",
                         ["先看同类样品的效果", "先补充数据"],
                         "把这一组留出来检验时，训练数据里就没有这个类别了",
                         "先看同类样品的效果时，去掉 --group 重跑"))
    if n < NESTED_GROUPS:
        folds = _folds(p.groups, p.y, p.task, n, seed)
        return Plan(kind="exploratory", outer=folds, final=folds, exploratory=True,
                    title=f"逐个留出“{name}”（共 {n} 组）", scope=scope, reasons=[f"“{name}”只有 {n} 组"])
    if n < HOLDOUT_GROUPS:
        return Plan(**_nested(p.groups, p, seed, 5 if n >= 5 else n, 3), scope=scope,
                    title=f"嵌套分组交叉验证（{n} 个“{name}”轮流用于检验）")
    parts = _holdout(p.groups, p, seed)
    k = len(np.unique(p.groups[parts["outer"][0][1]]))
    return Plan(**parts, scope=scope, title=f"留出 {k} 个“{name}”做最终检验，其余 {n - k} 个用于选算法")


def _by_sample(p, seed):
    n = p.n_samples
    scope = "与现有数据同类的样品，不代表换批次或换材料后的表现"
    if n < HOLDOUT_SAMPLES:
        return Plan(**_nested(p.units, p, seed, 5, 3), scope=scope,
                    title=f"嵌套交叉验证（{n} 个样品轮流用于检验）")
    parts = _holdout(p.units, p, seed)
    k = len(np.unique(p.units[parts["outer"][0][1]]))
    return Plan(**parts, scope=scope, title=f"随机留出 {k} 个样品做最终检验，其余 {n - k} 个用于选算法")


def _by_time(p):
    """最后约 20% 做最终检验，其余按时间向前验证。"""
    times = np.unique(p.time)
    if len(times) < MIN_TIMES:
        raise invalid(f"“{p.time_name}”只有 {len(times)} 个不同的时间点，至少需要 {MIN_TIMES} 个才能按时间检验。")
    later = np.array([(p.time >= t).mean() for t in times])
    cut = times[max(3, int(np.argmin(np.abs(later - 0.2))))]
    dev, test = _split_time(p, np.arange(len(p.y)), cut)
    dev_times = np.unique(p.time[dev])
    k = min(5, len(dev_times) - 1)
    folds = []
    for a, b in TimeSeriesSplit(k).split(dev_times):
        inside = dev[p.time[dev] <= dev_times[b[-1]]]
        folds.append(_split_time(p, inside, dev_times[b[0]]))
    folds = [(a, b) for a, b in folds if len(a) >= 5 and len(b)]
    folds = _usable(folds, p.y, p.task)
    if len(folds) < 2:
        raise invalid(f"按“{p.time_name}”划分后，早期数据太少，无法可靠地选算法。建议补充更早的数据。")
    return Plan(kind="time", outer=[(dev, test)], inner=[folds],
                title=f"用较早的数据训练，最后 {len(test)} 行做最终检验", scope="用过去的数据预测之后的样品时的表现")


def _split_time(p, index, cut):
    """时间上跨越分界的样品只留在检验侧，训练侧去掉。"""
    late = p.time[index] >= cut
    test = index[late]
    train = index[~late]
    return train[~np.isin(p.units[train], p.units[test])], test
