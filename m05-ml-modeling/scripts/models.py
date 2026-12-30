"""登记可用算法、内置参数和跳过条件。"""
from dataclasses import dataclass

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from contract import invalid

GPR_MAX_ROWS = 2000
SVM_MAX_ROWS = 10000
LBFGS_MAX_ROWS = 2000      # 神经网络：行数更多时只用 adam，并让它自己提前停止
MAX_CATEGORIES = 30        # 类别列最多单独编码这么多种取值，其余归为一类


@dataclass(frozen=True)
class Algorithm:
    name: str
    label: str
    plain: str             # 给新手看的一句话说明
    params: tuple


def _grid(**choices):
    combos = [{}]
    for key, values in choices.items():
        combos = [{**c, key: v} for c in combos for v in values]
    return tuple(combos)


# 没有指定算法时比较的几种。其余的由用户按名称指定。
DEFAULT = {"regression": ("svm", "random_forest", "gpr", "mlp"), "classification": ("svm", "random_forest", "mlp")}

REGRESSION = [
    Algorithm("ridge", "岭回归", "假设每个因素按固定比例影响结果，最简单也最好解释",
              _grid(alpha=(0.01, 0.1, 1.0, 10.0, 100.0))),
    Algorithm("pls", "偏最小二乘", "先把相关的因素归纳成几个综合指标，再做预测",
              _grid(n_components=(1, 2, 3, 5, 8))),
    Algorithm("tree", "决策树", "像流程图一样逐步判断，容易看懂，但不够稳定",
              _grid(max_depth=(2, 3, 5, None), min_samples_leaf=(2, 5))),
    Algorithm("knn", "K 近邻", "找出最相似的几个旧样品，取它们的平均",
              _grid(n_neighbors=(3, 5, 9, 15), weights=("uniform", "distance"))),
    Algorithm("svm", "SVM", "支持向量机，能拟合弯曲的关系，适合中小规模数据",
              _grid(C=(1.0, 10.0, 100.0), gamma=("scale", 0.02))),
    Algorithm("random_forest", "随机森林", "让很多棵决策树投票，稳定，不容易受个别数据影响",
              _grid(min_samples_leaf=(1, 3), max_features=(0.4, 1.0))),
    Algorithm("gbdt", "梯度提升树", "一棵接一棵地修正前面的误差，常常比较准",
              _grid(max_depth=(2, 3), learning_rate=(0.03, 0.1))),
    Algorithm("gpr", "高斯过程", "适合样本少、实验贵的情况",
              _grid(kernel=("matern", "rbf"))),
    Algorithm("mlp", "两层神经网络", "两层隐藏层的小型神经网络，能拟合复杂的交互关系，数据越多越容易发挥作用",
              _grid(hidden_layer_sizes=((32, 16), (64, 32)), alpha=(0.1, 1.0), solver=("lbfgs", "adam"))),
]

CLASSIFICATION = [
    Algorithm("logistic", "逻辑回归", "给每个因素打分再相加，最简单也最好解释",
              _grid(alpha=(0.1, 1.0, 10.0, 100.0), class_weight=(None, "balanced"))),
    Algorithm("tree", "决策树", "像流程图一样逐步判断，容易看懂，但不够稳定",
              _grid(max_depth=(2, 3, 5, None), class_weight=(None, "balanced"))),
    Algorithm("knn", "K 近邻", "找出最相似的几个旧样品，看它们多数属于哪一类",
              _grid(n_neighbors=(3, 5, 9, 15), weights=("uniform", "distance"))),
    Algorithm("svm", "SVM", "支持向量机，能画出弯曲的分界线，适合中小规模数据",
              _grid(C=(1.0, 10.0, 100.0), class_weight=(None, "balanced"))),
    Algorithm("random_forest", "随机森林", "让很多棵决策树投票，稳定，不容易受个别数据影响",
              _grid(min_samples_leaf=(1, 3), class_weight=(None, "balanced"))),
    Algorithm("gbdt", "梯度提升树", "一棵接一棵地修正前面的误差，常常比较准",
              _grid(max_depth=(2, 3), learning_rate=(0.03, 0.1))),
    Algorithm("mlp", "两层神经网络", "两层隐藏层的小型神经网络，能拟合复杂的交互关系，数据越多越容易发挥作用",
              _grid(hidden_layer_sizes=((32, 16), (64, 32)), alpha=(0.1, 1.0), solver=("lbfgs", "adam"))),
]

BASELINE = Algorithm("baseline", "基线", "不用任何算法，直接猜中位数或最常见的类别", ({},))

# scikit-learn 类名和中文名也能用来指定算法
ALIASES = {
    "ridge": "ridge", "logisticregression": "logistic", "plsregression": "pls",
    "gaussianprocessregressor": "gpr", "randomforest": "random_forest", "rf": "random_forest",
    "gradientboosting": "gbdt", "decisiontree": "tree", "kneighbors": "knn", "svr": "svm", "svc": "svm",
    "支持向量机": "svm", "nn": "mlp", "neuralnetwork": "mlp", "neural_network": "mlp", "多层感知机": "mlp",
    "神经网络": "mlp", "两层神经网络": "mlp",
}


def grid(algo, p):
    """这个数据实际要试的参数组合。神经网络在大数据上去掉 lbfgs，它太慢。"""
    if algo.name != "mlp" or len(p.y) <= LBFGS_MAX_ROWS:
        return algo.params
    return tuple(c for c in algo.params if c["solver"] == "adam")


def available(task):
    return REGRESSION if task == "regression" else CLASSIFICATION


def _resolve(name):
    key = name.strip().lower()
    everything = {a.name: a for a in REGRESSION + CLASSIFICATION}
    if key in everything:
        return key
    for a in everything.values():
        if name.strip() == a.label:
            return a.name
    stem = key.replace("regressor", "").replace("classifier", "") if key not in ALIASES else key
    if stem in ALIASES:
        return ALIASES[stem]
    if stem in everything:
        return stem
    raise invalid(f"不认识的算法“{name}”。可用的有：{'、'.join(f'{a.name}（{a.label}）' for a in everything.values())}。")


def choose(task, wanted):
    """返回要跑的算法和提示。"""
    names = [n for item in wanted for n in item.split(",") if n.strip()]
    pool = available(task)
    if not names or [n.lower() for n in names] == ["auto"]:
        return [a for a in pool if a.name in DEFAULT[task]], []
    if [n.lower() for n in names] == ["all"]:
        return list(pool), []
    names = list(dict.fromkeys(_resolve(n) for n in names if n.lower() != "auto"))
    chosen = [a for a in pool if a.name in names]
    unfit = [a.label for a in {**{a.name: a for a in CLASSIFICATION}, **{a.name: a for a in REGRESSION}}.values()
             if a.name in names and a.name not in {c.name for c in chosen}]
    kind = "数值" if task == "regression" else "类别"
    if not chosen:
        raise invalid(f"指定的算法（{'、'.join(unfit)}）不能用来预测{kind}。"
                      f"可用的有：{'、'.join(f'{a.name}（{a.label}）' for a in pool)}。")
    return chosen, [f"{'、'.join(unfit)}不能用来预测{kind}，已跳过。"] if unfit else []


def encoded_width(p):
    """编码后大约有多少列输入。"""
    return len(p.numeric) + sum(min(p.X[c].nunique(), MAX_CATEGORIES) for c in p.categorical)


def skip_reason(name, p):
    n = len(p.y)
    if name == "gpr" and n > GPR_MAX_ROWS:
        return f"数据有 {n} 行，超过 {GPR_MAX_ROWS} 行时计算太慢"
    if name == "svm" and n > SVM_MAX_ROWS:
        return f"数据有 {n} 行，超过 {SVM_MAX_ROWS} 行时计算太慢"
    if name == "pls" and encoded_width(p) < 2:
        return "输入不足 2 列，用不上"
    return None


def _preprocess(p):
    """填补、标准化、编码都放进管道，每一折只用训练部分计算。"""
    steps = []
    if p.numeric:
        steps.append(("num", Pipeline([
            ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler())]), p.numeric))
    if p.categorical:
        steps.append(("cat", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="（缺失）")),
            ("code", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=MAX_CATEGORIES,
                                   sparse_output=False))]), p.categorical))
    return ColumnTransformer(steps)


def _mlp_options(params, n):
    """行数多时让 adam 自己提前停止，不然 1000 轮太慢。"""
    options = dict(params)
    if options["solver"] == "adam" and n > LBFGS_MAX_ROWS:
        options.update(early_stopping=True, n_iter_no_change=10)
    return options


def _scaled_target(model):
    """这些算法对目标的量级敏感，先标准化目标再还原。"""
    return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())


def _estimator(name, task, params, seed, n):
    if name == "baseline":
        return (DummyRegressor(strategy="median") if task == "regression"
                else DummyClassifier(strategy="most_frequent"))
    if task == "regression":
        if name == "gpr":
            shape = Matern(nu=1.5) if params["kernel"] == "matern" else RBF()
            kernel = ConstantKernel(1.0) * shape + WhiteKernel(0.1)
            return GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed)
        return {
            "ridge": lambda: Ridge(**params),
            "pls": lambda: PLSRegression(**params),
            "tree": lambda: DecisionTreeRegressor(random_state=seed, **params),
            "knn": lambda: KNeighborsRegressor(**params),
            "svm": lambda: _scaled_target(SVR(**params)),
            "random_forest": lambda: RandomForestRegressor(n_estimators=200, random_state=seed, **params),
            "gbdt": lambda: GradientBoostingRegressor(n_estimators=200, subsample=0.8, random_state=seed, **params),
            "mlp": lambda: _scaled_target(MLPRegressor(max_iter=1000, random_state=seed, **_mlp_options(params, n))),
        }[name]()
    return {
        "logistic": lambda: LogisticRegression(max_iter=2000, **params),
        "tree": lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=seed, **params),
        "knn": lambda: KNeighborsClassifier(**params),
        "svm": lambda: SVC(random_state=seed, **params),
        "random_forest": lambda: RandomForestClassifier(n_estimators=200, random_state=seed, **params),
        "gbdt": lambda: GradientBoostingClassifier(n_estimators=100, subsample=0.8, random_state=seed, **params),
        "mlp": lambda: MLPClassifier(max_iter=1000, random_state=seed, **_mlp_options(params, n)),
    }[name]()


def build(name, p, params, seed):
    """预处理和算法装在一起，保存和预测时不会漏掉任何一步。"""
    return Pipeline([("prepare", _preprocess(p)), ("model", _estimator(name, p.task, params, seed, len(p.y)))])


def describe_params(params):
    return "，".join(f"{k}={v}" for k, v in params.items()) or "无"


def at_edge(algo, params, tried=None):
    """选中的参数落在可选范围的边上时，成绩可能还没到头。只看至少有 3 个数值可选的参数。"""
    found = []
    for key, value in params.items():
        choices = {p[key] for p in (tried or algo.params)}
        if all(isinstance(v, (int, float)) for v in choices) and len(choices) >= 3 and value in (min(choices), max(choices)):
            found.append(f"{key}={value}")
    return found
