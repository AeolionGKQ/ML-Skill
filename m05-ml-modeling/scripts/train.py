"""一键训练：检查 → 划分 → 比较算法 → 检验 → 保存 → 报告。"""
import hashlib
import json
import os
import platform
import secrets
import shutil
import sys
import time
import warnings
from datetime import datetime
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import evaluate
import guards
import models
import report
import validation
from contract import Stop, invalid

PACKAGES = ["scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl", "openpyxl", "Jinja2"]


def log(text):
    print(f"[{datetime.now():%H:%M:%S}] {text}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- 比较算法

def fit_and_score(name, p, y, params, seed, train, test):
    """训练一折并返回损失。单个参数失败不影响其他参数。"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = models.build(name, p, params, seed).fit(p.X.iloc[train], y[train])
            value = evaluate.loss(y[test], np.ravel(model.predict(p.X.iloc[test])), p.task)
            error = None if np.isfinite(value) else "预测结果不是有效数值"
        except Exception as exc:  # 任何算法错误都记录下来，继续跑其他算法
            value, error = np.nan, f"{type(exc).__name__}: {exc}"
    unsettled = any("converge" in str(w.message).lower() for w in caught)
    return (value if error is None else np.nan), error, unsettled


class Runner:
    """并行执行。环境不允许开子进程时自动改为逐个执行。"""

    def __init__(self, jobs):
        self.jobs = jobs if jobs > 0 else max(1, min(8, (os.cpu_count() or 2) - 1))

    def __call__(self, tasks):
        if self.jobs > 1:
            try:
                with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
                    # 隔离模式（python -I）会忽略环境变量，所以在每个进程启动时再关一次缓存
                    quiet = dict(initializer=setattr, initargs=(sys, "dont_write_bytecode", True))
                    return joblib.Parallel(n_jobs=self.jobs, **quiet)(joblib.delayed(fit_and_score)(*t) for t in tasks)
            except (OSError, RuntimeError, ImportError) as exc:
                log(f"无法并行，改为逐个执行：{exc}")
                self.jobs = 1
        return [fit_and_score(*t) for t in tasks]


def _stages(plan):
    """需要选算法的各个阶段，以及每个阶段用的折。"""
    stages = {f"inner{i}": folds for i, folds in enumerate(plan.inner or [])}
    if plan.final is not None:
        stages["final"] = plan.final
    return stages


def score_algorithm(algo, p, y, plan, seed, runner, deadline):
    """返回 {阶段: 参数 × 折 的损失}。中途超时返回 None。"""
    grid = [algo.params[algo.default]] if plan.kind == "exploratory" else list(algo.params)
    scores, errors, unsettled, runs = {}, [], 0, 0
    for stage, folds in _stages(plan).items():
        table = np.full((len(grid), len(folds)), np.nan)
        for j, (train, test) in enumerate(folds):
            if deadline is not None and time.monotonic() > deadline:
                return None
            for i, (value, error, flag) in enumerate(
                    runner([(algo.name, p, y, params, seed, train, test) for params in grid])):
                table[i, j] = value
                unsettled += flag
                runs += 1
                if error:
                    errors.append(error)
        if np.isnan(table).any(axis=1).all():
            raise RuntimeError(errors[0] if errors else "没有得到有效结果")
        scores[stage] = table
    return {"grid": grid, "scores": scores, "unsettled": unsettled / max(runs, 1)}


def best_params(result, stage):
    table = result["scores"][stage]
    means = np.where(np.isnan(table).any(axis=1), np.inf, np.nan_to_num(table).mean(axis=1))
    i = int(np.argmin(means))
    return i, table[i]


def select(results, stage):
    """先找平均损失最小的，再在差距不超过一个标准误的算法中选最简单的。"""
    picked = {name: best_params(r, stage) for name, r in results.items()}
    best = min(picked, key=lambda n: picked[n][1].mean())
    for name in results:  # 字典顺序就是从简单到复杂
        gap = picked[name][1] - picked[best][1]
        if gap.mean() <= (gap.std(ddof=1) / np.sqrt(len(gap)) if len(gap) > 1 else 0):
            return name, picked[name][0], best
    return best, picked[best][0], best


def compare_algorithms(algorithms, p, y, plan, args):
    runner = Runner(args.jobs)
    deadline = time.monotonic() + args.time_budget
    results, board = {}, []
    for algo in algorithms:
        entry = {"name": algo.name, "label": algo.label, "plain": algo.plain, "status": "完成",
                 "note": "", "seconds": 0.0, "loss": None, "std": None, "params": ""}
        board.append(entry)
        reason = models.skip_reason(algo.name, p)
        if reason:
            entry.update(status="跳过", note=reason)
            continue
        if results and time.monotonic() > deadline:
            entry.update(status="超时", note=f"训练时间达到上限 {args.time_budget:g} 秒，没有开始")
            continue
        log(f"正在训练 {algo.label} …")
        start = time.monotonic()
        try:
            # 至少让第一个算法跑完，保证总有结果
            result = score_algorithm(algo, p, y, plan, args.seed, runner, deadline if results else None)
        except Exception as exc:
            entry.update(status="失败", note=str(exc)[:300], seconds=time.monotonic() - start)
            continue
        entry["seconds"] = time.monotonic() - start
        if result is None:
            entry.update(status="超时", note=f"训练时间达到上限 {args.time_budget:g} 秒，没有跑完")
            continue
        results[algo.name] = result
        stage = "final" if plan.final is not None else "inner0"
        i, folds = best_params(result, stage)
        entry.update(loss=float(folds.mean()), std=float(folds.std(ddof=1)) if len(folds) > 1 else 0.0,
                     params=models.describe_params(result["grid"][i]))
        if result["unsettled"] > 0.2:
            entry["note"] = "部分训练没有完全收敛，成绩可能不稳定"
    if not results:
        details = "；".join(f"{e['label']}：{e['note']}" for e in board)
        raise Stop("error", f"没有算法成功完成训练。{details}")
    return results, board


# ---------------------------------------------------------------- 最终检验

def final_check(results, p, y, plan, seed):
    """每一折用该折内选出的算法，在没参与选算法的数据上算成绩。"""
    stage_final = "final" if plan.final is not None else "inner0"
    winner = select(results, stage_final)
    predictions = np.empty(len(y), dtype=y.dtype if p.task == "regression" else object)
    baseline = predictions.copy()
    fold_of = np.full(len(y), -1)
    fitted, picks = [], []
    for i, (train, test) in enumerate(plan.outer):
        name, k, _ = winner if plan.inner is None else select(results, f"inner{i}")
        params = results[name]["grid"][k]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = models.build(name, p, params, seed).fit(p.X.iloc[train], y[train])
            dummy = models.build("baseline", p, {}, seed).fit(p.X.iloc[train], y[train])
            predictions[test] = np.ravel(model.predict(p.X.iloc[test]))
            baseline[test] = np.ravel(dummy.predict(p.X.iloc[test]))
        fold_of[test] = i + 1
        fitted.append((model, test))
        picks.append(name)
    return winner, predictions, baseline, fold_of, fitted, picks


# ---------------------------------------------------------------- 保存

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_csv(path, df):
    df.to_csv(path, index=False, encoding="utf-8-sig")  # 带 BOM，Excel 打开中文不乱码


def check_locations(args, skill_dir):
    """结果不能写进 Skill 目录；整理目录要名副其实，避免误拷整个工作区。"""
    output = Path(args.output_dir).resolve()
    skill = Path(skill_dir).resolve()
    if output == skill or skill in output.parents:
        raise invalid("结果目录不能放在 Skill 安装目录里。请在自己的工作目录运行，或用 --output-dir 指定其他位置。")
    prep = None
    if args.prep_dir:
        prep = Path(args.prep_dir).resolve()
        if not prep.is_dir():
            raise invalid(f"找不到整理目录：{args.prep_dir}")
        if prep == output or prep in output.parents:
            raise invalid("整理目录不能包含结果目录，请单独建一个子目录存放整理代码，如 prep/tensile。")
    for raw in args.raw:
        if not Path(raw).is_file():
            raise invalid(f"找不到原始数据文件：{raw}")
    return output, prep


def feature_ranges(p):
    """保存训练数据的范围，以后预测时用来提示超出范围的样品。"""
    rows = []
    for c in p.X.columns:
        col = p.X[c]
        info = {"name": c, "missing_in_training": int(col.isna().sum())}
        if c in p.numeric:
            info.update(kind="numeric", min=float(col.min()), max=float(col.max()))
        else:
            info.update(kind="categorical", categories=sorted(col.dropna().unique().tolist()))
        rows.append(info)
    return rows


def versions():
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def run(args, argv, skill_dir):
    started = datetime.now()
    if not np.isfinite(args.time_budget) or args.time_budget <= 0:
        raise invalid("--time-budget 必须大于 0。")
    if not 0 <= args.seed < 2**32 - 1:
        raise invalid("--seed 必须是非负整数。")
    output, prep = check_locations(args, skill_dir)
    log("检查数据 …")
    p = guards.build_problem(args)
    y = models.as_target(p.y, p.task)
    algorithms, hints = models.choose(p.task, args.models)
    plan = validation.make_plan(p, args.seed)
    p.notes.extend(hints)
    log(f"{len(y)} 行，{p.n_samples} 个样品，{p.X.shape[1]} 列输入。检验方式：{plan.title}")

    run_id = f"{started:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    folder = output / run_id
    try:
        (folder / "model").mkdir(parents=True)
        (folder / "reproduce").mkdir()
    except OSError as exc:
        raise invalid(f"无法在 {output} 写入结果：{exc.strerror or exc}。请用 --output-dir 指定可写的目录。")
    place = {"run_id": run_id, "output_dir": str(folder)}
    record = {
        "run_id": run_id, "status": "running", "started": started.isoformat(timespec="seconds"),
        "command": ["run.py", *argv], "options": vars(args), "seed": args.seed,
        "data": {"path": str(Path(args.data).resolve()), "sha256": sha256(args.data)},
        "raw": [{"path": str(Path(r).resolve()), "sha256": sha256(r)} for r in args.raw],
        "python": platform.python_version(), "platform": platform.platform(), "packages": versions(),
    }
    write_json(folder / "reproduce" / "run.json", record)
    try:
        summary = _train(args, p, y, algorithms, plan, folder, prep, run_id)
    except Exception as exc:
        exc.run = place  # 让入口仍能告诉用户结果目录在哪里
        record.update(status="error", error=str(exc))
        write_json(folder / "reproduce" / "run.json", record)
        raise
    record.update(status="completed", seconds=round((datetime.now() - started).total_seconds(), 1))
    write_json(folder / "reproduce" / "run.json", record)
    log("完成")
    return {"status": "completed", **place, "message": summary.pop("message"), "questions": [], "summary": summary}


def _train(args, p, y, algorithms, plan, folder, prep, run_id):
    results, board = compare_algorithms(algorithms, p, y, plan, args)
    log("最终检验 …")
    winner, y_pred, y_base, fold_of, fitted, picks = final_check(results, p, y, plan, args.seed)
    name, k, top = winner
    params = results[name]["grid"][k]
    label = {a.name: a.label for a in algorithms}

    tested = fold_of > 0
    true, pred, base = y[tested], y_pred[tested], y_base[tested]
    if p.task == "regression":
        pred, base = pred.astype(float), base.astype(float)
    else:
        pred, base = pred.astype(str), base.astype(str)
    group_names = p.group_labels[tested].astype(str) if p.groups is not None else None
    blocks = p.groups[tested] if p.groups is not None and len(np.unique(p.groups[tested])) > 1 else p.units[tested]
    comparison = evaluate.compare(true, pred, base, p.units[tested], blocks, p.task, plan.exploratory, args.seed)
    comparison["blocks_kind"] = p.group_name if blocks is not p.units[tested] and p.groups is not None \
        and len(np.unique(p.groups[tested])) > 1 else "样品"

    stage = "final" if plan.final is not None else "inner0"
    stage_folds = plan.final if plan.final is not None else plan.inner[0]
    base_losses = [fit_and_score("baseline", p, y, {}, args.seed, a, b)[0] for a, b in stage_folds]
    board.append({"name": "baseline", "label": models.BASELINE.label, "plain": models.BASELINE.plain,
                  "status": "完成", "note": "", "seconds": 0.0, "loss": float(np.mean(base_losses)),
                  "std": float(np.std(base_losses, ddof=1)), "params": ""})
    board.sort(key=lambda e: (e["loss"] is None, e["loss"] if e["loss"] is not None else 0))
    for e in board:
        e["selected"] = e["name"] == name

    facts = {
        "run_id": run_id, "task": p.task, "target": p.target, "unit": p.unit,
        "rows": len(y), "rows_total": p.rows_total, "rows_without_target": p.rows_without_target,
        "samples": p.n_samples, "features": list(p.X.columns), "dropped": p.dropped, "notes": p.notes, "alerts": p.alerts,
        "validation": {"kind": plan.kind, "title": plan.title, "scope": plan.scope, "exploratory": plan.exploratory,
                       "reasons": plan.reasons, "inner_missing": plan.inner is None,
                       "tested_rows": int(tested.sum()),
                       "tested_samples": len(np.unique(p.units[tested])), "algorithm_per_fold": [label[n] for n in picks]},
        "algorithm": {"name": name, "label": label[name], "params": params,
                      "lowest_error": top, "lowest_error_label": label[top]},
        "final": evaluate.metrics(true, pred, p.task),
        "baseline": evaluate.metrics(true, base, p.task),
        "comparison": comparison,
        "group_name": p.group_name,
        "groups": evaluate.by_group(true, pred, base, group_names, p.task) if group_names is not None else [],
    }
    log("分析重要因素 …")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        facts["importance"] = evaluate.importance(fitted, p, y, args.seed)
    warning = evaluate.too_good(facts["final"], facts["importance"], p.close, p.confirmed, p.task)
    if warning:
        p.alerts.insert(0, warning.format(target=p.target))

    evaluation = pd.DataFrame({"row_id": p.row_id[tested], "sample": p.sample_labels[tested]})
    if p.groups is not None:
        evaluation["group"] = group_names
    evaluation["fold"], evaluation["actual"] = fold_of[tested], true
    evaluation["predicted"], evaluation["baseline"] = pred, base
    if p.task == "regression":
        evaluation["error"] = pred - true
    else:
        evaluation["correct"] = pred == true
    write_csv(folder / "evaluation.csv", evaluation)

    splits = pd.DataFrame({"row_id": p.row_id, "sample": p.sample_labels, "sample_code": p.units})
    if p.groups is not None:
        splits["group"], splits["group_code"] = p.group_labels, p.groups
    splits["final_test_fold"] = np.where(tested, fold_of, 0)
    chosen_fold = np.zeros(len(y), dtype=int)
    for i, (_, test) in enumerate(stage_folds):
        chosen_fold[test] = i + 1
    splits["selection_fold"] = chosen_fold
    write_csv(folder / "splits.csv", splits)

    columns = {"name": "algorithm", "label": "algorithm_label", "status": "status", "selected": "selected",
               "loss": "cv_mae" if p.task == "regression" else "cv_macro_f1", "std": "cv_std",
               "params": "params", "seconds": "seconds", "note": "note"}
    table = pd.DataFrame(board)[list(columns)].rename(columns=columns)
    if p.task == "classification":
        table["cv_macro_f1"] = 1 - table["cv_macro_f1"]
    write_csv(folder / "leaderboard.csv", table)

    log("保存模型 …")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_model = models.build(name, p, params, args.seed).fit(p.X, y)
    file = folder / "model" / "pipeline.joblib"
    joblib.dump(final_model, file, compress=3)  # 大数据上的随机森林不压缩会有几百 MB
    if not np.array_equal(joblib.load(file).predict(p.X), final_model.predict(p.X)):
        raise RuntimeError("模型保存后重新加载，预测结果不一致")
    packages = versions()
    write_json(folder / "model" / "manifest.json", {
        "model_id": run_id, "created": datetime.now().isoformat(timespec="seconds"), "sha256": sha256(file),
        "algorithm": name, "algorithm_label": label[name], "params": params, "task": p.task,
        "target": p.target, "unit": p.unit,
        "classes": sorted(np.unique(y).tolist()) if p.task == "classification" else None,
        "features": feature_ranges(p), "training_rows": len(y), "training_samples": p.n_samples,
        "score_note": "成绩来自检验过程。保存的模型用全部数据重新训练，没有另外的独立成绩。",
        "scope": plan.scope, "exploratory": plan.exploratory, "verdict": comparison["verdict"],
        "python": platform.python_version(), "packages": packages})
    lock = [f"# Python {platform.python_version()}"] + [f"{k}=={v}" for k, v in packages.items()]
    (folder / "reproduce" / "requirements.lock").write_text("\n".join(lock) + "\n", encoding="utf-8")
    if prep:
        shutil.copytree(prep, folder / "reproduce" / "prep", ignore=shutil.ignore_patterns("__pycache__"))

    log("生成报告 …")
    facts["conclusion"] = report.conclusion(facts)
    write_json(folder / "metrics.json", facts)
    report.write(folder / "report.html", facts, board, evaluation, args)
    finished = [e["label"] for e in board if e["status"] == "完成" and e["name"] != "baseline"]
    return {
        "message": facts["conclusion"]["text"],
        "verdict": comparison["verdict_text"], "algorithm": label[name], "scope": plan.scope,
        "validation": plan.title, "exploratory": plan.exploratory,
        "final": {k: v for k, v in facts["final"].items() if not isinstance(v, (list, dict))},
        "baseline": {k: v for k, v in facts["baseline"].items() if not isinstance(v, (list, dict))},
        "finished": finished,
        "unfinished": [{"algorithm": e["label"], "status": e["status"], "reason": e["note"]}
                       for e in board if e["status"] != "完成"],
        "dropped_columns": p.dropped, "notes": p.alerts + p.notes,
        "report": str(folder / "report.html"), "model": str(folder / "model"),
    }
