"""一键训练：检查 → 在 train 内调参并定下推荐模型 → 所有模型预测同一份 test → 比较 → 用全部数据重新训练 → 报告。"""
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

import calibrate
import evaluate
import guards
import models
import report
import reuse
import validation
from contract import Stop, ask, invalid, short
from data_overview import sha256

PACKAGES = ["scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl", "openpyxl", "Jinja2"]


def log(text):
    print(f"[{datetime.now():%H:%M:%S}] {text}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- 只用 train 的部分

def fit_and_score(name, p, y, params, seed, train, test):
    """训练一折，返回损失和预测。单个参数失败不影响其他参数。"""
    guess = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = models.build(name, p, params, seed).fit(p.X.iloc[train], y[train])
            guess = np.ravel(model.predict(p.X.iloc[test]))
            value = evaluate.loss(y[test], guess, p.task)
            error = None if np.isfinite(value) else "预测结果不是有效数值"
        except Exception as exc:  # 任何算法错误都记录下来，继续跑其他算法
            value, error = np.nan, f"{type(exc).__name__}: {exc}"
    unsettled = any("converge" in str(w.message).lower() for w in caught)
    return (value if error is None else np.nan), error, unsettled, guess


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


def tune(algo, p, folds, seed, runner, deadline):
    """返回最好的参数、它在各折的损失和预测。中途超时返回 None。"""
    tried = models.grid(algo, p)
    table = np.full((len(tried), len(folds)), np.nan)
    rough = np.zeros((len(tried), len(folds)))   # 这一折有没有在迭代上限内收敛
    errors, guesses = [], {}
    for j, (fit, check) in enumerate(folds):
        if deadline is not None and time.monotonic() > deadline:
            return None
        for i, (value, error, flag, guess) in enumerate(
                runner([(algo.name, p, p.y, params, seed, fit, check) for params in tried])):
            table[i, j], guesses[i, j], rough[i, j] = value, guess, flag
            if error:
                errors.append(error)
    if np.isnan(table).any(axis=1).all():
        raise RuntimeError(errors[0] if errors else "没有得到有效结果")
    i = int(np.argmin(np.where(np.isnan(table).any(axis=1), np.inf, np.nan_to_num(table).mean(axis=1))))
    return {"params": tried[i], "tried": tried, "folds": table[i], "unsettled": float(rough[i].mean()),
            "held": np.concatenate([guesses[i, j] for j in range(len(folds))])}


def fit_all(algorithms, p, folds, args, folder):
    """为每个候选模型调参，再用全部 train 重新训练并保存。p 只含 train 的行。

    held 是各模型在交叉验证中对没见过的行的预测，按折的先后排列。
    """
    runner = Runner(args.jobs)
    deadline = time.monotonic() + args.time_budget
    board, files, held = [], {}, {}
    for algo in [*algorithms, models.BASELINE]:
        entry = {"name": algo.name, "label": algo.label, "plain": algo.plain, "status": "完成",
                 "note": "", "seconds": 0.0, "loss": None, "std": None, "params": {}, "edge": []}
        board.append(entry)
        base = algo.name == "baseline"
        if base:
            entry["label"] = "猜中位数" if p.task == "regression" else "总猜最常见的类别"
        reason = models.skip_reason(algo.name, p)
        if reason:
            entry.update(status="跳过", note=reason)
            continue
        if files and not base and time.monotonic() > deadline:
            entry.update(status="超时", note=f"训练时间达到上限 {args.time_budget:g} 秒，没有开始")
            continue
        if not base:
            log(f"正在训练 {algo.label} …")
        start = time.monotonic()
        try:
            # 至少让第一个模型跑完，保证总有结果
            result = tune(algo, p, folds, args.seed, runner, deadline if files and not base else None)
            if result is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = models.build(algo.name, p, result["params"], args.seed).fit(p.X, p.y)
                file = folder / f"{algo.name}.joblib"
                joblib.dump(model, file, compress=3)  # 大数据上的随机森林不压缩会有几百 MB
        except Exception as exc:
            entry.update(status="失败", note=str(exc)[:300], seconds=time.monotonic() - start)
            continue
        entry["seconds"] = time.monotonic() - start
        if result is None:
            entry.update(status="超时", note=f"训练时间达到上限 {args.time_budget:g} 秒，没有跑完")
            continue
        files[algo.name], held[algo.name] = file, result["held"]
        entry.update(loss=float(result["folds"].mean()), std=float(result["folds"].std(ddof=1)) if len(folds) > 1 else 0.0,
                     params=result["params"], edge=models.at_edge(algo, result["params"], result["tried"]))
        if result["unsettled"] > 0.2:
            entry["note"] = "部分训练没有完全收敛，成绩可能不稳定"
    done = [e for e in board if e["status"] == "完成" and e["name"] != "baseline"]
    if not done:
        raise Stop("error", f"没有模型成功完成训练。{'；'.join(e['label'] + '：' + e['note'] for e in board if e['note'])}")
    if "baseline" not in files:
        raise Stop("error", f"基线训练失败：{board[-1]['note']}")
    return board, files, held, min(done, key=lambda e: e["loss"])


# ---------------------------------------------------------------- 保存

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
        if skill == prep or skill in prep.parents or prep in skill.parents:
            raise invalid("整理目录不能和 Skill 安装目录重叠，请在自己的工作目录单独建一个，如 prep/tensile。")
    raw = []
    for given in map(Path, args.raw):
        if not given.exists():
            raise invalid(f"找不到原始数据：{given}")
        raw += sorted(f for f in given.rglob("*") if f.is_file()) if given.is_dir() else [given]
    return output, prep, raw


def same_kind_before(p, args, prep):
    """认出原始数据的特征，并和这个整理目录上次训练时核对。返回 (特征, 没认出的原因, 是否沿用)。"""
    seen, why = None, "训练时要同时给出 --raw 和 --prep-dir，下次才能沿用整理代码"
    if args.raw and prep:
        try:
            seen = reuse.scan(args.raw, prep)
        except Exception as exc:  # 只影响下次能否认出同类数据，不影响这次训练
            why = f"读取原始文件时出错：{exc}"
            log(why)
    odd = reuse.check_raw(prep, seen, args) if seen else {}
    if odd:
        raise ask(f"原始数据中有 {len(odd)} 列的数值大小和以前的同类数据差很多，可能换了单位：{'、'.join(odd)}。请先问用户。",
                  *[reuse.ask_scale(c, text) for c, text in odd.items()])
    old = reuse.load(prep) if prep else None
    if old:
        reuse.check(old, p, args)
    return seen, why, reuse.describe(old, seen, prep)


def fingerprint(*columns):
    """一组行的指纹，与行的先后无关。"""
    lines = sorted("\x1f".join(map(str, row)) for row in zip(*columns))
    return hashlib.sha256("\x1e".join(lines).encode("utf-8")).hexdigest()


def earlier_runs(output, target, data, test):
    """同一结果目录里，同一份数据以前用过几次这份 test，以及用过几次别的划分。"""
    same = other = 0
    for path in output.glob("*/reproduce/run.json"):
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        mark = old.get("split") or {}
        if old.get("status") == "completed" and mark.get("target") == target and mark.get("data_sha256") == data:
            same += mark.get("test_sha256") == test
            other += mark.get("test_sha256") != test
    return same, other


def feature_ranges(p):
    """已有数据的范围，预测时用来提示超出范围的样品。"""
    rows = []
    for c in p.X.columns:
        col = p.X[c]
        info = {"name": c, "missing_in_training": int(col.isna().sum())}
        if c in p.numeric:
            size = col.abs()[col.abs() > 0]  # 元素含量常有很多 0，量级只看不为 0 的
            info.update(kind="numeric", min=float(col.min()), max=float(col.max()),
                        smallest=float(size.min()) if len(size) else 0.0, typical=float(size.median()) if len(size) else 0.0,
                        largest=float(size.max()) if len(size) else 0.0)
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
    output, prep, raw = check_locations(args, skill_dir)
    log("检查数据 …")
    p = guards.build_problem(args)
    if args.high is not None and (p.task != "regression" or not np.isfinite(args.high)):
        raise invalid("--high 只用于数值预测，而且必须是一个数。")
    algorithms, hints = models.choose(p.task, args.models)
    p.notes.extend(hints)
    seen, why, reused = same_kind_before(p, args, prep)
    train = p.part(~p.test)
    folds = validation.train_folds(train, args.seed)
    split = {**validation.describe(p), "target": p.target, "data_sha256": fingerprint(p.row_id, p.y),
             "test_sha256": fingerprint(p.row_id[p.test], p.y[p.test]), "folds": len(folds)}
    split["used_before"], split["other_splits"] = earlier_runs(output, p.target, split["data_sha256"], split["test_sha256"])
    if split["used_before"]:
        p.notes.append(f"这份 test 是第 {split['used_before'] + 1} 次使用。如果看过之前的成绩后改过特征或参数，这次的成绩会偏好。")
    if split["other_splits"]:
        p.alerts.append(f"同一份数据之前用另一种 train/test 划分跑过 {split['other_splits']} 次。反复换划分再挑好看的成绩，结果不可信。")
    log(f"train {split['train']['rows']} 行，test {split['test']['rows']} 行，{p.X.shape[1]} 列输入。")

    run_id = f"{started:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    folder = output / run_id
    try:
        (folder / "models").mkdir(parents=True)
        (folder / "reproduce").mkdir()
    except OSError as exc:
        raise invalid(f"无法在 {output} 写入结果：{exc.strerror or exc}。请用 --output-dir 指定可写的目录。")
    place = {"run_id": run_id, "output_dir": str(folder)}
    record = {
        "run_id": run_id, "status": "running", "started": started.isoformat(timespec="seconds"),
        "command": ["run.py", *argv], "options": vars(args), "seed": args.seed,
        "data": {"path": str(Path(args.data).resolve()), "sha256": sha256(args.data)},
        "raw": [{"path": str(r.resolve()), "sha256": sha256(r)} for r in raw], "reused_prep": reused,
        "python": platform.python_version(), "platform": platform.platform(), "packages": versions(),
        "split": split,
    }
    write_json(folder / "reproduce" / "run.json", record)
    try:
        summary = _train(args, p, train, algorithms, folds, split, folder, prep, run_id)
    except Exception as exc:
        exc.run = place  # 让入口仍能告诉用户结果目录在哪里
        record.update(status="error", error=str(exc))
        write_json(folder / "reproduce" / "run.json", record)
        raise
    record.update(status="completed", seconds=round((datetime.now() - started).total_seconds(), 1))
    write_json(folder / "reproduce" / "run.json", record)
    if seen:
        try:
            reuse.save(prep, args, p, seen, run_id, split["scope"], folder / "report.html")
        except OSError as exc:
            seen, why = None, f"无法写入整理目录：{exc}"
    summary["saved_for_reuse"] = str(prep) if seen else f"没有保存。{why}。"
    log("完成")
    return {"status": "completed", **place, "message": summary.pop("message"), "questions": [], "summary": summary}


def _train(args, p, train, algorithms, folds, split, folder, prep, run_id):
    board, files, held, best = fit_all(algorithms, train, folds, args, folder / "models")
    recommended = best["name"]
    write_json(folder / "selection.json", {
        "note": "在预测 test 之前写入，之后没有改动。", "written": datetime.now().isoformat(timespec="milliseconds"),
        "recommended": recommended, "reason": f"train 内 {len(folds)} 折交叉验证的误差最低",
        "train_rows": len(train.y), "train_rows_sha256": fingerprint(train.row_id, train.y),
        "models": {e["name"]: {"params": e["params"], "cv_loss": e["loss"], "cv_std": e["std"],
                               "file": files[e["name"]].name, "sha256": sha256(files[e["name"]])}
                   for e in board if e["name"] in files}})
    _describe_models(folder, train, p, board, recommended, split, run_id)

    # 到这里推荐模型和参数都已定下，下面才第一次用到 test
    log("预测 test …")
    test = p.part(p.test)
    loaded = {name: joblib.load(file) for name, file in files.items()}
    predictions = {name: np.ravel(model.predict(test.X)) for name, model in loaded.items()}
    if p.task == "classification":
        predictions = {name: v.astype(str) for name, v in predictions.items()}
    facts = _compare(args, p, train, test, board, predictions, recommended, split, run_id)

    log("分析重要因素 …")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        facts["importance"] = evaluate.importance(loaded[recommended], test, args.seed)
        facts["effects"] = evaluate.effects(loaded[recommended], train, facts["importance"], args.seed)
    main = next(m for m in facts["models"] if m["name"] == recommended)
    warning = evaluate.too_good(main["test"], facts["importance"], p.close, p.confirmed, p.task)
    if warning:
        facts["alerts"].insert(0, warning.format(target=p.target))

    table = _records(test, facts, predictions)
    write_csv(folder / "test_predictions.csv", table)
    fold_of = np.zeros(len(p.y), dtype=int)
    for i, (_, check) in enumerate(folds):
        fold_of[np.flatnonzero(~p.test)[check]] = i + 1
    write_csv(folder / "splits.csv", pd.DataFrame({
        "row_id": p.row_id, p.block_name if p.block_name not in ("row_id", "split") else "样品": p.block_labels,
        "split": np.where(p.test, "test", "train"), "train 内的折": fold_of}))
    score = "cv_mae" if p.task == "regression" else "cv_macro_f1"
    write_csv(folder / "leaderboard.csv", pd.DataFrame([{
        "algorithm": e["name"], "algorithm_label": e["label"], "status": e["status"], "recommended": e["name"] == recommended,
        score: e["loss"] if p.task == "regression" or e["loss"] is None else 1 - e["loss"], "cv_std": e["std"],
        "params": models.describe_params(e["params"]), "seconds": round(e["seconds"], 2), "note": e["note"]} for e in board]))
    lock = [f"# Python {platform.python_version()}"] + [f"{k}=={v}" for k, v in versions().items()]
    (folder / "reproduce" / "requirements.lock").write_text("\n".join(lock) + "\n", encoding="utf-8")
    if prep:
        shutil.copytree(prep, folder / "reproduce" / "prep", ignore=shutil.ignore_patterns("__pycache__"))

    log("用全部数据重新训练，供预测新样品使用 …")
    facts["final"] = fit_final(args, p, board, facts, folds, held, predictions, folder)

    log("生成报告 …")
    facts["conclusion"] = report.conclusion(facts)
    write_json(folder / "comparison.json", facts)
    report.write(folder, facts, test, train, predictions, args, prep)
    j, by_label = facts["judgement"], {m["name"]: m["label"] for m in facts["models"]}
    if facts["high"]:
        facts["high"] = {k: v for k, v in facts["high"].items() if k != "models"} | {
            "models": {by_label[n]: {k: r[k] for k in ("state", "bias", "under", "claimed_bias", "claimed_right")}
                       for n, r in facts["high"]["models"].items() if n != "baseline"}}
    if facts["by_source"]:
        for side in ("seen", "fresh"):
            old = facts["by_source"][side]["errors"]
            facts["by_source"][side]["errors"] = old and {by_label[n]: e for n, e in old.items()}
    return short({
        "message": facts["conclusion"]["text"], "judgement": j["kind"], "recommended": main["label"], "scope": split["scope"],
        "models": [{"name": m["label"], **{k: v for k, v in m["test"].items() if not isinstance(v, (list, dict))},
                    "gap_to_recommended": j["rivals"].get(m["name"])} for m in facts["models"]],
        "high": facts["high"], "weak_spots": facts["weak"]["found"], "by_source": facts["by_source"],
        "split": {k: split[k] for k in ("train", "test", "used_before", "other_splits")},
        "unfinished": [{"algorithm": e["label"], "status": e["status"], "reason": e["note"]} for e in board if e["status"] != "完成"],
        "dropped_columns": p.dropped, "notes": facts["alerts"] + facts["notes"],
        "report": str(folder / "report.html"), "report_md": str(folder / "report.md"),
        "next": f"预测新样品：run.py predict --run {folder.as_posix()} --data 新样品.csv", "predictions": str(folder / "test_predictions.csv"), "models_dir": str(folder / "models"),
    })


def _describe_models(folder, train, p, board, recommended, split, run_id):
    write_json(folder / "models" / "manifest.json", {
        "run_id": run_id, "created": datetime.now().isoformat(timespec="seconds"), "recommended": recommended,
        "note": "models 里的模型都只用 train 训练，可以重新算出报告中的成绩。预测新样品用 final 里的，见 final/final.json。",
        "models": [{"name": e["name"], "label": e["label"], "file": f"{e['name']}.joblib", "params": e["params"],
                    "sha256": sha256(folder / "models" / f"{e['name']}.joblib")} for e in board if e["loss"] is not None],
        "task": p.task, "target": p.target, "unit": p.unit,
        "classes": sorted(np.unique(train.y).tolist()) if p.task == "classification" else None,
        "inputs": list(train.X.columns), "training_rows": len(train.y), "scope": split["scope"],
        "python": platform.python_version(), "packages": versions()})


# ---------------------------------------------------------------- 供预测新样品使用的模型

def fit_final(args, p, board, facts, folds, held, predictions, folder):
    """成绩已经算完，用同样的算法和参数、全部数据重新训练，预测新样品时用。同时存下估计误差范围所需的旧预测。"""
    place = folder / "models" / "final"
    place.mkdir()
    train_rows, test_rows = np.flatnonzero(~p.test), np.flatnonzero(p.test)
    rows = np.concatenate([*(train_rows[check] for _, check in folds), test_rows])
    seen = pd.DataFrame({"row_id": p.row_id[rows], "分组": p.block_labels[rows], "来自": np.where(p.test[rows], "test", "交叉验证"),
                         "实测值": p.y[rows]})
    kept, started, order = [], time.monotonic(), [m["name"] for m in facts["models"] if m["name"] != "baseline"]
    entries = {e["name"]: e for e in board}
    for name in sorted(order, key=lambda n: n != facts["recommended"]):
        if kept and time.monotonic() - started > args.time_budget:
            log(f"{entries[name]['label']}没有用全部数据重新训练：已达到时间上限")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = models.build(name, p, entries[name]["params"], args.seed).fit(p.X, p.y)
        joblib.dump(model, place / f"{name}.joblib", compress=3)
        old = np.concatenate([held[name], predictions[name]])
        seen[entries[name]["label"]] = old.astype(str) if p.task == "classification" else old
        kept.append({"name": name, "label": entries[name]["label"], "file": f"{name}.joblib", "params": entries[name]["params"],
                     "sha256": sha256(place / f"{name}.joblib"), "check": np.ravel(model.predict(p.X.head(20))).tolist()})
        if name == facts["recommended"]:
            prepared = model.named_steps["prepare"].transform(p.X)
    write_csv(place / "seen.csv", seen)
    known = pd.DataFrame({"row_id": p.row_id, "分组": p.block_labels, "实测值": p.y})
    known.to_csv(place / "known.csv", index=False, encoding="utf-8-sig")
    p.X.to_csv(place / "inputs.csv", index=False, encoding="utf-8-sig")
    info = {
        "note": "用全部数据（train 和 test）重新训练，只用来预测新样品。报告中的成绩来自只用 train 训练的模型。",
        "recommended": facts["recommended"], "task": p.task, "target": p.target, "unit": p.unit, "rows": len(p.y), "blocks": p.n_blocks,
        "block_name": p.block_name, "group": args.group, "id": args.id, "source": args.source, "time": args.time,
        "not_inputs": sorted({*args.exclude, args.split}), "models": kept, "features": feature_ranges(p),
        "usual_distance": calibrate.usual_distance(prepared, p.blocks, args.seed),
        "nonnegative": bool(p.task == "regression" and p.y.min() >= 0),
        "files": {f: sha256(place / f) for f in ("seen.csv", "known.csv", "inputs.csv")}, "level": calibrate.LEVEL}
    if p.task == "regression":
        info.update(low=float(p.y.min()), high=float(p.y.max()))
        # 只用交叉验证的误差估计范围，看 test 有多少落在里面，检验这个范围可不可信
        main = facts["recommended"]
        low, high = calibrate.spans(predictions[main], held[main], p.y[rows][:len(held[main])])
        info["test_covered"], info["test_width"] = calibrate.covered(p.y[p.test], low, high), float(np.median(high - low))
    write_json(place / "final.json", info)
    return {k: info[k] for k in ("rows", "blocks", "level")} | {
        "models": [m["label"] for m in kept], "test_covered": info.get("test_covered"), "test_width": info.get("test_width")}


def _compare(args, p, train, test, board, predictions, recommended, split, run_id):
    """所有数字都由同一份 test 的预测算出。"""
    y, base = test.y, predictions["baseline"]
    regression = p.task == "regression"
    # 按时间划分又没有分组时，相邻的数据往往相似，按时间段抽样才不会低估波动
    resampler = evaluate.Resampler(test.blocks, args.seed, test.time if not p.group_name else None)
    drawn = {n: resampler.loss(y, v, p.task) for n, v in predictions.items()}
    losses = {n: evaluate.loss(y, v, p.task) for n, v in predictions.items()}
    names = sorted((n for n in predictions if n != "baseline"), key=losses.get)
    versus = {n: evaluate.versus_baseline(y, predictions[n], base, test.units, test.blocks, p.task, args.seed) for n in names}
    judgement = evaluate.judge({n: losses[n] for n in names}, drawn, recommended,
                               versus[recommended]["verdict"] == "clear", split["exploratory"])
    info = {e["name"]: e for e in board}
    rows = [{"name": n, "label": info[n]["label"], "plain": info[n]["plain"], "recommended": n == recommended,
             "params": info[n]["params"], "edge": info[n]["edge"], "cv": info[n]["loss"], "cv_std": info[n]["std"],
             "loss": losses[n], "range": evaluate.span(drawn[n]), "test": evaluate.metrics(y, predictions[n], p.task),
             "impossible": int((predictions[n] < 0).sum()) if regression and train.y.min() >= 0 else 0,
             "versus_baseline": versus.get(n)} for n in [*names, "baseline"]]
    errors = {n: np.abs(v - y) if regression else (v != y).astype(float) for n, v in predictions.items()}
    high, weak = None, ([], 0)
    if regression:
        threshold = args.high if args.high is not None else float(np.quantile(train.y, evaluate.HIGH_SHARE))
        high = {"given": args.high is not None, "word": "高强度" if "强度" in p.target else "高值",
                **evaluate.high_values(y, predictions, test.blocks, threshold, resampler)}
        weak = evaluate.weak_spots(test, train, errors[recommended], resampler)
    return {
        "run_id": run_id, "task": p.task, "target": p.target, "unit": p.unit, "split": split, "models": rows,
        "recommended": recommended, "judgement": judgement, "high": high,
        "weak": {"found": weak[0], "checked": weak[1]}, "by_source": evaluate.by_source(test, train, errors),
        "features": list(p.X.columns), "dropped": p.dropped, "notes": list(p.notes), "alerts": list(p.alerts),
        "skipped": [{"label": e["label"], "status": e["status"], "note": e["note"]} for e in board if e["status"] != "完成"],
        "unsettled": [e["label"] for e in board if e["status"] == "完成" and e["note"]]}


def _records(test, facts, predictions):
    """逐条导出：来源、实测值、各模型的预测值和误差，最后附上输入。误差为负表示低估。"""
    columns = {"row_id": test.row_id}
    if test.group_name:
        columns[test.group_name] = test.block_labels
    if test.source_name:
        columns[test.source_name] = test.source
    columns["实测值"] = test.y
    if facts["high"]:
        columns[f"是否{facts['high']['word']}"] = np.where(test.y >= facts["high"]["threshold"], "是", "否")
    for m in facts["models"]:
        v = predictions[m["name"]]
        if facts["task"] == "regression":  # 六位有效数字，方便在 Excel 里看
            v = np.array([float(f"{x:.6g}") for x in v])
        columns[f"{m['label']} 预测值"] = v
        if facts["task"] == "regression":
            columns[f"{m['label']} 误差"] = v - test.y
        else:
            columns[f"{m['label']} 是否正确"] = np.where(v == test.y, "是", "否")
    for c in test.X.columns:
        columns[c if c not in columns else f"{c}（输入）"] = test.X[c].to_numpy()
    return pd.DataFrame(columns)
