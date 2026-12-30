"""预测新样品：核对模型来源 → 读入新样品 → 预测 → 标出要谨慎使用的 → 报告。不重新训练，也不改动模型。"""
import json
import platform
import secrets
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
import report
from contract import ask, invalid, question, short
from data_overview import sha256

SCALE = 5                  # 新数据的典型大小相差这么多倍，而且超出已有范围很多，就怀疑单位不同
SLACK = 0.01               # 超出已有范围不到跨度的 1%，不算超出
RARELY_MISSING = 0.2       # 已有数据中缺失少于这个比例的列，新样品缺了才要提醒
LISTED = 20

FINE, CAREFUL = "可参考", "谨慎"


# ---------------------------------------------------------------- 找到模型并核对

def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _available(root):
    """当前目录里能用来预测的训练结果，最近的排在前面。"""
    found = []
    for path in root.rglob("models/final/final.json") if root.is_dir() else []:
        info, folder = _read_json(path), path.parents[2]
        if info:
            found.append((folder.name, f"{folder.as_posix()}（预测“{info.get('target')}”，{info.get('rows')} 行数据）"))
    return [text for _, text in sorted(found, reverse=True)]


def locate(args):
    """返回训练结果文件夹。模型文件加载时能执行代码，所以默认只用当前目录 runs 里的。"""
    root = Path("runs")
    if not args.run:
        have = _available(root)
        raise invalid("请用 --run 指定用哪次训练的结果来预测。"
                      + ("可用的有：" + "；".join(have[:8]) if have else "当前目录的 runs 里还没有能用来预测的结果，请先训练。"))
    folder = Path(args.run)
    if not folder.is_dir():
        same = [p for p in root.rglob(folder.name) if p.is_dir()] if root.is_dir() else []
        if len(same) != 1:
            have = _available(root)
            raise invalid(f"找不到训练结果：{args.run}。" + ("可用的有：" + "；".join(have[:8]) if have else
                                                   "当前目录的 runs 里还没有训练结果。"))
        folder = same[0]
    if (folder / "report.html").is_file() and not (folder / "models" / "final" / "final.json").is_file():
        raise invalid("这次训练没有保存用于预测的模型，可能是旧版本生成的。请用同一份数据重新训练一次。")
    if not (folder / "models" / "final" / "final.json").is_file():
        raise invalid(f"{args.run} 不是训练结果文件夹，请指定 runs 下以时间命名的那个文件夹。")
    if root.resolve() not in folder.resolve().parents and not args.trust_model:
        raise ask("这个模型不在当前目录的 runs 里，不能确定是谁训练的。",
                  question("trust_model", f"“{folder.as_posix()}”里的模型是您自己或信得过的人训练的吗？",
                           ["是，可以用", "不确定，先不用"], "打开模型文件时会执行其中的代码，来源不明的可能有害",
                           "用户确认可以用之后，加 --trust-model 重跑"))
    return folder


def load(folder, wanted):
    """核对版本和文件，再加载模型。返回说明、{名称: 模型}、旧样品和旧预测。"""
    place = folder / "models" / "final"
    info, manifest = _read_json(place / "final.json"), _read_json(folder / "models" / "manifest.json")
    if not info or not manifest:
        raise invalid("模型说明文件损坏，请重新训练。")
    for name in ("scikit-learn", "numpy"):
        then, now = manifest["packages"].get(name, ""), metadata.version(name)
        if then.split(".")[:2] != now.split(".")[:2]:
            raise invalid(f"训练时用的是 {name} {then}，现在是 {now}，结果可能不同。请装回原来的版本，或用同一份数据重新训练。")
    damaged = [f for f, mark in {**info["files"], **{m["file"]: m["sha256"] for m in info["models"]}}.items()
               if not (place / f).is_file() or sha256(place / f) != mark]
    if damaged:
        raise invalid(f"文件和训练时保存的不一致：{'、'.join(damaged)}，可能损坏或被改过。请重新训练，不要继续使用。")
    names = {m["name"]: m for m in info["models"]}
    chosen = info["recommended"]
    if wanted:
        match = [n for n, m in names.items() if wanted.strip().lower() == n or wanted.strip() == m["label"]]
        if not match:
            raise invalid(f"这次训练里没有“{wanted}”。可用的有：{'、'.join(f'{n}（{m['label']}）' for n, m in names.items())}。")
        chosen = match[0]
    kinds = {f["name"]: float if f["kind"] == "numeric" else str for f in info["features"]}
    inputs = pd.read_csv(place / "inputs.csv", encoding="utf-8-sig", dtype=kinds, keep_default_na=False, na_values=[""])
    inputs = _typed(inputs, info["features"])
    text = {"row_id": str, "分组": str, **({} if info["task"] == "regression" else {"实测值": str})}
    known = pd.read_csv(place / "known.csv", encoding="utf-8-sig", dtype=text, keep_default_na=False)
    labels = [m["label"] for m in info["models"]]
    seen = pd.read_csv(place / "seen.csv", encoding="utf-8-sig", keep_default_na=False,
                       dtype={**text, **({} if info["task"] == "regression" else dict.fromkeys(labels, str))})
    loaded = {}
    for name in [chosen, *(n for n in names if n != chosen)]:
        loaded[name] = joblib.load(place / names[name]["file"])
        again, before = np.ravel(loaded[name].predict(inputs.head(len(names[name]["check"])))), names[name]["check"]
        same = np.allclose(again, before, rtol=1e-6) if info["task"] == "regression" else list(map(str, again)) == list(map(str, before))
        if not same:
            raise invalid(f"{names[name]['label']}加载后算出的结果和训练时不同，可能是运行环境变了。请重新训练。")
    return info, loaded, inputs, known, seen


def _typed(X, features):
    """列的顺序和类型与训练时一致。"""
    return pd.DataFrame({f["name"]: X[f["name"]].astype(float) if f["kind"] == "numeric"
                         else X[f["name"]].astype(object).where(X[f["name"]].notna(), np.nan) for f in features}, index=X.index)


# ---------------------------------------------------------------- 读入新样品

def read_new(args, info):
    """返回整理成训练时格式的输入，以及整张表。"""
    df = guards.read_table(args.data)
    needed = [f["name"] for f in info["features"]]
    lost = [c for c in needed if c not in df.columns]
    if lost:
        spare = [c for c in df.columns if c not in needed]
        raise invalid(f"新样品的表里缺少这些列：{'、'.join(lost)}。" + (f"表里多出来的列有：{'、'.join(spare[:20])}。" if spare else "")
                      + "请按训练时的整理方法改好列名。确实没有这个值时，加上这一列并留空，脚本会用已有数据的中位数代替，并提醒用户。")
    X = {}
    for f in info["features"]:
        name, series = f["name"], df[f["name"]]
        if f["kind"] == "numeric":
            numbers = guards.to_numbers(series)
            if (series.notna() & numbers.isna()).any():
                raise invalid(f"“{name}”应为数值，但有无法识别的内容：{guards._bad_rows(series, numbers)}。请在整理时处理。")
            X[name] = numbers
        else:
            X[name] = guards.as_labels(series)
    X = _typed(pd.DataFrame(X, index=df.index), info["features"])
    if X.isna().all(axis=None):
        raise invalid("新样品的输入全是空的，无法预测。")
    _check_scale(X, info, args)
    return X, df


def _check_scale(X, info, args):
    """新数据的大小和已有数据差很多倍时，多半是单位或写法不同，先问用户。"""
    odd = {}
    for f in info["features"]:
        if f["kind"] != "numeric" or f["name"] in args.confirm_scale or not f["typical"]:
            continue
        size = X[f["name"]].abs()
        size = size[size > 0]
        if not len(size):
            continue
        now = float(size.median())
        if (now >= SCALE * f["typical"] and now > 2 * f["largest"]) or (now <= f["typical"] / SCALE and now < f["smallest"] / 2):
            odd[f["name"]] = f"新样品通常是 {report.num(now)}，已有数据通常是 {report.num(f['typical'])}，范围 {report.num(f['min'])} 至 {report.num(f['max'])}"
    if odd:
        raise ask(f"新样品有 {len(odd)} 列的数值大小和已有数据差很多，可能单位不同：{'、'.join(odd)}。",
                  *[question(f"scale:{c}", f"“{c}”{text}。是不是单位不同？", ["单位不同", "单位相同，新样品就是这样"],
                             "单位不一致会让预测完全错误，只有用户能确定",
                             f"单位不同就在整理时换算后重跑；相同则加 --confirm-scale \"{c}\"，表示用户已经确认") for c, text in odd.items()])


def names_of(df, info, args):
    """新样品怎么称呼：优先用编号列，再用配方等分组列，都没有就用行号。同名的加上序号。"""
    if args.id and args.id not in df.columns:
        raise invalid(f"--id 指定的列“{args.id}”不存在。现有的列：{'、'.join(df.columns)}")
    inputs = {f["name"] for f in info["features"]}
    for name in [args.id, info["id"], info["group"], "row_id"]:
        if name and name in df.columns and name not in inputs and df[name].notna().all():
            label = guards.as_labels(df[name]).astype(str)
            order = label.groupby(label).cumcount() + 1
            return name, label.where(~label.duplicated(keep=False), label + "（" + order.astype(str) + "）").to_numpy()
    return "行号", np.array([f"第 {i} 行" for i in df.index])


# ---------------------------------------------------------------- 哪些预测要谨慎

def warnings_for(X, info, distance):
    """每个新样品要留意的地方，以及整批样品的提醒。"""
    reasons, notes = [[] for _ in range(len(X))], []
    for f in info["features"]:
        name, col = f["name"], X[f["name"]]
        if col.isna().any() and f["missing_in_training"] < RARELY_MISSING * info["rows"]:
            for i in np.flatnonzero(col.isna()):
                reasons[i].append(("缺少输入", f"缺少{name}，用已有数据的常见值代替"))
        if f["kind"] == "numeric":
            slack = SLACK * (f["max"] - f["min"])
            out = ((col < f["min"] - slack) | (col > f["max"] + slack)).to_numpy()
            for i in np.flatnonzero(out):
                reasons[i].append(("超出已有范围", f"{name} {report.num(col.iloc[i], 4)}，已有数据是 {report.num(f['min'], 4)} 至 {report.num(f['max'], 4)}"))
            if out.all() and len(col) >= 3:
                notes.append(f"所有新样品的“{name}”都超出已有数据的范围，请核对单位和写法是否一致。")
        else:
            fresh = (col.notna() & ~col.isin(f["categories"])).to_numpy()
            for i in np.flatnonzero(fresh):
                reasons[i].append(("没见过的类别", f"{name}“{col.iloc[i]}”没在已有数据中出现过"))
            if fresh.any():
                shown = "、".join(dict.fromkeys(col[fresh].astype(str)))
                notes.append(f"“{name}”里有没见过的取值：{shown[:80]}。请核对是不是同一类别的另一种写法。已有的是：{'、'.join(f['categories'][:12])}。")
    usual = info["usual_distance"]
    if usual is not None:
        for i in np.flatnonzero(distance > max(usual, 1e-9)):
            reasons[i].append(("和已有样品都不像", "各项输入组合起来，和已有样品都相差较远"))
    return reasons, notes


# ---------------------------------------------------------------- 主流程

def run(args, argv, skill_dir):
    started = datetime.now()
    output, skill = Path(args.output_dir).resolve(), Path(skill_dir).resolve()
    if output == skill or skill in output.parents:
        raise invalid("结果目录不能放在 Skill 安装目录里。请在自己的工作目录运行，或用 --output-dir 指定其他位置。")
    folder = locate(args)
    info, loaded, inputs, known, seen = load(folder, args.model)
    facts = _read_json(folder / "comparison.json")
    if not facts:
        raise invalid("训练结果不完整，缺少 comparison.json。请重新训练。")
    X, df = read_new(args, info)
    id_name, names = names_of(df, info, args)
    regression, chosen = info["task"] == "regression", next(iter(loaded))
    label = {m["name"]: m["label"] for m in info["models"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 没见过的类别会单独提醒
        predictions = {n: np.ravel(m.predict(X)) for n, m in loaded.items()}
        prepare = loaded[chosen].named_steps["prepare"]
        index, distance = calibrate.nearest(prepare.transform(inputs), prepare.transform(X))
    reasons, notes = warnings_for(X, info, distance)

    rows = {"样品": names, **({"row_id": df["row_id"].to_numpy()} if "row_id" in df.columns else {}), "预测值": predictions[chosen]}
    low = high = share = basis = None
    if regression:
        low, high = calibrate.spans(predictions[chosen], seen[label[chosen]], seen["实测值"], info["level"])
        if info["nonnegative"]:
            low = np.maximum(low, 0)
            for i in np.flatnonzero(predictions[chosen] < 0):
                reasons[i].append(("预测为负数", f"“{info['target']}”不会是负数，这个预测不能采用"))
        for n in list(loaded)[1:]:
            # 两个模型各自的范围都算出来，完全没有重叠才算意见不一
            a, b = calibrate.spans(predictions[n], seen[label[n]], seen["实测值"], info["level"])
            for i in np.flatnonzero((b < low) | (a > high)):
                reasons[i].append(("模型意见不一", f"{label[n]}预测 {report.num(predictions[n][i], 4)}，范围 {report.num(a[i])} 至 {report.num(b[i])}，和上面的范围没有重叠"))
        rows.update({"范围下限": low, "范围上限": high})
    else:
        predictions = {n: v.astype(str) for n, v in predictions.items()}
        rows["预测值"] = predictions[chosen]
        together = lambda table: np.all([table[n] == table[chosen] for n in loaded], axis=0)
        before = {n: seen[label[n]].to_numpy() for n in loaded}
        agree = together(predictions)
        share, basis = calibrate.reliability(predictions[chosen], agree, before[chosen], together(before), seen["实测值"].to_numpy())
        for i in np.flatnonzero(~agree):
            others = "、".join(f"{label[n]}判断为“{predictions[n][i]}”" for n in list(loaded)[1:] if predictions[n][i] != predictions[chosen][i])
            reasons[i].append(("模型意见不一", others))
        rows["以往正确率"] = share
    advice = np.array([CAREFUL if r else FINE for r in reasons])
    rows["使用建议"], rows["原因"] = advice, ["；".join(f"{kind}：{text}" for kind, text in r) for r in reasons]
    for n in list(loaded)[1:]:
        rows[f"{label[n]} 预测值"] = predictions[n]
    twin = distance < 1e-6
    rows["最像的已有样品"] = known["分组"].to_numpy()[index]
    rows["它的来源行"], rows["它的实测值"] = known["row_id"].to_numpy()[index], known["实测值"].to_numpy()[index]

    actual = checked = None
    if info["target"] in df.columns and df[info["target"]].notna().any():
        actual = _actual(df[info["target"]], info, regression)
        rows["实测值"] = actual
        if regression:
            rows["误差"] = predictions[chosen] - actual
        checked = check(actual, predictions, chosen, label, low, high, advice, facts, regression)
    table = pd.DataFrame(rows)
    table.attrs["ignored"] = [c for c in df.columns if c not in X.columns and c not in (id_name, info["target"], "row_id")]
    for c in X.columns:
        table[c if c not in table else f"{c}（输入）"] = X[c].to_numpy()

    facts_new = _facts(args, info, facts, folder, table, X, label, chosen, reasons, advice, notes, twin, checked, id_name, low, high, share, basis,
                       predictions, known, index)
    run_id = f"{started:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    place = output / run_id
    try:
        place.mkdir(parents=True)
    except OSError as exc:
        raise invalid(f"无法在 {output} 写入结果：{exc.strerror or exc}。请用 --output-dir 指定可写的目录。")
    facts_new["run_id"] = run_id
    for c in table.select_dtypes("number").columns.difference(list(X.columns)):  # 六位有效数字，方便在 Excel 里看
        table[c] = [float(f"{v:.6g}") for v in table[c]]
    table.to_csv(place / "predictions.csv", index=False, encoding="utf-8-sig")
    record = {"run_id": run_id, "command": ["run.py", *argv], "started": started.isoformat(timespec="seconds"),
              "data": {"path": str(Path(args.data).resolve()), "sha256": sha256(args.data)}, "trained_in": str(folder.resolve()),
              "model": {"name": chosen, "sha256": next(m["sha256"] for m in info["models"] if m["name"] == chosen)},
              "trusted_by_user": bool(args.trust_model), "confirmed_scale": args.confirm_scale, "python": platform.python_version()}
    (place / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    facts_new["conclusion"] = report.prediction_conclusion(facts_new)
    report.write_prediction(place, facts_new)
    main = [{"sample": r["name"], "prediction": r["pred"], **({"low": r["low"], "high": r["high"]} if regression else {"past_accuracy": r["share"]}),
             "advice": r["advice"], "why": [t for _, t in r["reasons"]]} for r in facts_new["rows"][:LISTED]]
    return {"status": "completed", "run_id": run_id, "output_dir": str(place), "message": facts_new["conclusion"]["text"], "questions": [],
            "summary": short({
                "samples": len(X), "careful": int((advice == CAREFUL).sum()), "reasons": facts_new["reason_counts"], "model": label[chosen],
                "trained_in": folder.as_posix(), "first_rows": main, "checked_with_measurements": checked,
                "notes": facts_new["conclusion"]["cautions"], "report": str(place / "report.html"), "report_md": str(place / "report.md"),
                "predictions": str(place / "predictions.csv")}, digits=5)}


def _actual(series, info, regression):
    """新样品里已经有实测值时，用来核对预测。它不参与预测。"""
    if not regression:
        return guards.as_labels(series).to_numpy()
    numbers = guards.to_numbers(series)
    if (series.notna() & numbers.isna()).any():
        raise invalid(f"“{info['target']}”应为数值，但有无法识别的内容：{guards._bad_rows(series, numbers)}。请在整理时处理。")
    return numbers.to_numpy()


def check(actual, predictions, chosen, label, low, high, advice, facts, regression):
    """预测和实测对照，并和报告里 test 的成绩比较。"""
    have = ~pd.isna(actual)
    y = actual[have].astype(float) if regression else actual[have].astype(str)
    score = lambda v: float(np.abs(v[have] - y).mean()) if regression else float((v[have] == y).mean())
    old = {m["name"]: m for m in facts["models"]}
    result = {"rows": int(have.sum()), "models": [{"label": label[n], "chosen": n == chosen, "now": score(v),
                                                   "report": old[n]["test"]["mae" if regression else "accuracy"]} for n, v in predictions.items()]}
    if regression:
        result["covered"] = calibrate.covered(y, low[have], high[have])
        a, b = old[chosen]["range"]
        now = result["models"][0]["now"]
        result["verdict"] = "worse" if now > b else "better" if now < a else "same"
    for name, key in ((FINE, "fine"), (CAREFUL, "careful")):
        rows = advice[have] == name
        value = (np.abs(predictions[chosen][have][rows] - y[rows]) if regression else predictions[chosen][have][rows] == y[rows])
        result[key] = {"rows": int(rows.sum()), "score": float(value.mean()) if rows.any() else None}
    return result


def _facts(args, info, facts, folder, table, X, label, chosen, reasons, advice, notes, twin, checked, id_name, low, high, share, basis,
           predictions, known, index):
    """报告需要的全部内容。"""
    regression = info["task"] == "regression"
    main = next(m for m in facts["models"] if m["name"] == chosen)
    count = {}
    for r in reasons:
        for kind in dict.fromkeys(k for k, _ in r):
            count[kind] = count.get(kind, 0) + 1
    order = [r["feature"] for r in facts["importance"] if r["feature"] in X.columns]
    shown = order[:6]
    rows = []
    value = (lambda v: float(v)) if regression else str
    for i, name in enumerate(table["样品"]):
        row = {"name": str(name), "pred": value(predictions[chosen][i]), "advice": str(advice[i]), "reasons": reasons[i],
               "others": [value(predictions[n][i]) for n in list(predictions)[1:]],
               "like": str(known["分组"].iloc[index[i]]), "like_row": str(known["row_id"].iloc[index[i]]),
               "like_actual": value(known["实测值"].iloc[index[i]]), "twin": bool(twin[i]),
               "inputs": [None if pd.isna(X[c].iloc[i]) else (float(X[c].iloc[i]) if X[c].dtype == float else str(X[c].iloc[i])) for c in shown]}
        if regression:
            row.update(low=float(low[i]), high=float(high[i]))
        else:
            row.update(share=float(share[i]), basis=int(basis[i]))
        if checked:
            a = table["实测值"].iloc[i]
            row["actual"] = None if pd.isna(a) else value(a)
        rows.append(row)
    best = main["versus_baseline"]["verdict"]
    return {
        "task": info["task"], "target": info["target"], "unit": info["unit"], "rows": rows, "id_name": id_name, "shown_inputs": shown,
        "model": label[chosen], "is_recommended": chosen == info["recommended"], "other_models": [label[n] for n in list(predictions)[1:]],
        "recommended": label.get(info["recommended"]), "useful": best, "judgement": facts["judgement"]["kind"], "scope": facts["split"]["scope"],
        "goal": facts["split"]["goal"], "test": {"rows": facts["split"]["test"]["rows"], "blocks": facts["split"]["test"]["blocks"], **{
            k: v for k, v in main["test"].items() if not isinstance(v, (list, dict))}},
        "known": {"rows": info["rows"], "blocks": info["blocks"], "block_name": info["block_name"], "low": info.get("low"), "high": info.get("high"),
                  "values": [float(v) for v in np.quantile(known["实测值"], np.linspace(0, 1, 41))] if regression else None},
        "level": info["level"], "test_covered": info.get("test_covered"), "reason_counts": count, "careful": int((advice == CAREFUL).sum()),
        "twins": int(twin.sum()), "notes": notes, "alerts": facts["alerts"], "checked": checked, "trained_in": folder.as_posix(),
        "features": [f["name"] for f in info["features"]], "ignored": table.attrs["ignored"]}
