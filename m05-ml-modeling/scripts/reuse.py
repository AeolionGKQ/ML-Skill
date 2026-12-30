"""记住整理代码、设置和划分，下次遇到同类数据时直接沿用。

记录保存在整理目录的 profile.json 中，只在训练成功后写入，换一次会话也能用。
"""
import difflib
import json
import secrets
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

import data_overview as overview
from contract import ask, invalid, question, short

FILE = "profile.json"
CODE = {".py", ".ipynb", ".r"}
CLOSE_ENOUGH = 0.8     # 旧数据有这么多列在新数据里还在，才算接近
SCALE = 5              # 中位数相差这么多倍，就怀疑换了单位
KEPT = ("target", "unit", "group", "source", "time", "id", "exclude", "categorical", "confirm_features", "high", "models", "task")


# ---------------------------------------------------------------- 数据特征

def signature(tables):
    """各类表的列名、类型、单位和量级。格式相同的多个文件算一类，数量和文件名不影响。"""
    found = []
    for group in overview.group_alike(tables):
        shapes = [t.shape for t in group]
        columns = {}
        for name in shapes[0]:
            infos = [s[name] for s in shapes]
            kinds = [i["kind"] for i in infos if i["kind"] != "空"]
            columns[name] = {"kind": max(kinds, key=kinds.count) if kinds else "空"}
            # 每个文件分开记。合在一起算中位数，会盖住其中一个文件换了单位
            medians = sorted((i["median"], t.name) for i, t in zip(infos, group) if i["median"])
            if medians:
                columns[name].update(low=medians[0], high=medians[-1])
            units = sorted({u for i in infos for u in i.get("units", [])})
            if units:
                columns[name]["units"] = units
        found.append({"example": group[0].name, "columns": columns})
    return found


def features(tables):
    return {"files": sorted({t.mark for t in tables}), "tables": signature(tables)}


def scan(raw, prep):
    """原始文件的特征。压缩包临时解到整理目录里，用完删除：有的 agent 环境不能写系统临时目录。"""
    spare = prep / f".unpack-{secrets.token_hex(4)}"
    try:
        files, _ = overview.expand(raw, spare)
        tables, _, _ = overview.read_tables(files)
        if not tables:
            raise invalid("原始文件里没有能读的表格")
        old = load(prep)
        return {**features(tables), "match": closest(old, tables)[0] if old else None, "read": tables}
    finally:
        shutil.rmtree(spare, ignore_errors=True)


def _scale(old, new):
    """中位数相差的倍数。有一个是 0 或正负不同时无法比较。"""
    if not old or not new or (old > 0) != (new > 0):
        return 1.0
    return max(old / new, new / old)


def _changed_scale(name, old, new):
    """新文件的中位数是否远远超出以前各文件的范围。"""
    if "low" not in old or "low" not in new:
        return None
    (low, _), (high, _) = old["low"], old["high"]
    for value, file in (new["low"], new["high"]):
        if not low <= value <= high and min(_scale(low, value), _scale(high, value)) >= SCALE:
            before = f"{low:.4g}" if low == high else f"{low:.4g}～{high:.4g}"
            return f"在 {file} 中的中位数是 {value:.4g}，以前是 {before}"
    return None


def compare(old, new):
    """比较两份特征，返回最接近的程度和具体差别。"""
    left, total, common, gone, added = list(new["tables"]), 0, 0, [], []
    differ, scale, same = [], {}, len(old["tables"]) == len(new["tables"])
    for a in old["tables"]:
        total += len(a["columns"])
        best = max(left, key=lambda b: len(a["columns"].keys() & b["columns"].keys()), default=None)
        shared = a["columns"].keys() & best["columns"].keys() if best else set()
        if not shared:
            gone += [(c, a["columns"][c]) for c in a["columns"]]
            continue
        left.remove(best)
        common += len(shared)
        gone += [(c, a["columns"][c]) for c in a["columns"] if c not in shared]
        added += [(c, best["columns"][c]) for c in best["columns"] if c not in shared]
        for c in (c for c in a["columns"] if c in shared):
            x, y = a["columns"][c], best["columns"][c]
            if "空" not in (x["kind"], y["kind"]) and x["kind"] != y["kind"]:
                differ.append(f"“{c}”以前是{x['kind']}，这次是{y['kind']}")
            fresh = set(y.get("units", [])) - set(x.get("units", []))
            if fresh:
                differ.append(f"“{c}”出现没见过的单位或写法：{'、'.join(sorted(fresh))}")
            odd = _changed_scale(c, x, y)
            if odd:
                scale[c] = odd
    added += [(c, info) for b in left for c, info in b["columns"].items()]
    result = {"differences": differ, "changed_scale": scale}
    if gone or added:
        result.update(missing_columns=[c for c, _ in gone], new_columns=[c for c, _ in added])
        names = {c: info for c, info in added}
        renamed = []
        for c, info in gone:
            alike = [n for n in names if names[n]["kind"] == info["kind"]]
            near = difflib.get_close_matches(c, alike, n=1, cutoff=0.5)
            if near:
                renamed.append(f"{c} → {near[0]}")
        if renamed:
            result["maybe_renamed"] = renamed
    if old["files"] and old["files"] == new["files"]:
        return "数据没变", result
    if same and not gone and not added and not differ:
        return "格式一致", result
    if common >= CLOSE_ENOUGH * total and common >= 0.5 * (common + len(added)):
        return "接近", result
    return "不同", result


def closest(old, tables):
    """新旧文件常常一起给出。除了整体比较，再单独比较没见过的文件，取更接近的结果。"""
    known = {c for t in old["tables"] for c in t["columns"]}
    fresh = [t for t in tables if t.mark not in old["files"]]
    apart = [t for t in fresh if not known & set(t.columns)]
    tables, fresh = ([t for t in group if t not in apart] for group in (tables, fresh))
    if not tables:
        return "不同", {}
    results = [compare(old, features(tables))]
    if fresh and len(fresh) < len(tables):
        results.append(compare(old, features(fresh)))
    match, detail = min(results, key=lambda r: [*ADVICE, "不同"].index(r[0]))
    return match, {**detail, "unrelated_tables": [t.name for t in apart]}


# ---------------------------------------------------------------- 查找可沿用的代码

def _code(folder):
    return {f.relative_to(folder).as_posix(): overview.sha256(f) for f in sorted(folder.rglob("*"))
            if f.is_file() and f.suffix.lower() in CODE and "__pycache__" not in f.parts}


def load(folder):
    try:
        old = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))
        return old if {"files", "tables", "settings", "code", "clean"} <= old.keys() else None
    except (OSError, ValueError, AttributeError):
        return None


ADVICE = {
    "数据没变": "原始数据和上次相同，直接用 {clean} 训练，不用重新整理和划分。",
    "格式一致": "直接运行已有的整理代码，把以前的和新的文件一起传给它，不要改代码。旧配方的划分保持不变。",
    "接近": "在旧代码的基础上改，存到新的整理目录，不要改动旧目录。旧配方的划分保持不变。",
}


def find(paths, tables):
    """从各整理目录的记录中找同类数据的代码和设置，最像的排在前面。"""
    found = []
    for path in paths if tables else []:
        old = load(path.parent)
        if not old:
            continue
        match, detail = closest(old, tables)
        if match == "不同":
            continue
        folder, now = path.parent, _code(path.parent)
        clean = folder / old["clean"]["path"]
        ready = clean.is_file() and overview.sha256(clean) == old["clean"]["sha256"]
        advice = ADVICE[match].format(clean=clean.as_posix())
        if match == "数据没变" and not ready:
            advice = "原始数据和上次相同，但整理好的表不在了或被改过。重新运行整理代码得到它，不要改代码。"
        if detail["changed_scale"]:
            advice = "有的列数值大小和上次差很多，现在就停下来问用户。得到回答之前，不要自己换算，也不要整理和训练。"
        if detail["unrelated_tables"]:
            advice += f"另有 {len(detail['unrelated_tables'])} 张表和它没有相同的列，要另外整理：{'、'.join(detail['unrelated_tables'][:5])}。"
        found.append({
            "match": match, "what_to_do": advice, "prep_dir": folder.as_posix(), "code": list(now),
            "code_changed_since_last_training": now != old["code"], "clean_table": clean.as_posix() if ready else None,
            "last_settings": {k: v for k, v in old["settings"].items() if v not in (None, "", [], "auto")},
            "last_scope": old.get("scope"), "last_trained": old.get("saved"), "last_report": old.get("report"),
            **{k: v for k, v in detail.items() if v}})
    order = list(ADVICE)
    return sorted(found, key=lambda f: (order.index(f["match"]), -datetime.fromisoformat(f["last_trained"]).timestamp()))


# ---------------------------------------------------------------- 训练时核对和保存

def _kept_together(args):
    """按哪一列划分。按时间划分，或用行号当编号时，下次的数据对不上，不记录。"""
    name = args.group or args.id
    return None if args.time or name == "row_id" else name


def ask_scale(column, text):
    return question(f"scale:{column}", f"“{column}”{text}。是不是换了单位？", ["换了单位", "单位没换，数据本来就不一样"],
                    "单位不一致会让预测完全错误。表头写的单位也可能是错的，只有用户能确定",
                    f"用户回答后再继续：换了单位就在整理时换算，没换就照常整理。训练时加 --confirm-scale \"{column}\"，表示用户已经确认")


def check_raw(prep, seen, args):
    """原始数据的量级和以前的同类数据差很多时，要有用户的确认。换了整理目录也要查。"""
    known = find(dict.fromkeys([prep / FILE, *sorted(prep.parent.glob(f"*/{FILE}"))]), seen["read"])
    odd = known[0].get("changed_scale", {}) if known else {}
    return {c: text for c, text in odd.items() if c not in args.confirm_scale}


def check(old, p, args):
    """沿用整理目录时，核对单位和划分有没有变。"""
    name, last = _kept_together(args), old["clean"]["columns"]
    before = old.get("sides", {}).get(name, {}) if name else {}
    odd = {c: f"这次的中位数是 {v:.4g}" for c, (_, v, _) in spread(p).items() if c in last and _scale(last[c][1], v) >= SCALE}
    fresh = ~np.isin(p.block_labels.astype(str), list(before)) if before else np.zeros(len(p.y), bool)
    if fresh.any() and not fresh.all():
        # 新增的行不多时，整张表的中位数看不出变化，要单独核对
        for c, (_, v, _) in spread(p, fresh).items():
            if c in last and c not in odd and not last[c][0] <= v <= last[c][2] and _scale(last[c][1], v) >= SCALE:
                odd[c] = f"在新增的 {int(fresh.sum())} 行中，中位数是 {v:.4g}"
    odd = {c: text for c, text in odd.items() if c not in args.confirm_scale}
    if odd:
        raise ask(f"有 {len(odd)} 列的数值大小和上次差很多，可能换了单位：{'、'.join(odd)}。",
                  *[ask_scale(c, f"{text}，上次是 {last[c][1]:.4g}") for c, text in odd.items()])
    if name:
        moved = [n for n, side in sides(p).items() if before.get(n, side) != side]
        if moved:
            shown = "、".join(moved[:8]) + (f" 等 {len(moved)} 个" if len(moved) > 8 else "")
            raise invalid(f"有的“{name}”和上次训练时不在同一边：{shown}。以前分好的要留在原来的一边，只给新增的分边。"
                          f"上次的划分记录在整理目录的 {FILE} 里。用户同意重新划分时，换一个新的整理目录再跑。")


def spread(p, rows=slice(None)):
    """各数值列的最小值、中位数和最大值。"""
    values = {c: p.X[c].to_numpy(float)[rows] for c in p.numeric}
    if p.task == "regression":
        values[p.target] = np.asarray(p.y, float)[rows]
    return {c: [float(f(v)) for f in (np.nanmin, np.nanmedian, np.nanmax)] for c, v in values.items() if not np.isnan(v).all()}


def sides(p):
    return dict(zip(p.block_labels.astype(str), np.where(p.test, "test", "train")))


def describe(old, raw, prep):
    """这次有没有沿用旧代码，写进 run.json。"""
    if not old:
        return None
    return {"last_run": old.get("run_id"), "code_unchanged": _code(prep) == old["code"],
            "raw_data": raw["match"] if raw else "没有提供原始文件"}


def save(prep, args, p, raw, run_id, scope, report):
    """训练成功后更新记录。以前的划分保留，新增的并进去。"""
    old = load(prep) or {}
    known, name = dict(old.get("sides", {})), _kept_together(args)
    if name:
        known[name] = {**known.get(name, {}), **sides(p)}
    data = Path(args.data).resolve()
    settings = {k: getattr(args, k) for k in KEPT}
    profile = {
        "note": "由训练脚本生成，用来识别同类数据并沿用整理代码。请不要手动修改。",
        "saved": datetime.now().isoformat(timespec="seconds"), "run_id": run_id, "report": Path(report).as_posix(), "scope": scope,
        "files": raw["files"], "tables": raw["tables"], "settings": settings, "code": _code(prep),
        "clean": {"path": data.relative_to(prep).as_posix() if prep in data.parents else data.as_posix(),
                  "sha256": overview.sha256(data), "columns": spread(p)},
        "sides": known}
    (prep / FILE).write_text(json.dumps(profile, ensure_ascii=False, indent=1), encoding="utf-8")


def inspect(args, skill_dir):
    """inspect 命令。"""
    where, skill = Path(args.unpack_dir).resolve(), Path(skill_dir).resolve()
    if where == skill or skill in where.parents:
        raise invalid("解包目录不能放在 Skill 安装目录里。请在自己的工作目录运行，或用 --unpack-dir 指定其他位置。")
    files, unpacked = overview.expand(args.paths, Path(args.unpack_dir))
    tables, others, failed = overview.read_tables(files)
    groups = overview.group_alike(tables)
    described = []
    for n, group in enumerate(groups):
        info = group[0].describe(full=n < overview.MAX_TABLES)
        if len(group) > 1:
            info["same_format"] = {"count": len(group) - 1, "rows_in_total": sum(t.rows for t in group),
                                   "tables": [t.name for t in group[1:21]]}
            odd = _uneven(group)
            if odd:
                info["notes"] = info["notes"] + ["同格式的文件之间数值大小差很多，可能单位不同：" + "；".join(odd[:5])]
        described.append(info)
    marks = {}
    for file, mark in {t.file: t.mark for t in tables}.items():
        marks.setdefault(mark, []).append(file.as_posix())
    copies = [names for names in marks.values() if len(names) > 1]
    root = Path(args.prep_root)
    reuse = find(root.rglob(FILE) if root.is_dir() else [], tables)
    parts = [f"共 {len(files)} 个文件、{len(tables)} 张表。"]
    if tables:
        shown = "；".join(f"{t.name} {t.rows} 行 {len(t.details)} 列" for t in tables[:5])
        parts.append(shown + (f"；其余 {len(tables) - 5} 张见 summary。" if len(tables) > 5 else "。"))
    if copies:
        parts.append(f"有内容完全相同的文件：{'；'.join(' 和 '.join(c) for c in copies[:3])}。")
    if failed:
        parts.append(f"有 {len(failed)} 个文件打不开。")
    if unpacked:
        parts.append(f"压缩包已解到 {'、'.join(f.as_posix() for f in unpacked)}。")
    if reuse:
        parts.append(f"找到可以沿用的整理代码（{reuse[0]['match']}）：{reuse[0]['prep_dir']}。{reuse[0]['what_to_do']}")
    elif tables:
        parts.append("工作区里没有能沿用的整理代码。")
    if not tables:
        raise invalid("没有找到能读的表格。" + (f"{failed[0]['file']}：{failed[0]['reason']}。" if failed else "支持 CSV、TXT、XLSX 和 ZIP。"))
    asks = [ask_scale(c, text) for c, text in reuse[0].get("changed_scale", {}).items()] if reuse else []
    return {"status": "needs_input" if asks else "completed", "message": "".join(parts), "questions": asks, "summary": short({
        "tables": described, "links": overview.find_links(groups[:overview.MAX_TABLES]),
        "reuse": reuse, "identical_files": copies, "other_files": others[:50], "unreadable": failed}, digits=6)}


def _uneven(group):
    """同格式的几张表，某一列的量级是否差很多。"""
    odd, shapes = [], [(t.shape, t.name) for t in group]
    for name in group[0].columns:
        seen = [(shape[name]["median"], n) for shape, n in shapes]
        seen = sorted((m, n) for m, n in seen if m)
        if len(seen) > 1 and _scale(seen[0][0], seen[-1][0]) >= SCALE:
            odd.append(f"“{name}”在 {seen[0][1]} 中位数是 {seen[0][0]:.4g}，在 {seen[-1][1]} 是 {seen[-1][0]:.4g}")
    return odd

