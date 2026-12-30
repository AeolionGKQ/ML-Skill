"""把结果写成新手能看懂的报告：一份带交互图表的 HTML，一份文字版 Markdown。两份的数字来自同一份数据。"""
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup, escape

import evaluate
from models import describe_params

ASSETS = Path(__file__).resolve().parent.parent / "assets"
MAX_POINTS = 600           # 图表里最多放这么多条记录，避免文件过大
MAX_BARS = 10
MAX_KINDS = 40             # 对照图里最多能按这么多类筛选
MAX_SHOWN = 8              # 每条记录最多带上这么多个最重要的输入
MAX_NOTES = 20000          # 整理说明太长时截断
COVERED = 0.8              # 范围在 test 上至少要覆盖这么多，否则照实说它偏窄
WORST = 10

GOOD, WARN, BAD = "good", "warning", "critical"


def num(value, digits=3):
    """保留三位有效数字，不用科学计数法。"""
    if value is None or not math.isfinite(value):
        return "—"
    if value == 0:
        return "0"
    places = min(max(0, digits - 1 - math.floor(math.log10(abs(value)))), 8)
    return f"{value:,.{places}f}".replace("-", "−")


def signed(value, digits=3):
    return ("+" if value is not None and value > 0 else "") + num(value, digits)


def tick(value):
    text = num(value, 4)
    return text.rstrip("0").rstrip(".") if "." in text else text


def pct(value):
    return "—" if value is None else f"{value * 100:.0f}%"


def spaced(text):
    """中文和 SVM 之间留空格。"""
    return re.sub(r"(?<=[\u4e00-\u9fff])(?=SVM)|(?<=SVM)(?=[\u4e00-\u9fff])", " ", text)


def joined(names):
    return names[0] if len(names) == 1 else "、".join(names[:-1]) + "和" + names[-1]


# ---------------------------------------------------------------- 文字

def conclusion(f):
    """首页的判断和注意事项。报告和命令行输出共用。"""
    regression, j, split = f["task"] == "regression", f["judgement"], f["split"]
    unit = f" {f['unit']}" if f["unit"] else ""
    by = {m["name"]: m for m in f["models"]}
    main, base, goal = by[f["recommended"]], by["baseline"], split["goal"]
    label = lambda n: by[n]["label"]
    rec = main["label"]
    if regression:
        what, better, worse, value = "平均误差", "低", "高", lambda m: num(m["loss"]) + unit
        gap = lambda v: num(abs(v)) + unit
    else:
        what, better, worse, value = "综合得分（宏平均 F1）", "高", "低", lambda m: num(1 - m["loss"], 2)
        gap = lambda v: num(abs(v), 2)

    runner = j["rivals"].get(j["runner"])
    if runner:
        same = abs(runner["gap"]) < 0.01 * main["loss"]
        lead = (f"和{label(j['runner'])}几乎一样" if same else
                f"比{label(j['runner'])}{better if runner['gap'] >= 0 else worse} {gap(runner['gap'])}")
        unsure = f"但换一批样品，可能{better} {gap(runner['high'])}，也可能{worse} {gap(runner['low'])}，所以不能确认谁更好"
    score = f"预测 test 的“{f['target']}”时，它的{what}是 {value(main)}"
    kind, paras, steps = j["kind"], [], []
    if kind == "clear":
        icon, title = GOOD, f"{rec}更适合预测{goal}"
        paras.append(f"{score}，{lead}。换一批样品，这个优势大约在 {gap(runner['low'])} 至 {gap(runner['high'])} 之间。")
        steps.append("挑几个新样品，先预测再实测，确认误差和这里相近。")
    elif kind == "tie":
        icon, count = WARN, len(j["rivals"]) + 1
        near = joined([rec, *map(label, j["tied"])])
        title = (f"{count} 个模型差距很小，现有数据分不出高下" if not j["behind"] and count > 2
                 else f"{near}差距很小，分不出高下")
        paras.append(f"可以先用{rec}，因为它在 train 内的交叉验证中表现最好。{score}，{lead}。{unsure}。"
                     + (f"{rec}明显好于{joined([label(n) for n in j['behind']])}。" if j["behind"] else ""))
        steps.append("想分出高下，需要更多配方。继续换模型的作用有限。" if split["block_name"] == "配方" else
                     "想分出高下，需要更多样品。继续换模型的作用有限。")
        steps.append("挑几个新样品，先预测再实测，确认误差和这里相近。")
    elif kind == "conflict":
        best = min(j["ahead"], key=lambda n: j["rivals"][n]["gap"])
        r = j["rivals"][best]
        icon, title = WARN, "train 和 test 的结论相反，暂不能确定用哪个模型"
        paras.append(f"只看 train 时选中的是{rec}，但在 test 上{label(best)}的{what}{better} {gap(r['gap'])}"
                     f"（范围 {gap(r['high'])} 至 {gap(r['low'])}）。看过 test 再改选，成绩会偏好，所以这里不改选。")
        steps.append(f"用一批新的样品再比较一次{rec}和{label(best)}，然后再决定。")
    elif kind == "unusable":
        icon, title = BAD, f"暂不建议用来预测{goal}"
        v = main["versus_baseline"]
        why = {"none": "没有证据表明它比不用模型更准", "slight": "提升太小，不适合单独用来做决定"}[v["verdict"]]
        paras.append(f"候选中选出的是{rec}。{score}，{base['label']}是 {value(base)}，{why}。")
        steps += ["检查是否缺少真正影响结果的因素。", "检查目标的测量误差是不是本来就很大。", "补充数据后再试。"]
    elif kind == "single":
        icon, title = GOOD, f"{rec}可以用来预测{goal}"
        paras.append(f"{score}。这次只有它完成了训练，没有其他模型可以比较。")
        steps.append("挑几个新样品，先预测再实测，确认误差和这里相近。")
    else:
        icon, title = WARN, "数据太少，还不能判断哪个模型更好"
        paras.append(f"test 只有 {split['test']['blocks']} 个{split['block_name']}，下面的数字换一批样品就可能明显变化。"
                     f"train 内表现最好的是{rec}，{score}。")
        steps.append(f"先补充数据，再重新训练。优先增加新的{split['block_name']}，而不是重复测量。")
    if kind != "unusable":
        if regression and base["loss"] > 0:
            cut = 1 - main["loss"] / base["loss"]
            paras.append(f"不用模型、直接{base['label'].removeprefix('直接')}的平均误差是 {value(base)}，{rec}"
                         + (f"比它低 {pct(cut)}。" if cut >= 0.005 else "并没有更准。"))
        elif not regression:
            paras.append(f"它的正确率是 {pct(main['test']['accuracy'])}，{base['label']}是 {pct(base['test']['accuracy'])}。")

    points = _points(f, main, unit) if regression else _class_points(main)
    cautions = [f"这个成绩代表{split['scope']}。"]
    if regression:
        cautions.append(f"{rec}的十次预测里，大约有九次误差不超过 {num(main['test']['abs_error_p90'])}{unit}。")
    if j["resolution"] and kind != "exploratory":
        cautions.append(f"成绩只来自这一次划分，换一种划分会有变化。这份 test 大约只能分辨 {gap(j['resolution'])} 以上的差距。")
    for m in f["models"]:
        if m["impossible"]:
            cautions.append(f"{m['label']}有 {m['impossible']} 条预测是负数，而 train 中的“{f['target']}”没有负数。遇到这种预测不要采用。")
    cautions += f["alerts"] + f["notes"]
    cautions += [f"{s['label']}没有参加比较：{s['note']}。" for s in f["skipped"]]
    if f["unsettled"]:
        cautions.append(f"{joined(f['unsettled'])}的部分训练没有完全收敛，成绩可能不稳定。")
    using = _using(f, main, unit)
    text = f"{title}。" + "".join(paras) + "".join(f"{a}：{b}" for a, b in points) + "".join(f["alerts"])
    return {"icon": icon, "title": spaced(title), "paras": [spaced(p) for p in paras], "points": [(a, spaced(b)) for a, b in points],
            "cautions": [spaced(c) for c in cautions], "steps": [spaced(s) for s in steps],
            "using": [spaced(u) for u in using], "text": spaced(text)}


def _using(f, main, unit):
    """怎样用保存的模型预测新样品，以及预测范围可不可信。"""
    final, lines = f["final"], []
    lines.append(f"把新样品的数据交给 AI 助手，说明用这次的结果预测就行。需要这些信息：{'、'.join(f['features'])}。")
    lines.append(f"预测时用的模型，算法和参数与这里相同，但用全部 {final['rows']} 行数据重新训练过。上面的成绩来自只用 train 训练的模型。")
    if final["test_covered"] is not None:
        enough = final["test_covered"] >= COVERED
        lines.append(f"每个预测会附一个范围，目标是十次里大约有九次实测值落在里面。在 test 上检验，实际有 {pct(final['test_covered'])} 落在范围内"
                     + ("。" if enough else "，比目标低，说明范围偏窄，实际误差可能超出去。")
                     + f"范围的宽度一般是 {num(final['test_width'])}{unit}。")
    lines.append("超出已有数据范围、和已有样品都不像、或几个模型意见不一的新样品，会标为“谨慎”。")
    return lines


def _points(f, main, unit):
    """首页的两条要点：高值样品和容易失准的样品。"""
    high, points = f["high"], []
    row, word = high["models"][f["recommended"]], high["word"]
    line = f"实测达到 {num(high['threshold'], 4)}{unit} 的"
    if row["state"] == "few":
        text = f"test 中{word}的{f['split']['block_name']}只有 {high['blocks']} 个，太少，无法判断是否系统性低估。"
    elif row["state"] == "under":
        every = [m for m in f["models"] if m["name"] != "baseline"]
        text = f"{line}样品，{main['label']}平均低估 {num(-row['bias'])}{unit}，其中 {pct(row['under'])} 被低估。"
        if len(every) > 1 and all(high["models"][m["name"]]["state"] == "under" for m in every):
            text += "其他模型也都系统性低估。"
    elif row["state"] == "over":
        text = f"{line}样品，{main['label']}平均高估 {num(row['bias'])}{unit}。"
    else:
        text = f"{line}样品，没有发现{main['label']}系统性低估。"
    points.append((f"{word}样品", text))

    sure = [r for r in f["weak"]["found"] if r["sure"]][:3]
    maybe = [r for r in f["weak"]["found"] if not r["sure"]][:3 - len(sure)]
    show = lambda rows: "、".join(f"{r['label']}（{num(r['ratio'], 2)} 倍）" for r in rows)
    if sure:
        text = f"下面几类的误差明显高于整体：{show(sure)}。" + (f"可能还有{show(maybe)}，但不能确定。" if maybe else "")
    elif maybe:
        text = f"误差偏大的有{show(maybe)}，但不能确定，可能只是碰巧。"
    else:
        text = "没有发现误差明显偏大的类别。"
    points.append(("容易失准的样品", text))
    return points


def _class_points(main):
    weak = min(main["test"]["classes"], key=lambda r: (r["support"] == 0, r["recall"]))
    return [("最难认出的类别", f"“{weak['class']}”，{weak['support']} 个里认出了 {round(weak['recall'] * weak['support'])} 个。")]


# ---------------------------------------------------------------- 图表要用的数据

def plain(value):
    """转成 JSON 能写的普通类型。数值保留六位有效数字，减小文件。"""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.6g}") if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def embed(data):
    """放进网页的 JSON。尖括号转义，数据里的文字不会被当成网页代码。"""
    text = json.dumps(plain(data), ensure_ascii=False, separators=(",", ":"))
    return Markup(text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e"))


def _picked(f, test, predictions, seed):
    """图表和逐条记录用哪些行。类别预测优先放认错的。"""
    index = np.arange(len(test.y))
    if len(index) <= MAX_POINTS:
        return index
    rng = np.random.default_rng(seed)
    if f["task"] == "regression":
        return np.sort(rng.choice(index, MAX_POINTS, replace=False))
    wrong = np.any([v != test.y for n, v in predictions.items() if n != "baseline"], axis=0)
    first = index[wrong] if wrong.sum() <= MAX_POINTS else rng.choice(index[wrong], MAX_POINTS, replace=False)
    rest = rng.choice(index[~wrong], min(MAX_POINTS - len(first), int((~wrong).sum())), replace=False)
    return np.sort(np.concatenate([first, rest]).astype(int))


def _kinds(f, test, train, errors, index):
    """对照图里能单独查看的各类样品，容易失准的排在前面。"""
    weak = [r["label"] for r in f["weak"]["found"]]
    found = [(label, mask) for label, mask in evaluate.kinds(test, train) if mask.sum() >= 5 and not mask.all()]
    found.sort(key=lambda k: weak.index(k[0]) if k[0] in weak else len(weak))
    return [{"label": label, "weak": label in weak, "rows": int(mask.sum()), "errors": [float(e[mask].mean()) for e in errors],
             "member": np.flatnonzero(mask[index]).tolist()} for label, mask in found[:MAX_KINDS]]


def chart_data(f, test, train, predictions, seed):
    regression, index = f["task"] == "regression", _picked(f, test, predictions, seed)
    flip = (lambda v: v) if regression else (lambda v: 1 - v)
    order = [r["feature"] for r in f["importance"]]
    inputs = [c for c in order if c in test.X.columns][:MAX_SHOWN]
    models = []
    for m in f["models"]:
        low, high = sorted(flip(v) for v in m["range"])
        row = {"label": m["label"], "recommended": m["recommended"], "baseline": m["name"] == "baseline", "loss": flip(m["loss"]), "low": low, "high": high}
        if regression:
            row.update(p90=m["test"]["abs_error_p90"], errors=np.percentile(np.abs(predictions[m["name"]] - test.y), np.arange(101)))
        else:
            row.update(labels=m["test"]["confusion"]["labels"], matrix=m["test"]["confusion"]["matrix"])
        models.append(row)
    names = [m["name"] for m in f["models"] if m["name"] != "baseline"]
    value = float if regression else str
    points = [{"b": str(test.block_labels[i]), "r": str(test.row_id[i]), "s": None if test.source is None else str(test.source[i]),
               "y": value(test.y[i]), "p": [value(predictions[n][i]) for n in names],
               "x": [None if v != v else float(v) if c in test.numeric else str(v) for c, v in ((c, test.X[c].iloc[i]) for c in inputs)]} for i in index]
    data = {"task": f["task"], "what": "平均误差" if regression else "综合得分", "unit": f["unit"], "target": f["target"], "block": f["split"]["block_name"],
            "source": test.source_name, "models": models, "points": points, "total": len(test.y), "inputs": inputs, "effects": f["effects"]}
    if regression:
        errors = [np.abs(predictions[n] - test.y) for n in names]
        data.update(threshold=f["high"]["threshold"], word=f["high"]["word"], kinds=_kinds(f, test, train, errors, index))
    return data


def bars(rows, label, value, tip, mark=None, kind=lambda r: None):
    """横向条形的数据：宽度按最大值折算，mark 是参考线所在的数值，kind 是在对照图中对应的类别。"""
    top = max([value(r) for r in rows] + ([mark] if mark is not None else []) + [1e-12])
    return {"mark": None if mark is None else mark / top * 100,
            "rows": [{"label": label(r), "value": value(r), "width": max(value(r), 0) / top * 100, "tip": tip(r), "kind": kind(r)} for r in rows]}


def _worst(f, test, predictions):
    """推荐模型误差最大的记录，同时列出其他模型的预测。"""
    main = predictions[f["recommended"]]
    if f["task"] == "regression":
        order = np.argsort(-np.abs(main - test.y), kind="stable")[:WORST]
    else:
        order = np.flatnonzero(main != test.y)[:WORST]
    names = [m["name"] for m in f["models"] if m["name"] != "baseline"]
    return [{"block": test.block_labels[i], "row_id": test.row_id[i], "actual": test.y[i], "predicted": [predictions[n][i] for n in names]} for i in order]


# ---------------------------------------------------------------- 整理说明

def _inline(text):
    text = str(escape(text))
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)


def rich(text):
    """把 agent 写的 Markdown 说明转成网页。只认标题、列表、表格和代码块，其余按段落显示。"""
    out, rows, items, code = [], [], [], None

    def close():
        if rows:
            body = [r for r in rows if not all(re.fullmatch(r":?-+:?", c) for c in r)]
            cells = lambda r, tag: "".join(f"<{tag}>{_inline(c)}</{tag}>" for c in r)
            out.append(f'<div class="scroll"><table><thead><tr>{cells(body[0], "th")}</tr></thead><tbody>'
                       + "".join(f"<tr>{cells(r, 'td')}</tr>" for r in body[1:]) + "</tbody></table></div>")
            rows.clear()
        if items:
            out.append("<ul>" + "".join(f'<li{" style=margin-left:1.2em" if deep else ""}>{_inline(t)}</li>' for deep, t in items) + "</ul>")
            items.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            close()
            if code is None:
                code = []
            else:
                out.append(f"<pre>{escape(chr(10).join(code))}</pre>")
                code = None
        elif code is not None:
            code.append(line)
        elif m := re.match(r"\s*(#+)\s+(.*)", line):
            close()
            out.append(f"<{'h3' if len(m[1]) <= 2 else 'h4'}>{_inline(m[2])}</{'h3' if len(m[1]) <= 2 else 'h4'}>")
        elif line.strip().startswith("|"):
            if items:
                close()
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif m := re.match(r"(\s*)(?:[-*+]|\d+[.、)])\s+(.*)", line):
            if rows:
                close()
            items.append((len(m[1]) >= 2, m[2]))
        else:
            close()
            if line.strip():
                out.append(f"<p>{_inline(line.strip())}</p>")
    if code:
        out.append(f"<pre>{escape(chr(10).join(code))}</pre>")
    close()
    return Markup("\n".join(out))


def prep_notes(prep):
    """整理目录里的说明。训练报告把它收进来，用户不用另外打开。"""
    path = next((f for f in sorted(prep.glob("*.md")) if f.name.lower() == "notes.md"), None) if prep else None
    try:
        text = path.read_text(encoding="utf-8-sig").strip() if path else ""
    except (OSError, UnicodeDecodeError):
        return None
    if not text:
        return None
    if len(text) > MAX_NOTES:
        text = text[:MAX_NOTES] + "\n\n（内容太长，后面的见原文件）"
    text = re.sub(r"\A#\s+[^\n]*\n+", "", text)  # 大标题和报告的小节标题重复
    return {"name": path.name, "html": rich(text), "md": re.sub(r"(?m)^#+(?=\s)", lambda m: "#" * min(6, len(m[0]) + (2 if len(m[0]) == 1 else 1)), text)}


# ---------------------------------------------------------------- 写文件

def _cell(value):
    """Markdown 表格里的一格。"""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _environment(html):
    env = Environment(loader=FileSystemLoader(ASSETS), autoescape=html, undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    env.filters.update(num=num, pct=pct, signed=signed, params=describe_params, cell=_cell, spaced=spaced, count="{:,}".format)
    env.globals.update(num=num, pct=pct)
    return env


def write(folder, f, test, train, predictions, args, prep):
    regression = f["task"] == "regression"
    unit = f" {f['unit']}" if f["unit"] else ""
    main = next(m for m in f["models"] if m["recommended"])
    data = chart_data(f, test, train, predictions, args.seed)
    context = {"f": f, "c": f["conclusion"], "regression": regression, "unit": unit, "main": main, "seed": args.seed, "data": embed(data),
               "now": f"{datetime.now():%Y-%m-%d %H:%M}", "candidates": [m for m in f["models"] if m["name"] != "baseline"],
               "scatter": {"shown": len(data["points"]), "total": data["total"]}, "worst": _worst(f, test, predictions),
               "notes": prep_notes(prep), "weak_bars": None, "factor_bars": None}
    if regression and f["weak"]["found"]:
        place = {k["label"]: i for i, k in enumerate(data["kinds"])}
        context["weak_bars"] = bars(
            f["weak"]["found"], lambda r: r["label"] + ("" if r["sure"] else "（不能确定）"), lambda r: r["value"],
            lambda r: (f"{r['rows']} 条记录，{r['blocks']} 个{f['split']['block_name']}\n平均误差 {num(r['value'])}{unit}，"
                       f"范围 {num(r['low'])} 至 {num(r['high'])}"), main["loss"], lambda r: place.get(r["label"]))
    useful = [r for r in f["importance"] if r["importance"] > 0][:MAX_BARS]
    if useful and main["versus_baseline"]["verdict"] != "none":
        context["factor_bars"] = bars(
            useful, lambda r: r["feature"], lambda r: r["importance"],
            lambda r: (f"打乱后误差增加 {num(r['importance'])}{unit}" if regression else f"打乱后综合得分下降 {num(r['importance'], 2)}")
            + f"\n重复 10 次的波动 ±{num(r['std'], 2)}")
    for name in ("report.html", "report.md"):
        (folder / name).write_text(_environment(name.endswith("html")).get_template(name + ".j2").render(**context), encoding="utf-8")


# ---------------------------------------------------------------- 预测新样品的报告

def prediction_conclusion(f):
    """预测报告首页的话。报告和命令行输出共用。"""
    regression, rows, checked = f["task"] == "regression", f["rows"], f["checked"]
    unit, n, k = f" {f['unit']}" if f["unit"] else "", len(rows), f["careful"]
    shown = lambda v: f"{num(v, 4)}{unit}" if regression else f"“{v}”"
    title = f"{n} 个新样品的“{f['target']}”已预测" + (f"，其中 {k} 个要谨慎使用" if k and k < n else "，但都要谨慎使用" if k else "")
    icon, paras, points = WARN if k else GOOD, [], []
    if f["useful"] == "none" or f["judgement"] == "unusable":
        icon, title = BAD, f"{n} 个新样品已预测，但这个模型还不可靠，不要据此做决定"
        paras.append("训练时，它在 test 上没有明显好过不用模型。")
    elif f["judgement"] == "exploratory":
        icon = WARN
        paras.append(f"训练时的 test 只有 {f['test']['blocks']} 个{f['known']['block_name']}，模型好不好还没有定论，下面的预测只能作为探索。")
    if regression:
        covered = f["test_covered"]
        if covered is None:
            span = "每个预测都附有范围，在和已有数据相近的情况下，十次里大约有九次实测值落在里面。"
        elif covered >= COVERED:
            span = f"每个预测都附有范围，目标是十次里大约有九次实测值落在里面，在 test 上检验是 {pct(covered)}。"
        else:
            span = (f"每个预测都附有范围，目标是十次里大约有九次实测值落在里面，但在 test 上检验只有 {pct(covered)} 落在范围内，"
                    "所以范围偏窄，要当作下限看。")
        paras.append(f"用{f['model']}预测。训练时，它在没见过的 test 样品上平均误差是 {num(f['test']['mae'])}{unit}。" + span)
        order = sorted(rows, key=lambda r: -r["pred"])
        if n > 1:
            say = lambda r: f"{r['name']}，{shown(r['pred'])}（范围 {num(r['low'])} 至 {num(r['high'])}{'，谨慎' if r['advice'] == '谨慎' else ''}）"
            points += [("预测最高", say(order[0]) + "。"), ("预测最低", say(order[-1]) + "。")]
        else:
            points.append(("预测", f"{rows[0]['name']}，{shown(rows[0]['pred'])}，范围 {num(rows[0]['low'])} 至 {num(rows[0]['high'])}。"))
    else:
        paras.append(f"用{f['model']}判断。训练时，它在没见过的 test 样品上正确率是 {pct(f['test']['accuracy'])}。"
                     "每个判断都附有以往同样情况下的正确率。")
        count = {}
        for r in rows:
            count[r["pred"]] = count.get(r["pred"], 0) + 1
        points.append(("判断结果", "，".join(f"“{c}”{v} 个" for c, v in sorted(count.items(), key=lambda t: -t[1])) + "。"))
    if k:
        points.append(("谨慎的原因", "、".join(f"{a}（{b} 个）" for a, b in sorted(f["reason_counts"].items(), key=lambda t: -t[1])) + "。同一个样品可能有几个原因。"))
    if checked:
        main = checked["models"][0]
        few = "" if checked["rows"] >= 20 else "数量不多，只能大致参考。"
        if regression:
            what = {"worse": "明显比报告中的大，用在这类样品上要小心", "better": "比报告中的小", "same": "和报告中的相近"}[checked["verdict"]]
            points.append(("和实测对照", f"有 {checked['rows']} 个已有实测值，平均误差 {num(main['now'])}{unit}，{what}（test 上是 {num(main['report'])}）。"
                                     f"{pct(checked['covered'])} 落在给出的范围内。{few}"))
        else:
            points.append(("和实测对照", f"有 {checked['rows']} 个已有实测结果，正确率 {pct(main['now'])}，test 上是 {pct(main['report'])}。{few}"))
    cautions = [f"预测的依据是{f['scope']}。用在别的情况下，误差可能更大。"]
    if regression and f["test_covered"] is not None and f["test_covered"] < COVERED:
        cautions.append(f"范围是按模型以往的误差算的。训练时在 test 上检验，只有 {pct(f['test_covered'])} 的实测值落在范围内，"
                        "没有达到九成。把范围当作乐观的估计，不要据此下结论。")
    if f["judgement"] in ("exploratory", "unusable"):
        cautions.append("test 太小，成绩和范围都还没有验证过。想确认，需要更多没参与训练的样品。")
    if not f["is_recommended"]:
        cautions.append(f"这次按指定用了{f['model']}，训练时推荐的是{f['recommended']}。" if f["recommended"] else f"这次按指定用了{f['model']}，它不是训练时推荐的模型。")
    if f["reason_counts"].keys() & {"超出已有范围", "没见过的类别", "和已有样品都不像"}:
        cautions.append("超出已有范围，或和已有样品都不像时，模型没有相近的经验，实际误差可能超出给出的范围。" if regression else
                        "超出已有范围，或和已有样品都不像时，模型没有相近的经验，实际正确率可能更低。")
    if f["twins"]:
        cautions.append(f"有 {f['twins']} 个样品的输入和已有样品完全相同，已有的实测值见“最像的已有样品”一列。")
    if f["judgement"] == "conflict":
        cautions.append("训练时 train 和 test 的结论相反，还不能确定用哪个模型。各模型的预测都列在表里，可以对照着看。")
    cautions += f["notes"] + f["alerts"]
    steps = ["先挑几个可参考的样品做实验，把实测值填进表里再预测一次，就能核对误差。"] if not checked else ["把这批实测结果并进原来的数据重新训练，模型会更准。"]
    if k:
        steps.append("谨慎的样品如果很重要，先做实验，再把结果加进数据重新训练。")
    text = f"{title}。" + "".join(paras) + "".join(f"{a}：{b}" for a, b in points) + "".join(f["notes"])
    return {"icon": icon, "title": spaced(title), "paras": [spaced(p) for p in paras], "points": [(a, spaced(b)) for a, b in points],
            "cautions": [spaced(c) for c in cautions], "steps": [spaced(s) for s in steps], "text": spaced(text)}


def write_prediction(folder, f):
    regression = f["task"] == "regression"
    data = {k: f[k] for k in ("task", "target", "unit", "rows", "id_name", "other_models", "known")} | {"checked": bool(f["checked"])}
    context = {"f": f, "c": f["conclusion"], "regression": regression, "unit": f" {f['unit']}" if f["unit"] else "", "data": embed(data),
               "now": f"{datetime.now():%Y-%m-%d %H:%M}"}
    for name in ("prediction.html", "prediction.md"):
        text = _environment(name.endswith("html")).get_template(name + ".j2").render(**context)
        (folder / name.replace("prediction", "report")).write_text(text, encoding="utf-8")
