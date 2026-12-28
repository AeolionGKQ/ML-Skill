"""把结果写成新手能看懂的单文件 HTML 报告。所有数字都来自 comparison.json 中的同一份数据。"""
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup, escape

from models import describe_params

ASSETS = Path(__file__).resolve().parent.parent / "assets"
MAX_POINTS = 600           # 每张散点图最多画这么多点，避免文件过大
MAX_BARS = 10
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
    text = f"{title}。" + "".join(paras) + "".join(f"{a}：{b}" for a, b in points) + "".join(f["alerts"])
    return {"icon": icon, "title": spaced(title), "paras": [spaced(p) for p in paras], "points": [(a, spaced(b)) for a, b in points],
            "cautions": [spaced(c) for c in cautions], "steps": [spaced(s) for s in steps], "text": spaced(text)}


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


# ---------------------------------------------------------------- 图形

def _ticks(low, high, count=5):
    """整齐的刻度。"""
    span = high - low
    if span <= 0:
        return [low]
    step = 10 ** math.floor(math.log10(span / count))
    step *= next(m for m in (1, 2, 5, 10) if span / (step * m) <= count)
    first = math.ceil(low / step - 1e-9)
    return [k * step for k in range(first, math.floor(high / step + 1e-9) + 1)]


def scatters(f, test, predictions, seed):
    """每个模型一张实测与预测对照图，坐标范围相同，方便比较。"""
    names = [m["name"] for m in f["models"] if m["name"] != "baseline"]
    values = np.concatenate([test.y, *(predictions[n] for n in names)])
    low, high = values.min(), values.max()
    pad = (high - low) * 0.04 or 1
    low, high = low - pad, high + pad
    left, top, size = 50, 8, 260
    x = lambda v: left + (v - low) / (high - low) * size
    y = lambda v: top + size - (v - low) / (high - low) * size
    index = np.arange(len(test.y))
    if len(index) > MAX_POINTS:
        index = np.sort(np.random.default_rng(seed).choice(index, MAX_POINTS, replace=False))
    unit, line = (f" {f['unit']}" if f["unit"] else ""), f["high"]["threshold"]
    figures = []
    for m in f["models"]:
        if m["name"] == "baseline":
            continue
        pred = predictions[m["name"]]
        parts = [f'<svg class="scatter" viewBox="0 0 {left + size + 10} {top + size + 44}" role="img" '
                 f'aria-label="{escape(m["label"])}的实测值与预测值对照图，点越靠近斜线预测越准">']
        for t in _ticks(low, high, 4):
            parts.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{top + size}"/>'
                         f'<line class="grid" x1="{left}" x2="{left + size}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                         f'<text class="tick" x="{x(t):.1f}" y="{top + size + 17}" text-anchor="middle">{tick(t)}</text>'
                         f'<text class="tick" x="{left - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{tick(t)}</text>')
        parts.append(f'<line class="axis" x1="{left}" x2="{left + size}" y1="{top + size}" y2="{top + size}"/>'
                     f'<line class="ideal" x1="{x(low)}" y1="{y(low)}" x2="{x(high)}" y2="{y(high)}"/>'
                     f'<text class="tick" x="{left + size / 2}" y="{top + size + 37}" text-anchor="middle">实测值{escape(unit)}</text>')
        if low < line < high:
            parts.append(f'<line class="limit" x1="{x(line):.1f}" x2="{x(line):.1f}" y1="{top}" y2="{top + size}"/>')
        for i in index:
            tip = (f"实测 {num(test.y[i], 4)}{unit}，预测 {num(pred[i], 4)}{unit}\n"
                   f"{f['split']['block_name']} {test.block_labels[i]}")
            parts.append(f'<circle class="dot" cx="{x(test.y[i]):.1f}" cy="{y(pred[i]):.1f}" r="3.6" data-tip="{escape(tip)}"/>')
        figures.append({"label": m["label"], "recommended": m["recommended"], "svg": Markup("".join(parts) + "</svg>"), "loss": m["loss"]})
    return {"figures": figures, "shown": len(index), "total": len(test.y)}


def bars(rows, label, value, tip, mark=None):
    """横向条形的数据：宽度按最大值折算，mark 是参考线所在的数值。"""
    top = max([value(r) for r in rows] + ([mark] if mark is not None else []) + [1e-12])
    return {"mark": None if mark is None else mark / top * 100,
            "rows": [{"label": label(r), "value": value(r), "width": max(value(r), 0) / top * 100, "tip": tip(r)} for r in rows]}


def _worst(f, test, predictions):
    """推荐模型误差最大的记录，同时列出其他模型的预测。"""
    main = predictions[f["recommended"]]
    if f["task"] == "regression":
        order = np.argsort(-np.abs(main - test.y), kind="stable")[:WORST]
    else:
        order = np.flatnonzero(main != test.y)[:WORST]
    names = [m["name"] for m in f["models"] if m["name"] != "baseline"]
    return [{"block": test.block_labels[i], "row_id": test.row_id[i], "source": test.source[i] if test.source is not None else None,
             "actual": test.y[i], "predicted": [predictions[n][i] for n in names]} for i in order]


def write(path, f, test, predictions, args):
    regression = f["task"] == "regression"
    unit = f" {f['unit']}" if f["unit"] else ""
    main = next(m for m in f["models"] if m["recommended"])
    context = {"f": f, "c": f["conclusion"], "regression": regression, "unit": unit, "main": main, "seed": args.seed,
               "now": f"{datetime.now():%Y-%m-%d %H:%M}", "candidates": [m for m in f["models"] if m["name"] != "baseline"],
               "worst": _worst(f, test, predictions), "scatter": None, "weak_bars": None, "factor_bars": None, "matrix": None}
    if regression:
        context["scatter"] = scatters(f, test, predictions, args.seed)
        if f["weak"]["found"]:
            context["weak_bars"] = bars(
                f["weak"]["found"], lambda r: r["label"] + ("" if r["sure"] else "（不能确定）"), lambda r: r["value"],
                lambda r: (f"{r['rows']} 条记录，{r['blocks']} 个{f['split']['block_name']}\n平均误差 {num(r['value'])}{unit}，"
                           f"范围 {num(r['low'])} 至 {num(r['high'])}"), main["loss"])
    else:
        table = main["test"]["confusion"]["matrix"]
        context["matrix"] = [[{"n": n, "share": n / max(sum(row), 1)} for n in row] for row in table]
    useful = [r for r in f["importance"] if r["importance"] > 0][:MAX_BARS]
    if useful and main["versus_baseline"]["verdict"] != "none":
        context["factor_bars"] = bars(
            useful, lambda r: r["feature"], lambda r: r["importance"],
            lambda r: (f"打乱后误差增加 {num(r['importance'])}{unit}" if regression else f"打乱后综合得分下降 {num(r['importance'], 2)}")
            + f"\n重复 10 次的波动 ±{num(r['std'], 2)}")

    env = Environment(loader=FileSystemLoader(ASSETS), autoescape=True, undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True)
    env.filters.update(num=num, pct=pct, signed=signed, params=describe_params)
    env.globals.update(num=num, pct=pct)
    path.write_text(env.get_template("report.html.j2").render(**context), encoding="utf-8")
