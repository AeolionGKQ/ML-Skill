"""把结果写成新手能看懂的单文件 HTML 报告。所有数字都来自 metrics.json 中的同一份数据。"""
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup, escape

ASSETS = Path(__file__).resolve().parent.parent / "assets"
MAX_POINTS = 1500          # 散点太多时只画一部分，避免文件过大
MAX_BARS = 10

ADVICE = {
    "clear": "可以用来初步筛选样品、安排实验的先后。关键决定仍要以实测为准。",
    "slight": "有一点帮助，但提升有限。可以当作参考，不适合单独用来做决定。",
    "none": "不建议使用这个模型。它的预测和不用模型直接猜差不多。",
    "exploratory": "先不要用来做决定。数据太少，这些数字换一批数据就可能明显变化。",
}


def num(value, digits=3):
    """保留三位有效数字，不用科学计数法。"""
    if value is None or not math.isfinite(value):
        return "—"
    if value == 0:
        return "0"
    places = min(max(0, digits - 1 - math.floor(math.log10(abs(value)))), 8)
    return f"{value:,.{places}f}"


def tick(value):
    text = num(value, 4)
    return text.rstrip("0").rstrip(".") if "." in text else text


def pct(value):
    return f"{value * 100:.0f}%"


# ---------------------------------------------------------------- 文字

def conclusion(f):
    """一句话结论、能不能用、注意事项。报告和命令行输出共用。"""
    c, unit = f["comparison"], f" {f['unit']}" if f["unit"] else ""
    final, base = f["final"], f["baseline"]
    if f["task"] == "regression":
        change = c["gain"]
        versus = (f"误差降低了 {pct(change)}" if change >= 0.005 else
                  f"误差反而高了 {pct(-change)}" if change <= -0.005 else "两者几乎一样")
        headline = f"预测{f['target']}，平均误差约 {num(final['mae'])}{unit}"
        detail = f"直接猜中位数的平均误差是 {num(base['mae'])}{unit}，{versus}。"
        usual = f"十次预测里大约有九次，误差不超过 {num(final['abs_error_p90'])}{unit}。"
    else:
        headline = f"预测{f['target']}，正确率 {pct(final['accuracy'])}"
        detail = (f"总是猜最常见的类别，正确率是 {pct(base['accuracy'])}。"
                  f"兼顾每个类别的综合得分（宏平均 F1）是 {num(final['macro_f1'], 2)}，"
                  f"总是猜最常见的类别只有 {num(base['macro_f1'], 2)}。")
        weak = min(final["classes"], key=lambda r: r["recall"])
        usual = f"最难认出的是“{weak['class']}”，{weak['support']} 个里认出了 {round(weak['recall'] * weak['support'])} 个。"

    verdict = f"判断：{c['verdict_text']}。"
    if c["verdict"] == "none" and c["gain"] > 0:
        verdict += "虽然数字上略好，但不能排除只是碰巧。"
    cautions = [f"这个成绩代表{f['validation']['scope']}。"]
    if f["validation"]["exploratory"]:
        cautions.append(f"{'，'.join(f['validation']['reasons'])}，所以只能算探索性结果。")
    if len(f["groups"]) > 1:
        worst = f["groups"][0]
        if f["task"] == "regression":
            cautions.append(f"{f['group_name']} {worst['group']} 的误差最大，平均 {num(worst['mae'])}{unit}，"
                            "用在类似样品上要小心。")
        else:
            cautions.append(f"{f['group_name']} {worst['group']} 的正确率最低，只有 {pct(worst['accuracy'])}，"
                            "用在类似样品上要小心。")
    cautions.extend(f["notes"])

    steps = {
        "clear": ["挑几个新样品，先预测再实测，确认误差和这里相近。"],
        "slight": ["补充数据，尤其是误差最大的那些情况，再重新训练。", "想想有没有影响结果、但还没记录的因素。"],
        "none": ["检查是否缺少真正影响结果的因素。", "检查目标的测量误差是不是本来就很大。", "补充数据后再试。"],
        "exploratory": ["先补充数据，再重新训练。优先增加新的批次或样品，而不是重复测量。"],
    }[c["verdict"]]
    return {"headline": headline, "detail": detail, "usual": usual, "verdict": verdict,
            "advice": ADVICE[c["verdict"]], "cautions": cautions, "next_steps": steps,
            "text": f"{headline}。{detail}{verdict}选用的算法是{f['algorithm']['label']}。{cautions[0]}"
                    + (cautions[1] if f["validation"]["exploratory"] else "")}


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


def scatter(evaluation, f, seed):
    """真实值与预测值。误差最大的分组单独标出。"""
    actual, predicted = evaluation["actual"].to_numpy(float), evaluation["predicted"].to_numpy(float)
    low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    pad = (high - low) * 0.04 or 1
    low, high = low - pad, high + pad
    left, top, size = 64, 12, 440
    x = lambda v: left + (v - low) / (high - low) * size
    y = lambda v: top + size - (v - low) / (high - low) * size

    worst = f["groups"][0]["group"] if len(f["groups"]) > 1 else None
    index = np.arange(len(actual))
    if len(index) > MAX_POINTS:
        index = np.sort(np.random.default_rng(seed).choice(index, MAX_POINTS, replace=False))
    unit = f" {f['unit']}" if f["unit"] else ""
    parts = [f'<svg class="scatter" viewBox="0 0 {left + size + 16} {top + size + 56}" role="img" '
             f'aria-label="真实值与预测值对照图，点越靠近斜线预测越准">']
    for t in _ticks(low, high):
        parts.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{top + size}"/>'
                     f'<line class="grid" x1="{left}" x2="{left + size}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                     f'<text class="tick" x="{x(t):.1f}" y="{top + size + 20}" text-anchor="middle">{tick(t)}</text>'
                     f'<text class="tick" x="{left - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{tick(t)}</text>')
    parts.append(f'<line class="axis" x1="{left}" x2="{left + size}" y1="{top + size}" y2="{top + size}"/>'
                 f'<line class="ideal" x1="{x(low)}" y1="{y(low)}" x2="{x(high)}" y2="{y(high)}"/>'
                 f'<text class="tick" x="{left + size / 2}" y="{top + size + 46}" text-anchor="middle">真实值{escape(unit)}</text>'
                 f'<text class="tick" transform="translate(14 {top + size / 2}) rotate(-90)" text-anchor="middle">预测值{escape(unit)}</text>')
    groups = evaluation["group"].astype(str).to_numpy() if "group" in evaluation else None
    order = sorted(index, key=lambda i: groups is not None and groups[i] == worst)
    for i in order:
        flag = worst is not None and groups[i] == worst
        tip = f"预测 {num(predicted[i], 4)}{unit}，真实 {num(actual[i], 4)}{unit}\n样品 {evaluation['sample'].iloc[i]}"
        if groups is not None:
            tip += f"，{f['group_name']} {groups[i]}"
        parts.append(f'<circle class="{"dot worst" if flag else "dot"}" cx="{x(actual[i]):.1f}" '
                     f'cy="{y(predicted[i]):.1f}" r="4.5" data-tip="{escape(tip)}"/>')
    parts.append("</svg>")
    return {"svg": Markup("".join(parts)), "worst": worst,
            "shown": len(index), "total": len(actual)}


def bars(rows, label, value, tip, highlight=lambda i, r: False, mark=None):
    """横向条形的数据：宽度按最大值折算，mark 是参考线所在的数值。"""
    top = max([value(r) for r in rows] + ([mark] if mark is not None else []) + [1e-12])
    return {"mark": None if mark is None else mark / top * 100,
            "rows": [{"label": label(r), "value": value(r), "width": max(value(r), 0) / top * 100,
                      "tip": tip(r), "strong": highlight(i, r)} for i, r in enumerate(rows)]}


def _worst_samples(evaluation, f, limit=8):
    if f["task"] == "regression":
        rows = evaluation.assign(_a=evaluation["error"].abs()).nlargest(limit, "_a")
    else:
        rows = evaluation[~evaluation["correct"]].head(limit)
    return rows.to_dict("records")


def write(path, f, board, evaluation, args):
    regression = f["task"] == "regression"
    unit = f" {f['unit']}" if f["unit"] else ""
    context = {"f": f, "c": f["conclusion"], "board": board, "regression": regression, "unit": unit,
               "now": f"{datetime.now():%Y-%m-%d %H:%M}", "command_seed": args.seed,
               "score": (lambda e: e["loss"]) if regression else (lambda e: 1 - e["loss"]),
               "scatter": scatter(evaluation, f, args.seed) if regression else None,
               "worst_samples": _worst_samples(evaluation, f), "group_bars": None, "factor_bars": None}

    done = [e for e in board if e["loss"] is not None]
    context["board_max"] = max([e["loss"] if regression else 1 - e["loss"] for e in done] + [1e-12])

    if len(f["groups"]) > 1:
        shown = f["groups"][:MAX_BARS]
        context["group_total"] = len(f["groups"])
        key = "mae" if regression else "accuracy"
        context["group_bars"] = bars(
            shown, lambda r: r["group"], lambda r: r[key],
            lambda r: (f"平均误差 {num(r['mae'])}{unit}\n直接猜中位数 {num(r['baseline_mae'])}{unit}，共 {r['rows']} 行"
                       if regression else
                       f"正确率 {pct(r['accuracy'])}\n总猜最常见类别 {pct(r['baseline_accuracy'])}，共 {r['rows']} 行"),
            lambda i, r: i == 0, f["final"]["mae"] if regression else f["final"]["accuracy"])
    useful = [r for r in f["importance"] if r["importance"] > 0][:MAX_BARS]
    if useful and f["comparison"]["verdict"] != "none":
        context["factor_bars"] = bars(
            useful, lambda r: r["feature"], lambda r: r["importance"],
            lambda r: (f"打乱后误差增加 {num(r['importance'])}{unit}\n重复 10 次的波动 ±{num(r['std'], 2)}" if regression else
                       f"打乱后综合得分下降 {num(r['importance'], 2)}\n重复 10 次的波动 ±{num(r['std'], 2)}"))
    if not regression:
        matrix = f["final"]["confusion"]["matrix"]
        context["matrix"] = [[{"n": n, "share": n / max(sum(row), 1)} for n in row] for row in matrix]

    env = Environment(loader=FileSystemLoader(ASSETS), autoescape=True, undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True)
    env.filters.update(num=num, pct=pct)
    env.globals.update(num=num, pct=pct)
    path.write_text(env.get_template("report.html.j2").render(**context), encoding="utf-8")
