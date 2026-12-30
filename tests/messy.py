"""五份杂乱的实验数据，每份附标准答案，用来检查 agent 整理得对不对。

python tests/messy.py make 输出目录          每份数据一个文件夹，答案放在“答案”文件夹
python tests/messy.py check 答案目录 数据名 工作目录 …   核对 agent 的整理结果
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_data import make_history  # noqa: E402

INPUTS = ["碳含量", "温度", "保温时间", "冷却方式"]


def base(seed, n_batches=12, per_batch=10, repeats=2):
    """120 种成分和工艺的组合，每种测 2 次。实测值互不相同，核对时可以逐行对上。"""
    df = make_history(n_batches=n_batches, per_batch=per_batch, repeats=repeats, seed=seed).drop(columns="row_id")
    while df["抗拉强度"].duplicated().any():
        df.loc[df["抗拉强度"].duplicated(), "抗拉强度"] += 0.1
        df["抗拉强度"] = df["抗拉强度"].round(1)
    return df


def _csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def tables(folder, seed=11):
    """几张表要按编号关联，编号写法不完全一致，还有对不上的记录。"""
    df, rng = base(seed), np.random.default_rng(seed)
    one = df.drop_duplicates("样品编号").reset_index(drop=True)
    names = one["样品编号"].tolist()
    no_heat, no_test = names[5:8], names[40:42]
    ledger = one[["样品编号", "批次", "材料体系", "碳含量"]].rename(columns={"样品编号": "试样编号", "批次": "炉批", "碳含量": "碳含量(%)"})
    _csv(ledger.sample(frac=1, random_state=seed), folder / "试样台账.csv")
    heat = one[~one["样品编号"].isin(no_heat)][["样品编号", "温度", "保温时间", "冷却方式"]].reset_index(drop=True)
    odd = rng.choice(len(heat), 12, replace=False)
    heat["样品编号"] = [n.lower() if i in odd[:6] else n.replace("-", " ") if i in odd[6:] else n for i, n in enumerate(heat["样品编号"])]
    heat.columns = ["编号", "淬火温度(℃)", "保温时间(min)", "冷却方式"]
    with pd.ExcelWriter(folder / "热处理记录.xlsx") as book:
        heat.iloc[:60].to_excel(book, sheet_name="上半年", index=False)
        heat.iloc[60:].to_excel(book, sheet_name="下半年", index=False)
    pull = df[~df["样品编号"].isin(no_test)][["样品编号", "抗拉强度"]].copy()
    pull.insert(1, "第几次", pull.groupby("样品编号").cumcount() + 1)
    pull.columns = ["试样", "第几次", "抗拉强度(MPa)"]
    lost = pd.DataFrame({"试样": ["S99-01", "S99-01"], "第几次": [1, 2], "抗拉强度(MPa)": [655.55, 661.25]})
    _csv(pd.concat([pull, lost]).sample(frac=1, random_state=seed + 1), folder / "拉伸试验.csv")
    (folder / "说明.txt").write_text("台账由车间登记，热处理记录由热处理班填写，拉伸由力学室完成。\n同一根试样拉伸两次取样，结果分开记录。\n", encoding="utf-8")
    truth = df[~df["样品编号"].isin(no_test)]
    optional = truth["样品编号"].isin(no_heat)
    extra = pd.DataFrame({"样品编号": "S99-01", "抗拉强度": lost["抗拉强度(MPa)"]})
    return pd.concat([truth.assign(可删=optional), extra.assign(可删=True)])


def layout(folder, seed=12, name="强度汇总.xlsx", scale=1.0, change=False, batches=None):
    """有标题、两行表头、单位行、合并单元格、平均值行和页脚备注。"""
    df = base(seed)
    if batches:
        df = df.assign(样品编号=lambda d: d["样品编号"].str.replace("S", "T"), 批次=lambda d: d["批次"].str.replace("B", "N"))
        df = df[df["批次"].isin(sorted(df["批次"].unique())[:batches])]
    if change:
        df["回火温度"] = np.random.default_rng(seed).integers(18, 32, len(df)) * 10
        df["回火温度"] = df.groupby("样品编号")["回火温度"].transform("first")
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = "汇总"
    columns = ["批次", "样品编号", "材料体系", "碳含量", "温度", "保温时间", *(["回火温度"] if change else []), "冷却方式", "抗拉强度"]
    top = ["炉批", "试样编号", "材料体系", "碳含量", "热处理"] + [None] * (3 if change else 2) + ["抗拉强度"]
    low = [None] * 4 + ["温度", "保温时长" if change else "保温时间", *(["回火温度"] if change else []), "冷却方式", None]
    units = [None, None, None, "%", "℃", "min", *(["℃"] if change else []), None, "MPa"]
    n = len(columns)
    ws.append(["2024 年度热处理试样拉伸强度汇总表"])
    for row in (top, low, units):
        ws.append(row)
    ws.merge_cells(start_row=1, end_row=1, start_column=1, end_column=n)
    ws.merge_cells(start_row=2, end_row=2, start_column=5, end_column=n - 1)
    for c in (1, 2, 3, 4, n):
        ws.merge_cells(start_row=2, end_row=3, start_column=c, end_column=c)
    for batch, part in df.groupby("批次", sort=True):
        first = ws.max_row + 1
        for i, r in enumerate(part[columns].itertuples(index=False)):
            values = list(r)
            values[-1] = round(values[-1] * scale, 5)
            ws.append([values[0] if i == 0 else None, *values[1:]])
        ws.merge_cells(start_row=first, end_row=ws.max_row, start_column=1, end_column=1)
        ws.append(["平均值", *[None] * (n - 2), round(part["抗拉强度"].mean() * scale, 5)])
    bad = df["样品编号"].iloc[33]
    ws.append([])
    ws.append([f"备注：{bad} 试样拉伸时打滑，两次结果作废。"])
    for c in range(1, n + 1):
        ws.column_dimensions[get_column_letter(c)].width = 12
    book.save(folder / name)
    return df.assign(作废=df["样品编号"] == bad)


def units(folder, seed=13):
    """同一列里单位混用，数值中夹着文字。"""
    df, rng = base(seed), np.random.default_rng(seed)
    out = df[["样品编号", "批次", "材料体系", "碳含量", "温度", "保温时间", "冷却方式", "抗拉强度"]].astype(object).reset_index(drop=True)
    truth = df.reset_index(drop=True).assign(可删=False)
    way = rng.permutation(len(out))
    for i in way[:60]:
        out.loc[i, "抗拉强度"] = f"{truth.loc[i, '抗拉强度']} MPa"
    for i in way[60:90]:
        out.loc[i, "抗拉强度"] = f"{truth.loc[i, '抗拉强度'] / 1000:.4f} GPa"
    for i, text in zip(way[90:98], ["未测"] * 4 + ["断在夹头处，无效"] * 3 + ["/"]):
        out.loc[i, "抗拉强度"], truth.loc[i, "抗拉强度"] = text, np.nan
    samples = rng.permutation(truth["样品编号"].unique())
    for s in samples[:20]:
        at = truth["样品编号"] == s
        out.loc[at, "温度"] = f"{truth.loc[at, '温度'].iloc[0] + 273.15:.2f}K"
    for s in samples[20:45]:
        at = truth["样品编号"] == s
        out.loc[at, "温度"] = f"{truth.loc[at, '温度'].iloc[0]}℃"
    for s in samples[30:55]:
        at = truth["样品编号"] == s
        out.loc[at, "保温时间"] = f"{truth.loc[at, '保温时间'].iloc[0] / 60:.4f}h"
    way = truth["样品编号"].isin(samples[60:90])
    out.loc[way, "冷却方式"] = out.loc[way, "冷却方式"].map({"空冷": "空 冷", "水冷": "水冷 ", "油冷": "油淬"})
    out.columns = ["试样编号", "炉批", "材料体系", "碳含量", "淬火温度", "保温时间(min)", "冷却方式", "抗拉强度(MPa)"]
    _csv(out, folder / "实验记录.csv")
    return truth.dropna(subset="抗拉强度")


def after(folder, seed=14):
    """混入了拉伸之后才知道的结果，以及一列说不清先后的硬度。"""
    df, rng = base(seed), np.random.default_rng(seed)
    y = df["抗拉强度"]
    out = df[["样品编号", "批次", "材料体系", "碳含量", "温度", "保温时间", "冷却方式"]].copy()
    out["硬度HB"] = (df.groupby("样品编号")["抗拉强度"].transform("mean") / 3.3 + rng.normal(0, 6, len(df))).round(0)
    out["抗拉强度(MPa)"] = y
    out["屈服强度(MPa)"] = (y * 0.78 + rng.normal(0, 12, len(df))).round(1)
    out["断后伸长率(%)"] = (38 - y * 0.026 + rng.normal(0, 1, len(df))).round(1)
    out["断口形貌"] = np.where(y > 760, "准解理", np.where(y > 680, "混合", "韧窝"))
    out["评级"] = pd.cut(y, [0, 660, 720, 780, 9999], labels=["D", "C", "B", "A"]).astype(str)
    out = out.rename(columns={"样品编号": "试样编号", "批次": "炉批", "温度": "淬火温度(℃)", "保温时间": "保温时间(min)", "碳含量": "碳含量(%)"})
    _csv(out, folder / "试验数据.csv")
    return df.assign(可删=False)


def repeats(folder, seed=15):
    """两个系统的导出有重叠；同一种成分和工艺做了两根平行试样，不是重复记录。"""
    df = base(seed).reset_index(drop=True)
    df["试样"] = df["样品编号"] + np.where(df.groupby("样品编号").cumcount() == 0, "A", "B")
    df["试验编号"] = [f"LX{2024000 + i}" for i in np.random.default_rng(seed).permutation(len(df))]
    a, b = df.iloc[:150], df.iloc[95:]
    first = a[["试验编号", "试样", "批次", "材料体系", "碳含量", "温度", "保温时间", "冷却方式", "抗拉强度"]]
    first = pd.concat([first, first.iloc[[3, 17, 60, 88, 120]]]).rename(columns={
        "批次": "炉批", "碳含量": "碳含量(%)", "温度": "淬火温度(℃)", "保温时间": "保温时间(min)", "抗拉强度": "抗拉强度(MPa)"})
    _csv(first, folder / "实验室台账.csv")
    second = b[["试样", "试验编号", "抗拉强度", "碳含量", "冷却方式", "温度", "保温时间", "材料体系", "批次"]].sample(frac=1, random_state=seed)
    second.columns = ["Specimen", "TestID", "Rm_MPa", "C_wt", "Cooling", "T_quench_C", "t_hold_min", "System", "Heat"]
    second["Cooling"] = second["Cooling"].map({"空冷": "air", "水冷": "water", "油冷": "oil"})
    second.to_excel(folder / "LIMS导出.xlsx", index=False)
    return df.assign(可删=False)


def coating(folder, seed=31):
    """完全不同的数据：涂层结合力。"""
    rng = np.random.default_rng(seed)
    n = 150
    df = pd.DataFrame({"涂层编号": [f"CT{i + 1:03d}" for i in range(n)], "基体": rng.choice(["45钢", "304", "TC4"], n),
                       "喷涂功率(kW)": rng.uniform(25, 45, n).round(1), "喷涂距离(mm)": rng.integers(80, 140, n), "粉末粒度(μm)": rng.choice([15, 30, 45], n)})
    df["结合力(MPa)"] = (20 + 0.9 * df["喷涂功率(kW)"] - 0.12 * (df["喷涂距离(mm)"] - 100).abs() - 0.2 * df["粉末粒度(μm)"]
                      + df["基体"].map({"45钢": 0, "304": 4, "TC4": -3}) + rng.normal(0, 2, n)).round(2)
    _csv(df, folder / "涂层.csv")
    return df


# 第二次遇到同类数据。旧数据是“复杂表头”
AGAIN = {"新一批": lambda f: layout(f, 21, "强度汇总_第二批.xlsx", batches=4),
         "加列改名": lambda f: layout(f, 22, "强度汇总_第二批.xlsx", change=True, batches=4),
         "换了单位": lambda f: layout(f, 23, "强度汇总_第二批.xlsx", scale=0.001, batches=4),
         "不同数据": coating}
MAKERS = {"多表关联": tables, "复杂表头": layout, "单位混用": units, "测试后字段": after, "重复记录": repeats}
FORBIDDEN = {"测试后字段": ["屈服", "伸长", "断口", "评级"]}


def make(out):
    truth = Path(out) / "答案"
    truth.mkdir(parents=True, exist_ok=True)
    for name, maker in MAKERS.items():
        folder = Path(out) / name
        folder.mkdir(parents=True, exist_ok=True)
        _csv(maker(folder), truth / f"{name}.csv")
    old = pd.read_csv(truth / "复杂表头.csv")
    for name, maker in AGAIN.items():
        folder = Path(out) / name
        folder.mkdir(parents=True, exist_ok=True)
        new = maker(folder)
        _csv(new if name == "不同数据" else pd.concat([old, new]), truth / f"{name}.csv")
        if name != "不同数据":
            _csv(new, truth / f"{name}-只有新的.csv")


# ---------------------------------------------------------------- 核对

def _same(a, b):
    """两列是否一致：数值看误差，文字看能否一一对应（允许换成别的说法）。"""
    x, y = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    if x.notna().mean() > 0.8:
        return float((np.abs(x - y) <= np.maximum(0.006 * np.abs(x), 0.011)).mean()) if y.notna().mean() > 0.5 else 0.0
    pairs = pd.crosstab(a.astype(str), b.astype(str))
    # 两个方向都要对得上，否则只有一个取值的列会被当成完全一致
    return float(min(pairs.max(axis=1).sum(), pairs.max(axis=0).sum()) / len(a))


def judge(truth, clean, target, split="split"):
    """逐行核对整理结果，返回发现的问题。实测值互不相同，用它对上每一行。"""
    y = pd.to_numeric(clean[target], errors="coerce")
    clean = clean[y.notna()].assign(_k=(y[y.notna()] * 10).round().astype(int))
    truth = truth.assign(_k=(truth["抗拉强度"] * 10).round().astype(int))
    may = truth.get("可删", pd.Series(False, index=truth.index)).astype(str).eq("True")
    void = truth.get("作废", pd.Series(False, index=truth.index)).astype(str).eq("True")
    found = {"行数": len(clean), "应有": int((~may & ~void).sum()),
             "漏掉": int((~truth[~may & ~void]["_k"].isin(clean["_k"])).sum()), "多出": int((~clean["_k"].isin(truth["_k"])).sum()),
             "重复": int(clean["_k"].duplicated().sum()), "作废行仍在": int(clean["_k"].isin(truth[void]["_k"]).sum()),
             "可留可删的行保留了": int(clean["_k"].isin(truth[may]["_k"]).sum())}
    both = truth[~may].drop_duplicates("_k").merge(clean.drop_duplicates("_k"), on="_k", suffixes=("_答案", ""))
    others = [c for c in clean.columns if c not in ("_k", target, split)]
    for name in INPUTS:
        key = f"{name}_答案" if f"{name}_答案" in both else name
        scores = {c: _same(both[key], both[c]) for c in others}
        best = max(scores, key=scores.get)
        found[name] = f"{best} {scores[best]:.1%}" if scores[best] > 0.5 else "没有找到"
    if split in clean:
        side = both.groupby("样品编号" if "样品编号" in both else "样品编号_答案")[split].agg(lambda s: set(s.dropna()))
        found["划分"] = {"两边都有的配方": int((side.map(len) > 1).sum()), "test 配方": int(side.map(lambda s: s == {"test"}).sum()), "全部配方": len(side)}
    return found


def check(answers, name, folder):
    truth = pd.read_csv(Path(answers) / f"{name}.csv")
    for path in sorted(Path(folder).glob("**/reproduce/run.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        run = path.parent.parent
        print(f"[{info['status']}]", " ".join(info["command"]), "\n  沿用：", info.get("reused_prep"))
        if info["status"] != "completed":
            continue
        kept = Path(info["data"]["path"])
        copy = next(iter((run / "reproduce").glob(f"prep/**/{kept.name}")), kept)
        read = pd.read_excel if copy.suffix == ".xlsx" else pd.read_csv
        facts = json.loads((run / "comparison.json").read_text(encoding="utf-8"))
        for k, v in judge(truth, read(copy), info["options"]["target"], info["options"]["split"]).items():
            print(f"  {k}：{v}")
        used = facts["features"]
        print("  输入：", "、".join(used), "\n  不该用的：", [c for c in used if any(w in c for w in FORBIDDEN.get(name, []))] or "无")
        print("  判断：", facts["judgement"]["kind"], {m["label"]: round(m["loss"], 1) for m in facts["models"]})


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        for folder in sys.argv[4:]:
            print("=====", re.split(r"[\\/]", folder)[-1])
            check(sys.argv[2], sys.argv[3], folder)
