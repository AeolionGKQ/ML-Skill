"""读取整理好的表，拦截不合格的输入，并确定哪些列能当作输入。"""
import csv
import difflib
import io
import re
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from contract import ask, invalid, question

# ---- 默认阈值，集中放在这里方便调整 ----
MAX_FILE_MB = 200          # 单个文件上限
MAX_UNPACKED_MB = 500      # 压缩格式解开后的合计上限
MAX_ENTRIES = 1000         # 压缩格式内的文件数上限
MOSTLY_NUMERIC = 0.8       # 达到这个比例能解析为数值，就视为“数值列里混了文字”
FEW_INTEGERS = 10          # 整数目标不超过这么多种取值时，要问是数值还是类别
NEAR_COPY = 0.999          # 与目标的相关系数超过它就要用户确认
VERY_CLOSE = 0.97          # 超过它不打断，但在结果里提醒
REPEATED = 0.3             # 有这么多行只差一列不同时，提醒可能是同一样品
MIN_SAMPLES = 10           # train 中的独立样品少于它就停止
MIN_PER_CLASS = 5          # 每个类别至少要有的独立样品数
UNEVEN = 0.25              # train 与 test 的目标值分布相差超过它就提醒

MISSING = {"", "na", "n/a", "nan", "null", "none", "-", "—", "–", "/"}
BATCH_HINT = re.compile(r"配方|批次|批号|炉号|炉次|炉批|文献|batch|\blot\b|heat_?(no|id)|\bdoi\b", re.I)


@dataclass
class Problem:
    """通过检查的建模问题。"""
    X: pd.DataFrame
    y: np.ndarray
    task: str
    target: str
    unit: str
    row_id: np.ndarray
    test: np.ndarray             # True 的行属于 test
    units: np.ndarray            # 独立样品编码
    blocks: np.ndarray           # 不能拆到两边的编码：有 --group 按分组，没有则按独立样品
    block_labels: np.ndarray
    numeric: list
    categorical: list
    group_name: str = None
    source: np.ndarray = None    # 来源，如文献，只用来说明误差来自哪里
    source_name: str = None
    time: np.ndarray = None
    time_name: str = None
    notes: list = field(default_factory=list)
    close: list = field(default_factory=list)      # 与目标关系很密切、需要提醒的列
    confirmed: list = field(default_factory=list)  # 用户确认过预测时已知的列
    alerts: list = field(default_factory=list)     # 会影响成绩可信度的提醒，写进结论
    dropped: list = field(default_factory=list)
    rows_total: int = 0
    rows_without_target: int = 0

    @property
    def n_samples(self):
        return len(np.unique(self.units))

    @property
    def n_blocks(self):
        return len(np.unique(self.blocks))

    @property
    def block_name(self):
        return self.group_name or "样品"

    def part(self, mask):
        """只含一部分行的问题。训练阶段只拿到 train 这一份，看不到 test。"""
        pick = lambda v: None if v is None else v[mask]
        return replace(self, X=self.X[mask].reset_index(drop=True), y=self.y[mask], row_id=self.row_id[mask],
                       test=self.test[mask], units=self.units[mask], blocks=self.blocks[mask],
                       block_labels=self.block_labels[mask], source=pick(self.source), time=pick(self.time))


# ---------------------------------------------------------------- 读表

def check_archive(path):
    """XLSX 本质是压缩包，先看解开后有多大。"""
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
    except zipfile.BadZipFile:
        raise invalid(f"文件损坏或格式不对，无法打开：{path.name}")
    if len(infos) > MAX_ENTRIES or sum(i.file_size for i in infos) > MAX_UNPACKED_MB * 2**20:
        raise invalid(f"{path.name} 解开后过大（上限 {MAX_ENTRIES} 个文件、合计 {MAX_UNPACKED_MB} MB），已停止读取。")


def decode(path):
    """读出文字，自动识别常见编码。"""
    raw = path.read_bytes()
    encodings = ["utf-16"] if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ["utf-8-sig", "gb18030"]
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise invalid(f"无法识别 {path.name} 的文字编码，请另存为 UTF-8 编码的 CSV。")
    if not text.strip():
        raise invalid(f"{path.name} 是空文件。")
    return text


def _read_csv(path):
    text = decode(path)
    first = next(csv.reader(io.StringIO(text)), [])
    header_line = text.lstrip().splitlines()[0]
    sep = "," if len(first) > 1 else max(",\t;", key=header_line.count)
    try:
        return pd.read_csv(io.StringIO(text), header=None, dtype=str, keep_default_na=False,
                           sep=sep, skip_blank_lines=False)
    except pd.errors.ParserError as exc:
        raise invalid(f"{path.name} 各行的列数不一致，请检查：{exc}")


def _read_xlsx(path):
    check_archive(path)
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object,
                           keep_default_na=False, engine="openpyxl")
    filled = {name: df for name, df in sheets.items() if not df.empty}
    if not filled:
        raise invalid(f"{path.name} 是空文件。")
    if len(filled) > 1:
        raise invalid(f"{path.name} 有多个工作表（{'、'.join(filled)}），请先整理成一张表。")
    return next(iter(filled.values()))


def _cell(value):
    """统一单元格：去掉首尾空白，把各种缺失写法变成 NaN。"""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT:
        return np.nan
    if isinstance(value, str):
        value = value.strip()
        return np.nan if value.lower() in MISSING else value
    if isinstance(value, bool):
        return str(value)
    if hasattr(value, "isoformat"):
        return value.isoformat(sep=" ") if hasattr(value, "hour") else value.isoformat()
    return value


def _title(value):
    """表头单元格。不像数据那样把 NA 当成缺失：列名 Na 多半是钠。"""
    if isinstance(value, str):
        return value.strip()
    value = _cell(value)
    return "" if pd.isna(value) else _text(value)


def _text(value):
    """转成文字标签，避免 Excel 中的 45 和 45.0 变成两类。"""
    if isinstance(value, (float, np.floating)):
        return str(int(value)) if float(value).is_integer() else repr(float(value))
    return str(value)


def as_labels(series):
    return series.map(lambda v: v if pd.isna(v) else _text(v)).astype(object)


def read_table(path):
    path = Path(path)
    if not path.is_file():
        raise invalid(f"找不到数据文件：{path}")
    if path.stat().st_size > MAX_FILE_MB * 2**20:
        raise invalid(f"{path.name} 超过 {MAX_FILE_MB} MB，已停止读取。")
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv", ".txt"):
        raw = _read_csv(path)
    elif suffix == ".xlsx":
        raw = _read_xlsx(path)
    else:
        raise invalid(f"不支持 {suffix or '没有扩展名的'} 文件，请整理成 CSV 或 XLSX。")

    names = [_title(v) for v in raw.astype(object).iloc[0]]
    raw = raw.astype(object).map(_cell)
    # 末尾整列为空的多余分隔符直接忽略
    keep = [i for i, n in enumerate(names) if n or raw.iloc[1:, i].notna().any()]
    names, raw = [names[i] for i in keep], raw.iloc[:, keep]
    if "" in names:
        raise invalid(f"第 {names.index('') + 1} 列没有列名。表格只能有一行表头，且每列都要有名字。")
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise invalid(f"列名重复：{'、'.join(repeated)}。请改成不同的名字。")
    df = raw.iloc[1:].copy()
    df.columns = names
    df.index = np.arange(2, len(df) + 2)  # 与表格软件中看到的行号一致
    df = df.dropna(how="all")
    if df.empty:
        raise invalid(f"{path.name} 只有表头，没有数据。")
    return df


# ---------------------------------------------------------------- 列的判断

def to_numbers(series):
    numbers = pd.to_numeric(series, errors="coerce").astype(float)
    return numbers.where(np.isfinite(numbers))


def _bad_rows(series, numbers, limit=5):
    bad = series[series.notna() & numbers.isna()]
    shown = "、".join(f"第 {i} 行“{v}”" for i, v in bad.head(limit).items())
    return shown + (f" 等共 {len(bad)} 处" if len(bad) > limit else "")


def _need_columns(df, names, option):
    for name in names:
        if name not in df.columns:
            near = difflib.get_close_matches(name, list(df.columns), n=1, cutoff=0.5)
            hint = f"是否想写“{near[0]}”？" if near else f"现有的列：{'、'.join(df.columns)}"
            raise invalid(f"{option} 指定的列“{name}”不存在。{hint}")


def _need_complete(df, name, option):
    gaps = df.index[df[name].isna()]
    if len(gaps):
        rows = "、".join(str(i) for i in gaps[:5])
        raise invalid(f"{option} 指定的列“{name}”有 {len(gaps)} 行缺失（如第 {rows} 行）。"
                      "缺了它就无法保证划分正确，请补全或在整理时处理这些行。")


def detect_task(target, series, wanted):
    """返回任务类型和目标值。"""
    numbers = to_numbers(series)
    share = numbers.notna().mean()
    if wanted == "regression" or (wanted == "auto" and MOSTLY_NUMERIC <= share < 1):
        if share < 1:
            raise invalid(f"目标列“{target}”应为数值，但有无法解析的内容：{_bad_rows(series, numbers)}。")
        return "regression", numbers.to_numpy()
    if wanted == "classification":
        return "classification", as_labels(series).to_numpy()
    if share == 1:
        kinds = numbers.nunique()
        if kinds <= FEW_INTEGERS and (numbers % 1 == 0).all() and kinds > 1:
            values = "、".join(_text(v) for v in sorted(numbers.unique()))
            raise ask(
                f"目标列“{target}”只有 {kinds} 种整数取值，看不出是数值还是类别。",
                question("task", f"“{target}”的取值是 {values}。它们代表大小可比的数值，还是不同的类别？",
                         ["数值", "类别"], "两种理解会用不同的算法和评分方式",
                         "数值加 --task regression，类别加 --task classification"))
        return "regression", numbers.to_numpy()
    return "classification", as_labels(series).to_numpy()


def _type_columns(df, columns, categorical):
    """数值列转成浮点数，其余当作类别。"""
    X, numeric, texts = {}, [], []
    for name in columns:
        series = df[name]
        numbers = to_numbers(series)
        filled = series.notna()
        share = numbers[filled].notna().mean() if filled.any() else 1.0
        if name in categorical or share < MOSTLY_NUMERIC:
            X[name] = as_labels(series)
            texts.append(name)
        elif share < 1:
            raise invalid(
                f"“{name}”大多是数值，但夹杂了其他内容：{_bad_rows(series, numbers)}。"
                f"请在整理时处理；如果它本来就是类别（如牌号），加 --categorical {name}。")
        else:
            X[name] = numbers
            numeric.append(name)
    return pd.DataFrame(X, index=df.index), numeric, texts


def _useless_columns(X, texts):
    """找出对预测没有帮助、或只是编号的列。"""
    n, dropped = len(X), {}
    for name in X.columns:
        kinds = X[name].nunique()
        if kinds == 0:
            dropped[name] = "整列为空"
        elif kinds == 1 and X[name].notna().all():
            dropped[name] = "所有行取值相同"
        elif name in texts:
            others = X.drop(columns=name)
            distinct = len(others.drop_duplicates()) if others.shape[1] else n
            if kinds >= max(10, 0.9 * distinct, n / 5):
                dropped[name] = "几乎每个样品都不同，像编号或备注"
        elif n >= 10 and kinds == n and X[name].notna().all():
            # test 的行已经拿走，序号中间会缺号，所以不能只认首尾相连的整数
            values = X[name]
            span = values.max() - values.min() + 1
            in_step = (values - X.index).nunique() == 1
            if (values % 1 == 0).all() and (span == n or in_step or (n >= 30 and span <= n / 0.6)):
                dropped[name] = "整数几乎连续、互不重复，像序号"
    return dropped


def _check_leakage(X, y, task, numeric, target, confirmed):
    """拦截目标的副本。其余可疑列交给用户判断。返回用户已确认的列，以及只需提醒的列。"""
    suspicious, close = [], []
    labels = pd.Series(y, index=X.index)
    for name in X.columns:
        both = X[name].notna()
        x, t = X.loc[both, name], labels[both]
        if len(x) < MIN_SAMPLES or x.nunique() < 2 or t.nunique() < 2:
            continue
        if task == "regression":
            if name not in numeric:
                continue
            if np.allclose(x.astype(float), t.astype(float), rtol=1e-9, atol=0):
                raise invalid(f"“{name}”与目标“{target}”完全相同，等于直接告诉模型答案。请加 --exclude {name}。")
            r = max(abs(x.astype(float).corr(t.astype(float), method=m)) for m in ("pearson", "spearman"))
            if r > NEAR_COPY:
                suspicious.append((name, "与目标几乎完全同步变化"))
            elif r > VERY_CLOSE and name not in confirmed:
                close.append(name)
        else:
            if (as_labels(x) == t).all():
                raise invalid(f"“{name}”与目标“{target}”完全相同，等于直接告诉模型答案。请加 --exclude {name}。")
            if name in numeric:
                # 按该列排序后，各类别各占一段，说明单看这一列就能判断
                order = pd.DataFrame({"x": x.astype(float), "t": t}).sort_values(["x", "t"])
                changes = int((order["t"] != order["t"].shift()).sum()) - 1
                mixed = order.groupby("x")["t"].nunique().max() > 1
                if len(x) >= 20 and changes == t.nunique() - 1 and not mixed:
                    suspicious.append((name, "单看这一列就能完全区分各个类别"))
            elif x.nunique() == t.nunique() and pd.crosstab(x, t).gt(0).sum(axis=1).max() == 1:
                suspicious.append((name, "取值与目标类别一一对应"))
    pending = [(n, why) for n, why in suspicious if n not in confirmed]
    if pending:
        raise ask(
            f"有 {len(pending)} 列可能泄漏了答案：{'、'.join(n for n, _ in pending)}。",
            *[question(f"feature:{n}", f"预测“{target}”的时候，“{n}”是不是已经知道了？",
                       ["预测时已经知道，可以用", "要等结果出来才知道，或由结果算出来的，不能用"],
                       f"“{n}”{why}", f"可以用则加 --confirm-features {n}，不能用则加 --exclude {n}")
              for n, why in pending])
    return [n for n, _ in suspicious], close


def _repeated_except_one(X, units):
    """找出一列：除它之外，很多样品的其余输入完全相同。例如同一配方在不同龄期各测一次。"""
    rows = X.assign(_u=units).drop_duplicates("_u").drop(columns="_u")
    if rows.shape[1] < 3:
        return None
    counts = {c: int(rows.duplicated([k for k in rows.columns if k != c], keep=False).sum()) for c in rows.columns}
    name = max(counts, key=counts.get)
    return (name, counts[name]) if counts[name] >= REPEATED * len(rows) else None


def _merge_groups(units, groups):
    """同一样品出现在多个分组时，把这些分组连成一组。"""
    parent = list(range(groups.max() + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for u, g in zip(units, groups):
        a, b = find(first.setdefault(u, g)), find(g)
        parent[max(a, b)] = min(a, b)
    return pd.factorize(np.array([find(g) for g in groups]))[0]


# ---------------------------------------------------------------- train 与 test

def _read_split(df, name):
    """返回哪些行属于 test。划分由 agent 完成，这里只检查有没有划好。"""
    if name not in df.columns:
        raise invalid(f"表里没有划分列“{name}”。请先划分 train 和 test：在表中加一列“{name}”，每行填 train 或 test，"
                      "再重新训练。划分要求见 SKILL.md。")
    gaps = df.index[df[name].isna()]
    if len(gaps):
        raise invalid(f"有 {len(gaps)} 行有目标值，却没有划分到 train 或 test（如第 {'、'.join(map(str, gaps[:5]))} 行）。")
    side = as_labels(df[name]).str.strip().str.lower()
    wrong = side[~side.isin(["train", "test"])]
    if len(wrong):
        raise invalid(f"划分列“{name}”只能填 train 或 test，但第 {wrong.index[0]} 行是“{df[name][wrong.index[0]]}”，"
                      f"共 {len(wrong)} 行不符合。")
    test = (side == "test").to_numpy()
    if test.all() or not test.any():
        raise invalid(f"划分列“{name}”里全是 {'test' if test.all() else 'train'}，两边都要有数据。")
    return test


def _check_sides(p, rows, has_id):
    """同一分组或同一样品不能同时出现在两边。"""
    codes, inverse = np.unique(p.blocks, return_inverse=True)
    both = (np.bincount(inverse, p.test) > 0) & (np.bincount(inverse, ~p.test) > 0)
    if both.any():
        bad = both[inverse]
        if p.group_name or has_id:
            labels = list(dict.fromkeys(p.block_labels[bad].astype(str)))
            what = f"“{p.group_name}”" if p.group_name else "样品"
            shown = "、".join(labels[:8]) + (f" 等 {len(labels)} 个" if len(labels) > 8 else "")
            raise invalid(f"有的{what}同时出现在 train 和 test 里：{shown}。同一个{what}只能放在一边，请修改划分后重跑。")
        first = rows[p.blocks == codes[both][0]]
        raise invalid(f"有 {int(both.sum())} 组输入完全相同的行被分到了两边（如第 {'、'.join(map(str, first[:4]))} 行）。"
                      "它们应当放在同一边。如果确实是不同的样品，加 --id row_id 重跑。")
    if p.time is not None and p.time[~p.test].max() >= p.time[p.test].min():
        raise invalid(f"按“{p.time_name}”看，test 里有的数据不晚于 train。预测以后的样品时，test 应当全部晚于 train。")


def _compare_sides(p):
    """两边差别太大，或有重复收录的记录时，写进提醒。"""
    if p.task == "regression":
        value = pd.Series(p.y).groupby(p.blocks).median()
        side = pd.Series(p.test).groupby(p.blocks).first()
        a, b = value[~side], value[side]
        gap = ks_2samp(a, b)
        uneven = gap.statistic > UNEVEN and gap.pvalue < 0.01
        if uneven:
            p.notes.append(f"train 和 test 的“{p.target}”分布相差较大：中位数分别是 {a.median():.4g} 和 {b.median():.4g}。"
                           "成绩可能不代表一般情况。")
        if p.time is None:
            key = pd.util.hash_pandas_object(p.X.assign(_y=p.y), index=False).to_numpy()
            leaked = int(np.isin(key[p.test], key[~p.test]).sum())
            if leaked:
                p.alerts.append(f"有 {leaked} 条 test 记录与 train 中的记录输入和“{p.target}”完全相同，可能是重复收录。"
                                "这会让成绩偏好，应去重后重新划分。")
            if p.source is not None:
                same = pd.DataFrame({"k": key, "b": p.blocks, "s": p.source.astype(str)}).drop_duplicates()
                extra = int(same.duplicated(["k", "b"]).sum())
                if extra:
                    p.notes.append(f"有 {extra} 条记录与另一个“{p.source_name}”中的记录完全相同，可能是重复收录，计算误差时会被重复计入。")
    else:
        share = [pd.Series(p.y[m]).value_counts(normalize=True) for m in (~p.test, p.test)]
        if share[0].sub(share[1], fill_value=0).abs().sum() / 2 > UNEVEN:
            p.notes.append("train 和 test 的各类别比例相差较大，成绩可能不代表一般情况。")


# ---------------------------------------------------------------- 汇总

def build_problem(args):
    """从命令参数得到可以直接训练的问题。任何不合格之处都在这里停下。

    哪些列能用、有没有可疑的列，都只看 train 来判断，test 的内容不影响训练。
    """
    df = read_table(args.data)
    _need_columns(df, args.exclude, "--exclude")
    if not args.target:
        options = [c for c in df.columns if c not in [*args.exclude, args.split, "row_id"]]
        raise ask("还没有指定要预测什么。",
                  question("target", "想预测哪一列？", options, "没有确认目标就不能训练", "加 --target 列名"))
    roles = {"--target": args.target, "--group": args.group, "--source": args.source, "--time": args.time, "--id": args.id}
    roles = {option: name for option, name in roles.items() if name}
    generated_row_id = "row_id" not in df.columns
    if generated_row_id:
        df["row_id"] = [str(i) for i in df.index]
    for option, name in roles.items():
        _need_columns(df, [name], option)
        if option != "--target" and name == args.target:
            raise invalid(f"“{name}”既是目标又是 {option}，请检查参数。")
    if args.target in args.exclude or args.target == args.split:
        raise invalid(f"“{args.target}”既是目标又有其他用途，请检查参数。")
    _need_columns(df, args.confirm_features, "--confirm-features")
    _need_columns(df, args.categorical, "--categorical")

    notes = []
    if generated_row_id:
        notes.append("表中没有 row_id 列，结果里用行号代替，无法追溯到原始文件。")
    total = len(df)
    df = df[df[args.target].notna()]
    lost = total - len(df)
    if lost:
        notes.append(f"有 {lost} 行缺少“{args.target}”的实测值，没有参与训练和检验。")
    if df.empty or df[args.target].nunique() < 2:
        raise invalid(f"目标列“{args.target}”只有一个取值或全部缺失，无法训练。")
    for option in ("--group", "--time", "--id"):
        if option in roles:
            _need_complete(df, roles[option], option)

    task, y = detect_task(args.target, df[args.target], args.task)
    y = y.astype(float) if task == "regression" else np.asarray(y, dtype=object).astype(str)
    test = _read_split(df, args.split)
    if len(np.unique(y[~test])) < 2:
        raise invalid(f"train 中的“{args.target}”只有一个取值，无法训练。请重新划分。")

    reserved = set(roles.values()) | set(args.exclude) | {"row_id", args.split}
    columns = [c for c in df.columns if c not in reserved]
    X, numeric, texts = _type_columns(df, columns, set(args.categorical))
    confirmed, close = _check_leakage(X[~test], y[~test], task, numeric, args.target, set(args.confirm_features))
    if confirmed:
        notes.append(f"{'、'.join(confirmed)}与目标关系异常密切，用户已确认可以使用。")

    dropped = _useless_columns(X[~test], texts)
    X = X.drop(columns=list(dropped))
    numeric = [c for c in numeric if c in X.columns]
    texts = [c for c in texts if c in X.columns]
    if X.shape[1] == 0:
        raise invalid("排除之后没有剩下可以当作输入的列。" + "；".join(f"{k}：{v}" for k, v in dropped.items()))

    # 独立样品：有编号按编号，没有编号时输入完全相同的行视为同一样品
    group = as_labels(df[args.group]) if args.group else None
    if args.id:
        sample_labels = as_labels(df[args.id])
        units = pd.factorize(sample_labels)[0]
        if not args.group and not args.time:
            repeats = X.assign(_u=units).drop_duplicates().drop(columns="_u").duplicated(keep=False).sum()
            if repeats:
                notes.append(f"有 {repeats} 个样品的输入与其他样品完全相同，成绩部分反映的是对已知配方的重复预测。")
    else:
        key = X.copy()
        if args.group:
            key["_group"] = group
        if args.time:
            key["_time"] = as_labels(df[args.time])
        units = pd.factorize(pd.util.hash_pandas_object(key, index=False))[0]
        sample_labels = pd.Series([f"样品{u + 1}" for u in units], index=df.index)

    n_units = len(np.unique(units[~test]))
    if n_units < MIN_SAMPLES:
        hint = "" if args.id else "如果每一行其实是不同的样品，加 --id row_id。"
        raise invalid(f"train 中的独立样品只有 {n_units} 个，少于 {MIN_SAMPLES} 个，训练结果没有参考价值，建议补充数据。{hint}")
    if task == "classification":
        counts = pd.Series(units).groupby(np.asarray(y, dtype=object)).nunique().sort_values()
        rare = counts[counts < MIN_PER_CLASS]
        if len(rare):
            shown = "、".join(f"{k}（{v} 个样品）" for k, v in rare.head(8).items())
            more = f"等 {len(rare)} 个类别" if len(rare) > 8 else ""
            raise ask(f"有的类别样品太少：{shown}{more}，每类至少需要 {MIN_PER_CLASS} 个。",
                      question("rare_classes", f"这些类别样品太少：{shown}{more}。怎么处理？",
                               ["与相近的类别合并", "这次先不预测这些类别", "先补充数据"],
                               "样品太少，学不到规律，也没法检验",
                               "合并或去掉这些类别后，重新整理数据、重新划分再训练"))
        unseen = sorted(set(y[test]) - set(y[~test]))
        if unseen:
            raise invalid(f"类别“{'、'.join(unseen)}”只出现在 test 里，模型没有机会学到它。请重新划分，让每个类别两边都有。")

    codes = units if group is None else _merge_groups(units, pd.factorize(group)[0])
    if group is not None and len(np.unique(codes)) < group.nunique():
        notes.append(f"有样品同时出现在多个“{args.group}”中，这些分组已当作同一组处理。")
    problem = Problem(
        X=X.reset_index(drop=True), y=y, task=task, target=args.target, unit=args.unit,
        row_id=as_labels(df["row_id"].where(df["row_id"].notna(), pd.Series(df.index, index=df.index))).to_numpy(),
        test=test, units=units, blocks=codes, block_labels=(sample_labels if group is None else group).to_numpy(),
        numeric=numeric, categorical=texts, group_name=args.group,
        source=as_labels(df[args.source]).fillna("未记录").to_numpy() if args.source else None, source_name=args.source,
        notes=notes, close=close, confirmed=list(args.confirm_features), dropped=[{"column": k, "reason": v} for k, v in dropped.items()],
        rows_total=total, rows_without_target=lost)
    if args.time:
        problem.time, problem.time_name = _parse_time(df[args.time], args.time), args.time

    _check_sides(problem, df.index.to_numpy(), bool(args.id))
    _compare_sides(problem)
    if not args.group and not args.time and not args.id:
        found = _repeated_except_one(problem.X, units)
        if found:
            problem.alerts.append(f"有 {found[1]} 个样品除了“{found[0]}”，其他输入都与别的样品相同，可能是同一样品测了多次。"
                                  "如果是，应给每个样品编号，让同一样品只在一边，并加 --id 重跑，否则成绩会偏好。")
    if not args.group and not args.time:
        hints = [c for c in df.columns if BATCH_HINT.search(c) and c not in (args.target, args.source) and df[c].nunique() > 1]
        if hints:
            notes.append(f"数据里有“{hints[0]}”列，但这次没有用 --group 说明它不能拆开。如果要预测新的{hints[0]}，"
                         f"应按{hints[0]}划分，并加 --group {hints[0]} 重跑。"
                         + (f"它现在还被当作输入，但新样品会有新的{hints[0]}，模型没见过。只是编号时，应加 --exclude {hints[0]} 重跑。"
                            if hints[0] in problem.X.columns else ""))
    return problem


def _parse_time(series, name):
    numbers = to_numbers(series)
    if numbers.notna().all():
        return numbers.to_numpy()
    parsed = pd.to_datetime(series.astype(str), errors="coerce", format="mixed")
    if parsed.isna().any():
        row = parsed.index[parsed.isna()][0]
        raise invalid(f"时间列“{name}”第 {row} 行“{series[row]}”无法识别为时间。")
    return parsed.astype("int64").to_numpy()
