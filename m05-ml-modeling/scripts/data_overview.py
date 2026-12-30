"""查看原始数据：安全解包，概括每张表，找出几张表之间的对应关系。

只描述看到了什么，不修改数据，也不替 agent 决定怎么整理。
"""
import csv
import hashlib
import io
import re
import shutil
import statistics
import warnings
import zipfile
import zlib
from collections import Counter
from datetime import date, datetime, time
from functools import cached_property, lru_cache
from pathlib import Path, PurePosixPath

import openpyxl

from contract import invalid
from guards import MAX_ENTRIES, MAX_FILE_MB, MAX_UNPACKED_MB, MISSING, check_archive, decode

TABLES = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm"}
HEAD_ROWS = 6          # 原样展示开头几行
HEADER_WITHIN = 15     # 只在开头这么多行里找表头
MAX_COLUMNS = 60       # 一张表最多详细说明这么多列
MAX_TABLES = 20        # 最多详细说明这么多张表
FEW_VALUES = 12        # 取值不超过这么多种时全部列出
MOSTLY = 0.8           # 达到这个比例是数值，就当作数值列
LINKED = 0.2           # 两列至少有这么多取值相同，才算对得上
LINKED_INTEGERS = 0.5  # 整数容易碰巧相同，要求更高

NUMBER = re.compile(r"[+-]?(\d{1,3}(,\d{3})+|\d+)?(\.\d+)?([eE][+-]?\d+)?$")
INSIDE = re.compile(r"\d+(?:[.,]\d+)*")
DAY = re.compile(r"^#\s*[-/年]\s*#\s*[-/月]\s*#\s*日?([T\s]*#[:时]\s*#.*)?$")
SUMMARY = re.compile(r"^(平均值?|均值|合计|总计|标准差|最大值|最小值|average|mean|total|sum|std\.?|max|min)[:：]?$", re.I)


# ---------------------------------------------------------------- 找到文件

def _inside(name):
    """压缩包内的路径必须留在解包目录里。"""
    path = PurePosixPath(name.replace("\\", "/"))
    return not (path.is_absolute() or ".." in path.parts or ":" in name or not path.parts)


def _same_content(path, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    crc = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            crc = zlib.crc32(chunk, crc)
    return crc == info.CRC


def unpack(path, folder):
    """把压缩包解到 folder，返回 (实际目录, 文件)。先检查全部内容，有问题就一个文件也不写。

    folder 里已经有同样的内容时直接使用；内容不同时换一个目录，不覆盖原有文件。
    """
    try:
        with zipfile.ZipFile(path) as z:
            infos = [i for i in z.infolist() if not i.is_dir()]
            for i in infos:
                if not i.flag_bits & 0x800:  # 国内压缩软件常用 GBK 存文件名，zipfile 会按 cp437 读成乱码
                    try:
                        i.filename = i.filename.encode("cp437").decode("gb18030")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        pass
            unsafe = [i.filename for i in infos if not _inside(i.filename)]
            if unsafe:
                raise invalid(f"{path.name} 里有指向外部的路径（{unsafe[0]}），可能不安全，已停止解包。")
            if any(i.flag_bits & 0x1 for i in infos):
                raise invalid(f"{path.name} 有密码，请解开后再提供。")
            if len(infos) > MAX_ENTRIES:
                raise invalid(f"{path.name} 有 {len(infos)} 个文件，超过上限 {MAX_ENTRIES} 个，已停止解包。")
            if max((i.file_size for i in infos), default=0) > MAX_FILE_MB * 2**20 or \
                    sum(i.file_size for i in infos) > MAX_UNPACKED_MB * 2**20:
                raise invalid(f"{path.name} 解开后过大（上限为单个 {MAX_FILE_MB} MB、合计 {MAX_UNPACKED_MB} MB），已停止解包。")
            members = {PurePosixPath(i.filename.replace("\\", "/")).parts: i for i in infos}
            members = {k: i for k, i in members.items() if k[0] != "__MACOSX" and not k[-1].startswith(".")}
            base, n = folder, 2
            while folder.exists():
                if all(_same_content(folder.joinpath(*k), i) for k, i in members.items()):
                    return folder, [folder.joinpath(*k) for k in members]
                folder, n = base.with_name(f"{base.name}-{n}"), n + 1
            for k, i in members.items():
                to = folder.joinpath(*k)
                to.parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as source, open(to, "wb") as f:
                    shutil.copyfileobj(source, f)
            return folder, [folder.joinpath(*k) for k in members]
    except (zipfile.BadZipFile, NotImplementedError, EOFError) as exc:
        raise invalid(f"{path.name} 损坏或格式不对，无法解包：{exc}")


def expand(paths, unpack_to):
    """把文件、文件夹和压缩包展开成文件清单，返回 (文件, 解包目录)。"""
    files, unpacked = [], []

    def add(path):
        if path.suffix.lower() == ".zip":
            folder, found = unpack(path, unpack_to / path.stem)
            unpacked.append(folder)
            files.extend(found)  # 压缩包里再套压缩包时不继续解，作为其他文件列出
        else:
            files.append(path)

    for given in map(Path, paths):
        if given.is_dir():
            found = sorted(f for f in given.rglob("*") if f.is_file() and not any(
                part.startswith((".", "~$")) for part in f.relative_to(given).parts))
            if not found:
                raise invalid(f"文件夹是空的：{given}")
            if len(found) > MAX_ENTRIES:
                raise invalid(f"{given} 里有 {len(found)} 个文件，超过上限 {MAX_ENTRIES} 个。请只给出实验数据所在的文件夹。")
            for f in found:
                add(f)
        elif given.is_file():
            add(given)
        else:
            raise invalid(f"找不到文件或文件夹：{given}")
    return list(dict.fromkeys(files)), unpacked


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- 读成格子

def _csv_grid(path):
    text = decode(path)
    lines = [line for line in text.splitlines() if line.strip()][:30]
    # 开头可能有标题行，所以看多数行用哪个分隔符，而不是只看第一行
    sep = max(",\t;|", key=lambda s: (sum(line.count(s) > 0 for line in lines), sum(line.count(s) for line in lines)))
    if path.suffix.lower() == ".txt":
        counts = Counter(line.count(sep) for line in lines)
        usual, times = counts.most_common(1)[0]
        if usual == 0 or times < 0.6 * len(lines):
            return None  # 各行的列数不一致，是说明文字，不是表
    return [list(row) for row in csv.reader(io.StringIO(text), delimiter=sep)]


def _formulas_without_result(path, sheet, grid):
    """公式没有保存计算结果时会读成空。返回这样的格子数和第一个的位置。"""
    if path.stat().st_size > 20 * 2**20 or all(v is not None for row in grid for v in row):
        return 0, None
    count, first = 0, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        book = openpyxl.load_workbook(path, read_only=True)
        for i, row in enumerate(book[sheet].iter_rows()):
            for j, c in enumerate(row):
                if c.data_type == "f" and i < len(grid) and j < len(grid[i]) and grid[i][j] is None:
                    count, first = count + 1, first or c.coordinate
        book.close()
    return count, first


def _sheets(path):
    """逐个工作表给出 (名称, 格子, 合并区域, 是否隐藏, 没有结果的公式)。"""
    check_archive(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            book = openpyxl.load_workbook(path, data_only=True)
        except Exception as exc:
            raise invalid(f"文件损坏或格式不对，无法打开：{path.name}（{type(exc).__name__}）")
        for sheet in book.worksheets:
            grid = [list(row) for row in sheet.iter_rows(values_only=True)]
            merged = [(r.min_row, r.min_col, r.max_row, r.max_col, str(r)) for r in sheet.merged_cells.ranges]
            yield sheet.title, grid, sorted(merged), sheet.sheet_state != "visible", _formulas_without_result(path, sheet.title, grid)


def _plain(value):
    if isinstance(value, str):
        return value.strip() or None
    return value


def _empty(value):
    return value is None or (isinstance(value, str) and value.lower() in MISSING)


@lru_cache(maxsize=1 << 16, typed=True)
def _number(value):
    """能直接当作数值的返回浮点数，否则返回 None。"""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if abs(value) < float("inf") else None
    if isinstance(value, str) and value and NUMBER.match(value) and any(ch.isdigit() for ch in value):
        return float(value.replace(",", ""))
    return None


def _show(value, limit=40):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, (datetime, date, time)):
        value = value.isoformat(sep=" ") if isinstance(value, datetime) else value.isoformat()
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


# ---------------------------------------------------------------- 表头

def _numbers_as_names(rows, i):
    """列名本身是数字，如光谱的波长：依次增大或减小，而下一行不是这样。"""
    def in_order(row):
        found = [n for v in row if (n := _number(v)) is not None]
        steps = {b > a for a, b in zip(found, found[1:]) if a != b}
        return len(found) >= 4 and len(set(found)) == len(found) and len(steps) == 1
    return i + 1 < len(rows) and in_order(rows[i]) and not in_order(rows[i + 1])


def _find_header(grid, merged):
    """猜表头在哪几行。返回 (标题行, 表头行, 数据起始行)，行号从 0 开始。"""
    width = max((sum(v is not None for v in row) for row in grid), default=0)
    if not width:
        return [], [], 0
    top = grid[:HEADER_WITHIN]
    enough = [sum(v is not None for v in row) >= max(1, 0.5 * width) for row in top]
    numeric = [any(_number(v) is not None for v in row) for row in top]
    start = next((i for i, row in enumerate(top) if enough[i] and numeric[i] and not _numbers_as_names(top, i)), None)
    if start is None:  # 整张表没有数值，把第一个填满的行当作表头
        start = next((i for i, ok in enumerate(enough) if ok), 0) + 1
    titles, header = [], []
    for i in range(start):
        filled = [v for v in grid[i] if v is not None]
        if not filled:
            continue
        spans = [m for m in merged if m[0] == i + 1 and m[3] > m[1]]
        # 只有一个格子有字，而且不是横跨几列的分组表头
        lone = len(filled) == 1 and width > 1 and not (spans and spans[0][3] - spans[0][1] + 1 < width - 1)
        (titles if lone and not header else header).append(i)
    return titles, header, start


def _names(grid, header, merged, width):
    """多行表头拼成一个名字，如“热处理 / 温度 / ℃”。"""
    rows = {i: list(grid[i]) + [None] * (width - len(grid[i])) for i in header}
    for r0, c0, r1, c1, _ in merged:
        value = rows.get(r0 - 1, [None] * width)[c0 - 1] if c0 <= width else None
        for r in range(r0 - 1, r1):
            if r in rows and value is not None:
                rows[r][c0 - 1:c1] = [value] * (min(c1, width) - c0 + 1)
    names = []
    for c in range(width):
        parts = [_show(rows[i][c], 60).replace("\n", " ") for i in header if rows[i][c] is not None]
        names.append(" / ".join(dict.fromkeys(parts)))
    return names


# ---------------------------------------------------------------- 概括一列

def _pattern(value):
    """把“712 MPa”写成“# MPa”，同一种写法就能归在一起计数。"""
    if isinstance(value, (datetime, date, time)):
        return "日期"
    return INSIDE.sub("#", _show(value, 60))


def _loose(value):
    """忽略大小写、空格和连字符后的写法，用来发现只是写法不同的取值。"""
    return re.sub(r"[\s\-_‐–—·.]+", "", _show(value, 200)).upper()


def _column(name, values, numbers_of_rows):
    """values 是这一列的全部数据，numbers_of_rows 是它们在文件中的行号。"""
    rows = [(i, v) for i, v in zip(numbers_of_rows, values) if not _empty(v)]
    info = {"name": name, "missing": len(values) - len(rows)}
    if not rows:
        return {**info, "kind": "空"}
    numbers = [(i, n) for i, v in rows if (n := _number(v)) is not None]
    dates = sum(isinstance(v, (datetime, date)) for _, v in rows)
    info["distinct"] = len({v for _, v in rows})
    if dates >= MOSTLY * len(rows):
        only = [v if isinstance(v, datetime) else datetime(v.year, v.month, v.day) for _, v in rows if isinstance(v, (datetime, date))]
        info.update(kind="日期", first=_show(min(only)), last=_show(max(only)))
        return info
    if sum(bool(DAY.match(_pattern(v))) for _, v in rows[:50]) >= MOSTLY * len(rows[:50]):
        info.update(kind="日期", patterns=_patterns(rows, 3))  # 年月日的先后可能有歧义，只给出写法
        return info
    others = [(i, v) for i, v in rows if _number(v) is None]
    # 带单位或符号的数，如“712 MPa”“>750”，本意仍是数值
    with_digits = sum(bool(INSIDE.search(_show(v))) and len(re.sub(r"[\d.,\s]", "", _show(v))) <= 6 for _, v in others)
    if numbers and len(numbers) + with_digits >= MOSTLY * len(rows) and (len(numbers) >= 0.3 * len(rows) or len(numbers) == len(rows)):
        only = [n for _, n in numbers]
        info.update(kind="数值", min=min(only), median=statistics.median(only), max=max(only))
        if others:
            info["not_numeric"] = {"count": len(others), "patterns": _patterns(others)}
        if len(set(only)) <= 6:
            info["values"] = {_show(v): n for v, n in sorted(Counter(only).items())}
        return info
    info["kind"] = "文字"
    counts = Counter(_show(v, 60) for _, v in rows)
    shown = counts.most_common(FEW_VALUES if len(counts) <= FEW_VALUES else 5)
    info["values"] = dict(shown)
    if len(shown) < len(counts):
        info["more_values"] = len(counts) - len(shown)
        found = _patterns(rows, 8)
        if sum(p["count"] for p in found) >= MOSTLY * len(rows):  # 只有几种写法时才有参考价值
            info["patterns"] = found
    loose = {}
    for v in counts:
        loose.setdefault(_loose(v), []).append(v)
    odd = [group for key, group in loose.items() if len(group) > 1 and key]
    if odd:
        info["same_but_written_differently"] = odd[:5]
    return info


def _patterns(rows, limit=6):
    """每种写法出现几次，附一个例子和它的行号。"""
    kinds = {}
    for i, v in rows:
        kinds.setdefault(_pattern(v), []).append((i, v))
    top = sorted(kinds.items(), key=lambda kv: -len(kv[1]))[:limit]
    return [{"pattern": k, "count": len(v), "example": f"第 {v[0][0]} 行：{_show(v[0][1])}"} for k, v in top]


# ---------------------------------------------------------------- 概括一张表

class Table:
    """一张原始表：概况，以及用来找对应关系的各列取值。"""

    @cached_property
    def mark(self):
        """文件内容的指纹，换了名字也认得出。"""
        return sha256(self.file)

    def __init__(self, file, sheet, grid, merged=(), hidden=False, formulas=(0, None)):
        self.file, self.sheet = file, sheet
        padded = Counter(i for row in grid for i, v in enumerate(row) if isinstance(v, str) and v.strip() and v != v.strip())
        grid = [[_plain(v) for v in row] for row in grid]
        width = max((max((i + 1 for i, v in enumerate(row) if v is not None), default=0) for row in grid), default=0)
        grid = [row[:width] + [None] * (width - len(row)) for row in grid]
        titles, header, start = _find_header(grid, merged)
        names = _names(grid, header, merged, width) if header else []
        body = list(enumerate(grid[start:], start + 1))
        while body and all(v is None for v in body[-1][1]):
            body.pop()

        notes = []
        # 末尾只有一个格子有字的行，多半是备注
        tail = []
        while len(body) > 1 and width > 2 and sum(v is not None for v in body[-1][1]) <= 1:
            row, cells = body.pop()
            text = next((v for v in cells if v is not None), None)
            if text is not None:
                tail.append((row, text))
        if tail:
            notes.append("末尾像备注：" + "；".join(f"第 {r} 行“{_show(v, 80)}”" for r, v in reversed(tail)))
        blank = [r for r, cells in body if all(v is None for v in cells)]
        totals = [(r, next(v for v in cells if isinstance(v, str) and SUMMARY.match(v)))
                  for r, cells in body if any(isinstance(v, str) and SUMMARY.match(v) for v in cells)]
        if totals:
            notes.append("像汇总行，不是单次测量，下面的统计没有算进去：" + "、".join(f"第 {r} 行“{v}”" for r, v in totals[:5])
                         + (f" 等共 {len(totals)} 行" if len(totals) > 5 else ""))
        if blank:
            notes.append(f"中间有 {len(blank)} 个空行（如第 {blank[0]} 行）")
        if titles:
            notes.append("表头上方有标题或说明：" + "；".join(
                f"第 {i + 1} 行“{_show(next(v for v in grid[i] if v is not None), 80)}”" for i in titles[:3]))
        if len(header) > 1:
            notes.append(f"表头占 {len(header)} 行（第 {header[0] + 1} 至 {header[-1] + 1} 行），下面的列名是各行拼起来的")
        if not header:
            notes.append("开头就是数据，像是没有表头")
        inside = [m for m in merged if m[2] > start and m[2] > m[0]]
        if inside:
            notes.append(f"数据区有 {len(inside)} 处上下合并的单元格（如 {inside[0][4]}），只有第一格有值，其余会读成空")
        if hidden:
            notes.append("这是隐藏的工作表")
        if formulas[0]:
            notes.append(f"有 {formulas[0]} 个公式没有保存计算结果（如 {formulas[1]}），会读成空。请用户用 Excel 打开并保存一次再提供")
        if padded:
            shown = "、".join(f"“{names[c] if c < len(names) and names[c] else f'第 {c + 1} 列'}”{k} 处" for c, k in padded.most_common(5))
            notes.append(f"有的取值首尾带空格，直接比较会对不上：{shown}")
        keep = [c for c in range(width) if (names and names[c]) or any(cells[c] is not None for _, cells in body)]
        names = [(names[c] if names else "") or f"第 {c + 1} 列" for c in keep]
        repeated = sorted(n for n, k in Counter(names).items() if k > 1)
        if repeated:
            notes.append(f"列名重复：{'、'.join(repeated)}")
            seen = Counter()
            for i, n in enumerate(names):
                seen[n] += 1
                if seen[n] > 1:
                    names[i] = f"{n}（第 {seen[n]} 个）"

        summary_rows = {r for r, _ in totals} | set(blank)
        rows = [(r, [cells[c] for c in keep]) for r, cells in body if r not in summary_rows]
        self.columns = {n: [cells[i] for _, cells in rows] for i, n in enumerate(names)}
        whole = Counter(tuple(cells) for _, cells in rows)
        extra = sum(k - 1 for k in whole.values())
        if extra:
            notes.append(f"有 {extra} 行与前面某一行完全相同")
        self.rows = len(rows)
        self.details = [_column(n, v, [r for r, _ in rows]) for n, v in self.columns.items()]
        self.head = [[None if v is None else _show(v, 24) for v in row[:20]] for row in grid[:HEAD_ROWS]]
        self.header = [i + 1 for i in header]
        self.notes = notes

    @property
    def name(self):
        return f"{self.file.name} / {self.sheet}" if self.sheet else self.file.name

    @property
    def shape(self):
        """识别同类数据用的特征：列名、类型、单位写法和量级，不含任何具体取值。"""
        found = {}
        for d in self.details:
            units = sorted({u for p in d.get("not_numeric", d).get("patterns", []) if isinstance(p, dict)
                            for u in re.findall(r"#\s*([A-Za-zμµ°℃%Ω/·²³^\-\d]{1,12})$", p["pattern"])})
            found[d["name"]] = {"kind": d["kind"], "median": d.get("median"), **({"units": units} if units else {})}
        return found

    def describe(self, full=True):
        info = {"table": self.name, "file": self.file.as_posix(), "rows": self.rows, "columns_count": len(self.details)}
        if self.sheet:
            info["sheet"] = self.sheet
        info.update(header_rows=self.header, notes=self.notes)
        if full:
            info["first_rows"] = self.head
            info["columns"] = self.details[:MAX_COLUMNS]
            if len(self.details) > MAX_COLUMNS:
                info["more_columns"] = [d["name"] for d in self.details[MAX_COLUMNS:]][:300]
        return info


def read_tables(files):
    """返回 (表, 不是表的文件, 打不开的文件)。"""
    tables, others, failed = [], [], []
    for f in files:
        kind = f.suffix.lower()
        if kind == ".xls":
            failed.append({"file": f.as_posix(), "reason": "旧版 .xls 读不了。请用户另存为 .xlsx，或征得同意后安装 xlrd，在整理代码里读取"})
            continue
        if kind not in TABLES:
            others.append(f.as_posix())
            continue
        try:
            if f.stat().st_size > MAX_FILE_MB * 2**20:
                raise invalid(f"超过 {MAX_FILE_MB} MB")
            if kind in (".xlsx", ".xlsm"):
                sheets = [s for s in _sheets(f) if any(v is not None for row in s[1] for v in row)]
                tables += [Table(f, name if len(sheets) > 1 else None, *rest) for name, *rest in sheets]
                if not sheets:
                    failed.append({"file": f.as_posix(), "reason": "是空文件"})
            else:
                grid = _csv_grid(f)
                if grid is None:
                    others.append(f.as_posix())
                else:
                    tables.append(Table(f, None, grid))
        except Exception as exc:  # 一个文件打不开不影响其他文件
            failed.append({"file": f.as_posix(), "reason": getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"})
    return tables, others, failed


# ---------------------------------------------------------------- 表与表的对应

def _keys(group):
    """可能用来关联的列：文字或整数，而且取值足够多。格式相同的几张表合起来看。"""
    for d in group[0].details:
        values = [v for t in group for v in t.columns[d["name"]] if not _empty(v)]
        numbers = [_number(v) for v in values]
        if d["kind"] == "日期" or len(values) < 5:
            continue
        whole = all(n is not None and n.is_integer() for n in numbers)
        if d["kind"] == "数值" and not whole:
            continue
        texts = [_show(v if n is None else n, 200) for v, n in zip(values, numbers)]
        distinct = set(texts)
        if len(distinct) >= 5:
            yield d["name"], distinct, len(distinct) == len(texts), whole


def find_links(groups, limit=12):
    """两类表里哪些列对得上，各有多少取值找不到对应。"""
    keys, links = [list(_keys(g)) for g in groups], []
    names = [g[0].name + (f" 等 {len(g)} 张表" if len(g) > 1 else "") for g in groups]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            found = []
            for name_a, va, unique_a, whole_a in keys[i]:
                for name_b, vb, unique_b, whole_b in keys[j]:
                    if not (unique_a or unique_b) or (whole_a and whole_b and name_a != name_b):
                        continue
                    la, lb = {_loose(v): v for v in va}, {_loose(v): v for v in vb}
                    both = la.keys() & lb.keys()
                    if len(both) < max(5, (LINKED_INTEGERS if whole_a and whole_b else LINKED) * min(len(la), len(lb))):
                        continue
                    only_a, only_b = sorted(la[k] for k in la.keys() - both), sorted(lb[k] for k in lb.keys() - both)
                    written = [f"{la[k]} ↔ {lb[k]}" for k in sorted(both) if la[k] != lb[k] and not (la[k] in vb or lb[k] in va)]
                    link = {"left": f"{names[i]}：{name_a}", "right": f"{names[j]}：{name_b}", "matched": len(both),
                            "only_left": {"count": len(only_a), "examples": only_a[:5]},
                            "only_right": {"count": len(only_b), "examples": only_b[:5]},
                            "relation": {(True, True): "一对一", (True, False): "一对多", (False, True): "多对一"}[unique_a, unique_b]}
                    if written:
                        link["written_differently"] = {"count": len(written), "examples": written[:5]}
                    found.append((len(both) / max(len(la), len(lb)), name_a == name_b, link))
            links += [f[2] for f in sorted(found, key=lambda f: f[:2], reverse=True)[:2]]
    return links[:limit]


def group_alike(tables):
    """每次试验一个文件时，格式相同的表只详细说明第一张。"""
    groups = {}
    for t in tables:
        groups.setdefault((tuple(t.columns), tuple(t.header)), []).append(t)
    return list(groups.values())
