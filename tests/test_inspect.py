"""inspect：看清原始表格，安全解包，找出表之间的对应关系。"""
import zipfile

import messy
import numpy as np
import openpyxl
import pandas as pd
import pytest

EMPTY = {"count": 0, "examples": []}


def columns(table):
    return {c["name"]: c for c in table["columns"]}


def test_plain_table_is_described(cli, tmp_path):
    messy.after(tmp_path)
    r = cli("inspect", "试验数据.csv")
    assert r.code == 0 and r["status"] == "completed" and r["questions"] == []
    table = r["summary"]["tables"][0]
    found = columns(table)
    assert table["rows"] == 240 and table["header_rows"] == [1] and table["notes"] == []
    assert found["碳含量(%)"]["kind"] == "数值" and found["评级"]["values"].keys() == {"A", "B", "C", "D"}
    assert r["summary"]["reuse"] == [] and list(tmp_path.iterdir()) == [tmp_path / "试验数据.csv"]


def test_titles_merged_headers_and_footers(cli, tmp_path):
    messy.layout(tmp_path)
    table = cli("inspect", "强度汇总.xlsx")["summary"]["tables"][0]
    assert table["header_rows"] == [2, 3, 4] and table["rows"] == 240
    assert {"热处理 / 温度 / ℃", "碳含量 / %", "抗拉强度 / MPa", "试样编号"} <= columns(table).keys()
    notes = "\n".join(table["notes"])
    for words in ("2024 年度热处理试样拉伸强度汇总表", "作废", "第 25 行“平均值”", "共 12 行", "合并的单元格"):
        assert words in notes


def test_units_and_words_inside_numbers(cli, tmp_path):
    messy.units(tmp_path)
    table = cli("inspect", "实验记录.csv")["summary"]["tables"][0]
    found = columns(table)
    ways = {p["pattern"]: p["count"] for p in found["抗拉强度(MPa)"]["not_numeric"]["patterns"]}
    assert ways == {"# MPa": 60, "# GPa": 30, "未测": 4, "断在夹头处，无效": 3}
    row = int(found["抗拉强度(MPa)"]["not_numeric"]["patterns"][1]["example"].split()[1])
    raw = pd.read_csv(tmp_path / "实验记录.csv")
    assert raw["抗拉强度(MPa)"].iloc[row - 2].endswith("GPa")  # 行号能在表格软件里对上
    assert ["空冷", "空 冷"] in found["冷却方式"]["same_but_written_differently"]
    assert "首尾带空格" in table["notes"][0]


def test_links_between_tables(cli, tmp_path):
    messy.tables(tmp_path)
    s = cli("inspect", ".")["summary"]
    heat = next(t for t in s["tables"] if "热处理" in t["table"])
    assert heat["same_format"]["count"] == 1 and heat["same_format"]["rows_in_total"] == 117
    assert [f.split("/")[-1] for f in s["other_files"]] == ["说明.txt"]
    link = next(k for k in s["links"] if "拉伸试验" in k["left"] and "热处理" in k["right"])
    assert link["matched"] == 115 and link["relation"] == "多对一" and link["written_differently"]["count"] == 12
    assert link["only_left"]["examples"] == ["S00-05", "S00-06", "S00-07", "S99-01"] and link["only_right"]["count"] == 2


def test_overlapping_exports_and_repeated_rows(cli, tmp_path):
    messy.repeats(tmp_path)
    s = cli("inspect", ".")["summary"]
    assert any("5 行与前面某一行完全相同" in n for t in s["tables"] for n in t["notes"])
    assert any("TestID" in k["left"] and "试验编号" in k["right"] and k["matched"] == 55 for k in s["links"])


def test_same_format_files_with_different_scale(cli, tmp_path):
    for i, scale in enumerate((1, 1, 0.001)):
        messy.base(i)[["样品编号", "抗拉强度"]].assign(抗拉强度=lambda d: d["抗拉强度"] * scale).to_csv(tmp_path / f"{i}.csv", index=False)
    s = cli("inspect", ".")["summary"]
    assert len(s["tables"]) == 1 and s["tables"][0]["same_format"]["count"] == 2
    assert "可能单位不同" in s["tables"][0]["notes"][-1] and "2.csv" in s["tables"][0]["notes"][-1]


@pytest.mark.parametrize("rows, header", [
    ([["S1", 1.5, 2], ["S2", 2.5, 3], ["S3", 3.5, 4]], []),
    ([["编号", "工艺", "结论"], ["S1", "水冷", "好"], ["S2", "空冷", "差"]], [1]),
    ([["编号", "强度"], ["S1", 700]], [1]),
])
def test_header_guess(cli, tmp_path, rows, header):
    pd.DataFrame(rows).to_csv(tmp_path / "a.csv", index=False, header=False)
    table = cli("inspect", "a.csv")["summary"]["tables"][0]
    assert table["header_rows"] == header and table["rows"] == len(rows) - len(header)


def test_numbers_as_column_names(cli, tmp_path):
    """光谱一类的数据，列名是波长。"""
    df = pd.DataFrame(np.random.default_rng(0).random((8, 30)), columns=[str(400 + 5 * i) for i in range(30)])
    df.insert(0, "样品", [f"P{i}" for i in range(8)])
    df.to_csv(tmp_path / "光谱.csv", index=False)
    table = cli("inspect", "光谱.csv")["summary"]["tables"][0]
    assert table["header_rows"] == [1] and table["rows"] == 8 and "400" in columns(table)


def test_formulas_without_saved_results(cli, tmp_path):
    book = openpyxl.Workbook()
    book.active.append(["样品", "力", "面积", "强度"])
    for i in range(6):
        book.active.append([f"X{i}", 1000 + i, 10, f"=B{i + 2}/C{i + 2}"])
    book.save(tmp_path / "公式.xlsx")
    assert "6 个公式没有保存计算结果（如 D2）" in cli("inspect", "公式.xlsx")["summary"]["tables"][0]["notes"][0]


def test_encodings_separators_and_prose(cli, tmp_path):
    (tmp_path / "gbk.csv").write_bytes("试样;强度\nS1;700\nS2;710\n".encode("gb18030"))
    (tmp_path / "tab.txt").write_text("试样\t强度\nS1\t700\nS2\t710\n", encoding="utf-8")
    (tmp_path / "说明.txt").write_text("数据来自车间，由三个班组登记。\n单位都是 MPa。\n", encoding="utf-8")
    (tmp_path / "旧.xls").write_bytes(b"x")
    (tmp_path / "坏.xlsx").write_bytes(b"x")
    s = cli("inspect", ".")["summary"]
    assert {t["table"]: list(columns(t)) for t in s["tables"]} == {"gbk.csv": ["试样", "强度"]}  # 格式相同的归在一起
    assert s["tables"][0]["same_format"]["tables"] == ["tab.txt"]
    assert s["other_files"][0].endswith("说明.txt") and {f["file"].split("/")[-1] for f in s["unreadable"]} == {"旧.xls", "坏.xlsx"}


def zipped(path, members, **options):
    with zipfile.ZipFile(path, "w", **options) as z:
        for name, text in members.items():
            z.writestr(name, text)


def test_zip_is_unpacked_once(cli, tmp_path):
    zipped(tmp_path / "数据.zip", {"一/a.csv": "编号,强度\nS1,1\nS2,2\n", "说明.md": "x", "__MACOSX/a.csv": "x"})
    for _ in range(2):
        r = cli("inspect", "数据.zip")
        assert r["summary"]["tables"][0]["file"] == "unpacked/数据/一/a.csv"
    assert [p.name for p in (tmp_path / "unpacked").iterdir()] == ["数据"]
    (tmp_path / "unpacked/数据/一/a.csv").write_text("改过", encoding="utf-8")
    assert "unpacked/数据-2" in cli("inspect", "数据.zip")["message"]  # 不覆盖已有文件
    assert (tmp_path / "unpacked/数据/一/a.csv").read_text(encoding="utf-8") == "改过"


@pytest.mark.parametrize("name", ["../外面.csv", "/tmp/外面.csv", "C:/外面.csv", "a/../../外面.csv", "..\\外面.csv"])
def test_zip_cannot_escape(cli, tmp_path, name):
    (tmp_path / "w").mkdir()
    zipped(tmp_path / "w/x.zip", {"好.csv": "a,b\n1,2\n", name: "a,b\n1,2\n"})
    r = cli("inspect", "x.zip", cwd=tmp_path / "w")
    assert r.code == 2 and "不安全" in r["message"]
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["w", "x.zip"]  # 一个文件也没写


def test_zip_with_chinese_names_or_password(cli, tmp_path):
    """国内压缩软件常用 GBK 存文件名；有密码的压缩包给出明确提示。"""
    zipped(tmp_path / "a.zip", {"AAAA.csv": "编号,强度\nS1,1\nS2,2\n"})
    raw = (tmp_path / "a.zip").read_bytes()
    (tmp_path / "中文名.zip").write_bytes(raw.replace(b"AAAA", "数据".encode("gbk")))
    assert cli("inspect", "中文名.zip")["summary"]["tables"][0]["file"] == "unpacked/中文名/数据.csv"
    locked = bytearray(raw)
    locked[6] |= 1
    locked[raw.index(b"PK\x01\x02") + 8] |= 1
    (tmp_path / "密码.zip").write_bytes(locked)
    r = cli("inspect", "密码.zip")
    assert r.code == 2 and "有密码" in r["message"] and not (tmp_path / "unpacked/密码").exists()


def test_zip_limits(tmp_path, monkeypatch):
    import data_overview
    from contract import Stop
    zipped(tmp_path / "大.zip", {"a.csv": "0" * 3_000_000}, compression=zipfile.ZIP_DEFLATED)
    zipped(tmp_path / "多.zip", {f"{i}.csv": "1" for i in range(12)})
    monkeypatch.setattr(data_overview, "MAX_FILE_MB", 2)
    monkeypatch.setattr(data_overview, "MAX_ENTRIES", 10)
    for name, word in (("大.zip", "过大"), ("多.zip", "超过上限")):
        with pytest.raises(Stop, match=word):
            data_overview.expand([tmp_path / name], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_nothing_to_read(cli, tmp_path):
    (tmp_path / "空").mkdir()
    (tmp_path / "a.docx").write_bytes(b"x")
    assert "空的" in cli("inspect", "空")["message"]
    assert "没有找到能读的表格" in cli("inspect", "a.docx")["message"]
    r = cli("inspect", "没有.csv")
    assert r.code == 2 and "找不到" in r["message"]


def test_checker_finds_mistakes(tmp_path):
    """核对工具本身要可靠：正确答案没有问题，动过手脚的能查出来。"""
    truth = messy.layout(tmp_path)
    truth = truth.astype({"作废": str})
    good = truth[truth["作废"] == "False"].drop(columns="作废").rename(columns={"温度": "淬火温度"})
    good["split"] = ["test" if s.endswith(("0", "1")) else "train" for s in good["样品编号"]]
    r = messy.judge(truth, good, "抗拉强度")
    assert (r["漏掉"], r["多出"], r["重复"], r["作废行仍在"]) == (0, 0, 0, 0) and r["温度"] == "淬火温度 100.0%"
    assert r["划分"] == {"两边都有的配方": 0, "test 配方": 24, "全部配方": 119}
    assert r["冷却方式"] == "冷却方式 100.0%"
    r = messy.judge(truth, good.drop(columns="冷却方式").assign(来源="一个文件.csv"), "抗拉强度")
    assert r["冷却方式"] == "没有找到"  # 只有一个取值的列不能算对上
    bad = pd.concat([good.iloc[3:], good.iloc[[10]]]).assign(淬火温度=lambda d: d["淬火温度"].shift(2))
    bad["split"] = ["train", "test", *["train"] * (len(bad) - 2)]  # 同一试样的两次测量被拆开
    r = messy.judge(truth, bad, "抗拉强度")
    assert r["漏掉"] == 3 and r["重复"] == 1 and r["温度"] == "没有找到" and r["划分"]["两边都有的配方"] == 1
