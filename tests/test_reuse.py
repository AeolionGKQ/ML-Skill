"""第二次遇到同类数据时，沿用整理代码、设置和划分。"""
import json
import re
import zipfile

import messy
import numpy as np
import pandas as pd
import pytest
from conftest import SKILL
from make_data import with_split

PREP = "import sys\nimport pandas as pd\n"


@pytest.fixture
def trained(cli, tmp_path):
    """已经用整理目录 prep/拉伸 成功训练过一次的工作区。"""
    folder = tmp_path / "prep/拉伸"
    folder.mkdir(parents=True)
    messy.after(tmp_path)
    (folder / "prep.py").write_text(PREP, encoding="utf-8")

    def train(*extra, change=None, raw="试验数据.csv", by="试样编号", extra_raw=None):
        df = pd.read_csv(tmp_path / raw).rename(columns=lambda c: re.sub(r"\(.*", "", c))
        df = with_split(df, by="试样编号")
        df = change(df) if change else df
        df.to_csv(folder / "clean.csv", index=False)
        return cli("train", "--data", folder / "clean.csv", "--target", "抗拉强度", *(["--group", by] if by else []), "--unit", "MPa",
                   "--exclude", "屈服强度", "断后伸长率", "断口形貌", "评级", "硬度HB", "炉批",
                   "--models", "ridge", "--jobs", 1, "--raw", *(extra_raw or [raw]), "--prep-dir", folder, *extra)
    return folder, train


def profile(folder):
    return json.loads((folder / "profile.json").read_text(encoding="utf-8"))


def test_same_data_is_recognised(cli, trained, tmp_path):
    folder, train = trained
    assert not cli("inspect", "试验数据.csv")["summary"]["reuse"]  # 没有训练成功过，不推荐
    first = train()
    assert first["status"] == "completed", first["message"]
    (tmp_path / "试验数据.csv").rename(tmp_path / "换了名字.csv")
    r = cli("inspect", "换了名字.csv")
    found = r["summary"]["reuse"][0]
    assert found["match"] == "数据没变" and found["clean_table"] == "prep/拉伸/clean.csv" and "直接用" in r["message"]
    assert found["code"] == ["prep.py"] and found["code_changed_since_last_training"] is False
    assert found["last_settings"]["target"] == "抗拉强度" and "评级" in found["last_settings"]["exclude"]
    (folder / "clean.csv").write_text("改过", encoding="utf-8")
    (folder / "prep.py").write_text(PREP + "# 改过\n", encoding="utf-8")
    found = cli("inspect", "换了名字.csv")["summary"]["reuse"][0]
    assert found["clean_table"] is None and "重新运行" in found["what_to_do"] and found["code_changed_since_last_training"]


def test_new_batch_similar_and_different_data(cli, trained, tmp_path):
    folder, train = trained
    train()
    (tmp_path / "新").mkdir()
    messy.after(tmp_path / "新", seed=99)
    new = pd.read_csv(tmp_path / "新/试验数据.csv")
    found = cli("inspect", "新")["summary"]["reuse"][0]
    assert found["match"] == "格式一致" and "不要改代码" in found["what_to_do"] and "changed_scale" not in found

    new.rename(columns={"保温时间(min)": "保温时长(min)"}).assign(回火温度=200).to_csv(tmp_path / "改列.csv", index=False)
    found = cli("inspect", "改列.csv")["summary"]["reuse"][0]
    assert found["match"] == "接近" and "旧目录" in found["what_to_do"]
    assert found["missing_columns"] == ["保温时间(min)"] and set(found["new_columns"]) == {"保温时长(min)", "回火温度"}
    assert found["maybe_renamed"] == ["保温时间(min) → 保温时长(min)"]

    new.assign(**{"抗拉强度(MPa)": new["抗拉强度(MPa)"].astype(str) + " ksi"}).to_csv(tmp_path / "新单位.csv", index=False)
    found = cli("inspect", "新单位.csv")["summary"]["reuse"][0]
    assert found["match"] == "接近" and "ksi" in "".join(found["differences"])

    messy.repeats(tmp_path / "新")
    assert not cli("inspect", "新/LIMS导出.xlsx")["summary"]["reuse"]


def test_changed_unit_is_asked_twice(cli, trained, tmp_path):
    """查看数据和训练两处都要拦住，任何一处漏掉都会给出错误的预测。"""
    folder, train = trained
    train()
    new = pd.read_csv(tmp_path / "试验数据.csv")
    new["抗拉强度(MPa)"] /= 1000
    new.to_csv(tmp_path / "吉帕.csv", index=False)
    r = cli("inspect", "吉帕.csv")
    found = r["summary"]["reuse"][0]
    assert r["status"] == "needs_input" and r["questions"][0]["id"] == "scale:抗拉强度(MPa)" and "停下来问用户" in r["message"]
    assert found["match"] == "格式一致" and list(found["changed_scale"]) == ["抗拉强度(MPa)"]
    r = train(raw="吉帕.csv")
    assert r["status"] == "needs_input" and r["questions"][0]["id"] == "scale:抗拉强度(MPa)"
    r = train("--confirm-scale", "抗拉强度(MPa)", raw="吉帕.csv")  # 说确认了，但整理好的表没有换算
    assert r["status"] == "needs_input" and r["questions"][0]["id"] == "scale:抗拉强度"
    assert profile(folder)["clean"]["columns"]["抗拉强度"][1] > 100  # 没有成功的训练不更新记录
    assert train("--confirm-scale", "抗拉强度(MPa)", "抗拉强度", raw="吉帕.csv")["status"] == "completed"


def test_converting_without_asking_is_stopped(cli, trained, tmp_path):
    """agent 自己猜单位、换算后存到新的整理目录，也要停下来问。确认过一次后不再问。"""
    folder, train = trained
    train()
    new = pd.read_csv(tmp_path / "试验数据.csv")
    new["试样编号"] = "N" + new["试样编号"]
    new.assign(**{"抗拉强度(MPa)": new["抗拉强度(MPa)"] / 1000}).to_csv(tmp_path / "吉帕.csv", index=False)
    other = tmp_path / "prep/换算"
    other.mkdir()
    clean = pd.read_csv(folder / "clean.csv")
    pd.concat([clean, clean.assign(试样编号="N" + clean["试样编号"], 碳含量=clean["碳含量"] + 0.01)]).to_csv(other / "clean.csv", index=False)
    args = ["train", "--data", other / "clean.csv", "--target", "抗拉强度", "--group", "试样编号", "--unit", "MPa", "--jobs", 1, "--models", "ridge",
            "--exclude", "屈服强度", "断后伸长率", "断口形貌", "评级", "硬度HB", "炉批", "--raw", "试验数据.csv", "吉帕.csv", "--prep-dir", other]
    r = cli(*args)
    assert r["status"] == "needs_input" and "先问用户" in r["message"] and "吉帕.csv" in r["questions"][0]["question"]
    assert cli(*args, "--confirm-scale", "抗拉强度(MPa)")["status"] == "completed"
    assert cli(*args)["status"] == "completed" and cli("inspect", "试验数据.csv", "吉帕.csv")["status"] == "completed"


def test_old_and_new_files_are_compared_separately(cli, trained, tmp_path):
    """新旧文件常常一起给出，合在一起比较会漏掉改列和换单位。"""
    folder, train = trained
    train()
    (tmp_path / "新").mkdir()
    messy.after(tmp_path / "新", seed=99)
    new = pd.read_csv(tmp_path / "新/试验数据.csv")
    new["试样编号"] = "N" + new["试样编号"]

    def look(name, df):
        df.to_csv(tmp_path / name, index=False)
        return cli("inspect", "试验数据.csv", name)["summary"]["reuse"][0]
    same = look("同格式.csv", new)
    assert same["match"] == "格式一致" and "一起传给它" in same["what_to_do"] and "changed_scale" not in same
    found = look("改列.csv", new.rename(columns={"保温时间(min)": "保温时长(min)"}).assign(回火温度=200))
    assert found["match"] == "接近" and set(found["new_columns"]) == {"保温时长(min)", "回火温度"}
    found = look("吉帕.csv", new.assign(**{"抗拉强度(MPa)": new["抗拉强度(MPa)"] / 1000}))
    assert found["match"] == "格式一致" and "吉帕.csv" in found["changed_scale"]["抗拉强度(MPa)"] and "停下来问用户" in found["what_to_do"]
    found = look("涂层.csv", pd.DataFrame({"基体": ["TC4", "304"] * 6, "结合力": range(30, 42)}))
    assert found["match"] == "数据没变" and found["unrelated_tables"] == ["涂层.csv"] and "另外整理" in found["what_to_do"]


def test_wrong_unit_in_a_few_new_rows(trained):
    """只新增几个配方时，整张表的中位数几乎不变，也要发现单位不对。"""
    folder, train = trained
    train()

    def add(factor):
        def change(df):
            extra = df[df["试样编号"].isin(["S01-00", "S01-01"])].assign(
                试样编号=lambda d: "N" + d["试样编号"], 碳含量=lambda d: d["碳含量"] + 0.01, 抗拉强度=lambda d: d["抗拉强度"] * factor, split="train")
            return pd.concat([df, extra])
        return change
    r = train(change=add(0.001))
    assert r["status"] == "needs_input" and [q["id"] for q in r["questions"]] == ["scale:抗拉强度"] and "新增的 4 行" in r["questions"][0]["question"]
    assert train(change=add(1))["status"] == "completed"


def test_old_recipes_stay_on_their_side(trained):
    folder, train = trained
    first = train()
    before = profile(folder)["sides"]["试样编号"]
    assert sum(v == "test" for v in before.values()) == 24

    def swap(df):
        return df.assign(split=np.where(df["试样编号"] == "S00-00", np.where(df["split"] == "test", "train", "test"), df["split"]))
    r = train(change=swap)
    assert r["status"] == "invalid_config" and "S00-00" in r["message"] and "留在原来的一边" in r["message"]

    def add(df):
        extra = df[df["试样编号"].str.startswith("S01")].assign(
            试样编号=lambda d: "N" + d["试样编号"], 碳含量=lambda d: d["碳含量"] + 0.01, split="train")
        return pd.concat([df[~df["试样编号"].str.startswith("S02")], extra])
    r = train(change=add)
    assert r["status"] == "completed", r["message"]
    after = profile(folder)["sides"]["试样编号"]
    assert before.items() <= after.items() and after["NS01-00"] == "train"  # 这次没出现的旧配方也要记住
    old, new = (json.loads((x.folder / "reproduce/run.json").read_text(encoding="utf-8"))["reused_prep"] for x in (first, r))
    assert old is None and new["last_run"] == first["run_id"] and new["code_unchanged"] and new["raw_data"] == "数据没变"


def test_sides_are_remembered_by_sample_id(trained):
    """按样品编号划分时同样要记住。用行号当编号时不记，因为下次行号会对不上。"""
    folder, train = trained
    args = ["--id", "试样编号"]
    assert train(*args, by=None)["status"] == "completed" and len(profile(folder)["sides"]["试样编号"]) == 120
    r = train(*args, by=None, change=lambda df: with_split(df, by="试样编号", seed=5))
    assert r["status"] == "invalid_config" and "不在同一边" in r["message"]
    (folder / "profile.json").unlink()
    assert train("--id", "row_id", by=None, change=lambda df: df.drop_duplicates("试样编号"))["status"] == "completed"
    assert profile(folder)["sides"] == {}


def test_zipped_raw_data_and_unreadable_raw_data(cli, trained, tmp_path):
    folder, train = trained
    with zipfile.ZipFile(tmp_path / "数据.zip", "w") as z:
        z.write(tmp_path / "试验数据.csv", "里面/试验数据.csv")
    r = train(extra_raw=["数据.zip"])
    assert r["summary"]["saved_for_reuse"] == str(folder) and [p.name for p in folder.glob(".*")] == []  # 临时解包已清理
    assert cli("inspect", "数据.zip")["summary"]["reuse"][0]["match"] == "数据没变"
    (folder / "profile.json").unlink()
    (tmp_path / "图.png").write_bytes(b"x")
    r = train(extra_raw=["图.png"])
    assert r["status"] == "completed" and "没有能读的表格" in r["summary"]["saved_for_reuse"]


def test_system_temp_folder_is_not_needed():
    """有的 agent 沙箱不能写系统临时目录，实测中因此没存上记录。"""
    assert not [p.name for p in (SKILL / "scripts").glob("*.py") if "tempfile" in p.read_text(encoding="utf-8")]


def test_profile_needs_raw_and_prep_dir(cli, save, tmp_path):
    from make_data import make_history
    path = save(make_history())
    r = cli("train", "--data", path, "--target", "抗拉强度", "--group", "样品编号", "--exclude", "硬度", "是否合格", "性能等级",
            "--models", "ridge")
    assert "没有保存" in r["summary"]["saved_for_reuse"] and not list(tmp_path.glob("**/profile.json"))


def test_damaged_profile_is_ignored(cli, trained):
    folder, train = trained
    (folder / "profile.json").write_text("{坏的", encoding="utf-8")
    assert not cli("inspect", "试验数据.csv")["summary"]["reuse"]
    assert train()["status"] == "completed" and profile(folder)["settings"]["target"] == "抗拉强度"


def test_example_code_in_the_guide(tmp_path, capsys):
    """整理参考里的代码片段可以直接用，结果正确。"""
    text = (SKILL / "references/data-prep.md").read_text(encoding="utf-8")
    tools = {}
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        exec(block, tools)
    truth = messy.units(tmp_path)
    raw = pd.read_csv(tmp_path / "实验记录.csv", keep_default_na=False)
    ways = {"": float, "MPa": float, "GPa": lambda v: v * 1000}
    y = raw["抗拉强度(MPa)"].map(lambda v: tools["to_number"](v, ways, ("", "-", "/", "未测", "断在夹头处，无效")))
    assert np.allclose(y.dropna(), truth["抗拉强度"], atol=0.051) and y.isna().sum() == 8
    with pytest.raises(ValueError, match="700 ksi"):
        tools["to_number"]("700 ksi", ways)

    (tmp_path / "多表").mkdir()
    messy.tables(tmp_path / "多表")
    pull = pd.read_csv(tmp_path / "多表/拉伸试验.csv")
    heat = pd.concat(pd.read_excel(tmp_path / "多表/热处理记录.xlsx", sheet_name=None).values()).rename(columns={"编号": "试样"})
    both = tools["join"](pull, heat, "试样")
    assert len(both) == len(pull) and both["淬火温度(℃)"].isna().sum() == 8 and "4 个编号" in capsys.readouterr().out
    with pytest.raises(pd.errors.MergeError):
        tools["join"](pull, pd.concat([heat, heat.head(1)]), "试样")

    df, saved = messy.base(3), tmp_path / "split.csv"
    first = tools["split"](df[df["批次"] < "B09"], "样品编号", "抗拉强度", saved)
    again = tools["split"](df, "样品编号", "抗拉强度", saved)
    assert (again[first.index] == first).all() and not again.isna().any()
    sides = again.groupby(df["样品编号"]).first()
    assert (sides == "test").sum() == 24 and again.groupby(df["样品编号"]).nunique().max() == 1
