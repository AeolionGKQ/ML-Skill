"""输入检查：A9，以及表格读取。"""
import numpy as np
import pandas as pd
import pytest
from conftest import others
from contract import Stop
from make_data import make_history

BASE = ["--target", "抗拉强度", "--id", "样品编号", "--exclude", *others("抗拉强度")]


def stop(problem, df, *args):
    with pytest.raises(Stop) as caught:
        problem(df, *args)
    return caught.value


def test_a9_exact_copy_is_refused(problem):
    df = make_history().assign(强度备份=lambda d: d["抗拉强度"])
    s = stop(problem, df, *BASE)
    assert s.status == "invalid_config" and "强度备份" in s.message
    df = make_history().assign(等级备份=lambda d: d["性能等级"])
    s = stop(problem, df, "--target", "性能等级", "--id", "样品编号", "--exclude", *others("性能等级"))
    assert s.status == "invalid_config" and "等级备份" in s.message


@pytest.mark.parametrize("make", [lambda y: y * 0.145 + 3, lambda y: np.log(y)])
def test_a9_near_copy_asks_then_can_be_confirmed(problem, make):
    df = make_history().assign(强度换算=lambda d: make(d["抗拉强度"]))
    s = stop(problem, df, *BASE)
    assert s.status == "needs_input" and "强度换算" in s.questions[0]["question"]
    p = problem(df, *BASE, "--confirm-features", "强度换算")
    assert "强度换算" in p.X.columns and any("强度换算" in n for n in p.notes)


def test_a9_column_that_decides_the_class_asks(problem):
    df = make_history(repeats=1)
    df["是否合格"] = np.where(df["抗拉强度"] > 700, "合格", "不合格")
    s = stop(problem, df, "--target", "是否合格", "--id", "样品编号", "--exclude", "硬度", "性能等级")
    assert s.status == "needs_input" and "抗拉强度" in s.message


def test_a9_label_like_columns_are_dropped(problem):
    df = make_history()
    df["备注号"] = [f"X-{i * 7}" for i in range(len(df))]
    df["序号"] = range(1, len(df) + 1)
    df["空列"], df["设备"] = np.nan, "一号机"
    p = problem(df, *BASE)
    assert {d["column"] for d in p.dropped} == {"备注号", "序号", "空列", "设备"}
    assert "材料体系" in p.X.columns


def test_a9_forgotten_sample_id_is_dropped(problem):
    p = problem(make_history(), "--target", "抗拉强度", "--exclude", *others("抗拉强度"))
    assert "样品编号" in {d["column"] for d in p.dropped}
    assert p.n_samples == 80  # 输入完全相同的两次测量算同一样品


def test_target_with_text_lists_rows(problem):
    df = make_history().astype({"抗拉强度": object})
    df.loc[3, "抗拉强度"] = "约700"
    s = stop(problem, df, *BASE)
    assert s.status == "invalid_config" and "第 5 行“约700”" in s.message


def test_mostly_numeric_feature_with_text(problem):
    df = make_history().astype({"温度": object})
    df.loc[0, "温度"] = "850左右"
    s = stop(problem, df, *BASE)
    assert s.status == "invalid_config" and "第 2 行“850左右”" in s.message


def test_numeric_looking_grades_can_be_marked_as_categories(problem):
    df = make_history().assign(牌号=lambda d: (["20", "35", "45", "45", "30", "50", "60", "65", "40Cr", "20"] * 16))
    s = stop(problem, df, *BASE)
    assert s.status == "invalid_config" and "--categorical 牌号" in s.message
    assert "牌号" in problem(df, *BASE, "--categorical", "牌号").categorical


def test_few_integers_asks_for_task(problem):
    df = make_history().assign(评分=lambda d: pd.cut(d["抗拉强度"], 4, labels=False) + 1)
    args = ["--target", "评分", "--id", "样品编号", "--exclude", *others("评分")]
    s = stop(problem, df, *args)
    assert s.status == "needs_input" and s.questions[0]["id"] == "task"
    assert problem(df, *args, "--task", "regression").task == "regression"
    assert problem(df, *args, "--task", "classification").task == "classification"


def test_missing_target_rows_are_reported(problem):
    df = make_history()
    df.loc[:9, "抗拉强度"] = np.nan
    p = problem(df, *BASE)
    assert len(p.y) == 150 and p.rows_without_target == 10 and any("10 行" in n for n in p.notes)


def test_missing_group_or_id_is_refused(problem):
    for column, option in (("批次", "--group"), ("样品编号", "--id")):
        df = make_history()
        df.loc[4, column] = np.nan
        s = stop(problem, df, "--target", "抗拉强度", "--exclude", *others("抗拉强度"), option, column)
        assert s.status == "invalid_config" and "第 6 行" in s.message


def test_too_few_samples_and_rare_class(problem):
    s = stop(problem, make_history(n_batches=1, per_batch=9), *BASE)
    assert s.status == "invalid_config" and "9 个" in s.message
    df = make_history()
    df.loc[df["样品编号"].isin(["S00-00", "S01-00"]), "性能等级"] = "特高"
    s = stop(problem, df, "--target", "性能等级", "--id", "样品编号", "--exclude", *others("性能等级"))
    assert s.status == "needs_input" and "特高（2 个样品）" in s.message


def test_unknown_column_suggests_the_right_one(problem):
    s = stop(problem, make_history(), "--target", "抗拉强")
    assert s.status == "invalid_config" and "抗拉强度" in s.message


@pytest.mark.parametrize("header", ["a,a,y", "a,,y"])
def test_bad_headers(tmp_path, header):
    import guards
    path = tmp_path / "t.csv"
    path.write_text(header + "\n1,2,3\n", encoding="utf-8")
    with pytest.raises(Stop):
        guards.read_table(path)


@pytest.mark.parametrize("encoding,sep", [("utf-8", ","), ("utf-8-sig", ";"), ("gb18030", "\t"), ("utf-16", ",")])
def test_csv_variants(tmp_path, encoding, sep):
    import guards
    path = tmp_path / "t.csv"
    path.write_text(f"名称{sep}温度\n甲{sep}1\n\n乙{sep}—\n", encoding=encoding)
    df = guards.read_table(path)
    assert list(df.columns) == ["名称", "温度"] and list(df["名称"]) == ["甲", "乙"]
    assert list(df.index) == [2, 4] and pd.isna(df["温度"].iloc[1])


def test_xlsx_and_multiple_sheets(tmp_path, save):
    import guards
    df = guards.read_table(save(make_history(), "表.xlsx"))
    assert len(df) == 160
    path = tmp_path / "两张.xlsx"
    with pd.ExcelWriter(path) as w:
        make_history().to_excel(w, sheet_name="一", index=False)
        make_history().to_excel(w, sheet_name="二", index=False)
    with pytest.raises(Stop, match="多个工作表"):
        guards.read_table(path)


def test_size_limits(tmp_path, monkeypatch, save):
    import guards
    path = save(make_history(), "表.xlsx")
    monkeypatch.setattr(guards, "MAX_UNPACKED_MB", 0.001)
    with pytest.raises(Stop, match="过大"):
        guards.read_table(path)
    monkeypatch.setattr(guards, "MAX_FILE_MB", 0.001)
    with pytest.raises(Stop, match="超过"):
        guards.read_table(path)
    fake = tmp_path / "假.xlsx"
    fake.write_bytes(b"not a zip")
    monkeypatch.setattr(guards, "MAX_FILE_MB", 200)
    with pytest.raises(Stop, match="损坏"):
        guards.read_table(fake)
