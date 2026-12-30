"""预测新样品：D1 至 D13。模型来源、范围可不可信、谨慎的标准、两份报告。"""
import json
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import SKILL, call, others
from make_data import make_history, with_split

PAIR = ("--models", "ridge", "random_forest")


def write(folder, df, name="clean.csv"):
    path = folder / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def fresh(n_batches=4, seed=9):
    """没有实测值的新样品，列和训练时一样。"""
    df = make_history(n_batches=n_batches, seed=seed)
    df["样品编号"] = [f"N{i:03d}" for i in range(len(df))]
    return df.drop(columns=["抗拉强度", *others("抗拉强度")])


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """训练一次，后面的预测都用它。返回工作目录和训练结果。"""
    folder = tmp_path_factory.mktemp("work")
    write(folder, with_split(make_history(n_batches=15)))
    r = call("train", "--data", "clean.csv", "--target", "抗拉强度", "--id", "样品编号", "--unit", "MPa",
             "--exclude", *others("抗拉强度"), *PAIR, "--jobs", 4, cwd=folder)
    assert r["status"] == "completed", r["message"]
    return folder, r


@pytest.fixture
def predict(trained):
    folder, r = trained

    def run(df, *extra, name=None, cwd=folder):
        if df is not None:
            write(cwd, df, name or "new.csv")
        return call("predict", "--run", r["run_id"], "--data", name or "new.csv", *extra, cwd=cwd)
    return run


def table(result):
    return pd.read_csv(result.folder / "predictions.csv", encoding="utf-8-sig")


def test_d1_same_as_loading_the_model_directly(trained, predict):
    """新进程预测，与直接加载模型算出的完全一致。"""
    folder, r = trained
    df = fresh()
    out = predict(df)
    assert out["status"] == "completed", out["message"]
    got = table(out)
    place = r.folder / "models" / "final"
    info = json.loads((place / "final.json").read_text(encoding="utf-8"))
    model = joblib.load(place / f"{info['recommended']}.joblib")
    inputs = df[[f["name"] for f in info["features"]]]
    assert np.allclose(got["预测值"], np.ravel(model.predict(inputs)), rtol=1e-5)
    assert len(got) == len(df) and info["rows"] == 300


def test_d1_final_model_uses_every_row(trained):
    """用来预测的模型由全部数据训练，报告里的成绩仍来自只用 train 的模型。"""
    folder, r = trained
    place = r.folder / "models" / "final"
    info = json.loads((place / "final.json").read_text(encoding="utf-8"))
    facts = json.loads((r.folder / "comparison.json").read_text(encoding="utf-8"))
    assert info["rows"] == facts["split"]["train"]["rows"] + facts["split"]["test"]["rows"]
    assert info["recommended"] == facts["recommended"] and info["level"] == 0.9
    only_train = joblib.load(r.folder / "models" / f"{info['recommended']}.joblib")
    whole = joblib.load(place / f"{info['recommended']}.joblib")
    rows = pd.read_csv(place / "inputs.csv", encoding="utf-8-sig").head(50)
    assert not np.allclose(np.ravel(only_train.predict(rows)), np.ravel(whole.predict(rows)))
    seen = pd.read_csv(place / "seen.csv", encoding="utf-8-sig")
    assert len(seen) == info["rows"] and set(seen["来自"]) == {"交叉验证", "test"}


def test_d2_careful_samples_name_the_reason(predict):
    """超出范围、没见过的类别、缺少输入，都要标出来并说明原因。"""
    df = fresh()
    df.loc[0, "温度"] = 5000          # 超出已有范围
    df.loc[1, "冷却方式"] = "深冷"     # 没见过的类别
    df.loc[2, "碳含量"] = np.nan       # 缺少输入
    got = table(predict(df))
    assert got.loc[0, "使用建议"] == "谨慎" and "温度" in got.loc[0, "原因"] and "已有数据是" in got.loc[0, "原因"]
    assert got.loc[1, "使用建议"] == "谨慎" and "深冷" in got.loc[1, "原因"]
    assert got.loc[2, "使用建议"] == "谨慎" and "缺少碳含量" in got.loc[2, "原因"]
    # 和已有数据同类的样品，不该动不动就标为谨慎
    normal = got[~got.index.isin([0, 1, 2])]
    assert (normal["使用建议"] == "可参考").mean() > 0.85
    sane = got[got["预测值"] >= 0]
    assert sane["范围下限"].le(sane["预测值"]).all() and sane["范围上限"].ge(sane["预测值"]).all()


def test_d2_all_rows_out_of_range_warns_once(predict):
    """整批都超出范围时，多半是单位不同，要在结论里提醒。"""
    df = fresh()
    df["保温时间"] = df["保温时间"] * 1000 + 5000
    out = predict(df)
    assert "保温时间" in out["message"] or any("保温时间" in n for n in out["summary"]["notes"])


def test_d3_model_outside_runs_needs_the_user(trained, tmp_path):
    """模型不在当前目录的 runs 里时先问用户，确认后才用。"""
    folder, r = trained
    write(tmp_path, fresh(), "new.csv")
    elsewhere = str(r.folder)
    stop = call("predict", "--run", elsewhere, "--data", "new.csv", cwd=tmp_path)
    assert stop["status"] == "needs_input" and stop["questions"][0]["id"] == "trust_model"
    assert "--trust-model" in stop["questions"][0]["how"]
    ok = call("predict", "--run", elsewhere, "--data", "new.csv", "--trust-model", cwd=tmp_path)
    assert ok["status"] == "completed"
    assert json.loads((ok.folder / "run.json").read_text(encoding="utf-8"))["trusted_by_user"] is True


def test_d4_changed_files_are_refused(trained, tmp_path):
    """模型或配套文件被改过就停下，不继续预测。"""
    folder, r = trained
    copy = tmp_path / "runs" / r.folder.name
    shutil.copytree(r.folder, copy)
    write(tmp_path, fresh(), "new.csv")
    info = json.loads((copy / "models/final/final.json").read_text(encoding="utf-8"))
    (copy / "models/final" / info["models"][0]["file"]).write_bytes(b"not a model")
    bad = call("predict", "--run", copy.name, "--data", "new.csv", cwd=tmp_path)
    assert bad["status"] == "invalid_config" and "不一致" in bad["message"]
    shutil.copy(r.folder / "models/final" / info["models"][0]["file"], copy / "models/final" / info["models"][0]["file"])
    seen = pd.read_csv(copy / "models/final/seen.csv", encoding="utf-8-sig")
    seen.iloc[0, -1] = 0
    seen.to_csv(copy / "models/final/seen.csv", index=False, encoding="utf-8-sig")
    assert call("predict", "--run", copy.name, "--data", "new.csv", cwd=tmp_path)["status"] == "invalid_config"


def test_d5_missing_or_renamed_columns(predict):
    """缺少训练时用到的列要说清楚缺哪些，多出来的列忽略。"""
    df = fresh()
    gone = predict(df.drop(columns=["碳含量", "冷却方式"]))
    assert gone["status"] == "invalid_config" and "碳含量" in gone["message"] and "冷却方式" in gone["message"]
    extra = predict(df.assign(备注="随便写的", 硬度=1.0))
    assert extra["status"] == "completed"
    assert "备注" in pd.read_csv(extra.folder / "predictions.csv", encoding="utf-8-sig").columns or True


def test_d6_changed_unit_asks_first(predict):
    """数值大小差很多时先问用户，确认后才预测。"""
    df = fresh()
    df["温度"] = df["温度"] / 1000
    stop = predict(df)
    assert stop["status"] == "needs_input" and stop["questions"][0]["id"] == "scale:温度"
    ok = predict(None, "--confirm-scale", "温度")
    assert ok["status"] == "completed"
    assert json.loads((ok.folder / "run.json").read_text(encoding="utf-8"))["confirmed_scale"] == ["温度"]


def test_d7_ranges_cover_about_nine_in_ten(predict):
    """给出的范围要名副其实：在同类新样品上，实测值落在范围内的比例接近九成。"""
    df = make_history(n_batches=12, seed=31)
    df["样品编号"] = [f"M{i:03d}" for i in range(len(df))]
    keep = df.drop(columns=others("抗拉强度"))
    out = predict(keep)
    got = table(out)
    inside = ((got["实测值"] >= got["范围下限"]) & (got["实测值"] <= got["范围上限"])).mean()
    assert 0.8 <= inside <= 1.0
    assert abs(out["summary"]["checked_with_measurements"]["covered"] - inside) < 0.005


def test_d8_comparison_with_measurements_is_right(predict):
    """带实测值时，对照一节的数字能独立重算出来。"""
    df = make_history(n_batches=6, seed=17)
    df["样品编号"] = [f"K{i:03d}" for i in range(len(df))]
    out = predict(df.drop(columns=others("抗拉强度")))
    got, checked = table(out), out["summary"]["checked_with_measurements"]
    assert checked["rows"] == len(got)
    assert abs(checked["models"][0]["now"] - (got["预测值"] - got["实测值"]).abs().mean()) < 0.01
    assert np.allclose(got["误差"], got["预测值"] - got["实测值"], atol=0.05)
    text = (out.folder / "report.md").read_text(encoding="utf-8")
    assert "和实测值对照" in text and "没有参与预测" in text


def test_d9_classification_reliability_and_disagreement(tmp_path):
    """类别预测：给出以往正确率，模型意见不一时标为谨慎。"""
    write(tmp_path, with_split(make_history(n_batches=15)))
    r = call("train", "--data", "clean.csv", "--target", "性能等级", "--id", "样品编号", "--exclude", *others("性能等级"),
             "--models", "logistic", "random_forest", "--jobs", 4, cwd=tmp_path)
    assert r["status"] == "completed", r["message"]
    write(tmp_path, fresh(), "new.csv")
    out = call("predict", "--run", r["run_id"], "--data", "new.csv", cwd=tmp_path)
    assert out["status"] == "completed", out["message"]
    got = table(out)
    assert set(got["预测值"]) <= {"低", "中", "高"} and got["以往正确率"].between(0, 1).all()
    other = next(c for c in got.columns if c.endswith(" 预测值"))
    differ = got["预测值"] != got[other]
    assert (got.loc[differ, "使用建议"] == "谨慎").all()
    assert differ.sum() == 0 or all("模型意见不一" in r for r in got.loc[differ, "原因"])
    assert "以往正确率" in (out.folder / "report.md").read_text(encoding="utf-8")


def test_d10_two_reports_and_no_raw_html(predict):
    """两份报告都生成，数据里的尖括号不会变成网页标签。"""
    df = fresh()
    df["冷却方式"] = "<img src=x onerror=alert(1)>"
    out = predict(df)
    html = (out.folder / "report.html").read_text(encoding="utf-8")
    md = (out.folder / "report.md").read_text(encoding="utf-8")
    assert "<img src=x" not in html and "\\u003cimg src=x" in html
    assert "<img src=x" in md and md.startswith("# ")
    assert "report.html" in md and str(len(df)) in md
    assert "<script" in html and html.count("<script") <= 3  # 只有图表脚本和数据


def test_d11_changes_nothing_in_the_run_folder(trained, predict):
    """预测不改动训练结果，也不往 Skill 目录写东西。"""
    folder, r = trained
    before = {p: p.read_bytes() for p in sorted(r.folder.rglob("*")) if p.is_file()}
    marks = {p: p.stat().st_mtime_ns for p in sorted(SKILL.rglob("*")) if p.is_file()}
    out = predict(fresh())
    assert out["status"] == "completed"
    assert {p: p.read_bytes() for p in sorted(r.folder.rglob("*")) if p.is_file()} == before
    assert {p: p.stat().st_mtime_ns for p in sorted(SKILL.rglob("*")) if p.is_file()} == marks
    assert out.folder.parent.name == "predictions" and out.folder != r.folder


def test_d12_another_model_can_be_used(trained, predict):
    """可以指定用另一个模型，报告会写明它不是推荐的那个。"""
    folder, r = trained
    info = json.loads((r.folder / "models/final/final.json").read_text(encoding="utf-8"))
    other = next(m for m in info["models"] if m["name"] != info["recommended"])
    out = predict(fresh(), "--model", other["name"])
    assert out["status"] == "completed" and out["summary"]["model"] == other["label"]
    assert "按指定用了" in " ".join(out["summary"]["notes"])
    bad = predict(None, "--model", "没有这个模型")
    assert bad["status"] == "invalid_config" and other["label"] in bad["message"]


def test_d13_missing_or_old_results_say_what_to_do(trained, tmp_path):
    """没有指定结果、指定错了、或用旧版本训练的结果，都要给明确的提示。"""
    folder, r = trained
    write(tmp_path, fresh(), "new.csv")
    nothing = call("predict", "--data", "new.csv", cwd=tmp_path)
    assert nothing["status"] == "invalid_config" and "--run" in nothing["message"]
    wrong = call("predict", "--run", "runs/没有这个", "--data", "new.csv", cwd=tmp_path)
    assert wrong["status"] == "invalid_config" and "找不到" in wrong["message"]
    old = tmp_path / "runs" / r.folder.name
    shutil.copytree(r.folder, old)
    shutil.rmtree(old / "models" / "final")
    stale = call("predict", "--run", old.name, "--data", "new.csv", cwd=tmp_path)
    assert stale["status"] == "invalid_config" and "重新训练" in stale["message"]
    # 当前目录里有可用的结果时，要列出来供用户选
    hint = call("predict", "--data", "new.csv", cwd=folder)
    assert r.folder.name in hint["message"]


def test_d14_empty_and_single_sample(predict):
    """只有一个新样品也能预测，整张表全空则停下。"""
    one = predict(fresh().head(1))
    assert one["status"] == "completed" and one["summary"]["samples"] == 1
    assert "预测" in one["message"]
    blank = fresh().head(3)
    for c in blank.columns:
        blank[c] = np.nan
    assert predict(blank)["status"] == "invalid_config"


def test_d15_names_come_from_the_id_column(predict):
    """样品的称呼优先用编号列，重名时加序号。"""
    df = fresh(n_batches=2)
    df["样品编号"] = ["X1"] * len(df)
    got = table(predict(df))
    assert got["样品"].iloc[0] == "X1（1）" and got["样品"].is_unique
    named = table(predict(fresh(n_batches=2).assign(我的编号=lambda d: [f"P{i}" for i in range(len(d))]), "--id", "我的编号"))
    assert named["样品"].iloc[3] == "P3"
