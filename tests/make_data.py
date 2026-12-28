"""合成材料数据。规律和噪声已知，用来核对脚本给出的误差是否可信。

命令行用法：python tests/make_data.py 输出目录
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_SD, MEASURE_SD = 10.0, 6.0  # 样品间波动、单次测量波动（MPa）


def make_history(n_batches=8, per_batch=10, repeats=2, batch_sd=5.0, seed=0):
    """默认 3 个体系、8 个批次、80 件试样、每件测 2 次，共 160 行。"""
    rng = np.random.default_rng(seed)
    systems = ["A系", "B系", "C系"]
    rows = []
    for b in range(n_batches):
        system = systems[b % 3]
        batch_effect = rng.normal(0, batch_sd)
        for s in range(per_batch):
            carbon = rng.uniform(0.2, 0.6)
            temp = rng.uniform(800, 950)
            hold = rng.uniform(20, 90)
            cooling = rng.choice(["空冷", "水冷", "油冷"])
            strength = (450 + 600 * carbon - 0.8 * (temp - 800) + 0.5 * hold
                        + {"空冷": 0, "油冷": 40, "水冷": 80}[cooling]
                        + {"A系": 0, "B系": 30, "C系": -20}[system]
                        + batch_effect + rng.normal(0, SAMPLE_SD))
            for _ in range(repeats):
                measured = strength + rng.normal(0, MEASURE_SD)
                rows.append({
                    "样品编号": f"S{b:02d}-{s:02d}", "批次": f"B{b + 1:02d}", "材料体系": system,
                    "碳含量": round(carbon, 3), "温度": round(temp, 1), "保温时间": round(hold, 1),
                    "冷却方式": cooling, "抗拉强度": round(measured, 1),
                    "硬度": round(measured / 3.2 + rng.normal(0, 4), 1),
                    "是否合格": "合格" if strength > 700 else "不合格",
                    "性能等级": "低" if strength < 670 else ("中" if strength < 740 else "高"),
                })
    df = pd.DataFrame(rows)
    df.insert(0, "row_id", [f"history.csv#{i + 2}" for i in range(len(df))])
    return df


def with_split(df, by="样品编号", share=0.2, seed=0, column="split"):
    """按某一列随机划分 train 和 test，同一取值只在一边。"""
    labels = df[by].map(str)
    names = np.unique(labels)
    picked = np.random.default_rng(seed).choice(names, max(1, round(len(names) * share)), replace=False)
    return df.assign(**{column: np.where(labels.isin(picked), "test", "train")})


def noise_floor(batch_sd=5.0):
    """即使规律完全掌握，平均绝对误差也不会低于这个水平。"""
    return float(np.sqrt(2 / np.pi) * np.sqrt(batch_sd**2 + SAMPLE_SD**2 + MEASURE_SD**2))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with_split(make_history(n_batches=15)).to_csv(out / "clean.csv", index=False, encoding="utf-8-sig")
    print(out / "clean.csv")
