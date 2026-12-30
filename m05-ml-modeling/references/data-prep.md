# 数据整理参考

这里是常见做法和可以直接改用的代码，不强制。数据和这里写的不一样时，以数据为准。

## 整理目录

每类数据一个子目录，训练时用 `--prep-dir` 指定：

```text
prep/拉伸/
├── prep.py       # 整理和划分的代码
├── clean.csv     # 整理好的表
├── split.csv     # 每个配方属于 train 还是 test，以后一直沿用
├── notes.md      # 原始多少行，每一步增减多少行、为什么
└── profile.json  # 训练成功后由脚本生成，用来识别同类数据，不要手动改
```

**表的要求**

- 只有一行表头，列名不重复，尽量沿用用户的叫法。
- 每行是一次测量。同一样品测了多次就保留多行，不取平均。
- `row_id` 写明来自哪个文件的哪一行，如 `拉伸.csv#12`。
- 没有实测值的行也留着，由训练脚本处理，换目标时还能用。

**代码要能重跑**

- 从一开始就能接收多个文件或文件夹，如 `prep.py --raw 数据 新数据 --out prep/拉伸`。下次来了新一批，不改代码就能一起整理。
- 不把文件名、行数和编号的写法写死，下一批的编号可能是 `T01` 而不是 `S01`。
- 遇到没见过的列、单位或写法就报错，不悄悄跳过。

## 常见情况

| 情况 | 做法 |
| --- | --- |
| 标题行、多行表头、单位行 | 跳过标题，把几行表头合成一个列名，单位写进列名 |
| 上下合并的单元格 | 只对合并过的那一列向下填充。其他列的空格是真的缺失，不能填 |
| 平均值行、合计行 | 去掉。它们不是测量结果，留着等于泄漏答案 |
| 页脚或备注说某些数据作废 | 按备注处理，并告诉用户去掉了哪些 |
| 同一列单位不同 | 按写明的单位换算。没写单位但数值差很多倍时，问用户 |
| “未测”“无效”“断在夹头” | 改成空白，数清有几行 |
| “>750”这类只知道范围的值 | 不能当作 750，问用户怎么处理 |
| 同一类别有几种写法 | 只合并确定是同一个意思的，如“空 冷”和“空冷” |
| 几张表要关联 | 先统一编号写法。关联后行数不该变多，对不上的记录要列出来 |
| 重复记录 | 试验编号和内容都相同，是同一条抄了两次，只留一条 |
| 重复测量、平行试样 | 编号不同，是真实的多次测量，全部保留，放在同一边 |
| 有的列测试之后才知道 | 留在表里，训练时用 `--exclude` 排除。说不清先后的（如硬度），问用户预测时手上有没有这个值 |
| 炉号、批次号、试样编号 | 只是标识，新样品会有新的号，不当作输入。要用来划分或说明来源时，用 `--group`、`--id` 或 `--source`，否则 `--exclude` |
| 想只留一部分数据，如只留室温 | 这会改变预测的范围，**先问用户**。用户没有明确要求时保留全部，把条件当作输入 |

## 代码片段

**解析带单位的数值**　没见过的写法会报错。

```python
import re
import numpy as np

def to_number(value, units, blank=("", "-", "/", "未测")):
    """units 是各单位的换算方法，"" 表示没写单位。例：{"": float, "MPa": float, "GPa": lambda v: v * 1000}"""
    text = "" if value is None or value != value else str(value).strip()
    if text in blank:
        return np.nan
    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(\S*)", text)
    if not m or m[2] not in units:
        raise ValueError(f"没见过的写法：{text}")
    return units[m[2]](float(m[1]))
```

**按编号关联两张表**　行数变多或编号重复都会报错，对不上的会列出来。

```python
def join(left, right, key):
    """left 是测量结果，right 每个编号只有一行。"""
    clean = lambda s: s.astype(str).str.upper().str.replace(r"[\s_]+", "-", regex=True)
    left, right = left.assign(**{key: clean(left[key])}), right.assign(**{key: clean(right[key])})
    out = left.merge(right, on=key, how="left", validate="many_to_one", indicator=True)
    lost = out.loc[out["_merge"] == "left_only", key].unique()
    unused = sorted(set(right[key]) - set(left[key]))
    print(f"{len(left)} 行，其中 {len(lost)} 个编号在右表找不到：{list(lost)}；右表有 {len(unused)} 个没用上：{unused}")
    return out.drop(columns="_merge")
```

**划分 train 和 test**　分过的配方不动，只给新配方分边，所以加了新数据可以直接重跑。

```python
from pathlib import Path
import pandas as pd

def split(df, group, target, saved, seed=42):
    """按目标值从低到高排好配方，每 5 个里随机抽 1 个作 test，这样低、中、高都有。"""
    old = pd.read_csv(saved, dtype=str).set_index(group)["split"] if Path(saved).exists() else pd.Series(dtype=str)
    names = df[group].astype(str)
    level = df[target].groupby(names).median().dropna().sort_values()
    new = level.index[~level.index.isin(old.index)]
    side, rng = pd.Series("train", index=new), np.random.default_rng(seed)
    for i in range(0, len(new) - 4, 5):
        side.iloc[i + rng.integers(5)] = "test"
    side = pd.concat([old, side]).rename("split")
    side.rename_axis(group).to_csv(saved, encoding="utf-8-sig")
    return names.map(side)
```

配方要先统一写法再划分，例如把成分换算成总和为 1 的比例。

## 沿用以前的代码

`inspect` 会比较列名、类型、单位和数值大小，在 `reuse` 里给出能沿用的整理目录和上次的设置。

| `match` | 做法 |
| --- | --- |
| `数据没变` | 直接用原来的 `clean.csv` 训练，不重新整理 |
| `格式一致` | 不改代码，把以前的和新的文件一起传给它，一起训练 |
| `接近` | 复制到新的整理目录再改，`split.csv` 也一起带过去，旧目录不动 |
| 没有结果 | 重新写 |

- 告诉用户沿用了什么，例如“沿用上次的设置：预测抗拉强度，用于新配方”。
- 列名一样，含义也可能变了。每次都重新核对行数。
- 代码不得不改时，都按“接近”处理。
- 出现 `changed_scale` 时，停下来问用户是不是换了单位，看起来再明显也不要自己换算。确认换了单位后，按“接近”处理，把换算写进代码。

## 整理要预测的新样品

新样品的表要和训练时长得一样：**同样的列名、同样的单位、同样的写法**。

- 用训练时那份整理代码处理新文件，存到新的整理目录（如 `prep/<数据名>-新样品/`），不要改动旧代码和旧的 `clean.csv`。
- 不需要 `split` 列，也不需要目标列。带了目标列的实测值也行，报告会多一节预测和实测的对照，这些值不参与预测。
- 某个输入实在没有，整列留空即可，脚本会用已有数据的常见值代替并在报告里标出来；不要随便填 0。
- 类别的写法要和训练时一致（“油淬”和“油冷”在训练时合并过，新样品也要合并）。没见过的类别会被标为谨慎。
- 列名里的 `Na`、`NA` 当作列名处理（钠），不会被当成缺失；单元格里的 `NA`、`N/A`、`-` 才算缺失。

整理完运行：

```bash
python "$SKILL_DIR/scripts/run.py" predict --run runs/<训练结果> --data prep/<数据名>-新样品/clean.csv
```

