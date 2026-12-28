# 命令说明

目前可用的命令是 `train`。`SKILL_DIR` 指本 Skill 所在的文件夹，结果默认写到当前目录的 `runs/`。

```bash
python "$SKILL_DIR/scripts/run.py" train --data prep/合金/clean.csv \
  --target 屈服强度 --unit MPa --group 配方 --source 文献 \
  --exclude 硬度 抗拉强度 --raw 原始数据.csv --prep-dir prep/合金
```

## 常见用法

| 想预测 | `split` 怎么划分 | 参数 |
| --- | --- | --- |
| 新配方 | 按配方 | `--group 配方` |
| 新批次 | 按批次 | `--group 批次`，有样品编号时再加 `--id 样品编号` |
| 以后的样品 | 按时间，test 全部晚于 train | `--time 日期` |
| 同类的新样品 | 按样品 | `--id 样品编号`；一行就是一个样品时用 `--id row_id` |

## 参数

| 参数 | 作用 |
| --- | --- |
| `--data` | 整理好的表，CSV 或 XLSX |
| `--target`、`--unit` | 要预测的列和它的单位 |
| `--split` | 划分列，默认 `split` |
| `--group` | 不能拆到两边的列 |
| `--source` | 来源列，如文献。只用来说明误差来自哪里，不当作输入 |
| `--id` | 样品编号，同一样品的多次测量靠它识别 |
| `--time` | 时间列 |
| `--exclude` | 不能当作输入的列，例如测试之后才知道的性能、备注 |
| `--categorical` | 看起来像数字、实际是类别的列，如牌号 |
| `--confirm-features` | 脚本认为可疑、但用户确认预测时已知的列 |
| `--high` | 目标达到多少算高，默认取 train 中最高的四分之一。用户有明确要求时再填 |
| `--models` | 默认比较 `svm`、`random_forest`、`gpr`，类别预测不含 `gpr`。用户点名其他算法时再填：`ridge`、`pls`、`tree`、`knn`、`gbdt`、`mlp`、`logistic`，`all` 为全部 |
| `--task` | 目标是数值还是类别，默认自动判断 |
| `--time-budget` | 训练时间上限，默认 600 秒 |
| `--raw`、`--prep-dir` | 原始文件和整理目录，用于记录来源 |
| `--output-dir` | 结果目录，同一份数据请一直用同一个，这样才能记录 test 用过几次 |

`--group`、`--source`、`--id`、`--time` 和 `split` 都不会当作输入。

## 输出

标准输出只有一个 JSON，日志在标准错误。

| `status` | 含义 | 怎么做 |
| --- | --- | --- |
| `completed` | 完成 | 转述 `message`，交付 `summary.report` |
| `needs_input` | 需要用户决定 | 转述 `questions`，按用户的回答改参数或数据 |
| `invalid_config` | 数据或参数不合格 | 按 `message` 修正 |
| `error` | 程序出错 | 把 `message` 告诉用户 |

`summary.judgement` 是报告首页的判断：

| 取值 | 含义 |
| --- | --- |
| `clear` | 推荐模型明显更好 |
| `tie` | 差距很小，分不出高下 |
| `conflict` | train 和 test 的结论相反，暂不能确定 |
| `unusable` | 没有明显好过不用模型，暂不建议使用 |
| `exploratory` | test 太小，只能作为探索 |
| `single` | 只有一个模型完成，没有比较对象 |

结果文件夹中，用户只需要看 `report.html`。`test_predictions.csv` 是逐条的实测值、各模型预测值和误差，`models/` 是训练好的模型，其余文件用于核对和重跑。
