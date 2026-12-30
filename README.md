# ML-Skill

面向机器学习新手的通用 Agent Skill：给出实验数据和想预测的目标，用同一份 train 训练 SVM、高斯过程和随机森林，在同一份 test 上比较，最后用一份报告说明哪个模型更适合预测新配方、领先多少、在哪些样品上容易失准。

**当前进度**　P2 已完成，agent 可以看懂并整理杂乱的原始数据，第二次遇到同类数据时沿用以前的代码、设置和划分。用训练好的模型预测新样品还在开发中。完整计划见 [PLAN-V3.md](PLAN-V3.md)，实测结果见 [data/README.md](data/README.md)。

## 使用

**交给 agent**　把 `m05-ml-modeling` 文件夹放到 agent 读取 Skill 的位置，然后告诉它数据在哪里、想预测什么。

**自己运行**　需要 Python 3.12 及以上版本。`inspect` 查看原始数据，指出表头、单位、缺失、重复和几张表能否对上，可以给文件、文件夹或 ZIP：

```bash
pip install -r m05-ml-modeling/requirements.txt
python m05-ml-modeling/scripts/run.py inspect 原始数据
```

然后把数据整理成一张表，并加一列 `split`，每行填 `train` 或 `test`，同一配方只能在一边。整理做法见 [data-prep.md](m05-ml-modeling/references/data-prep.md)。整理好以后训练：

```bash
python m05-ml-modeling/scripts/run.py train --data clean.csv --target 屈服强度 --group 配方 --source 文献 --unit MPa
```

- `--target`：要预测的列。数值和类别都可以。
- `--group`：不能拆到两边的列。预测新配方填配方列，预测新批次填批次列。
- `--source`：可选，来源列，用来说明误差来自哪里。
- `--exclude`：预测时还不知道的列，例如测试之后才有的结果。

全部参数见 [commands.md](m05-ml-modeling/references/commands.md)，划分要求见 [SKILL.md](m05-ml-modeling/SKILL.md)。结果保存在当前目录的 `runs/` 下，只需要看其中的 `report.html`。

## 开发

```bash
pip install -r requirements-dev.txt
python tests/make_data.py demo    # 生成一份合成数据 demo/clean.csv
python -m pytest
python tests/messy.py make messy  # 生成 5 份杂乱数据和标准答案，用来实测 agent
```
