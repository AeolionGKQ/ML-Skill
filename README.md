# ML-Skill

面向机器学习新手的通用 Agent Skill：给一张实验数据表和一个目标，一条命令比较多种 scikit-learn 算法，得到误差、报告和可复用的模型。

**当前进度**　P0 已完成，可以从命令行训练。`SKILL.md`、杂乱数据整理和新样品预测还在开发中，完整计划见 [PLAN-V2.md](PLAN-V2.md)。

## 使用

需要 Python 3.12 及以上版本。

```bash
pip install -r m05-ml-modeling/requirements.txt
python m05-ml-modeling/scripts/run.py train --data clean.csv --target 抗拉强度 --group 批次 --id 样品编号 --exclude 硬度
```

- `--data`：整理好的表，CSV 或 XLSX，只有一行表头。
- `--target`：要预测的列。数值和类别都可以。
- `--group`：批次或材料体系列，用来检验换一批后准不准。
- `--id`：样品编号列，保证同一样品不会同时用于训练和检验。
- `--exclude`：预测时还不知道的列，例如测试之后才有的结果。

其他参数用 `train --help` 查看。结果保存在当前目录的 `runs/` 下，先打开其中的 `report.html`。

## 开发

```bash
pip install -r requirements-dev.txt
python tests/make_data.py demo    # 生成一份合成数据 demo/clean.csv
python -m pytest
```
