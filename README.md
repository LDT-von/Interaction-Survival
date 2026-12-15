# Interaction Survival

病理与 RNA 共同预测生存时，交互项能增加多少预测价值？本项目提供 PyTorch 交互头、信息分解、对照实验和不完整结局下的决策工具。Python 包沿用 `task6_surv`，方便已有代码继续调用。

## 快速运行

在项目根目录使用 Python 3.10 或更高版本。以下命令使用合成数据，无需患者文件。

~~~bash
python -m pip install -e ".[stats,study,test]"
python -m examples.graph_head
python -m examples.plug_in
python -m pytest -q
~~~

只需核心库时可用 `python -m pip install .`。SciPy 求解器需要 stats 依赖。示例、研究脚本和历史对照从源码目录运行。训练和验证可使用 CPU，CUDA 专项测试需要可用的 GPU。

## 从哪里读起

| 目标 | 入口 |
|---|---|
| 接入自己的双编码器 | [使用说明](INTEGRATION.md) · [最小示例](examples/graph_head.py) |
| 训练共有、两侧独有、加性协同和非加性交互 | [核心代码](task6_surv/graph.py) · [数学定义](study/GRAPH.md) |
| 检验不完整结局下是否需要交互 | [必要性](study/FLOOR.md) · [统一预测](study/BRIDGE.md) · [连续幅度校准](study/CALIBRATION.md) |
| 查看 BLCA 高维接法 | [网络](blca_patch/model.py) · [实验设计](blca_patch/DESIGN.md) · [结果](blca_patch/RESULTS.md) |
| 查看旧参照和研究工具 | [Shannon 对照](task5_surv/core.py) · [生存指标](study/survival.py) |

## BLCA 开发结果

原训练名单 159 人，五次五折重复。原 Shannon 的平均三年 Uno C 为 0.51181，IPCW 区间 NLL 为 0.50744。完整模型分别为 0.51122 和 0.51336，仅一次同时改善。当前保留原骨干。历史汇总在 [results](results/summary.json)，未证明独立患者获益。仅供研究。

## 本地数据与复算

原始数据、患者标识、模型权重和逐人预测均不随库分发。需要重放 BLCA 时，在仓库外配置两个环境变量。

- `BLCA_DATA_DIR` 指向含 fold0_cohort_mean.npz 及 fold0_cohort_metadata.json 的目录，默认 local_data/blca。元数据中的 expression 指向原表达 CSV 的绝对路径。NPZ 包含原分组、患者键、时间、事件、病理均值及通路信息，详见 [Raw](study/native.py)。
- `BLCA_UNI_DIR` 指向对应的原发 DX UNI 特征目录，默认取上述目录的 uni 子目录。[载入器](blca_patch/data.py)仅使用原训练名单。

~~~bash
python -B -m blca_patch.run
python -B -m blca_patch.checks.audit
python -B -m blca_patch.checks.side
~~~

完成主实验后才能审计和追加比较。结果写入本地 blca_patch 目录，默认由 Git 忽略。原始环境的逐种子运行回执保留在原工作区。当前目录只收录汇总，重跑会为当前代码重新计算文件摘要。可单独运行 `python -B -m blca_patch.checks.planted` 检验合成机制。

## 版本与适用范围

研究快照基于 task6-surv 0.2.0。核心包、对照及研究脚本分别维护。五项信息对应固定状态表，不能直接解释为患者个人的生物学因果贡献。项目没有附带患者数据的使用授权。
