# 实验O新建CRA双输出一致性验证

复用新建CRA共同学习组在源域选出的第15轮权重，实际计算其O_full图像分数，定位采用H第14轮的完整最终图。固定seed=10、原正常参考图、518评价网格、12.5%局部融合、ALIGN与sigma=4。该阶段复用已有权重。

项目根目录运行：

```powershell
python .\models_test\pqa_cra_fresh_dual_output.py
```

依次完成Visa、BTAD、MPDD、SDD、DTD、part_glass，每集依次1、2、4-shot。每个dataset/shot使用独立子进程，等待退出并清理缓存后继续。

图像分数使用第15轮候选自身的完整评分路径，即0.75 SE25加0.25 G0。H定位图的最大值不参与该图像分数的重算。固定CRA9仍作为K双输出对照的评分供体。

一次编码同时报告三个条件：

| 条件 | 图像分数 | 最终定位图 |
| --- | --- | --- |
| K_dual | 原K图像分数 | H完整最终图 |
| O_full | 新建CRA组第15轮完整分数 | 该组完整最终图 |
| O_fresh_dual | 同一份O_full分数 | 同一份H完整最终图 |

每个条件保存历史评价与共同评价。历史AP采用原PR曲线积分，共同AP采用sklearn.average_precision_score。两种评价共享实际预测、原始掩码与查询身份，分别汇总。

结果保存于：

```text
results/pqa_cra_fresh_dual_output/O_fresh_dual_seed10/
```

重复运行自动增加编号。每轮保存metrics_combined.csv、common_metrics.csv、image_scores.csv、score_checks.csv、metric_checks.csv、离线组合表和对应差值。总目录保存两套类别／数据集汇总、逐shot保留判断及parity_summary.json。

核对包含实际逐图分数与原O第15轮记录的差异、当前H地图和新图像分数的张量身份、逐类别及均值六指标与离线组合的一致性，以及候选和供体在推理中的状态。历史全量像素数组未保存，本阶段的历史地图核对范围限于已有指标与当前实际供体地图。

中断后查看最近保存的数据集／shot：

```powershell
python .\models_test\pqa_cra_fresh_dual_output.py --status .\results\pqa_cra_fresh_dual_output\O_fresh_dual_seed10
```

核对已完成条件并继续：

```powershell
python .\models_test\pqa_cra_fresh_dual_output.py --resume_from .\results\pqa_cra_fresh_dual_output\O_fresh_dual_seed10
```

如实际目录带_run02等编号，使用对应目录。失败或中断后停止后续条件，未完成轮次在新的编号子目录重跑，已有结果保留。status只显示保存进度。

本阶段属于实验O的输出组合补充。离线分析预计相对K双输出的六集AVG变化为1-shot−0.052、2-shot+0.223、4-shot+0.359个百分点，实际一致性需要运行本入口确认。无CRA完整预测头训练对照是后续用于检验结构贡献的另一项工作。
