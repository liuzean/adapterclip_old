# 固定Q的评分分量诊断

本入口是Q的诊断补充，不是新训练路线。已有结果只保存了最终图像分数，不能从一个最终值唯一反解全局项和局部项，因此需补一次固定权重真实推理。它观察原计算中的中间结果，不替换任何部署输出。

从项目根目录运行：

```powershell
python .\models_test\q_score_components.py
```

默认只运行BTAD、part_glass，每集依次1、2、4-shot，seed=10，共6轮完整测试。范围由此前较大的外部DictAS差距确定；不再为每个微小内部退化单独增加机制任务。六数据集整体对照仍沿用已完成Q，本次两集诊断不能替代全六集效果验证。

## 固定输出与实际观测

原Q图像分数来自O fresh第15轮，定位图来自P五模块训练第14轮。CLIP编码、正常参考图、查询/标签和评价协议均与已完成Q核对。仍保留当前的12.5%部署定位路径、ALIGN及sigma=4平滑。

实际保存以下原生连续分数：

| 字段 | 含义 |
|---|---|
| G_VA / G_TA / G_PQA | 当前O15评分路径三个原生全局分支分数 |
| G0 | 上述三个分数原本的平均值 |
| L25_Max | O15评分路径中25%局部融合、ALIGN、平滑后的实际图最大值 |
| SE25 | 原路径中G0与L25_Max的调和平均 |
| Q_final | 原Q最终分数，固定为0.75 SE25加0.25 G0 |

这里的25%图属于原Q的**评分内部路径**。Q部署定位仍采用P14的12.5%最终图，不把这张定位图的最大值重新代入图像分数。

观测器在当前子进程临时包装原函数，调用原函数一次并原样返回其输出；只在O候选PQA对应的调用中复制标量。H/K其他供体及P候选调用不混入分量。退出或异常后恢复函数，原项目源文件不改动。组件原始值、最终Q分数与实际同次输出及历史记录一一核对；P图与Q图保持同一张真实最终图。

不重新训练，不更新参数或BN统计，不搜索lambda或局部比例，不按目标数据集挑选输出，也不在分量之间自动选指标更高的一项。各分量的图像AUROC/AP/F1仅解释评分链路；没有为一个标量分量伪造像素指标。

## 评价与辅助错误率

原Q及冻结对照继续分别保存历史六指标和共同评价六指标，与已完成Q的逐产品及Mean结果核对。两套口径不能挑高值报告：历史AP是PR积分面积，共同AP是非插值average_precision_score。新增诊断不改变原六指标。

各分量另保存共同口径图像三指标、同分记半个错误的排序配对统计，以及逐图正常/异常排序贡献。正常和异常两条归因轴解释的是相同配对，不可将两条轴相加。

每轮Q仍保存完整原始逐图异常分数、逐图决策及各产品/AVG的FPR、FNR；固定使用每产品min(0.8 FNR+0.2 FPR)规则，同分优先低FNR。FPR/FNR及加权错误率只作辅助参考，不参与保留判断。所有分量都报告，没有更换Q的阈值或算法来制造六指标变化。

part_glass的dusty/miss分别提供辅助子类表，沿用整个产品确定的阈值，不为子类另选最优阈值。子类指标不替代完整测试集六指标。

## 输出目录

```text
results/q_score_components/Q_components_seed10/
```

重复新运行自动增加编号，不覆盖已有结果。每轮主要文件：

- `score_components.csv`：每张图的路径、真值、dataset/shot/seed及原始分量。
- `component_reconstruction_checks.csv`：全局均值、原调和融合、Q混合、历史Q分数的逐图重构核对。
- `component_metrics.csv`、`component_macro.csv`：逐产品及AVG的图像指标和辅助错误率。
- `component_subtype_metrics.csv`：已有缺陷子类的辅助结果。
- `component_ranking_cases.csv`、`component_attribution.csv`：评分分量的错误排序与新增/修复配对。
- `metrics_combined.csv`、`common_metrics.csv`：原输出的历史及共同六指标。
- `six_metric_checks.csv`、`component_metric_parity_checks.csv`：原Q六指标及诊断Q图像指标一致性核对。
- `image_scores.csv`、`q_image_decisions.csv`、`fpr_fnr_by_product.csv`：固定Q和供体原始分数、Q独立错误率。
- 配置、引用图/查询台账、进度和文件指纹。

总目录汇总各轮标量及指标。默认不保存完整像素数组或固定样本矩阵，避免额外磁盘占用。本轮不额外展开BTAD03的H/P热图诊断。

## 预检与恢复

只检查代码、权重、参考图及历史文件，不加载模型：

```powershell
python .\models_test\q_score_components.py --dry_run
```

查看最后保存的数据集/shot，不启动模型，也不判断进程是否仍运行：

```powershell
python .\models_test\q_score_components.py --status .\results\q_score_components\Q_components_seed10
```

中断后使用实际会话路径：

```powershell
python .\models_test\q_score_components.py --resume_from .\results\q_score_components\Q_components_seed10
```

已完成且指纹核对通过的轮次跳过；失败轮次另建编号目录完整重跑，不覆盖或删除此前输出。每轮独立子进程，退出并释放CPU/GPU资源后才启动下一轮；任何异常立即停止后续并记录数据集/shot。

每次推理内核对Q定位张量与P完整最终图完全相同，并与历史Q逐图分数、两套六指标核对。历史完整像素数组没有重新导出逐元素比较，不能把上述检查说成已经完成历史全图逐像素一致性验证。

开发验证仅做CPU逻辑/接口测试和文件预检，完整CUDA/CLIP推理需实际运行后确认。诊断识别的是评分分量与错误的关联，不能仅据分量指标断言哪个内部模块具有独立因果贡献。
