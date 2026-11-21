# 原A独立误检漏检统计

从项目根目录运行：

```powershell
python .\models_test\baseline_error_rates.py
```

默认依次测试 Visa、BTAD、MPDD、SDD、DTD、part_glass；每个数据集依次运行1、2、4-shot，seed=10。每轮使用独立子进程，上一轮进程完全退出后再启动下一轮；失败或中断立即停止后续任务，并记录当前数据集和shot。

该入口调用原始 `test.py` 的模型加载、参考采样、预处理、推理、融合和平滑流程。原A权重固定为既有历史配置中的 `checkpoint/mvtec_three_adapters_ctx_seed10/epoch_15.pth`，CLIP预训练权重使用既有本地文件。VA、TA、PQA、PQ context均沿用原A设置。路径从项目根目录解析，也能在 `models_test` 中直接运行，不下载权重。

代码在子进程内观察原始Dataset、PromptDataset和Evaluator，不修改原始文件，不复制整份 `test.py`。原Evaluator先正常计算每类六指标；相同的连续分数和最终定位图再输出一套与Q/DictAS一致的共同评价，独立保存在 `common_metrics.csv`，不替换历史六指标。FPR/FNR统计也使用原始分数的独立副本，不向任何六指标传入二值预测或诊断阈值。权重、代码、元数据和Q参考记录均核对指纹；实际参考图、查询顺序及标签也核对历史台账。每轮另核对原A历史逐类别六指标，容差为0.001个百分点；原始数值保留，不裁剪0/100边界的正常浮点误差。

## 阈值及错误率

异常为阳性1，正常为阴性0；图像分数大于等于阈值即预测异常。真实标签来自原Dataset使用的 `meta.json` 测试记录，和历史测试台账核对，只统计实际参与测试的图片，不把其他目录图片或正常参考图加入分母。

每个产品、每个shot分别选择一个阈值，最小化：

```text
0.8 × FNR + 0.2 × FPR
FPR = FP / (TN + FP)
FNR = FN / (TP + FN)
```

阈值候选覆盖所有不同分数和全判正常的边界；相同分数一起判断，不拆开相同分数的图片。目标比较使用整数表达式避免舍入改变最优解。同分时先选FNR较小者，再选FPR较小者，再选较大的候选阈值。这个权重只用于独立选阈，不改变训练损失、I-F1max或任何原六指标。

结果率使用0–100百分数，保留全精度；数据集AVG是各产品错误率的等权平均，不是混合所有图片后重新算比例，不平均不同产品的阈值。只有一个产品的SDD也输出AVG。每个产品必须同时存在正常和异常测试图片，否则明确报错，不捏造错误率。

这是已知标签测试集上的最优离线工作点，不是已在独立校准集确定的未知图片部署阈值，也不保证FPR与FNR能同时各自最小。

## 输出

新结果写入项目根目录：

```text
results/baseline_error_rates/A_seed10/
```

重复新运行自动增加编号，不覆盖已有结果。每个数据集/shot目录保存：

- `six_metrics.csv`：原Evaluator直接返回的六指标和类别平均值。
- `six_metric_checks.csv`：与既有原A结果的逐类别六指标核对。
- `common_metrics.csv`、`common_evaluation.json`：同一次推理的共同评价六指标，AP采用 `average_precision_score`，原始518掩码与Q/DictAS一致；历史AP继续保存在 `six_metrics.csv`。
- `image_scores.csv`：每张测试图片的完整路径、真实标签、原始分数、dataset/shot/seed。`Score`是原A完整评分路径的最终连续异常分数，未用诊断阈值二值化或人为取整。
- `image_decisions.csv`：上述字段加产品阈值、预测标签及TN/FP/FN/TP。
- `fpr_fnr_by_product.csv`：各产品阈值、正常/异常数量、四种计数、FPR/FNR、加权错误率及AVG。
- `references.csv`、`sample_manifest.csv`、`experiment_config.json`、`run_status.json`：参考身份、实际测试范围、配置及完成记录。
- `native/`：原始test.py本轮运行日志和正常参考名单。

总目录另外汇总历史六指标、共同评价六指标、原始逐图分数、六指标核对和FPR/FNR，分别保存在独立文件中，不改写历史结果。共同评价额外处理当前产品的CPU图及像素排序，但不增加模型推理，不保留全部六集的像素数组。

只预检18轮配置，不加载模型：

```powershell
python .\models_test\baseline_error_rates.py --dry_run
```

查看保存进度，不启动模型：

```powershell
python .\models_test\baseline_error_rates.py --status .\results\baseline_error_rates\A_seed10
```

恢复时只传实际会话目录，已完成并通过文件核对的轮次会跳过，中断轮次换新编号重跑：

```powershell
python .\models_test\baseline_error_rates.py --resume_from .\results\baseline_error_rates\A_seed10
```

少量条件的选择示例：`--datasets SDD --shots 1`。默认仍是六集、全部1/2/4-shot。

## 已有K与Q分数的独立统计

不重复推理，可以直接从已完成Q记录中的K/Q原始逐图分数生成同一规则的统计：

```powershell
python .\models_test\baseline_error_rates.py --prepare_existing
```

结果写入 `results/baseline_error_rates/offline_K_Q_seed10/`，重复运行同样增加编号。该模式不计算原A，也不更新六指标。原A完成真实推理后再比较三者；不能用历史六指标反推出原A逐图分数。

## 同协议论文对照

```powershell
python .\models_test\prepare_q_paper_comparison.py
```

此脚本整理已完成的Q/K/官方DictAS重测结果，以及本入口完成后的原A共同评价六指标，输出在 `results/prepare_q_paper_comparison/`。默认读取 `results/baseline_error_rates/A_seed10/`；原A目录使用了其他编号时可显式指定：

```powershell
python .\models_test\prepare_q_paper_comparison.py --a_run .\results\baseline_error_rates\A_seed10
```

必须完成全部六数据集18条件并通过参考图、标签、共同评价协议和文件核对，才能将原A加入完整共同表。原A尚未运行时只能输出明确注明“原A待补”的准备表，不能把它称为包含原A的完整对照。

共同评价使用非插值AP，原A历史PR曲线积分AP单独列出。DictAS分类/分割两模式分别报告；共同参考图不等于训练源域、输入尺寸也相同，这些差异保存在报告中。外部论文比较仍只看六指标，FPR/FNR作为独立诊断。

实际开发验证包括CPU自动化测试、CLI和18轮文件预检。用户随后已完成原A完整GPU测试；2026年11月21日核对18/18条件、15408条逐图分数、738项历史六指标一致性检查全部通过，历史指标最大差值为0。共同评价结果另存，未覆盖历史指标。

## 结果保留和分析优先级

FPR、FNR及它们的加权错误率只作辅助参考，不参与本项目当前的模型保留判断。之后新增测试仍需保存原始逐图异常分数、各产品与数据集AVG的FPR/FNR；历史锁定入口不因此批量改写。

保留判断继续使用六项原有指标：同一shot下，六个数据集各自计算六指标有符号差值净和，至少三个数据集为正且六集合计为正；三个shot中至少两个通过。比较参照应事先说明，两种AP口径不得混算。

通常先考虑六数据集整体变化。单个数据集出现较大退化，例如六指标平均下降约1个百分点时，再优先开展该数据集的专项归因；微小下降不必逐项另开诊断。这里的约1个百分点是诊断优先级示例，不是新增的模型保留否决条件。
