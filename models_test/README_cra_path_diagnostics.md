# 实验N CRA输出路径与逐层归因诊断

这是不训练、不选择新参数的机制诊断，固定H/新D第14轮、CRA第9轮、seed10、原正常参考和测试查询。原K双输出继续作为部署参照。代码只新增文件，不改旧模型或已经绑定指纹的实验实现。

在项目根目录运行：

```powershell
python .\models_test\cra_path_diagnostics.py
```

默认Visa→BTAD→MPDD→SDD→DTD→part_glass，每集1→2→4-shot。每个dataset/shot启动独立子进程，等待退出并释放缓存后继续。也可在models_test目录直接运行脚本文件名。

## 比较什么

共9个条件，全部重新计算自己的六指标，图像分数不统一固定为K：

| 条件 | 图像评分与定位 |
|---|---|
| H | CRA全关，历史H端点 |
| K_CRA | CRA四层全开，历史原K端点 |
| without_L6/L12/L18/L24 | 分别仅关闭该层CRA，其他层照常 |
| G_H_Max_K | H的G0与K的25%评分图最大值组合；定位沿用K |
| G_K_Max_H | K的G0与H的25%评分图最大值组合；定位沿用H |
| K_dual | 完整K图像分数，H完整定位图 |

所有原始条件保持SE=harmonic(G0,max25)，最终图像分数=.75SE+.25G0。交叉替换也重新计算同一公式。定位保持12.5%混合→ALIGN→sigma4。G0是VA/TA/PQA原生全局均值，不能把SE当纯局部输出，也不能把这些条件混称为之前RMA的G/L开关。

PQA先做Top1正常参考匹配并计算ALIGN，再构造差异特征；CRA在差异特征进入sharebn前作用。它不会改匹配索引，RMA只算一次且不受CRA影响。本实验检验匹配后的特征判别和输出路径，不预设“CRA匹配更准确”。

## 如何节约计算并核对

每批CLIP编码一次，RMA一次，H/K各得到四层PQA结果。在冻结BN的eval模式下各层独立，逐层关闭可由该层H结果与其余层K结果重新聚合。每个dataset/shot首批额外实际前向四种单层旁路，逐张量检查重组与直接旁路一致；失败即停止，不忽略差异。H/K/K双输出逐图历史评分容差1e-6、各类别及Mean六指标容差0.001百分点，冻结参数和BN缓冲再次检查。

## 保存什么

结果在 `results/cra_path_diagnostics/N_seed10/`，重复运行自动编号。

- `metrics_summary.csv`、`metrics_by_category.csv`：9条件完整六指标。
- `deltas_vs_K.csv`：各类别及均值相对原K的六项差值，包含所有下降；诊断不自动挑选新方法。
- 每轮 `image_scores.csv`：逐图最终分数、G0、25%评分图最大值、SE。
- 每轮 `region_statistics.csv`：H/K各层PQA图、三图均值、RMA、ALIGN、25%/12.5%混合、ALIGN后及平滑后地图，按全图/缺陷/背景统计均值、P95/P99/最大值，并记录全图最高点是否在缺陷内。这些是解释性统计，外部比较仍只用六项指标。
- 每轮 `feature_statistics.csv`：CRA前后相对变化、BN输入/输出、分类前特征RMS、纯背景横向相邻格点余弦相似性、正常与缺陷的分类logit间隔。特征标签按area缩放，>=0.5记前景，恰为0为纯背景；混合边界不冒充严格像素对应。
- `history_checks.csv`、配置、参考/查询、状态与输出指纹。

不长期保存全量高分辨率特征或固定样本矩阵。临时像素评价缓存位于本轮E盘结果目录的 `temporary_maps/`，按类别写盘，只加载一套图评价，成功后清理该类别临时文件。需要足够E盘临时空间（取决于最大类别图片数）；该设计限制RAM累计，不承诺操作系统不使用分页文件。中断留下的临时目录保留，恢复不会覆盖它；未完成轮次另建编号目录重跑。

## 查看和恢复

```powershell
python .\models_test\cra_path_diagnostics.py --status .\results\cra_path_diagnostics\N_seed10
python .\models_test\cra_path_diagnostics.py --resume_from .\results\cra_path_diagnostics\N_seed10
```

状态只读最后保存进度，不启动模型、不判断进程是否仍在运行。失败停止后续并显示dataset/shot。恢复校验已完成输出，复用合格条件，重跑未完成条件。不要同时恢复同一会话。

## 解释边界

逐层旁路测当前权重下的条件边际作用，存在交互，不能把四层差值简单加成贡献百分比，不能当作重新训练的结构消融。邻域相似性变高可能是正常结构更一致，也可能是丢失缺陷差异；须结合缺陷/背景与六指标看，相关性不是因果证明。目标标签只用于回溯诊断和评价，不选择权重、层开关、融合比例或训练超参。诊断不保证查明唯一原因，也不保证新指标提升。

2026年11月14日，`results/cra_path_diagnostics/N_seed10/` 已完成六数据集1/2/4-shot的18个条件，共15,408次查询评价。逐轮记录均通过历史端点、冻结状态及首批直接旁路核对，历史逐图评分最大误差为0。交叉替换显示，当前CRA的平均图像收益主要经25%评分图峰值传递。K双输出沿用H定位图，18个条件的像素指标均与H一致。各层对定位的影响随数据集变化，SDD退化的具体错误来源仍待解释。CPU契约测试见 `tests/test_cra_path_diagnostics_contracts.py`，本次结果整理未执行pytest。
