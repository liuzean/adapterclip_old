# 实验Q：O fresh图像分数与P定位图

Q复用已完成实验O fresh第15轮的原生完整图像分数，以及P five_scratch第14轮的完整最终定位图。P图包含12.5%局部融合、ALIGN与sigma=4高斯平滑；O图像分数保持`0.75×SE25 + 0.25×G0`，不按P图重算最大值、融合、平滑或归一化。

独立入口：

```powershell
python .\models_test\pqa_cra_p_dual_output.py
```

默认读取`results/test_five_adapters_scratch/P_five_scratch_seed10`及其锁定的O fresh、O fresh双输出记录。实际源选优权重固定为P14和O15；预检核对三个会话已完成、全部登记产物和源代码指纹，并锁定源测试目录所有JSON/CSV产物。旧文件不修改，新结果写入`results/pqa_cra_p_dual_output/Q_seed10`，重跑自动增加编号。

固定seed=10，依次Visa、BTAD、MPDD、SDD、DTD、part_glass，每集依次1、2、4-shot。每个dataset/shot独立子进程，前一进程退出并清理后才启动下一条件。参考图、查询顺序、标签和原始掩码沿用既有H/P/O记录。

每批只编码一次CLIP图像特征，P与O供体复用同一份编码。先构造P候选，再安装历史O供体hook。继承的五条输出一并保存，增加Q：

| 保存条件 | 图像分数 | 完整最终定位图 |
| --- | --- | --- |
| K_dual | 固定K分数 | H14图 |
| O_full | O fresh15分数 | O fresh15图 |
| O_fresh_dual | O fresh15分数 | H14图 |
| route_full（报告名P_full） | P14分数 | P14图 |
| route_dual（报告名P_dual） | P14分数 | H14图 |
| Q | O fresh15分数 | P14图 |

`campaign_config.json`与每轮`experiment_config.json`中的`output_definition`是Q输出的正式定义，覆盖继承H/E配置中与Q不符的旧输出说明。预先固定比较Q与P_full、O_full、O_fresh_dual、K_dual和P_dual；historical另报original_A，common不与历史A混算。O_fresh_dual与Q共享同一份O图像分数，是隔离H／P定位差异的直接对照；O_full也必须报告，此前O双输出尚未满足替换O_full条件。全部数据集使用同一组合，不按数据集挑输出。

每轮同时保存historical与common六指标（I-AUROC、I-AP、I-F1max、P-AUROC、P-AP、P-F1max）。historical沿用原PR曲线积分AP，common使用sklearn非插值AP；两者共享实际预测与原始518掩码，分别汇总。

核对包括：O/K逐图原生分数与历史记录，P逐图原生分数与历史记录，Q与当前P最终图逐元素严格相同且SHA256一致，Q与当前O完整分数严格相同，所有旧五条件与已完成P的逐类别及均值六指标，以及Q与“历史O图像三指标＋历史P像素三指标”的离线组合六指标。图像分数容差为atol=1e-6、rtol=1e-5；历史指标容差0.001个百分点；同次推理指标容差1e-6个百分点。0/100边界允许浮点舍入，不裁剪结果。

每轮保存`score_checks.csv`、`p_score_checks.csv`、`routing_checks.csv`、`metric_checks.csv`、`offline_metrics.csv`、`offline_common_metrics.csv`及两套差值表；总目录保存类别／均值表、逐shot保留判断与`parity_summary.json`。保留规则逐shot独立核算六集六指标等权有符号差值：至少三集严格正净增益且六集合计严格正；再按三个shot中至少两个通过判定该参照下可保留。不跨shot合并指标值，保留所有下降。

历史未保存完整像素数组，因此不能宣称当前P图与历史P图逐像素一致。能够证明的是当前Q与当前P完整最终图严格同一输出，以及当前P的历史像素六指标一致；新推理逐图最终图哈希另存供后续核对。

查看保存进度（不加载模型，也不判断进程是否仍运行）：

```powershell
python .\models_test\pqa_cra_p_dual_output.py --status .\results\pqa_cra_p_dual_output\Q_seed10
```

恢复：

```powershell
python .\models_test\pqa_cra_p_dual_output.py --resume_from .\results\pqa_cra_p_dual_output\Q_seed10
```

恢复时只提供`--resume_from`；核验已完成轮次后跳过它们，失败／中断轮次使用新的编号子目录重跑，已有输出保留。任一条件失败即停止后续任务。Q是观察已有结果后提出的输出组合验证，不重新训练，也不能作为CRA独立因果贡献或跨seed稳定性的证明。
