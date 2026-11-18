# 实验O：完整PQA预测头与CRA共同微调

原有两臂之外，增加新建CRA的初始化补充臂。三组均保留H／新D第14轮的完整PQA局部解码器和全局预测头初始权重；CLIP、VA、TA、RMA和PQA进入预测头前的sharebn冻结。

| 路线 | 完整局部解码器 local_adapter | 完整全局预测头 global_adapter | CRA |
|---|---|---|---|
| head_only，对照臂 | 训练 | 训练 | 冻结CRA9 |
| joint，共同学习臂 | 训练 | 训练 | 训练 |
| fresh_joint，初始化补充臂 | 训练，继承H14 | 训练，继承H14 | 新建零门控CRA，从本阶段第1轮共同训练 |

完整预测头包括内部卷积、反卷积、全连接和BN，不只最后130参数。头内部BN训练时更新，验证／测试时eval；上游sharebn的参数与运行统计始终不变。四层共享头保持共享，优化器去重，不按四套计算参数。候选PQA与CRA是独立副本，原H14／CRA9作为不变的输出供体。

旧两臂的CRA均从选出的第9轮继续，fresh_joint不使用CRA9初始化候选。三个方案都不重新初始化PQA两个头，也不是五模块从头共同训练。旧M只调130参数，不能替代本实验的完整预测头对照。CRA9仍作为固定K图像分数的供体，冻结保留；新建CRA与其互不修改。各臂训练／测试结果分开保存，默认不保存大规模像素矩阵。

## 文件职责

| 新文件 | 职责 |
|---|---|
| train_pqa_head_control.py／test_pqa_head_control.py | 对照臂独立训练／测试入口 |
| train_pqa_cra_joint.py／test_pqa_cra_joint.py | 共同学习臂独立训练／测试入口 |
| train_pqa_cra_fresh.py／test_pqa_cra_fresh.py | 新建CRA初始化补充臂独立训练／测试入口 |
| run_pqa_cra_controls.py | 两臂训练和测试全部串行执行 |
| pqa_cra_joint_pipeline.py | 仅共同学习臂训练后测试 |
| run_pqa_cra_initializations.py | CRA9共同学习训练／测试后，再新建CRA共同学习训练／测试，并比较两套初始化路线 |
| pqa_cra_joint_workflow.py | 总调度、阶段回执、中断、恢复及两臂对比 |
| pqa_cra_joint_utils.py | 参数／输入锁、选优、完整性检查、六指标差值和保留判断 |
| pqa_cra_joint_model.py | 独立候选与冻结供体、全头／CRA训练范围和两种输出 |
| pqa_cra_joint_train.py | 两臂复用的训练、源域验证、权重保存与完整epoch恢复 |
| pqa_cra_joint_test.py | 两臂复用的18条件测试和独立子进程清理 |
| pqa_cra_joint_evaluation.py | 源域／目标域共用的有界分类别评价及身份／输出核对 |
| pqa_common_metrics.py | 不依赖Reference目录的共同评价器，目标测试同次预测保存sklearn AP等六指标 |
| tests/test_pqa_cra_joint_contracts.py | CPU小张量回归测试；不用于判断算法性能 |

## 项目根目录运行

在项目根目录按需要选择总入口：

```powershell
# 两臂完整对照：对照训练→对照测试→共同学习训练→共同学习测试→汇总两臂差值
python .\models_test\run_pqa_cra_controls.py

# 只跑共同学习臂：训练→本次源域best权重测试
python .\models_test\pqa_cra_joint_pipeline.py

# 本次要求：先跑CRA9共同学习的训练／测试，再跑新建CRA的训练／测试
python .\models_test\run_pqa_cra_initializations.py
```

总入口只负责串行运行，训练与测试实际由四个独立入口完成：

```powershell
python .\models_test\train_pqa_head_control.py
python .\models_test\test_pqa_head_control.py --training_run .\results\train_pqa_head_control\mvtec_seed10

python .\models_test\train_pqa_cra_joint.py
python .\models_test\test_pqa_cra_joint.py --training_run .\results\train_pqa_cra_joint\mvtec_seed10

python .\models_test\train_pqa_cra_fresh.py
python .\models_test\test_pqa_cra_fresh.py --training_run .\results\train_pqa_cra_fresh\mvtec_seed10
```

重复执行会生成_run02等目录，手工测试时须传入实际训练目录。总入口自动使用本次训练回执里的best.pth，绝不猜测最新目录。只跑joint可以判断其相对K的结果，不能替代两臂公平比较。

所有入口也支持在models_test内直接运行文件名，相对参数仍基于项目根目录解析。

## 训练和选优

- MVTec固定1380训练／345验证查询，沿用新D的正常支持池、逐条参考episode及顺序，不用目标测试标签训练或选权重。
- seed=10，15轮，每轮690批，batch=2、累积4，训练参考轮换1/2/4；AdamW、lr=1e-4、betas=(0.9,0.999)、weight_decay=1e-4、裁剪1，workers=0。
- 沿用K的joint_losses：各分支图像CE、局部Focal/Dice，加原25%四分支局部融合监督；冻结分支仍参与前向但不更新。不增加新损失、不修改损失系数。
- 主输出固定K图像分数，所以选优按源域验证的O_dual像素三指标类别宏平均，再对1/2/4-shot平均。两臂规则相同，包含epoch0，严格提高才替换best，平分保留早轮。
- 每轮保存权重、训练各项损失及验证指标，同时保存best.pth、完整epoch断点last.pth和随机状态。best可能是epoch0，不能强制称训练改善。
- fresh_joint的CRA使用局部CPU随机种子10新建，门控初值为0；epoch0应恢复H输出路径，旧两臂epoch0恢复原K路径。两种初始化都检查完整PQA头继承H14、候选与固定供体互不干扰。零门控首步卷积梯度可为0，CRA通过门控开始学习。
- 训练每轮结束清理闲置缓存；活跃模型和优化器保留到训练完成，不能声称每轮清空全部内存。

## 同一测试轮输出什么

六数据集依次Visa→BTAD→MPDD→SDD→DTD→part_glass，每集依次1、2、4-shot，固定历史参考身份／顺序、查询、评价尺寸和全部六指标。每dataset/shot独立子进程，等待退出释放模型／CPU张量／CUDA上下文，再跑下一条件。

共享一次CLIP编码，计算固定供体与本臂候选，保存四个条件：

| 条件 | 图像分数 | 定位图 |
|---|---|---|
| K_dual | 原H14＋CRA9完整K分数 | H完整12.5%图 |
| K_original_local | 同一原K分数 | 原K的CRA9完整12.5%图 |
| O_dual，主要定位对照 | 同一原K分数 | 本臂更新后12.5%图 |
| O_full，辅助完整输出 | 本臂更新后 .75 SE25＋.25 G0 | 与O_dual同一定位图 |

SE25使用25%评分图的最大值，G0仍是VA／TA／PQA原生全局均值，不启用RMA原生全局项；定位统一12.5%融合→ALIGN→sigma4。O_dual不从新图重算图像分数，O_full也不从12.5%图最大值替代SE25。两模式同时报告，不按数据集挑模式。

同一批预测同时交给历史评价和共同评价，不再为第二套指标重新提特征或推理。逐类别完成评价后释放地图，历史与共同评价按顺序计算，避免同时保留两套整数据集矩阵。共同评价仍增加CPU指标计算时间，不能声称没有额外耗时。

每个测试dataset/shot保存：

| 文件 | 口径与用途 |
|---|---|
| metrics_combined.csv | 历史AdaptCLIP六指标，AP为PR曲线梯形面积 |
| common_metrics.csv | 本轮论文共同六指标，AP为sklearn.average_precision_score |
| image_scores.csv | 两套评价共用的实际图像分数，不从定位图重算 |
| common_evaluation.json | 原始掩码、518评价网格、AP定义及身份核验记录 |
| deltas.csv | 历史口径下与K双输出／原K定位／原A的比较 |
| common_deltas.csv | 共同口径下与同次K双输出／原K定位的比较，不混用历史原A AP |

总目录保存原有metrics_summary.csv、metrics_by_category.csv、deltas_by_category.csv和保留判断，另外保存common_metrics_summary.csv、common_metrics_by_category.csv、common_deltas_by_category.csv、common_retention_by_shot.csv、common_retention_summary.json。两套口径分别汇总，不能交叉排名。原A未以共同评价重算时，仅在历史口径对照中出现。

两臂总流程另外保存joint减head_only；初始化串行流程保存fresh_joint减joint，两种输出、两套评价分别比较。至少两个shot通过才考虑整体保留，下降项完整保留。源域验证仍只使用原历史评价选权重，新增共同评价不参与训练损失或选优。

## 结果目录

- results/train_pqa_head_control/mvtec_seed10/：对照训练。
- results/test_pqa_head_control/O_head_only_seed10/：对照18条件测试。
- results/train_pqa_cra_joint/mvtec_seed10/：共同学习训练。
- results/test_pqa_cra_joint/O_joint_seed10/：共同学习18条件测试。
- results/run_pqa_cra_controls/O_both_seed10/：两臂串行总记录、arm_comparison/差值。
- results/pqa_cra_joint_pipeline/O_joint_seed10/：只跑共同学习臂总记录。
- results/train_pqa_cra_fresh/mvtec_seed10/：新建CRA补充臂训练。
- results/test_pqa_cra_fresh/O_fresh_joint_seed10/：新建CRA补充臂18条件双口径测试。
- results/run_pqa_cra_initializations/O_joint_then_fresh_seed10/：本次新增的四阶段串行流程及initialization_comparison/。

重复运行采用编号目录，既有结果、权重、模型源码不覆盖。O权重保存候选PQA和CRA；完整推理还依赖固定H14底座，不会把原权重写回。

## 进度、中断和恢复

```powershell
python .\models_test\run_pqa_cra_controls.py --status .\results\run_pqa_cra_controls\O_both_seed10
python .\models_test\run_pqa_cra_controls.py --resume_from .\results\run_pqa_cra_controls\O_both_seed10

python .\models_test\pqa_cra_joint_pipeline.py --status .\results\pqa_cra_joint_pipeline\O_joint_seed10
python .\models_test\pqa_cra_joint_pipeline.py --resume_from .\results\pqa_cra_joint_pipeline\O_joint_seed10

python .\models_test\run_pqa_cra_initializations.py --status .\results\run_pqa_cra_initializations\O_joint_then_fresh_seed10
python .\models_test\run_pqa_cra_initializations.py --resume_from .\results\run_pqa_cra_initializations\O_joint_then_fresh_seed10
```

--status只读最后保存进度，不启动／恢复模型，也不判断进程是否活着。失败或Ctrl+C停止后续任务，输出当前阶段；训练显示epoch、batch，测试显示dataset、shot。突然断电后可用status读取最近记录。

恢复训练从最近完整epoch之后继续，未提交半轮重新计算，恢复模型、头内部BN统计、优化器和随机状态。恢复测试先核验已完成轮次，未完成条件在新编号目录重跑，旧半轮保留。不承诺CUDA跨进程逐比特重现。会话锁禁止同时运行／恢复同一目录。

## 开发验证与证据边界

本次只新增独立文件，不改当前运行的DictAS或其依赖，不启动训练／推理或GPU验证。开发记录见results/pqa_cra_joint_development/20261116/。静态语法、CLI、源域／目标历史输入台账及受保护文件检查结果以该目录实际回执为准。

必要的CPU小张量回归测试放在tests/test_pqa_cra_joint_contracts.py，指标测试放在tests/test_pqa_common_metrics.py，串行调度测试放在tests/test_pqa_cra_initialization_workflow.py。实际执行记录见results/pqa_cra_joint_development/20261117/。CPU合成测试不等于真实权重、数据及GPU全流程验证；本次不自动启动训练或完整推理。

若joint胜head_only，支持所测协议下允许CRA继续配合完整预测头调整有价值；不能直接证明已排除参数量差异、所有匹配更准确或五模块从头训练一定更好。

fresh_joint比较的是不先单独训练CRA能否取得更好的结果。两组本阶段都训练15轮，但CRA9来自此前完整15轮训练中的第9轮，暖启动路线累计预算更多；因此这是两套初始化与训练路线的对照，不能称累计训练预算完全相同的纯初始化因果证明。O_dual在两组都固定原K图像分数，仍依赖原CRA9供体；O_full另行报告候选自身评分。
