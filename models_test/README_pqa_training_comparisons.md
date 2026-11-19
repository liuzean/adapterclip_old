# O无CRA完整预测头对照与P五模块共同训练

两项实验的训练、测试入口分开，总入口按顺序执行四个阶段。

| 实验 | 初始化 | 本次更新 |
| --- | --- | --- |
| O_no_CRA完整头对照 | H第14轮的PQA完整局部解码器和全局预测头 | 两个完整头及其内部BN，关闭CRA路径 |
| P_five_scratch五模块实验 | 冻结OpenAI CLIP，VA、TA、整个PQA、RMA、CRA全部新建 | 从本阶段第1轮共同训练五个模块，包含PQA输入BN、完整局部解码器和全局预测头 |

PQA的两个预测头属于PQA模块。五个模块是VA、TA、PQA、RMA、CRA；CRA在PQA内部处理特征，检测输出仍沿用VA、TA、PQA、RMA四路融合。CRA零门控在首步允许卷积梯度为零，门控先开始学习。

第一组用于对照此前新建CRA与完整头共同训练的结果，检查仅调整完整预测头能否带来相近收益。第二组研究从训练开始共同适应五个模块的效果。H14的冻结CLIP与数据上下文提供共享编码；第二组候选的五个模块全部独立初始化，旧适配器权重只用于历史对照供体。

## 项目根目录一次运行两项实验

```powershell
python .\models_test\run_pqa_training_comparisons.py
```

执行顺序：

1. 运行train_pqa_head_no_cra.py。
2. 用该次源域best运行test_pqa_head_no_cra.py。
3. 运行train_five_adapters_scratch.py。
4. 用该次源域best运行test_five_adapters_scratch.py。

独立入口：

```powershell
python .\models_test\train_pqa_head_no_cra.py
python .\models_test\test_pqa_head_no_cra.py --training_run .\results\train_pqa_head_no_cra\mvtec_seed10

python .\models_test\train_five_adapters_scratch.py
python .\models_test\test_five_adapters_scratch.py --training_run .\results\train_five_adapters_scratch\mvtec_seed10
```

重复执行会生成编号目录，独立测试时传入实际训练目录。总入口会读取本次子任务回执，自动选择对应权重。

## 训练设置与权重选优

两组采用seed=10，MVTec固定1380训练查询、345源域验证查询，重放已记录的20700条query/reference训练episode。15轮，实际batch=2、梯度累积4，训练参考数量按1/2/4轮换，AdamW，lr=1e-4，betas=(0.9,0.999)，weight_decay=1e-4，梯度裁剪1，workers=0。

损失沿用现有各分支图像CE、局部Focal/Dice和25%四分支局部融合监督。定位部署使用12.5%局部融合、ALIGN和sigma4平滑；图像分数采用本组实际计算的0.75 SE25加0.25 G0。

为与已完成O新建CRA组匹配，两组均按源域验证像素三指标的类别宏平均，再对1/2/4-shot平均选优。记录epoch0与15轮，严格提高才更新best，平分保留较早轮。P这一选择目标与旧新D的源域全六指标选优存在区别，比较P与历史新D时应披露。目标测试集只用于评价。

每轮保存权重、训练损失、源域验证表与training_history.csv，同时保存best.pth、完整epoch断点last.pth、优化器和随机状态。选优可能保留epoch0，需据实际历史判断是否学习改善。训练每轮结束清理闲置缓存，活跃模型和优化器保留至训练结束。

## 测试输出

六数据集依次Visa、BTAD、MPDD、SDD、DTD、part_glass，每个数据集依次1、2、4-shot。参考图身份、顺序和查询与历史台账核对。每个dataset/shot独立子进程，退出后释放模型和CUDA上下文再继续。

每份新权重同时报告：

| 条件 | 图像分数 | 定位图 |
| --- | --- | --- |
| route_full | 本组完整分数 | 本组完整12.5%最终图 |
| route_dual | 同一本组完整分数 | 固定H14完整最终图 |
| K_dual | 已有K图像分数 | 固定H14图 |
| O_full | 已有新建CRA组第15轮图像分数 | 该组定位图 |
| O_fresh_dual | 同一已有O图像分数 | 固定H14图 |

共享同一次CLIP图像编码，候选和固定历史供体各计算自己的分数、地图。保存历史PR积分AP与共同sklearn AP两套六指标，分别生成逐类别、每数据集和差值／保留判断。原A只使用相同历史AP口径进行比较。源域验证只计算候选和历史评价，保持选优数值一致。

默认结果目录：

```text
results/train_pqa_head_no_cra/mvtec_seed10/
results/test_pqa_head_no_cra/O_no_CRA_seed10/
results/train_five_adapters_scratch/mvtec_seed10/
results/test_five_adapters_scratch/P_five_scratch_seed10/
results/run_pqa_training_comparisons/O_control_P_scratch_seed10/
```

## 中断进度与恢复

```powershell
python .\models_test\run_pqa_training_comparisons.py --status .\results\run_pqa_training_comparisons\O_control_P_scratch_seed10
python .\models_test\run_pqa_training_comparisons.py --resume_from .\results\run_pqa_training_comparisons\O_control_P_scratch_seed10
```

status读取最后保存进度，训练显示epoch/batch，测试显示dataset/shot。失败停止后续阶段。恢复时核验并复用完整阶段，训练恢复最近完整epoch及优化器/RNG，未提交半轮重新计算；测试复用核对通过的完整条件，未完成条件在新编号目录重跑。突然断电造成事务文件未落盘时，以保存的完整epoch为恢复边界。

本次仅新增独立文件。开发验证记录放在results/pqa_training_routes_development/20261118/，其中CPU合成测试与静态预检查不等同于真实模型训练和六数据集正式推理。

## 新增文件分工

上面的四个训练／测试入口及run_pqa_training_comparisons.py是直接运行的入口。其余五个公共文件分别为：

- pqa_training_routes_model.py：两组模型初始化、冻结范围、训练与推理路径。
- pqa_training_routes_train.py：共同训练循环、源域选优和完整epoch恢复。
- pqa_training_routes_test.py：六数据集调度、双口径评价和逐图历史核对。
- pqa_training_routes_utils.py：输入台账、参数及权重核验、差值和保留判断。
- pqa_training_routes_workflow.py：两组四阶段串行执行、中断进度及恢复。

tests/test_pqa_training_routes_model.py、test_pqa_training_routes_train.py、test_pqa_training_routes_evaluation.py、test_pqa_training_routes_workflow.py分别检查模型训练范围、训练断点事务、评价路径以及串行恢复与汇总。它们不执行正式研究实验。

## 数值检查与接口复查

六指标使用0到100的百分点尺度，范围检查允许边界误差1e-6；例如100.00000000000003正常通过，100.01、NaN、Inf仍会拒绝。指标原值照常记录，不进行截断或改分。双输出共享指标核对采用绝对容差1e-6个百分点，历史六指标核对沿用0.001个百分点。

重复计算的初始预测，以及历史逐图分数核对，采用绝对容差1e-6、相对容差1e-5。容差和实际分数差写入配置／核对表；失败时也保存已核对的分数差。这里不放宽张量形状、dtype、权重指纹、冻结参数或参考图身份检查。直接引用同一张量的输出别名仍严格核对相等，因为它们没有重复计算误差。

接口测试使用真实768维VA、TA、完整PQA、RMA、CRA及原损失、融合代码，在CPU的小型4×4 patch网格上完成两组各1/2/4-shot前向、反向、更新和保存恢复，再通过实际测试权重加载接口核对预测。文本编码器与输入特征为合成替身；不替代正式518像素、完整CLIP和GPU显存验证。

tests/test_pqa_training_routes_numerics.py补充浮点边界、NaN／Inf、真实指标差异、预测误差及形状／dtype拒绝的回归测试。
