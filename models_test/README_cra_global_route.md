# 实验R CRA仅作用于全局预测路径

从项目根目录一次完成训练和测试：

```powershell
python .\models_test\cra_global_route_pipeline.py
```

这不是重复实验P的五模块从头训练。本次复用O新建CRA组的H第14轮底座；冻结CLIP、VA、TA、RMA和PQA输入BN，训练新建的零门控CRA以及完整PQA局部解码器、全局预测头（包括两头内部BN）。与既有O fresh组相比，只改变CRA服务的预测路径，不叠加新模块。

## 唯一结构变化

```text
原匹配残差 ┬→ CRA → 原冻结输入BN → 池化 → 完整全局预测头
           └─────→ 同一冻结输入BN ─────→ 完整局部解码器
```

O原对照是CRA增强后供两个头共用。R在PQA局部解码器入口使用BN(raw residual)，全局头仍读取原函数中BN(CRA(raw residual))。BN保持冻结，局部的函数式BN计算不更新统计量，也不增加参数；四个PQA层仍共用原来的完整预测头。原始PQA和O代码不改动。

训练入口在独立内存命名空间复用已有O训练循环，仅绑定新模型类、实验校验和格式；不会替换旧模块的全局对象。初始化头/CRA指纹、参数量和源域划分与O逐项核对，首次更新前不符即失败。

## 训练设置和选优

固定seed=10，训练15轮；H14完整PQA两头作初始化，CRA新建。实际batch size=2、累积4批、AdamW、学习率1e-4、betas=(0.9,0.999)、weight_decay=1e-4、梯度裁剪1.0，训练参考数量沿用1/2/4轮换及原O固定episode台账。

损失仍为原O的各分支CE/Focal/Dice及25%四分支ALIGN融合监督；推理定位仍使用12.5% RMA融合、ALIGN与sigma=4平滑，原生图像分数仍为0.75 SE25+0.25 G0。PQA局部/全局头都训练，不是只训练130参数分类层。

源域MVTec验证覆盖全部1/2/4-shot，沿用像素三指标的类别宏平均、再对shot平均选优，保存最早最大值为best.pth；包含epoch0检查。未改成用目标域或图像指标选权重。源域内部复用的O_full/O_dual列名表示当前R候选的完整/固定K评分视图，不表示加载旧O权重训练。R采用独立checkpoint格式，不能与O权重混用。

## 独立入口

```powershell
python .\models_test\train_cra_global_route.py
python .\models_test\test_cra_global_route.py --training_run .\results\train_cra_global_route\mvtec_seed10
```

测试脚本读取该训练目录已完成的best.pth，不默认固定第15轮。重复运行会新建编号目录；如训练目录实际带_run02等编号，应传入实际目录。串行入口会自动传递实际目录，不猜测最新权重。

## 测试和结果

依次Visa、BTAD、MPDD、SDD、DTD、part_glass，每集1/2/4-shot、seed=10，共18轮；每轮独立子进程，等待退出、释放CPU/GPU资源再继续。查询、标签、参考图身份及产品内顺序核对历史Q。P14、O15参数只作冻结供体，CLIP编码在同一batch共享。

- R_full是预先声明的主候选：R原生完整图像分数和R最终定位图。
- R_dual是辅助输出：R图像分数＋固定H最终图，仅作路径归因，所有结果均报告，不在目标测试后自动挑更好的视图。
- 同时真实计算并核对旧O_full、O_fresh_dual、P_full、K_dual和固定Q（O15图像＋P14图）。它们不是用R新权重重新定义的对照。
- 主结构对照为O_full，主部署对照为Q；同时报告相对原A、O双输出的差值。

同时保存历史PR积分AP和共同average_precision_score六指标，分别给出逐产品、数据集及各shot汇总，不能择高或混算。六指标容许边界浮点误差；越界、NaN和真实预测差异仍报错。逐图原始连续分数、阈值决策和产品/AVG的FPR/FNR独立保存，阈值规则为min(0.8 FNR+0.2 FPR)，仅作辅助，不参与保留判断。

按既有规则每shot至少3集净升且六集总净和为正才通过，至少2个shot通过才考虑保留。测试不改变采样、尺寸或掩码，不剔除part_glass难样本，不按数据集名称开关CRA。

```text
results/train_cra_global_route/mvtec_seed10/
results/test_cra_global_route/R_global_seed10/
results/cra_global_route_pipeline/R_global_seed10/
```

保存模型/运行配置、源域每轮损失及验证分数、每轮权重和best/last、参考/查询台账、双口径六指标、逐图原始分数、独立错误率、冻结供体核对及差值/保留汇总。不默认保存全量像素矩阵，原有结果不覆盖。

## 预检 中断与恢复

```powershell
python .\models_test\cra_global_route_pipeline.py --dry_run
python .\models_test\cra_global_route_pipeline.py --status .\results\cra_global_route_pipeline\R_global_seed10
python .\models_test\cra_global_route_pipeline.py --resume_from .\results\cra_global_route_pipeline\R_global_seed10
```

status只显示最后保存阶段，不启动模型也不判断进程是否仍在运行。训练记录epoch/batch，测试记录数据集/shot。失败停止后续；恢复跳过已完成并通过校验的阶段/测试轮次。训练从last.pth记录的完整epoch续训，半轮保留另建编号重跑；测试的未完成dataset/shot也另建目录完整重跑。单独训练/测试脚本均支持status/resume。

开发阶段仅做静态和CPU合成接口验证，不自动运行CLIP训练/目标推理；完整CUDA实验和性能收益需要实际运行确认。设计检验共享CRA路径的影响，不预先认定任务冲突已获证明。

已完成14项标准库unittest（无需安装pytest），包括局部/全局梯度隔离、完整头BN、冻结检查、真实评价流程的CPU合成集成、错误率文件及失败/恢复调度。另以实际H14/O15适配器权重完成CPU构造/初始化接口核对，并在小型合成特征网格检查局部输出不随CRA变化；这不等于完整CLIP或CUDA推理验证。
