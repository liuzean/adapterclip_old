# DictAS 官方设置复现：本地运行说明

DictAS 的原生测试保留官方代码的评分和模式。2026-11-16按用户要求改为直接使用
已下载的两份官方权重，并增加固定K参考图的共同评价。按用户确认，共同对照中seed10与seed222
都使用同一批K参考；官方参考测试另行记录。共同六指标使用同一评价器，不把它冒称为论文原生表格复现。
原始 AdaptCLIP、历史K/H及其权重没有修改；本次开发没有启动训练或模型推理。

官方资料：
- 论文及附录：https://arxiv.org/html/2508.13560v1
- 官方仓库：https://github.com/xiaozhen228/DictAS
- 具体示例：Reference/DictAS/train.sh、test.sh

## 1. 官方设置与明确边界

| 项目 | 官方论文/源码设置 | 当前本地默认 |
| --- | --- | --- |
| 主干 | 冻结OpenAI CLIP ViT-L/14@336px | 同；读取已有本地文件 |
| 输入尺寸 | 336×336 | 同 |
| 训练特征层 | 6、12、18、24 | 同 |
| 训练轮数/Batch Size | 30/24 | 同 |
| 优化器 | Adam，lr=0.0001，betas=(0.5,0.999)，weight_decay=0 | 同 |
| LR调度器 | ReduceLROnPlateau，factor=.8、patience=2，以平均query loss更新 | 同 |
| 训练参考数量 | 每查询1张，由该源图片变换生成 | 同 |
| 正则系数 | lambda1=lambda2=.1 | 同 |
| 邻域尺度 | scale_list=[1,3]，测试有原有动态覆盖 | 同 |
| 异常合成 | DRAEM式纹理+Perlin掩码；原代码random>.7时合成 | 同，不反转条件 |
| 训练/测试示例seed | train.sh与test.sh均222 | 已恢复222 |
| 论文完整重复 | 不同随机种子重复5次 | 尚未执行；论文未列出具体5个seed |
| AP | sklearn average_precision_score | 保留，不换成AdaptCLIP的PR曲线梯形面积 |

数据转换脚本中的seed228用于预处理，不是训练seed。
seed222是官方公开的单次脚本示例，不是论文唯一种子，也不代表五次均值和标准差。
仅更改seed不会改变默认固定参考列表；如使用不同参考，需要显式 --random_references。
没有擅自编造另外4个seed或“五次重训/选权重”的未公开细节。

## 2. 源域、验证与目标

默认训练VisA；其权重用于MVTec、BTAD、MPDD，以及扩展目标SDD、DTD、part_glass。
测试VisA时使用另外在MVTec训练的权重。
VisA训练按原代码使用MVTec六类验证：bottle、hazelnut、cable、metal_nut、leather、pill。
MVTec训练按原代码使用VisA五类验证：chewinggum、cashew、pipe_fryum、capsules、candle。
验证AP控制参数快照回退和Value_Generator冻结；没有改成同源验证。
当MVTec/VisA也是最终目标时，其部分测试标签参与过验证，必须披露这一官方实现事实。
SDD、DTD、part_glass不是论文报告的官方七数据集，属于本项目扩展，不冒称官方结果。

## 3. 图片、顺序和参考图

直接复用 E:/projects/datasets 下的Visa、mvtec、BTAD、MPDD、SDD、DTD、part_glass。
不复制或改名原图。official_data.py按官方转换器确定性命名规则建立原图对应关系，
并按自带meta_<dataset>.json的类别/样本顺序返回。BTAD恢复官方metal1/wood/metal2类名，
以source_cls_name额外记录01/02/03。

四个官方共有数据集全部样本集合、类别、标签、mask身份和顺序已核查；
它们的1/2/4/8/16-shot共20份官方固定参考列表均映射成功。
默认使用这些官方参考，不再自动读取AdaptCLIP历史H的参考台账。
随机选参考会额外消耗NumPy随机数，改变后续在线合成序列，不能默认代替官方固定参考。

官方先OpenCV读原图→写BMP→PIL读BMP。本地在内存用OpenCV解码转RGB，
重现同样的输入像素；mask按对应转换器阈值：VisA>0，其余三个官方共有集>128。
代表性的108张RGB图、36张mask与官方BMP/PNG编解码链逐像素比较通过，未对全部图片做像素比较。
不将“样本身份核对”写成“GPU模型结果一致”。

可选 --data_protocol local 使用现有元数据顺序；可选 --reference_csv 显式自定义参考；
这些都是与官方默认不同的比较，须单独标注。--random_references用于按seed随机采样，
与--reference_csv互斥。三个扩展目标没有官方固定列表，会按明确的seed采样并保存实际参考。
测试结果目录名包含seed，references.csv记录本次实际身份。

## 4. 本地CLIP与测试权重

本地OpenAI文件：
E:/projects/FSAD/AdaptCLIP/checkpoint/train_base/ViT-L-14-336px.pt
SHA256已核对为3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02，与官方URL一致。
不自动下载。它不是DictAS的训练权重，测试时两者都需要。

测试默认按官方示例选择发布权重：
- VisA目标：Reference/DictAS/DictAS_weight/train_mvtec.pth
- 其他目标：Reference/DictAS/DictAS_weight/train_visa.pth

两份发布权重已经由用户下载，CPU读取及模型state_dict兼容检查通过。
train_mvtec.pth SHA256：6ece22e1fc22b6e953f8e614eb79e728644991c3642c4ada7d585fd590491b18。
train_visa.pth SHA256：82d420868fbc2c7e5ae1cb0935b1838f5d9027faa57af3a36a78cfcb2212c74a。
它们只包含Mymodel状态，没有训练轮次或完整训练来源元数据，来源按官方下载文件名路由。
本地训练的辅助best.pth与发布权重不是同一文件。

训练保留原始ap_max=0及逐轮epoch_N.pth保存。
本地额外落盘best.pth，仅保存原验证排名中的最优快照，不改变损失/排名/冻结决策。
官方源码的save best仅为EMA辅助类内存快照，不生成best.pth。
官方发布权重具体采用哪轮的选择依据未完全公开，本地best不能冒称同一官方checkpoint。
--resume_path仍只加载Mymodel，不是恢复优化器/轮次/随机状态的严格续训。

## 5. DTD 已准备

用户原压缩包保留：Reference/DictAS/models/dtd-r1.0.1.tar.gz，625239812字节。
已安全解压到Reference/DictAS/datasets/DTD，检查归档路径，拒绝覆盖原目录；
共47类×120=5640张JPG纹理，5673个文件。解压记录位于results/dtd_preparation。
默认anomaly_source_path=./datasets/DTD/images可直接使用。

纹理用于在源域查询中制造伪缺陷，测试不合成。
它与E:/projects/datasets/DTD缺陷目标有同源风险，后者不应拿来替换训练素材。
此处保留官方全量纹理；在未核清同源重叠前，扩展DTD结果不能声称严格未见目标域。

## 6. 运行环境与命令

官方README：Python3.10，PyTorch2.1.1、torchvision0.16.1、torchaudio2.1.1、CUDA11.8，
以及原requirements.txt的固定依赖；硬件RTX3090 24GB。
本机GPU不同；不自动改Batch Size以掩盖差异。
2026年11月14日，按用户选择将Adaptclip克隆至
`E:/env/miniconda/Hold_temporarily/envs/DictAS`。用户已安装albumentations1.3.1、
imgaug0.4.0、transformers4.55.2及其依赖，并通过pip check和包导入检查。
该副本保留Python3.10.20、Torch2.6.0+cu124、torchvision0.21.0+cu124、
torchaudio2.6.0+cu124和NumPy1.26.2；本地结果须记录这些与官方环境的差异。
ReduceLROnPlateau在当前Torch中仍接受verbose参数，会给出弃用警告。
从项目根目录实际执行train.py和test.py的--help均成功；训练及GPU推理兼容性待正式运行验证。

已建立环境的激活命令为：

```powershell
conda activate E:\env\miniconda\Hold_temporarily\envs\DictAS
```

从AdaptCLIP项目根目录执行，默认训练VisA、seed222：

```powershell
python .\Reference\DictAS\train.py
```

输出Reference/DictAS/results/train/visa_seed222：逐轮epoch_N.pth、辅助best.pth、日志、参数与验证参考。
恢复官方示例默认测试MVTec、4-shot、seed222（需要官方发布权重先就位）：

```powershell
python .\Reference\DictAS\test.py
```

测试本地重训的辅助best则必须显式指定，不能把该选择冒称为已核实的官方发布权重选择：

```powershell
python .\Reference\DictAS\test.py --checkpoint_path .\results\train\visa_seed222\best.pth
```

单VisA目标需另外训练MVTec：

```powershell
python .\Reference\DictAS\train.py --dataset mvtec
python .\Reference\DictAS\test.py --dataset visa --checkpoint_path .\results\train\mvtec_seed222\best.pth
```

所有相对输入/输出路径按Reference/DictAS解析，输出限制在该项目results子目录。
重复运行另建_run02等目录，不清理既有结果。多数据集入口见第9节，不自动五次重复。

## 7. 测试模式与指标

默认TEST_For_BESTSEGMENTATION=True，与官方test.sh默认一致：
BTAD/MVTec用6、12层；MPDD/BTAD尺度[1]；sigma6；所有评价图平滑。
False为官方图像分类模式：BTAD/MVTec仍6、12层，MVTec/VisA尺度[1,3]、其他[1]，
sigma2；仅MVTec/MVTec3D平滑评价图。
alpha仍按原代码覆盖：MVTec/VisA为.2，bracket_brown/metal1/metal2/wood为0，其他默认.5。

一次默认运行也输出六指标，但不能称为“同时得到官方分类模式和分割模式的各自最佳结果”。
复现两种模式时须分别运行、分别标注；不暗中拼接。
论文主指标为像素AUROC/PRO/AP，图像AUROC/F1max/AP在附录；程序保留原指标口径。
保持print_freq=1：原版大于1会首轮跳过验证却访问未定义的ap_raw。

## 8. 文件和实际验证

修改Reference/DictAS/train.py、test.py、dataset.py、local_data.py、models/metric_and_visualization.py，
以及models/simple_tokenizer.py中默认词表的文件相对路径，使其支持从项目根目录导入。
新增Reference/DictAS/official_data.py；更新models_test/dictas_local_paths.py和本说明。
Reference被Git忽略，普通git status不会显示其中修改；本次没有Git提交或切分支。
实际完成数据身份/顺序/参考核查、代表性CPU编解码验证、语法和默认参数检查、DTD解压。
没有启动模型/训练/推理，没有检查GPU数值等价，未完成论文五次重复，未宣称复现指标已通过。

## 9. 官方权重重测及固定K共同评价（当前入口）

用户要求删除的旧会话results/run_train_test/visa_seed222已于2026-11-16删除，
包括旧18轮测试、9轮epoch权重和best.pth。官方权重、原始纹理、数据集、K/H/A均保留。
旧run_train_test.py现为新入口的兼容转发，直接运行也只测试，不会重新训练。
以前的--test_only参数和已删除的resume_from路径不再使用。

在项目根目录运行：

```powershell
python .\Reference\DictAS\run_official_comparison.py
```

默认严格分为两个阶段，前一阶段全部成功后才开始后一阶段：

1. 官方权重重测：先用train_visa.pth，依次完成BTAD→MPDD→SDD→DTD→part_glass→MVTec；
   再用train_mvtec.pth完成VisA。每集1→2→4-shot，seed222、官方参考协议；同一进程共享计算并分别输出两模式，
   合计21个进程、42份模式结果。
2. 共同六集对照：按Visa→BTAD→MPDD→SDD→DTD→part_glass，每集1→2→4-shot。
   每个条件输出下表五项：K独立运行，两组DictAS seed各自配对运行，合计54个进程、90份模式结果。

完整命令合计75个测试子进程，保留132份逻辑条件结果，不包含训练。第一阶段的分类模式是额外核对；官方test.sh示例
没有显式传模式参数，使用test.py的True默认值（分割配置）。True同样会输出图像级与像素级全部指标。

| 标识 | 权重与参考 | 测试设置 |
| --- | --- | --- |
| K | 固定H14+CRA9，历史seed10参考图 | K图像分数+H定位图，逐图核对历史分数 |
| DictAS_Kref_seg | 官方权重，完全相同的K参考图，seed10 | 分割优化模式 |
| DictAS_Kref_cls | 同上 | 图像分类优化模式 |
| DictAS_Kref222_seg | 官方权重，仍为同一批K参考图，运行seed222 | 分割优化模式 |
| DictAS_Kref222_cls | 同上 | 图像分类优化模式 |

分类模式判断的是“正常图片还是异常图片”，并非识别商品种类。两模式仍各自报告完整六指标。
模式会改变特征层/邻域尺度/平滑设置，不增加训练；不能把两模式各自的优点暗中拼成一次运行。
共同评价的seed222组显式读取K参考CSV，绝不按seed222重选图。固定权重推理不一定受seed影响，
两组结果可能相同。第一阶段及--scope official使用官方参考协议：四套官方数据集从固定名单取图；
SDD/DTD/part_glass没有官方名单，才使用seed222选择正常TRAIN参考，属于本地扩展。

K输入仍518、DictAS输入仍336。只在像素评价阶段将最终图双线性对齐518，并统一原始mask、
AUROC、sklearn AP、F1max及类别宏平均。图像分数保留模型原生最终结果，绝不从resize后的图重新计算。
K历史AP若原为PR曲线面积，这里会重算为共同sklearn AP，不能与历史AP不加说明地直接相减。
SDD划分沿用现有设置。DictAS官方权重的跨数据集验证和DTD纹理来源边界仍按第2、5节披露。

如只跑共同六集（54个进程、90份结果），或只跑官方参考（21个进程、42份结果），分别使用：

```powershell
python .\Reference\DictAS\run_official_comparison.py --scope common
python .\Reference\DictAS\run_official_comparison.py --scope official
```

父进程可以由当前终端Python启动，全部工作进程使用DictAS环境的python.exe，不依赖终端当前激活环境。
同一dataset/shot/seed/参考协议的分类、分割模式共享CLIP与相同层/尺度的字典匹配；
使用隔离配置分别聚合、平滑、计算各自完整图像分数和六指标，不将两模式的最终分数混用。
seed10与222保持两个独立进程，K不参与DictAS的特征共享。
每个配对条件结束必须等子进程退出，清理GC/CUDA上下文后才启动下一轮。保存到：
Reference/DictAS/results/run_official_comparison/official_K_seed10，重复运行自动编号。
其中official_metrics_summary.csv保存第一阶段的原生336尺寸六指标；
common_metrics_summary.csv只保存第二阶段的共同518尺寸六指标，deltas_vs_K.csv为同次共同评价相对K的差值，
seed222_minus_seed10.csv记录保持K参考不变时的seed差值。
第一阶段不混入共同六集差值表，MVTec也不并入共同六集。all_common_grid_metrics.csv保留全部条件的518辅助评价。
原生DictAS单轮CSV也保留；未请求的PRO与全量可视化不计算，
独立入口的PRO列留空/NaN，共享入口仅保存六指标列，不把零当作未测指标；不保存全量异常矩阵。

```powershell
python .\Reference\DictAS\run_official_comparison.py --status .\Reference\DictAS\results\run_official_comparison\official_K_seed10
python .\Reference\DictAS\run_official_comparison.py --resume_from .\Reference\DictAS\results\run_official_comparison\official_K_seed10
```

status只读最后进度；失败/Ctrl+C后停止后续任务并记录variant、dataset、shot。
resume校验权重、参考台账、完成轮次产物指纹，跳过完成条件，以新attempt目录重跑未完成条件。
OS锁防止同一会话同时恢复。--dry_run只进行本地输入检查并列出任务，不启动模型或建立结果会话。

### 共享计算的一致性门禁

新入口test_shared_modes.py只加载一套CLIP和DictAS模型、只遍历一次查询。
第一次遇到精确条件时，用相同已提取的CLIP特征分别执行原MyDictionary.forward与shared_modes.py，
覆盖全条件全部查询，比较逐图原始图、最终图、完整图像分数、各类别/宏平均的原生336及共同518六指标。
原生评分/指标仍调用原calcuate_metric_pixel，避免新公式本身充当唯一验证依据。
任何检查失败都不将配对的任一模式记为完成，不启动下一条件。

逐图核对只保存误差统计CSV及JSON，不保存整套异常图矩阵；缓冲按类别释放。
通过记录保存在Reference/DictAS/results/shared_mode_verification，绑定权重、CLIP、参考身份、元数据、
图像/掩码文件状态、相关代码和环境。之后完全一致的条件可复用该通过记录，跳过重复原字典路径核对。
缓存命中仍核对新输出的逐图图哈希、完整图像分数和六指标；有变化会停止，可用--force_verify重新完整核对。
首次全量核对会增加计算，不能承诺首次运行更快；实际加速幅度须实测。
验证边界是“相同CLIP特征输入下的字典推理与输出评价一致”，不冒称已经独立重提取两次CLIP完成端到端核对。

故障排查时可显式回到此前独立进程设置（新建独立会话，不覆盖共享结果）：

```powershell
python .\Reference\DictAS\run_official_comparison.py --new_run --separate_modes
```

### 2026-11-16 浮点范围修复与指定会话恢复

MVTec 1-shot的leather图像AP出现100.00000000000003，属于浮点舍入。原生和共同六指标的范围校验
统一允许1e-9个百分点的边界误差；不裁剪、不改写实际保存的指标，不调整评分或权重。NaN、Inf与实质越界仍会报错。

按用户要求，删除本次MVTec 1-shot失败配对目录、该次日志及专属验证缓存，保留前五集全部30份结果。
会话official_K_seed10明确标记为resume_by_default。未完成时在项目根目录直接运行即可恢复：

```powershell
python .\Reference\DictAS\run_official_comparison.py
```

先核验并跳过前五集，实际从MVTec 1-shot重新计算分类/分割，再继续MVTec 2/4-shot、VisA及共同六集对照。
不缩减全局DATASETS或丢弃后续阶段。再中断可重复此命令或显式--resume_from同一目录。
全部完成后不再自动恢复该完成会话。需要另开全新会话可显式--new_run。
有多个明确指定的未完成会话会报错要求给出--resume_from，不靠修改时间猜测。

只核对恢复位置、权重/台账与已完成结果、不启动模型：

```powershell
python .\Reference\DictAS\run_official_comparison.py --dry_run
```

修复只更新本调度脚本及范围校验辅助函数的对应指纹，其他锁定输入和30份完成结果必须继续逐项匹配。
恢复清理审计位于当前会话recovery_20261116，不保留被删除的MVTec异常图或指标副本。

新增共同评价代码common_evaluation.py、固定K worker evaluate_k_common.py、调度run_official_comparison.py。
实际完成CPU共同评价/调度回归、18个K历史输入核对、官方权重CPU加载与结构匹配、CLI和静态检查。
开发验证仅运行CPU小张量数值回归及模拟调度，没有启动此次75轮真实推理，也没有宣称全数据GPU门禁已通过。
Reference/被.gitignore忽略，提交需明确纳入相应代码。
