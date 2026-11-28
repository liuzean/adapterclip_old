# 实验 Q_refaug_tta：免训练正常参考图增强与查询图测试时增强

在已锁定实验 Q（O15 图像评分 + P14 定位图，固定 seed=10）基础上，不改动原 AdaptCLIP 代码、不重新训练权重、不引入额外目标域图片，仅对已登记的少量正常参考图与查询图增加无损几何变换，直接增强影响最大的 `ALIGN` 距离匹配、`PQA` 最近邻残差与 `RMA` Top-8 参考检索。

## 核心改动

1. **正常参考图无损增强（RefAug）**：对每张已登记的正常参考图在 518×518 网格上施加无插值、无黑边填充的二面体群变换（默认 `d4` 8 视图：`id / hflip / vflip / rot180 / rot90 / rot270 / hflip_rot90 / hflip_rot270`；可选 `hv180` 4 视图或 `none`），扩展正常 patch 记忆库 `S → S×K_ref`。完整记忆库存放在 CPU，仅缓存当前活跃类别到 GPU，并在大记忆库时自动微批推理，避免 4-shot 显存溢出。
2. **查询图测试时增强（Query TTA）**：默认 `hflip`（`id + hflip` 2 视图），将翻转视图得到的定位图精确逆变换回原坐标系后与原视图平均，图像分数取视图均值。
3. **同轮消融输出**：一次推理同时记录 `Q_refaug`（仅参考增强，即视图 0）与 `Q_refaug_tta`（参考增强 + 查询 TTA），无需重复推理即可获得 `Q → Q_refaug → Q_refaug_tta` 完整消融。
4. **快速等价 O15 路径**：跳过 `HeadCRAPaths.predict` 中未使用的 H/K 分支计算，并在每个数据集/shot 首批自动校验与 `donor.predict()['O_full']` 的数值一致性（差值阈值 `< 1e-5`）。

## 运行方式（使用 Adaptclip 环境）

```powershell
# 默认完整 6 数据集 × 1/2/4-shot（seed=10，ref_aug=d4，query_tta=hflip）
E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe .\models_test\q_refaug_tta.py

# 可选：4 视图轴对称参考增强 + hflip 查询 TTA
E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe .\models_test\q_refaug_tta.py --ref_aug hv180 --query_tta hflip

# 可选：查看保存进度（不加载模型）
E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe .\models_test\q_refaug_tta.py --status .\results\q_refaug_tta\Q_refaug_d4_tta_hflip_seed10

# 可选：断点恢复
E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe .\models_test\q_refaug_tta.py --resume_from .\results\q_refaug_tta\Q_refaug_d4_tta_hflip_seed10
```

## 保存规则与缓存清理

- 严格沿用实验 H–Q 规范：固定 seed=10，按 `Visa / BTAD / MPDD / SDD / DTD / part_glass` × `1 / 2 / 4-shot` 顺序执行。
- 每个 `(数据集, shot)` 由独立子进程执行，结束退出释放全部 CUDA 上下文，并调用 `cleanup()` 清理缓存后才启动下一轮。
- 结果保存于 `results/q_refaug_tta/<experiment>_seed10/<Dataset>/<shot>shot_seed10/`（重跑自动编号不覆盖）。
- 每轮保存 `historical` 与 `common` 两套六指标、`image_scores.csv`、辅助 `fpr_fnr_by_product.csv`，以及同时对照 `original_A` 与 `Q` 的 `deltas.csv` / `common_deltas.csv`；总目录汇总 `six_dataset_avg_comparison.csv`、`common_six_dataset_avg_comparison.csv` 及两套保留判据表。
