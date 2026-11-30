# 实验 V：冻结 DINOv2 ViT-L/14 reg4 免训练 DINO-ALIGN 融合到实验 T

在锁定实验 T（`Q_refaug_tta`：O15 图像分 + P14 定位图 + D4 参考增强 + HFlip 查询 TTA，固定 `seed=10`）基础上，引入冻结本地 DINOv2 ViT-L/14 reg4 权重构建免训练 `k=1` 余弦最近邻参考匹配分支（`DINO-ALIGN`），与实验 T 融合。不修改原 AdaptCLIP 与任何历史实验文件，不重训权重。

## 核心设计

1. **离线加载 DINOv2**：从 `checkpoint/DINOV2/dinov2_vitl14_reg4_pretrain.pth` 离线加载 `vit_large_patch14_reg4_dinov2.lvd142m`；输入 518×518 对应 `37×37` patch 网格，与 CLIP ViT-L/14 逐 patch 对齐。通道由 CLIP 归一化精确线性转换为 ImageNet 归一化，无需重复读图。
2. **D4 增强 + HFlip TTA + `k=1` 距离**：复用同一批正常参考图做 D4 八视图增强，patch 记忆库 fp16 常驻 CPU、仅缓存当前活跃类别到 GPU；逐层分块计算 `k=1` 余弦距离 `1 − max cos`，跨层平均后经 HFlip TTA 逆变换平均，输出 `37×37` Top-1% 均值图像分 `S_DINO` 与双线性上采样+`sigma=4` 平滑定位图 `M_DINO`。
3. **源域选型锁定超参**：已在 MVTec 留出源域验证集（345 张查询，1-shot）上客观对比 `uniform4 / midhigh4`、`linear / geom` 与权重 `{0.0, 0.20, 0.35, 0.50, 0.65, 1.0}`，锁定综合六指标最高配置：`--dino_layers midhigh4 --fusion_mode linear --w_image 0.20 --w_pixel 0.20`（源域六指标均值 90.483%，相对实验 T 90.176% 提升 +0.306 个百分点，6 项指标同步上升）。
4. **同轮双输出 + 内部 T 核对**：一次运行同时输出 `DINO_only` 与 `T_dino`，并逐图核对内部实验 T 分支分数与已锁定实验 T 一致；自动对照 `T / original_A / Q / U` 四参照并计算历史与共同双口径六指标及保留判据。

## 运行命令（已激活 `Adaptclip` 的项目根目录终端）

```powershell
# 完整六数据集 × 1/2/4-shot（seed=10，每轮独立子进程并清缓存）
python -u .\models_test\q_refaug_tta_dino.py

# 查看进度（不加载模型）
python .\models_test\q_refaug_tta_dino.py --status .\results\q_refaug_tta_dino\<session_dir>

# 中断续跑
python -u .\models_test\q_refaug_tta_dino.py --resume_from .\results\q_refaug_tta_dino\<session_dir>
```
