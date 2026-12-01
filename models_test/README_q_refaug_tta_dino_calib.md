# 实验 W（方向 1）：参考图自校准融合 + k=3 近邻均值 DINO-ALIGN

## 目标与动机
实验 V（`k=1`, 固定 `w=0.20`）已在 6 个目标数据集 × 1/2/4-shot 上以 3/3（6/6）全胜实验 T，但在 2/4-shot 时 `DINO_only` 的 I-AUROC（最高 `96.10%`）和 P-AUROC（`98.79%`）已超过固定 `w=0.20` 融合结果，说明：
1. `k=1` 仍受局部参考图单点噪声影响；
2. 不同类别下 T 与 DINOv2 的正常背景波动尺度不同，且随 shot 增多 DINOv2 参考库可靠性单调提升。

## 单次前向同时输出三个细支（2×2 完整消融）
在每个 `(dataset, shot)` 仅做一次 CLIP T + 一次 DINOv2 前向与一次分块矩阵乘法，输出：
- `T_dino_k3`：固定实验 V 权重（`w=0.20/0.20`），纯验证 `k=1 -> k=3` 的独立增益；
- `T_dino_k1_calib`：`k=1` + 零泄露正常参考图 SNR 尺度自校准（$\gamma_c \in [0.5, 2.0]$）+ shot 自适应权重（1s `0.20/0.20`、2s `0.30/0.30`、4s `0.40/0.35`）；
- `T_dino_k3_calib`（主条件）：`k=3` + 正常参考图自校准 + shot 自适应权重。

同时逐样本核验内部 `T_branch` 与 `V_T_dino (k=1, w=0.20)` 与锁定实验 V 的一致性。

## 独立运行方式
```powershell
# 全量 6 数据集 × 1/2/4-shot（seed=10，每轮独立子进程并释放显存）
python -u .\models_test\q_refaug_tta_dino_calib.py

# 查看进度（不加载模型）
python -u .\models_test\q_refaug_tta_dino_calib.py --status results\q_refaug_tta_dino_calib\<session>

# 断点续跑
python -u .\models_test\q_refaug_tta_dino_calib.py --resume_from results\q_refaug_tta_dino_calib\<session>

# 可选：MVTec 源域 1/2/4-shot 验证（零目标泄露）
python -u .\models_test\q_refaug_tta_dino_calib.py --source_val
```
