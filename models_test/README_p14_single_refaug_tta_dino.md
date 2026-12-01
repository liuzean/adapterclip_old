# 实验 X（选项 2A）：单权重 P14 + DINOv2 去 O15 轻量化消融

## 目标与动机
- 实验 U 证明在纯 CLIP 下移除 O15 供体会造成图像级掉点（`-0.264 / -0.530 / -0.554` pp）。
- 引入强冻结 `DINOv2 ViT-L/14 reg4` 后，实验 X 仅加载 **单权重 P14 + 冻结 DINOv2**（`o15_donor_loaded=False`，完全不加载 O15），检验双骨干下是否能去掉 O15 从而将部署从“三路（P14+O15+DINOv2）”简化为“两路（P14+DINOv2）”。

## 单次前向同时输出两个细支
- `P14_dino`（主条件）：沿用实验 V 锁定权重（`w_image=0.20, w_pixel=0.20, k=1`），作为最严格的去 O15 控制消融；
- `P14_dino_img35`：`w_image=0.35, w_pixel=0.20`，检验提高 DINO 图像端权重能否补齐移除 O15 的图像级缺口。

自动核验：
- 内部 `P14_refaug_tta` 图像分与锁定实验 U 逐样本对齐（`u_score_checks.csv`）；
- 输出像素指标与锁定实验 V（`T_dino`）零漂移对齐（`v_pixel_parity_checks.csv`）。

## 独立运行方式
```powershell
# 全量 6 数据集 × 1/2/4-shot（seed=10，每轮独立子进程并释放显存）
python -u .\models_test\p14_single_refaug_tta_dino.py

# 查看进度（不加载模型）
python -u .\models_test\p14_single_refaug_tta_dino.py --status results\p14_single_refaug_tta_dino\<session>

# 断点续跑
python -u .\models_test\p14_single_refaug_tta_dino.py --resume_from results\p14_single_refaug_tta_dino\<session>
```
