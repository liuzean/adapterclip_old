# 实验 U：单权重 P14 + 免训练正常参考增强（D4）与查询 TTA（HFlip）消融

本实验仅加载**单套权重 P14（五模块从头联训第 14 轮：VA / TA / PQA / RMA / CRA）**，不加载 O15 供体，复用实验 T 的无损 D4 正常参考增强与水平翻转查询 TTA，直接检验：

1. **单权重简化对比**：单权重 `P14_refaug_tta` 相对当前最优双权重方法 **实验 T（`Q_refaug_tta`）** 的差距与保留判定（由于定位图完全来自同一 P14，像素三指标与实验 T 严格等价，并在每轮自动校验像素一致性）。
2. **纯净模块消融**：同一单权重 P14 下，`P_full` → `P14_refaug` → `P14_refaug_tta` 的逐项增量。
3. **相对原 A / 原 Q 对照**：单权重模型是否已能全面超越原始 AdaptCLIP（原 A）与双权重原 Q。

## 运行命令（在已激活 `Adaptclip` 的项目根目录终端）

```powershell
# 完整六数据集 × 1/2/4-shot（seed=10，默认 ref_aug=d4，query_tta=hflip）
python -u .\models_test\p14_single_refaug_tta.py

# 查看保存进度（不加载模型）
python .\models_test\p14_single_refaug_tta.py --status .\results\p14_single_refaug_tta\P14_single_refaug_d4_tta_hflip_seed10

# 中断续跑
python -u .\models_test\p14_single_refaug_tta.py --resume_from .\results\p14_single_refaug_tta\P14_single_refaug_d4_tta_hflip_seed10
```

## 保存规则与缓存清理

- 固定 `seed=10`，依次评测 `Visa / BTAD / MPDD / SDD / DTD / part_glass` × `1 / 2 / 4-shot` 共 18 轮；每轮独立子进程，退出释放全部 CUDA 上下文并调用 `cleanup()` 清空缓存。
- 结果保存于 `results/p14_single_refaug_tta/<experiment>_seed10/<Dataset>/<shot>shot_seed10/`（重跑自动编号）。
- 同步保存 `historical` 与 `common` 两套六指标、相对 `T` / `original_A` / `P_full` / `Q` 四参照的差值与保留判据、`pixel_parity_checks.csv`、`image_scores.csv` 及辅助 `fpr_fnr_by_product.csv`。
