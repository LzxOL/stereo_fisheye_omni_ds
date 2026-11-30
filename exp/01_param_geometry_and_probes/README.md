# Exp 01 (Fair Audited): 球面参数化微分几何、网格/算力效率与预训练基础模型迁移对比（Table 1）

## 1. 实验设计与普适性保障（零定制指标嫌疑）
在**零端到端重训、零自造启发式算法、零绑定特定下游立体网络模块**的前提下，从三个纯公开、纯客观的正交维度严谨对比 **Yin–Yang (`dual_yin_50`)** 与全部主流鱼眼/球面网格表示（`Native Fisheye`、`Local ERP`、`Rotated ERP / Cassini`、`Cubemap-5`、`Tangent-4`、`Tangent-8`、`HEALPix Nside=64`）：

1. **Pillar 1 — 经典球面微分几何与拓扑效率（纯数学第一基本形式，零超参）**：
   - 仅汇报微分几何最经典的一对正交公理指标：**局部形状各向异性 $\kappa$（Mean / P99，Tissot 变形椭圆条件数，已天然涵盖拉伸与剪切）** 与 **面积畸变比 $\alpha_{95/5}$**；
   - 汇报双目全向任务的通用覆盖与拓扑指标：**共视域 FoV 覆盖率**、**双目有效像素占比 $\eta_S$** 以及 **分块数 / 接缝拓扑**（`HEALPix` 统一口径 $\eta_S = 43.9\%$）。
2. **Pillar 2 — 架构无关的 3D 网格开销 + 预训练基础模型精确算力**：
   - **`3D Grid Cost (×)`**：等左目有效像素预算（`~61.6k`）下，步长 8 对齐后的规则 3D 代价体张量相对体积（以 Yin–Yang = `1.00×` 为基准），对**任意** 3D CNN / 3D UNet 立体匹配骨干均成立；
   - **`DA-V2 Cost (Passes / GFLOPs)`**：PyTorch `FlopCounterMode` 逐层实测的公开预训练模型 `Depth Anything V2 ViT-B (+ DPTHead)` 精确前向次数与 GFLOPs。
3. **Pillar 3 — 严格对称的冻结预训练基础模型零样本迁移（DA-V2 ViT-B，64 帧验证集）**：
   - 所有兼容 2D ViT 的路线**一视同仁启用同等 A2 预处理**：`nearest_fill=True`、`drop_tok=True`、重力正立对齐（`Rotated ERP` 与 `Yang` 同享 `rot_k=3`）以及双向长宽比 $>1.75$ 滑动窗口推理；
   - 主表汇报通用全视域相关性与误差 **`ALL r / MAE (idx)`** 以及纯物理光学大入射角外环 **`Outer (θ ≥ 75°) MAE`**，并将 **`Tangent-8 (Equal-Compute, 8p@252)`** 直接纳入主表与 **`Tangent-8 (Full, 8p@336)`** 并列对比。

## 2. 运行方式
```bash
# 全量运行（Pillar 1 + Pillar 2 + Pillar 3, ~4 分钟）
CUDA_VISIBLE_DEVICES=0 python3 exp/01_param_geometry_and_probes/run_exp01.py --num_frames 64

# 仅复算几何/算力并重绘表格与图表（复用已验证的 64 帧 DA-V2 结果, ~15 秒）
CUDA_VISIBLE_DEVICES=0 python3 exp/01_param_geometry_and_probes/run_exp01.py --reuse_dav2_json
```

## 3. 产物文件
- `results/exp01_summary.json`：全量微分几何、精确 GFLOPs、3D 网格相对开销与 64 帧对称公平 DA-V2 探针数据；
- `results/table1_paper.md`：论文 Section 3.1 零定制嫌疑 Table 1 主表与等算力敏感性附表；
- `results/fig_motivation_and_probes.png`：球面各向异性热力图 + 几何畸变帕累托前沿 + DA-V2 精度-算力帕累托前沿。
