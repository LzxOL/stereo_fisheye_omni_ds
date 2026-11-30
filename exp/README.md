# OmniDS Experiments Registry (`exp/`)

本目录用于规范化沉淀论文各核心模块、对照消融与诊断分析的**可复现代码与实测产物**。每个子目录均包含一份独立的 `README.md`，用于说明实验目的、输入依赖、公平性协议、运行命令及实测结果路径。

## 子目录索引

| 目录 | 对应论文位置 | 核心内容 | 状态 |
| :--- | :--- | :--- | :--- |
| [01_param_geometry_and_probes](01_param_geometry_and_probes/README.md) | Section 3.1 (Table 1 & Motivation) | 7 种球面/鱼眼参数化的微分几何全指标、等有效像素预算下的冻结 DA-V2 零样本/Token 探针，以及零权重光度梯度描述子 $3\times 3$ 聚合匹配探针 | 初始化运行中 |
| `02_equal_budget_ablation` | Section 4.3 (Table 2) | 等有效像素预算（$\approx 61.6\text{k}$ 有效 / $\approx 71\text{k}$ 张量单元）下的端到端双目对照（Native Fisheye / Rotated Single ERP / Yin–Yang 等） | 规划中 |
| `03_loss_3d_structure` | Section 3.3 & 4.4 | 鱼眼无倒数三维空间结构损失消融 | 规划中 |
| `04_diagnostics_and_paper_figs` | Section 4.3–4.5 | 按视场角退化曲线、接缝不连续性（SDE）、精度–速度帕累托图与 3D 点云可视化 | 规划中 |
