# Table 1: Spherical Parameterization Geometry, Grid/Compute Efficiency, and Zero-Shot Foundation Model Transfer (64 Frames)

| Parameterization | $\kappa$ (Mean / P99) ↓ | Area $\alpha_{95/5}$ ↓ | FoV / $\eta_S$ (%) ↑ | #Charts (Topology) | 3D Grid Cost ↓ | DA-V2 Cost (Passes / GFLOPs) ↓ | Zero-Shot DA-V2 (`ALL r` ↑ / `MAE` ↓ / `Outer` ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native Fisheye | 1.41 / 2.01 | 1.88 | 100.0 / 43.6 | 1 (single) | 1.29× | 1p / 290 GF | 0.8284 / 7.14 / 7.10 |
| Local ERP | 2.05 / 10.54 | 4.98 | 100.0 / 55.0 | 1 (pole sing.) | 1.21× | 2p / 359 GF | 0.7673 / 8.39 / 8.44 |
| Rotated ERP / Cassini | 1.19 / 2.10 | 1.69 | 100.0 / 64.9 | 1 (single) | 1.10× | 2p / 383 GF | 0.8492 / 6.67 / 6.42 |
| Cubemap-5 | 1.17 / 1.56 | 2.84 | 99.3 / 47.9 | 5 (8 hard edges) | 1.15× | 5p / 588 GF | 0.8526 / 6.67 / 6.23 |
| Tangent-4 | 1.21 / 1.68 | 3.67 | 96.7 / 89.0 | 4 (4 overlap seams) | 0.92× | 4p / 557 GF | 0.8509 / 6.67 / 6.75 |
| Tangent-8 (Equal-Compute) | 1.09 / 1.36 | 1.87 | 100.0 / 74.5 | 8 (12+ overlap seams) | 1.03× | 8p / 549 GF | 0.8687 / 6.27 / 6.21 |
| Tangent-8 (Full) | 1.09 / 1.36 | 1.87 | 100.0 / 74.5 | 8 (12+ overlap seams) | 1.03× | 8p / 1003 GF | 0.8881 / 5.75 / 5.74 |
| HEALPix ($N_{\text{side}}=64$) | 1.30 / 1.95 | 1.00 | 100.0 / 43.9 | 12 (24 seams + 24 singularities) | 0.69×* | ✗ (non-2D ViT) | ✗ (incompatible) |
| **Ours: Yin–Yang** | **1.06 / 1.31** | **1.23** | **100.0 / 77.7** | **2 (1 smooth 5° band)** | **1.00×** | 3p / 598 GF | **0.8750 / 6.07 / 6.08** |

> *Notes: `3D Grid Cost` measures relative stride-8 padded 3D cost-volume tensor volume at equal left-valid pixel budget (~61.6k), normalized to Yin–Yang = 1.00× (architecture-agnostic across any 3D CNN stereo backbone; HEALPix 0.69×* excludes inter-face halo synchronization across 24 seams). `MAE` is in inverse-depth bin indices (0–95) on the unified 320×480 stereo FoV; `Outer` denotes physical off-axis angles $\theta \ge 75^\circ$.*

### Appendix Table: Equal-Compute / High-Token Sensitivity & S1→A2 Adaptation Ablation

| Route | Passes / Nominal→Kept Tokens | DA-V2 GFLOPs ↓ | 3D Grid Cost ↓ | ALL $r$ ↑ | ALL MAE ↓ | >5% ↓ | Outer ($\theta\ge 75^\circ$) MAE ↓ | ERP HiLat ($|\phi|>60^\circ$) MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native Fisheye | 1p / 1,406→1,009 | 290.0 | 1.29× | 0.8284 | 7.14 | 51.9% | 7.10 | 6.85 |
| Native Fisheye (~2.5k tok) | 1p / 2,499→1,764 | 558.4 | 1.29× | 0.8360 | 6.98 | 51.7% | 7.05 | 6.91 |
| Local ERP | 2p / 1,632→1,360 | 359.2 | 1.21× | 0.7673 | 8.39 | 59.6% | 8.44 | 9.47 |
| Rotated ERP / Cassini | 2p / 1,632→1,466 | 382.7 | 1.10× | 0.8492 | 6.67 | 49.3% | 6.42 | 6.45 |
| Rotated ERP (~2.5k tok) | 2p / 3,922→3,480 | 1040.6 | 1.10× | 0.8736 | 6.08 | 45.5% | 5.93 | 5.83 |
| Cubemap-5 | 5p / 2,880→2,256 | 587.7 | 1.15× | 0.8526 | 6.67 | 50.4% | 6.23 | 5.96 |
| Tangent-4 | 4p / 2,304→2,226 | 556.9 | 0.92× | 0.8509 | 6.67 | 49.9% | 6.75 | 7.17 |
| Tangent-8 (~600 GFLOPs) | 8p / 2,592→2,212 | 549.4 | 1.03× | 0.8687 | 6.27 | 47.2% | 6.21 | 6.10 |
| Tangent-8 | 8p / 4,608→3,906 | 1002.8 | 1.03× | 0.8881 | 5.75 | 43.2% | 5.74 | 5.69 |
| Yin-Yang (S1, no A2) | 2p / 2,400→2,400 | 658.2 | 1.00× | 0.8548 | 6.57 | 49.1% | 6.64 | 6.49 |
| Ours: Yin-Yang (A2) | 3p / 2,544→2,277 | 597.6 | 1.00× | 0.8750 | 6.07 | 45.4% | 6.08 | 5.98 |
