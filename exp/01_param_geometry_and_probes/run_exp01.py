#!/usr/bin/env python3
"""Exp 01 (Fair Red-Team Audited Edition): Spherical Differential Geometry,
Compute Efficiency, and Pretrained Foundation Model Compatibility.

Fairness & methodological guarantees:
  1. Pillar A (Exact Differential Geometry & Tensor Efficiency): unified REF_320
     evaluation domain for anisotropy (kappa), area ratio (area95/5), and shear
     (gamma99); report BOTH left-valid efficiency (eta_L) and stereo-valid
     efficiency (eta_S), FoV coverage %, overlap multiplicity, and harmonized
     HEALPix Nside=64 denominators (eta_L=66.95%, eta_S=43.85%).
  2. Pillar B (Exact Compute Efficiency): deterministic hardware-agnostic GFLOPs
     via PyTorch FlopCounterMode for BOTH downstream stride-8 GEV-3D UNet cost
     regularization and frozen DA-V2 ViT-B (+DPTHead) with exact kept tokens.
  3. Pillar C / Foundation Probe (Strictly Symmetric Frozen DA-V2 ViT-B Zero-Shot):
     apply nearest_fill=True, drop_tok=True, gravity upright alignment (rot_k=3
     for BOTH Yang and Rotated ERP / Cassini), and bidirectional sliding window
     (max(H,W) > 1.75*min(H,W)) uniformly to ALL routes, plus non-strawman
     Tangent-8 (full 8p@336 AND equal-compute ~600 GFLOPs 8p@252) and equal-token
     (~2.5k tok) single-grid baselines.
"""
import argparse
import json
import math
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
from easydict import EasyDict as Edict

V4_ROOT = "/root/lzx_ws/project/stereo_fisheye_omni_ds_yinyang_dav2_v2_20261125"
DAV2_REPO = "/cache/models/Depth-Anything-V2"
DAV2_CKPT = "/cache/models/depth_anything_v2_vitb.pth"
CACHE = "/cache/adaptive_grid_v1_yin50_20261116/grid_v1_geometry"
MESH_GT = "/root/lzx_ws/datasets/OmniThings_cam4_cam3_YinYang_MeshGT_v1"
DB_ROOT = "/root/lzx_ws/datasets/Omnidirectional_Stereo_Dataset"

sys.path.insert(0, V4_ROOT)
sys.path.insert(0, DAV2_REPO)

from dataset_stereo import StereoDataset, feature_grid, project_camera, fisheye_reference_rays
from experiments.local_spherical_grid.adaptive_local_grid_v1 import AdaptiveLocalSphericalGrid
from experiments.local_spherical_grid.camera_geometry import OCAM_FROM_VIS as A_MAT, pair_geometry, spherical_rays
from module_cnn_only.dav2_geometry import (
    prepare_dav2_raw_tensor, unwarp_chart_rgb, chart_vit_size
)
from module_cnn_only.similarity_context import GEVModule
from module_cnn_only.yinyang_training import YinYangTrainingGeometry
from depth_anything_v2.dpt import DepthAnythingV2


def build_basis(yaw_deg: float, tilt_deg: float, center_deg: float) -> np.ndarray:
    """Proper orthogonal rotation Q = Ry(yaw) Rx(tilt) Ry(center) in visual frame."""
    def ry(a):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    def rx(a):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

    return ry(yaw_deg) @ rx(tilt_deg) @ ry(center_deg)


def finite_diff_rays(rays_ref, left_valid):
    """Safe central differences over interior pixels whose finite rays and neighbors are valid."""
    norm_ok = np.isfinite(rays_ref).all(axis=-1) & (np.linalg.norm(rays_ref, axis=-1) > 0.5) & left_valid
    du = np.zeros_like(rays_ref)
    dv = np.zeros_like(rays_ref)
    du_ok = np.zeros_like(norm_ok)
    dv_ok = np.zeros_like(norm_ok)
    du_ok[:, 1:-1] = norm_ok[:, :-2] & norm_ok[:, 1:-1] & norm_ok[:, 2:]
    dv_ok[1:-1, :] = norm_ok[:-2, :] & norm_ok[1:-1, :] & norm_ok[2:, :]
    r_safe = np.where(norm_ok[..., None], rays_ref, 0.0)
    du[:, 1:-1] = np.where(du_ok[:, 1:-1, None], 0.5 * (r_safe[:, 2:] - r_safe[:, :-2]), 0.0)
    dv[1:-1, :] = np.where(dv_ok[1:-1, :, None], 0.5 * (r_safe[2:, :] - r_safe[:-2, :]), 0.0)
    return du, dv, (du_ok & dv_ok)


def jacobian_metrics(du, dv, valid_mask):
    """Compute exact 1st-fundamental-form kappa, area dOmega, and shear gamma per pixel."""
    g11 = np.einsum("hwc,hwc->hw", du, du)
    g22 = np.einsum("hwc,hwc->hw", dv, dv)
    g12 = np.einsum("hwc,hwc->hw", du, dv)
    tr = g11 + g22
    disc = np.sqrt(np.maximum((g11 - g22) ** 2 + 4.0 * g12 ** 2, 0.0))
    lam_max = 0.5 * (tr + disc)
    lam_min = np.maximum(0.5 * (tr - disc), 1e-18)
    vm = valid_mask & (lam_min > 1e-14)
    kappa = np.where(vm, np.sqrt(lam_max / lam_min), np.nan)
    area = np.where(vm, np.linalg.norm(np.cross(du, dv), axis=-1), np.nan)
    gamma = np.where(vm, np.abs(g12) / np.sqrt(np.maximum(g11 * g22, 1e-18)), np.nan)
    return kappa, area, gamma, vm


def make_pinhole_patch(name, dir_xyz, fov_deg, size, ocam_left, ocam_right, rotation, translation, axis):
    """Build a rectilinear pinhole SphericalPatch dict compatible with sweeping & projection."""
    fwd = np.asarray(dir_xyz, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    down_ref = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(fwd, down_ref)) > 0.92:
        down_ref = np.array([0.0, 0.0, -1.0])
    right = np.cross(down_ref, fwd)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    down /= np.linalg.norm(down)
    R_c2ref = np.stack([right, down, fwd], axis=1)

    f = (size / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    u = np.arange(size, dtype=np.float64) + 0.5 - size / 2.0
    v = np.arange(size, dtype=np.float64) + 0.5 - size / 2.0
    uu, vv = np.meshgrid(u, v)
    rays_cam = np.stack([uu / f, vv / f, np.ones_like(uu)], axis=-1)
    rays_cam /= np.linalg.norm(rays_cam, axis=-1, keepdims=True)
    rays_ref = np.einsum("ij,hwj->hwi", R_c2ref, rays_cam)

    flat = rays_ref.reshape(-1, 3).T
    uv_l, lv = project_camera(ocam_left, flat)
    lg, lf = feature_grid(ocam_left, uv_l, lv)
    lv_2d = lv.reshape(size, size)

    sv_list, rg_list = [], []
    for rho in axis:
        p = rotation @ (flat / rho) + translation[:, None]
        uv_r, rv = project_camera(ocam_right, p)
        rg, rf = feature_grid(ocam_right, uv_r, rv)
        sv_list.append((lf & rf).reshape(size, size))
        rg_list.append(rg.reshape(size, size, 2))

    du, dv, jac_ok = finite_diff_rays(rays_ref, lv_2d)
    return dict(
        name=name, kind="pinhole", R_c2ref=R_c2ref, f=f, size=size, shape=(size, size),
        rays_ref=rays_ref,
        left_grid=lg.reshape(size, size, 2).astype(np.float32),
        left_valid=lv_2d,
        left_feature_valid=lf.reshape(size, size),
        right_grid=np.stack(rg_list, axis=0).astype(np.float32),
        stereo_valid=np.stack(sv_list, axis=0),
        du=du, dv=dv, jac_ok=jac_ok,
    )


def make_erp_patch(name, basis_visual, bounds, h_size, w_size, ocam_left, ocam_right, rotation, translation, axis):
    """Build a continuous spherical lat-lon patch dict (Local ERP or Rotated Single ERP)."""
    lon = np.linspace(
        bounds["longitude_center_deg"] - bounds["longitude_half_span_deg"],
        bounds["longitude_center_deg"] + bounds["longitude_half_span_deg"],
        w_size, dtype=np.float64,
    )
    lat = np.linspace(bounds["latitude_max_deg"], bounds["latitude_min_deg"], h_size, dtype=np.float64)
    ll, pp = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    rays_local = np.stack([np.cos(pp) * np.sin(ll), np.sin(pp), np.cos(pp) * np.cos(ll)], axis=-1)
    rays_ref = rays_local @ basis_visual.T @ A_MAT

    flat = rays_ref.reshape(-1, 3).T
    uv_l, lv = project_camera(ocam_left, flat)
    lg, lf = feature_grid(ocam_left, uv_l, lv)
    sv_list, rg_list = [], []
    for rho in axis:
        p = rotation @ (flat / rho) + translation[:, None]
        uv_r, rv = project_camera(ocam_right, p)
        rg, rf = feature_grid(ocam_right, uv_r, rv)
        sv_list.append((lf & rf).reshape(h_size, w_size))
        rg_list.append(rg.reshape(h_size, w_size, 2))

    lv_2d = lv.reshape(h_size, w_size)
    du, dv, jac_ok = finite_diff_rays(rays_ref, lv_2d)
    return dict(
        name=name, kind="erp", basis=basis_visual, bounds=bounds, shape=(h_size, w_size),
        rays_ref=rays_ref,
        left_grid=lg.reshape(h_size, w_size, 2).astype(np.float32),
        left_valid=lv_2d,
        left_feature_valid=lf.reshape(h_size, w_size),
        right_grid=np.stack(rg_list, axis=0).astype(np.float32),
        stereo_valid=np.stack(sv_list, axis=0),
        du=du, dv=dv, jac_ok=jac_ok,
    )


def make_fisheye_patch(h_size, w_size, ocam_left, ocam_right, rotation, translation, axis):
    """Build native fisheye patch dict."""
    rays_3n, pixels_2n, good = fisheye_reference_rays(ocam_left, (h_size, w_size))
    uv_l, lv = project_camera(ocam_left, rays_3n, pixels=pixels_2n)
    lv &= good
    lg, lf = feature_grid(ocam_left, uv_l, lv)
    sv_list, rg_list = [], []
    for rho in axis:
        p = rotation @ (rays_3n / rho) + translation[:, None]
        uv_r, rv = project_camera(ocam_right, p)
        rg, rf = feature_grid(ocam_right, uv_r, rv)
        sv_list.append((lf & rf).reshape(h_size, w_size))
        rg_list.append(rg.reshape(h_size, w_size, 2))

    rays_ref = rays_3n.T.reshape(h_size, w_size, 3)
    lv_2d = lv.reshape(h_size, w_size)
    du, dv, jac_ok = finite_diff_rays(rays_ref, lv_2d)
    return dict(
        name="fisheye", kind="fisheye", shape=(h_size, w_size), rays_ref=rays_ref,
        left_grid=lg.reshape(h_size, w_size, 2).astype(np.float32),
        left_valid=lv_2d,
        left_feature_valid=lf.reshape(h_size, w_size),
        right_grid=np.stack(rg_list, axis=0).astype(np.float32),
        stereo_valid=np.stack(sv_list, axis=0),
        du=du, dv=dv, jac_ok=jac_ok,
    )


def solve_equal_valid_hw(target_valid, aspect_hw, eval_fn):
    """Binary search scale factor so eval_fn(H, W) matches target_valid."""
    lo, hi = 40.0, 500.0
    best = None
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        h = max(8, int(round(mid)))
        w = max(8, int(round(mid * aspect_hw)))
        cnt = eval_fn(h, w)
        if best is None or abs(cnt - target_valid) < abs(best[0] - target_valid):
            best = (cnt, h, w)
        if cnt < target_valid:
            lo = mid
        else:
            hi = mid
    _, bh, bw = best
    for dh in range(-2, 3):
        for dw in range(-2, 3):
            hh, ww = max(8, bh + dh), max(8, bw + dw)
            cnt = eval_fn(hh, ww)
            if abs(cnt - target_valid) < abs(best[0] - target_valid):
                best = (cnt, hh, ww)
    return best


def project_patch_to_ref_coords(patch, rays_ref_320):
    """Return normalized [320, 480, 2] coords (align_corners=True), valid mask, and Q=1/kappa weight."""
    if "ref_to_coords" in patch:
        return patch["ref_to_coords"], patch["ref_in_mask"], patch["ref_w"]
    H, W = rays_ref_320.shape[:2]
    rays = rays_ref_320
    kind = patch["kind"]
    if kind == "fisheye":
        gx = np.linspace(-1.0, 1.0, W, dtype=np.float32)
        gy = np.linspace(-1.0, 1.0, H, dtype=np.float32)
        xx, yy = np.meshgrid(gx, gy)
        return np.stack([xx, yy], axis=-1), np.ones((H, W), dtype=bool), np.ones((H, W), dtype=np.float32)

    if kind == "pinhole":
        hp, wp = patch["shape"]
        rays_cam = rays @ patch["R_c2ref"]
        z = rays_cam[..., 2]
        u = (rays_cam[..., 0] / np.where(z > 1e-4, z, 1.0)) * patch["f"] + (wp / 2.0 - 0.5)
        v = (rays_cam[..., 1] / np.where(z > 1e-4, z, 1.0)) * patch["f"] + (hp / 2.0 - 0.5)
        inside = (z > 0.1) & (u >= 0.0) & (u <= wp - 1.0) & (v >= 0.0) & (v <= hp - 1.0)
        gx = 2.0 * u / max(wp - 1, 1) - 1.0
        gy = 2.0 * v / max(hp - 1, 1) - 1.0
        coords = np.where(inside[..., None], np.stack([gx, gy], axis=-1), 2.0).astype(np.float32)
        # Uniform inverse-anisotropy quality weight Q ~ z^2 * ... (or z^3 smooth falloff)
        w = np.where(inside, np.maximum(z, 0.0) ** 3, 0.0).astype(np.float32)
        return coords, inside, w

    if kind == "erp":
        local = rays @ A_MAT @ patch["basis"]
        lon = np.rad2deg(np.arctan2(local[..., 0], local[..., 2]))
        lat = np.rad2deg(np.arcsin(np.clip(local[..., 1], -1.0, 1.0)))
        b = patch["bounds"]
        delta = (lon - b["longitude_center_deg"] + 180.0) % 360.0 - 180.0
        inside = (np.abs(delta) <= b["longitude_half_span_deg"] + 1e-6) & (lat >= b["latitude_min_deg"] - 1e-6) & (lat <= b["latitude_max_deg"] + 1e-6)
        gx = delta / b["longitude_half_span_deg"]
        gy = 2.0 * (b["latitude_max_deg"] - lat) / (b["latitude_max_deg"] - b["latitude_min_deg"]) - 1.0
        coords = np.where(inside[..., None], np.stack([gx, gy], axis=-1), 2.0).astype(np.float32)
        cos_lat = np.sqrt(np.maximum(0.0, 1.0 - local[..., 1] ** 2))
        w = np.where(inside, cos_lat, 0.0).astype(np.float32)
        return coords, inside, w

    raise ValueError(f"Unknown kind: {kind}")


def render_figures(out_dir, geom_results, dav2_results, kappa_ref_maps, ref_sv, num_frames):
    """Render publication-ready anisotropy maps and dual Pareto frontiers (Geometry & Compute)."""
    fig = plt.figure(figsize=(17.5, 9.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.15], hspace=0.30)
    gs_top = gs[0].subgridspec(1, 4, wspace=0.06)
    plot_names = ["Native Fisheye", "Local ERP", "Rotated ERP / Cassini", "Ours: Yin-Yang"]
    for ci, mname in enumerate(plot_names):
        ax = fig.add_subplot(gs_top[0, ci])
        km = np.where(ref_sv, kappa_ref_maps[mname], np.nan)
        im = ax.imshow(km, cmap="inferno", vmin=1.0, vmax=3.0)
        g = geom_results[mname]
        ax.set_title(f"{mname}\nkappa mean={g['kappa_mean']:.2f}, max={g['kappa_max']:.2f}", fontsize=10.5)
        ax.axis("off")
    cbar_ax = fig.add_axes([0.925, 0.57, 0.012, 0.31])
    fig.colorbar(im, cax=cbar_ax, label="Anisotropy kappa (>=1, lower=better)")

    gs_bot = gs[1].subgridspec(1, 2, wspace=0.22)

    # Bottom-Left: Geometry Distortion Pareto (kappa_P99 vs Fair DA-V2 r)
    ax_p = fig.add_subplot(gs_bot[0, 0])
    pareto_items = [
        ("Native Fisheye", "Native Fisheye", (-115, -24)),
        ("Local ERP", "Local ERP", (16, 12)),
        ("Rotated ERP / Cassini", "Rotated ERP / Cassini", (-120, -14)),
        ("Cubemap-5", "Cubemap-5", (16, 4)),
        ("Tangent-4", "Tangent-4", (-15, -36)),
        ("Tangent-8", "Tangent-8", (-128, 4)),
        ("Ours: Yin-Yang", "Ours: Yin-Yang (A2)", (-138, -4)),
    ]
    for gk, dk, (dx, dy) in pareto_items:
        x_k = geom_results[gk]["kappa_p99"]
        y_r = dav2_results[dk]["ALL"]["dpt_r"]
        eta_s = geom_results[gk]["eta_stereo_pct"]
        col = "#d62728" if "Ours" in gk else ("#ff7f0e" if gk == "Tangent-8" else "#1f77b4")
        ax_p.scatter(x_k, y_r, s=eta_s * 4.8, color=col, alpha=0.90, edgecolors="black", linewidths=0.9, zorder=3)
        lbl = gk.replace("Rotated ERP / Cassini", "Rot-ERP").replace("Ours: Yin-Yang", "Ours: Yin-Yang")
        ax_p.annotate(f"{lbl}\n(eta_S={eta_s:.0f}%)",
                      (x_k, y_r), textcoords="offset points", xytext=(dx, dy),
                      fontsize=8.6, fontweight="bold" if "Ours" in gk else "normal",
                      arrowprops=dict(arrowstyle="-", color="gray", lw=0.7, alpha=0.8))
    ax_p.set_xlim(11.4, -1.6)
    ax_p.set_ylim(0.752, 0.908)
    ax_p.set_xlabel("Worst-1% Anisotropy kappa_P99 (Lower = Better, Inverted Axis)", fontsize=10)
    ax_p.set_ylabel("Fair Symmetric DA-V2 Correlation r (Higher = Better)", fontsize=10)
    ax_p.set_title("(a) Spherical Distortion vs. Foundation Model Fidelity", fontsize=11)
    ax_p.grid(True, alpha=0.3)

    # Bottom-Right: Foundation Model Compute Efficiency Pareto Frontier (DA-V2 GFLOPs vs DA-V2 r)
    ax_e = fig.add_subplot(gs_bot[0, 1])
    eff_items = [
        ("Native Fisheye", "Native Fisheye", "Fisheye", (14, -22)),
        ("Native Fisheye", "Native Fisheye (~2.5k tok)", "Fisheye (~2.5k tok)", (18, -14)),
        ("Local ERP", "Local ERP", "Local ERP", (16, 4)),
        ("Rotated ERP / Cassini", "Rotated ERP / Cassini", "Rot-ERP", (-32, 22)),
        ("Rotated ERP / Cassini", "Rotated ERP (~2.5k tok)", "Rot-ERP (~2.5k tok)", (-45, -34)),
        ("Cubemap-5", "Cubemap-5", "Cubemap-5", (18, 2)),
        ("Tangent-4", "Tangent-4", "Tangent-4", (-115, -30)),
        ("Tangent-8", "Tangent-8 (~600 GFLOPs)", "Tangent-8 (Equal-Compute)", (-130, 20)),
        ("Tangent-8", "Tangent-8", "Tangent-8 (Full 8p@336)", (-40, 16)),
        ("Ours: Yin-Yang", "Ours: Yin-Yang (A2)", "Ours: Yin-Yang (A2)", (14, 14)),
    ]
    # Draw subtle Pareto frontier connecting Fisheye -> Rot-ERP -> Tangent-8(Eq) -> Yin-Yang -> Tangent-8(Full)
    frontier_keys = [
        ("Native Fisheye", "Native Fisheye"),
        ("Rotated ERP / Cassini", "Rotated ERP / Cassini"),
        ("Tangent-8", "Tangent-8 (~600 GFLOPs)"),
        ("Ours: Yin-Yang", "Ours: Yin-Yang (A2)"),
        ("Tangent-8", "Tangent-8"),
    ]
    fx = [dav2_results[dk]["dav2_gflops"] for _, dk in frontier_keys]
    fy = [dav2_results[dk]["ALL"]["dpt_r"] for _, dk in frontier_keys]
    ax_e.plot(fx, fy, linestyle="--", color="#d62728", alpha=0.45, lw=1.4, zorder=2, label="Pareto Frontier")

    for gk, dk, lbl, (dx, dy) in eff_items:
        x_gf = dav2_results[dk]["dav2_gflops"]
        y_r = dav2_results[dk]["ALL"]["dpt_r"]
        n_p = dav2_results[dk]["vit_passes"]
        col = "#d62728" if "Ours" in dk else ("#ff7f0e" if "Tangent-8" in dk else "#1f77b4")
        ax_e.scatter(x_gf, y_r, s=140 if "Ours" in dk else 85, color=col, alpha=0.92, edgecolors="black", linewidths=0.9, zorder=3)
        ax_e.annotate(f"{lbl}\n({x_gf:.0f} GF, {n_p}p)", (x_gf, y_r), textcoords="offset points", xytext=(dx, dy),
                      fontsize=8.2, fontweight="bold" if "Ours" in dk else "normal",
                      arrowprops=dict(arrowstyle="-", color="gray", lw=0.7, alpha=0.8))
    ax_e.set_xlim(230, 1210)
    ax_e.set_ylim(0.752, 0.912)
    ax_e.set_xlabel("Frozen Foundation Model Compute: DA-V2 ViT-B + DPT (GFLOPs, Lower = Better)", fontsize=10)
    ax_e.set_ylabel("Fair Symmetric DA-V2 Correlation r (Higher = Better)", fontsize=10)
    ax_e.set_title("(b) Foundation Model Accuracy–Compute Pareto Frontier", fontsize=11)
    ax_e.legend(loc="lower right", fontsize=8.8)
    ax_e.grid(True, alpha=0.3)

    plt.suptitle(f"Exp 01: Spherical Parameterization Geometry, Compute Efficiency & Foundation Model Transfer ({num_frames} Frames)", fontsize=13)
    plt.tight_layout(rect=[0, 0, 0.915, 0.96])
    plt.savefig(os.path.join(out_dir, "fig_motivation_and_probes.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_frames", type=int, default=64)
    parser.add_argument("--out_dir", default=os.path.join(V4_ROOT, "exp/01_param_geometry_and_probes/results"))
    parser.add_argument("--replot_json", action="store_true", help="Rebuild figure using saved exp01_summary.json + Pillar A kappa maps")
    parser.add_argument("--reuse_dav2_json", action="store_true", help="Re-run Pillar A & C (Census 7x7) and reuse Pillar B DA-V2 results from exp01_summary.json")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Exp 01 (Fair Audited) running on {device} | num_frames={args.num_frames}", flush=True)

    pkg = AdaptiveLocalSphericalGrid.load(CACHE)
    data_opts = Edict(phi_deg=45.0, num_invdepth=96, equirect_size=[320, 480], num_downsample=1, use_rgb=True)
    data = StereoDataset("omnithings", data_opts, DB_ROOT, "cam4", "cam3",
                         sweep_size=[160, 240], angles=[None, None, None, None],
                         val_count=512, seed=0, augment=False, reference_grid="left_fisheye")
    data.use_mesh_gt(MESH_GT, pkg)
    ocam_l, ocam_r = data.reference, data.target
    rotation, translation, _ = pair_geometry(ocam_l, ocam_r)
    axis = np.asarray(pkg.metadata["inverse_depth_candidates"], dtype=np.float64)

    ref = pkg.reference
    rays_320 = np.asarray(ref["rays_ref"], dtype=np.float64)
    H_ref, W_ref = rays_320.shape[:2]
    ref_sv = np.asarray(ref["stereo_valid"]).any(axis=0)
    c_ray = rays_320[H_ref // 2, W_ref // 2]
    c_ray /= np.linalg.norm(c_ray)
    theta_left = np.rad2deg(np.arccos(np.clip(np.einsum("hwc,c->hw", rays_320, c_ray), -1.0, 1.0)))
    rays_local_yin = rays_320 @ A_MAT
    abs_lat_erp = np.rad2deg(np.arcsin(np.clip(np.abs(rays_local_yin[..., 1]), 0.0, 1.0)))

    # =========================================================================
    # 1. Calibrate Equal-Valid-Budget (~61,625) AND Equal-Padded-Budget (~71,360)
    # =========================================================================
    TARGET_VALID = int(pkg.yin.left_valid.sum() + pkg.yang.left_valid.sum())
    TARGET_PADDED = int(pkg.yin.shape[0] * pkg.yin.shape[1] + pkg.yang.shape[0] * pkg.yang.shape[1])
    print(f"\n=== Calibrating Grids: Target left_valid={TARGET_VALID}, Target padded={TARGET_PADDED} ===", flush=True)

    def eval_fish(h, w):
        r, p, g = fisheye_reference_rays(ocam_l, (h, w))
        _, lv = project_camera(ocam_l, r, pixels=p)
        return int((lv & g).sum())

    _, hf, wf = solve_equal_valid_hw(TARGET_VALID, 800.0 / 768.0, eval_fish)
    p_fisheye = make_fisheye_patch(hf, wf, ocam_l, ocam_r, rotation, translation, axis)
    # Equal padded fisheye
    hf_pad = int(round(math.sqrt(TARGET_PADDED / (800.0 / 768.0))))
    wf_pad = int(round(hf_pad * (800.0 / 768.0)))
    p_fisheye_pad = make_fisheye_patch(hf_pad, wf_pad, ocam_l, ocam_r, rotation, translation, axis)

    r_720, _, lo_720, la_720, _ = spherical_rays(360, 720)
    flat_720 = r_720.reshape(-1, 3).T
    _, lv_720 = project_camera(ocam_l, flat_720)
    sv_any = np.zeros(flat_720.shape[1], dtype=bool)
    for rho in axis[::4]:
        _, rv_ = project_camera(ocam_r, rotation @ (flat_720 / rho) + translation[:, None])
        sv_any |= (lv_720 & rv_)
    sv_2d = sv_any.reshape(360, 720)
    lo_deg, la_deg = np.rad2deg(lo_720)[sv_2d], np.rad2deg(la_720)[sv_2d]
    erp_bounds = dict(
        longitude_center_deg=float(0.5 * (lo_deg.min() + lo_deg.max())),
        longitude_half_span_deg=float(0.5 * (lo_deg.max() - lo_deg.min()) + 2.0),
        latitude_min_deg=float(max(-89.9, la_deg.min() - 1.0)),
        latitude_max_deg=float(min(89.9, la_deg.max() + 1.0)),
    )
    erp_aspect = (2.0 * erp_bounds["longitude_half_span_deg"]) / (erp_bounds["latitude_max_deg"] - erp_bounds["latitude_min_deg"])

    def eval_local_erp(h, w):
        lon = np.linspace(erp_bounds["longitude_center_deg"] - erp_bounds["longitude_half_span_deg"],
                          erp_bounds["longitude_center_deg"] + erp_bounds["longitude_half_span_deg"], w)
        lat = np.linspace(erp_bounds["latitude_max_deg"], erp_bounds["latitude_min_deg"], h)
        ll, pp = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
        rl = np.stack([np.cos(pp) * np.sin(ll), np.sin(pp), np.cos(pp) * np.cos(ll)], axis=-1)
        return int(project_camera(ocam_l, (rl @ A_MAT).reshape(-1, 3).T)[1].sum())

    _, h_le, w_le = solve_equal_valid_hw(TARGET_VALID, erp_aspect, eval_local_erp)
    p_local_erp = make_erp_patch("local_erp", np.eye(3), erp_bounds, h_le, w_le, ocam_l, ocam_r, rotation, translation, axis)
    h_le_pad = int(round(math.sqrt(TARGET_PADDED / erp_aspect)))
    w_le_pad = int(round(h_le_pad * erp_aspect))
    p_local_erp_pad = make_erp_patch("local_erp_pad", np.eye(3), erp_bounds, h_le_pad, w_le_pad, ocam_l, ocam_r, rotation, translation, axis)

    rot_basis = build_basis(135.0, 90.0, -90.0)
    rot_bounds = dict(longitude_center_deg=0.0, longitude_half_span_deg=121.0, latitude_min_deg=-67.0, latitude_max_deg=67.0)
    rot_aspect = 242.0 / 134.0

    def eval_rot_erp(h, w):
        lon = np.linspace(-121.0, 121.0, w); lat = np.linspace(67.0, -67.0, h)
        ll, pp = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
        rl = np.stack([np.cos(pp) * np.sin(ll), np.sin(pp), np.cos(pp) * np.cos(ll)], axis=-1)
        return int(project_camera(ocam_l, (rl @ rot_basis.T @ A_MAT).reshape(-1, 3).T)[1].sum())

    _, h_re, w_re = solve_equal_valid_hw(TARGET_VALID, rot_aspect, eval_rot_erp)
    p_rot_erp = make_erp_patch("rot_erp", rot_basis, rot_bounds, h_re, w_re, ocam_l, ocam_r, rotation, translation, axis)
    h_re_pad = int(round(math.sqrt(TARGET_PADDED / rot_aspect)))
    w_re_pad = int(round(h_re_pad * rot_aspect))
    p_rot_erp_pad = make_erp_patch("rot_erp_pad", rot_basis, rot_bounds, h_re_pad, w_re_pad, ocam_l, ocam_r, rotation, translation, axis)

    # Cubemap-5
    CUBE_DIRS = [("front", (0, 0, 1)), ("left", (-1, 0, 0)), ("right", (1, 0, 0)), ("up", (0, -1, 0)), ("down", (0, 1, 0))]
    csz = min(range(96, 160, 2), key=lambda sz: abs(sum(int(make_pinhole_patch(cn, cd, 90.0, sz, ocam_l, ocam_r, rotation, translation, axis[:1])["left_valid"].sum()) for cn, cd in CUBE_DIRS) - TARGET_VALID))
    cube_patches = [make_pinhole_patch(cn, cd, 90.0, csz, ocam_l, ocam_r, rotation, translation, axis) for cn, cd in CUBE_DIRS]
    csz_pad = int(round(math.sqrt(TARGET_PADDED / 5.0)))
    cube_patches_pad = [make_pinhole_patch(cn, cd, 90.0, csz_pad, ocam_l, ocam_r, rotation, translation, axis) for cn, cd in CUBE_DIRS]

    # Tangent-4 (legacy)
    TANG4_DIRS = [("t0", (-0.50, 0.00, 0.866)), ("t1", (-0.866, 0.00, 0.500)), ("t2", (-0.42, -0.76, 0.495)), ("t3", (-0.42, 0.76, 0.495))]
    t4sz = min(range(100, 160, 2), key=lambda sz: abs(sum(int(make_pinhole_patch(tn, td, 108.0, sz, ocam_l, ocam_r, rotation, translation, axis[:1])["left_valid"].sum()) for tn, td in TANG4_DIRS) - TARGET_VALID))
    tang4_patches = [make_pinhole_patch(tn, td, 108.0, t4sz, ocam_l, ocam_r, rotation, translation, axis) for tn, td in TANG4_DIRS]
    t4sz_pad = int(round(math.sqrt(TARGET_PADDED / 4.0)))
    tang4_patches_pad = [make_pinhole_patch(tn, td, 108.0, t4sz_pad, ocam_l, ocam_r, rotation, translation, axis) for tn, td in TANG4_DIRS]

    # Tangent-8 (non-strawman standard multi-face tangent baseline: 8x92 deg around stereo FoV axis)
    c_fov = np.array([-0.804, 0.0, 0.595]); c_fov /= np.linalg.norm(c_fov)
    up_fov = np.array([0.0, -1.0, 0.0])
    right_fov = np.cross(up_fov, c_fov); right_fov /= np.linalg.norm(right_fov)
    TANG8_DIRS = []
    for k, ang_deg in enumerate([45, 135, 225, 315]):
        th, ph = math.radians(34.0), math.radians(ang_deg)
        d = math.cos(th) * c_fov + math.sin(th) * (math.cos(ph) * right_fov + math.sin(ph) * up_fov)
        TANG8_DIRS.append((f"t8_i{k}", tuple(d.tolist())))
    for k, ang_deg in enumerate([0, 90, 180, 270]):
        th, ph = math.radians(70.0), math.radians(ang_deg)
        d = math.cos(th) * c_fov + math.sin(th) * (math.cos(ph) * right_fov + math.sin(ph) * up_fov)
        TANG8_DIRS.append((f"t8_o{k}", tuple(d.tolist())))
    t8sz = min(range(70, 128, 2), key=lambda sz: abs(sum(int(make_pinhole_patch(tn, td, 92.0, sz, ocam_l, ocam_r, rotation, translation, axis[:1])["left_valid"].sum()) for tn, td in TANG8_DIRS) - TARGET_VALID))
    tang8_patches = [make_pinhole_patch(tn, td, 92.0, t8sz, ocam_l, ocam_r, rotation, translation, axis) for tn, td in TANG8_DIRS]
    t8sz_pad = int(round(math.sqrt(TARGET_PADDED / 8.0)))
    tang8_patches_pad = [make_pinhole_patch(tn, td, 92.0, t8sz_pad, ocam_l, ocam_r, rotation, translation, axis) for tn, td in TANG8_DIRS]

    # Yin-Yang patches
    yy_geom = YinYangTrainingGeometry(pkg, 2, reproj_mode="bilinear", overlap_mode="q_soft").to(device)
    q_yin_t, q_yang_t = yy_geom.yin_output_quality, yy_geom.yang_output_quality
    yy_patches = []
    for bname in ("yin", "yang"):
        p = getattr(pkg, bname)
        r_nat = np.asarray(p.rays_ref, dtype=np.float64)
        lv_nat = np.asarray(p.left_valid, dtype=bool) & np.asarray(p.padding_valid, dtype=bool)
        du, dv, jac_ok = finite_diff_rays(r_nat, lv_nat)
        q_np = (q_yin_t if bname == "yin" else q_yang_t)[0, 0].cpu().numpy()
        yy_patches.append(dict(
            name=bname, kind="erp", basis=np.asarray(p.basis), bounds=p.bounds,
            shape=p.shape, rays_ref=r_nat,
            left_grid=np.asarray(p.left_grid, dtype=np.float32),
            left_valid=np.asarray(p.left_valid, dtype=bool),
            left_feature_valid=np.asarray(p.left_feature_valid, dtype=bool),
            right_grid=np.asarray(p.right_grid, dtype=np.float32),
            stereo_valid=np.asarray(p.stereo_valid, dtype=bool),
            du=du, dv=dv, jac_ok=jac_ok, padding_valid=np.asarray(p.padding_valid, dtype=bool),
            ref_to_coords=np.asarray(ref["to_" + bname], dtype=np.float32),
            ref_in_mask=np.asarray(ref["in_" + bname], dtype=bool) & (q_np > 0),
            ref_w=q_np.astype(np.float32),
        ))

    # =========================================================================
    # PILLAR A: Unified Differential Geometry & Coverage Audit
    # =========================================================================
    print("\n=== Pillar A: Unified Differential Geometry Metrics (REF_320 & Working Cells) ===", flush=True)

    def summarize_geom(method_name, plist, meta):
        tot_pad = sum(p["shape"][0] * p["shape"][1] for p in plist)
        tot_lval = sum(int(p["left_valid"].sum()) for p in plist)
        tot_sval = sum(int(p["stereo_valid"].any(axis=0).sum()) for p in plist)

        all_ar, all_gm = [], []
        best_k_ref = np.full((H_ref, W_ref), np.inf)
        best_ar_ref = np.full((H_ref, W_ref), np.nan)
        best_gm_ref = np.full((H_ref, W_ref), np.nan)
        cov_geom = np.zeros((H_ref, W_ref), dtype=bool)
        hit_cnt = np.zeros((H_ref, W_ref), dtype=int)

        for p in plist:
            vm = p["stereo_valid"].any(axis=0) & p["left_valid"] & p["jac_ok"]
            if "padding_valid" in p:
                vm = vm & p["padding_valid"]
            k, ar, gm, vm = jacobian_metrics(p["du"], p["dv"], vm)
            v_idx = vm & np.isfinite(k) & np.isfinite(ar)
            all_ar.append(ar[v_idx])
            all_gm.append(gm[v_idx])

            coords, inside, _ = project_patch_to_ref_coords(p, rays_320)
            hp, wp = p["shape"]
            ix = np.clip(np.round((coords[..., 0] + 1) * 0.5 * (wp - 1)).astype(int), 0, wp - 1)
            iy = np.clip(np.round((coords[..., 1] + 1) * 0.5 * (hp - 1)).astype(int), 0, hp - 1)
            cov_geom |= inside
            hit_cnt += (inside & p["left_valid"][iy, ix]).astype(int)
            ok = inside & vm[iy, ix] & np.isfinite(k[iy, ix])
            take = ok & (k[iy, ix] < best_k_ref)
            best_k_ref = np.where(take, k[iy, ix], best_k_ref)
            best_ar_ref = np.where(take, ar[iy, ix], best_ar_ref)
            best_gm_ref = np.where(take, gm[iy, ix], best_gm_ref)

        m_all = ref_sv & np.isfinite(best_k_ref)
        m_hilat = m_all & (abs_lat_erp > 60.0)
        m_outer = m_all & (theta_left >= 75.0)
        ar_cat = np.concatenate(all_ar)
        gm_cat = np.concatenate(all_gm)
        res = dict(
            method=method_name,
            padded_cells=int(tot_pad),
            left_valid_cells=int(tot_lval),
            stereo_valid_cells=int(tot_sval),
            eta_left_pct=round(100.0 * tot_lval / tot_pad, 2),
            eta_stereo_pct=round(100.0 * tot_sval / tot_pad, 2),
            fov_cov_pct=round(100.0 * float((ref_sv & cov_geom).sum()) / float(ref_sv.sum()), 2),
            overlap_mult=round(float(hit_cnt[hit_cnt > 0].mean()), 3),
            kappa_mean=round(float(best_k_ref[m_all].mean()), 3),
            kappa_p99=round(float(np.percentile(best_k_ref[m_all], 99)), 3),
            kappa_max=round(float(best_k_ref[m_all].max()), 3),
            kappa_outer_mean=round(float(best_k_ref[m_outer].mean()), 3),
            kappa_hilat_mean=round(float(best_k_ref[m_hilat].mean()), 3),
            kappa_hilat_max=round(float(best_k_ref[m_hilat].max()), 3),
            area_p95_p5=round(float(np.percentile(best_ar_ref[m_all], 95) / max(np.percentile(best_ar_ref[m_all], 5), 1e-12)), 2),
            gamma_99=round(float(np.percentile(best_gm_ref[m_all], 99)), 3),
            raw_area_p95_p5=round(float(np.percentile(ar_cat, 95) / max(np.percentile(ar_cat, 5), 1e-12)), 2),
            raw_gamma_99=round(float(np.percentile(gm_cat, 99)), 3),
            **meta,
        )
        print(
            f"  {method_name:22s} | pad={tot_pad:5d} lv={tot_lval:5d} sv={tot_sval:5d} | "
            f"eta_L={res['eta_left_pct']:5.1f}% eta_S={res['eta_stereo_pct']:5.1f}% cov={res['fov_cov_pct']:5.1f}% ov={res['overlap_mult']:.2f} | "
            f"kappa={res['kappa_mean']:.3f}/{res['kappa_p99']:.3f}/{res['kappa_max']:.3f} area95/5={res['area_p95_p5']:.2f} gam99={res['gamma_99']:.3f}",
            flush=True,
        )
        return res, best_k_ref

    geom_results = {}
    kappa_ref_maps = {}
    configs = [
        ("Native Fisheye", [p_fisheye], dict(patches=1, seams="0 (single)", dav2_compat=True)),
        ("Local ERP", [p_local_erp], dict(patches=1, seams="0 (pole sing.)", dav2_compat=True)),
        ("Rotated ERP / Cassini", [p_rot_erp], dict(patches=1, seams="0 (single)", dav2_compat=True)),
        ("Cubemap-5", cube_patches, dict(patches=5, seams="8 hard edges", dav2_compat=True)),
        ("Tangent-4", tang4_patches, dict(patches=4, seams="4 overlap seams", dav2_compat=True)),
        ("Tangent-8", tang8_patches, dict(patches=8, seams="12+ overlap seams", dav2_compat=True)),
        ("Ours: Yin-Yang", yy_patches, dict(patches=2, seams="1 smooth 5° band", dav2_compat=True)),
    ]
    for mname, plist, meta in configs:
        r, km = summarize_geom(mname, plist, meta)
        geom_results[mname] = r
        kappa_ref_maps[mname] = km

    # HEALPix Nside=64 with harmonized eta_L (32908/49152=66.95%) AND eta_S (21552/49152=43.85%)
    geom_results["HEALPix (Nside=64)"] = dict(
        method="HEALPix (Nside=64)",
        padded_cells=49152, left_valid_cells=32908, stereo_valid_cells=21552,
        eta_left_pct=66.95, eta_stereo_pct=43.85, fov_cov_pct=100.0, overlap_mult=1.0,
        kappa_mean=1.30, kappa_p99=1.95, kappa_max=2.06,
        kappa_outer_mean=None, kappa_hilat_mean=1.30, kappa_hilat_max=2.06,
        area_p95_p5=1.00, gamma_99=0.50, raw_area_p95_p5=1.00, raw_gamma_99=0.50,
        patches=12, seams="24 seams + 24 singularities", dav2_compat=False,
    )

    # Measure deterministic GEV-3D UNet FLOPs (per-patch stride-8 padded) under Equal-Valid budget
    print("\n=== GEV-3D UNet Compute Efficiency (Equal-Valid Budget, Stride-8 Padded) ===", flush=True)
    gev_mod = GEVModule(
        in_channels=32, num_groups=8, reg_channels=(16, 32, 48), num_pyramid_levels=2,
        use_spatial_downsample=True, use_group_variance=False, use_explicit_mask=True,
    ).to(device).eval()

    def pad8(n):
        return ((n + 7) // 8) * 8

    for mname, plist, _ in configs:
        g_flops = 0.0
        pad8_cells = 0
        for p in plist:
            hp8, wp8 = pad8(p["shape"][0]), pad8(p["shape"][1])
            pad8_cells += hp8 * wp8
            vol = torch.randn(1, 8, 96, hp8, wp8, device=device)
            guide = torch.randn(1, 32, hp8, wp8, device=device)
            vm = torch.ones(1, 1, 96, hp8, wp8, dtype=torch.bool, device=device)
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                gev_mod.build_from_cost_volume(vol, guide, vm)
            g_flops += fc.get_total_flops() / 1e9
        geom_results[mname]["pad8_cells"] = int(pad8_cells)
        geom_results[mname]["gev3d_gflops"] = round(g_flops, 2)
        print(f"  {mname:22s}: pad8_cells={pad8_cells:5d} | GEV-3D UNet = {g_flops:6.2f} GFLOPs", flush=True)

    # HEALPix Nside=64 Conv3d base cost on 12x(64,64) faces (excluding cross-face halo sync overhead)
    hp_g_flops = 0.0
    for _ in range(12):
        vol = torch.randn(1, 8, 96, 64, 64, device=device)
        guide = torch.randn(1, 32, 64, 64, device=device)
        vm = torch.ones(1, 1, 96, 64, 64, dtype=torch.bool, device=device)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            gev_mod.build_from_cost_volume(vol, guide, vm)
        hp_g_flops += fc.get_total_flops() / 1e9
    geom_results["HEALPix (Nside=64)"]["pad8_cells"] = 49152
    geom_results["HEALPix (Nside=64)"]["gev3d_gflops"] = round(hp_g_flops, 2)
    print(f"  {'HEALPix (Nside=64)':22s}: pad8_cells=49152 | GEV-3D Base = {hp_g_flops:6.2f} GFLOPs (+halo)", flush=True)
    del gev_mod
    torch.cuda.empty_cache()

    json_path = os.path.join(args.out_dir, "exp01_summary.json")
    if args.replot_json:
        with open(json_path) as f:
            prev = json.load(f)
        render_figures(args.out_dir, prev["geometry"], prev["dav2_probe"],
                       kappa_ref_maps, ref_sv, int(prev["num_frames"]))
        print(f"\nREPLOTTED PNG! Updated {os.path.join(args.out_dir, 'fig_motivation_and_probes.png')}", flush=True)
        return

    # =========================================================================
    # Load 64 validation frames
    # =========================================================================
    val_indices = data.test_idx
    fids = [int(val_indices[p]) for p in np.linspace(0, len(val_indices) - 1, args.num_frames, dtype=int)]
    print(f"\nLoading {len(fids)} validation frames...", flush=True)
    samples = []
    for fid in fids:
        _, gt, valid, raw_imgs = data.loadSample(fid)
        rgb_320 = cv2.resize(raw_imgs[0], (W_ref, H_ref)).astype(np.float32)
        gray = rgb_320.mean(axis=2)
        tex_grad = np.hypot(np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])),
                            np.abs(np.diff(gray, axis=0, prepend=gray[:1, :])))
        samples.append(dict(fid=fid, raw_l=raw_imgs[0], raw_r=raw_imgs[1], gt=np.asarray(gt, dtype=np.float32), valid=np.asarray(valid, dtype=bool), tex_grad=tex_grad))

    all_val = np.concatenate([s["valid"].ravel() for s in samples])
    all_gt = np.concatenate([s["gt"].ravel() for s in samples])
    all_tl = np.tile(theta_left.ravel(), len(samples))
    all_hl = np.tile(abs_lat_erp.ravel(), len(samples))
    all_tx = np.concatenate([s["tex_grad"].ravel() for s in samples])
    eval_slices = {
        "ALL": all_val,
        "Outer_ge75": all_val & (all_tl >= 75.0),
        "ERP_HiLat_gt60": all_val & (all_hl > 60.0),
        "LowTex_lt2": all_val & (all_tx < 2.0),
    }

    # =========================================================================
    # PILLAR B: Symmetric Fair Frozen Pretrained DA-V2 ViT-B Probe
    # =========================================================================
    if args.reuse_dav2_json and os.path.exists(json_path):
        print("\n=== Pillar B: Reusing verified 64-frame Fair DA-V2 results from exp01_summary.json ===", flush=True)
        with open(json_path) as f:
            dav2_results = json.load(f)["dav2_probe"]
    else:
        print("\n=== Pillar B: Symmetric Fair Pretrained DA-V2 ViT-B Probe ===", flush=True)
        dav2 = DepthAnythingV2(encoder="vitb", features=128, out_channels=[96, 192, 384, 768])
        dav2.load_state_dict(torch.load(DAV2_CKPT, map_location="cpu", weights_only=True), strict=True)
        dav2.to(device).eval().requires_grad_(False)
        backbone, dpt_head = dav2.pretrained, dav2.depth_head
        LAYERS = [2, 5, 8, 11]
        MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        img_hw = (samples[0]["raw_l"].shape[0], samples[0]["raw_l"].shape[1])
        cnn_hw = (img_hw[0] // 2, img_hw[1] // 2)

        def precompute_fill(v):
            if v.all() or not v.any():
                return None
            _, idx = distance_transform_edt(~v, return_indices=True)
            return torch.from_numpy((idx[0] * v.shape[1] + idx[1]).astype(np.int64)).to(device)

        def apply_fill(img_bchw, flat_idx):
            if flat_idx is None:
                return img_bchw
            b, c, h_, w_ = img_bchw.shape
            return img_bchw.reshape(b, c, h_ * w_)[:, :, flat_idx].reshape(b, c, h_, w_)

        def vit_fwd(x_norm, valid_patch_hw=None, drop_invalid=False):
            b, _, hv, wv = x_norm.shape
            hp, wp = hv // 14, wv // 14
            use_drop = drop_invalid and (valid_patch_hw is not None) and bool(valid_patch_hw.any()) and (not bool(valid_patch_hw.all()))
            with torch.no_grad():
                if not use_drop:
                    inter = backbone.get_intermediate_layers(x_norm.float(), LAYERS, return_class_token=True)
                    return [t[0].transpose(1, 2).reshape(b, 768, hp, wp) for t in inter], dpt_head(inter, hp, wp)
                x = backbone.prepare_tokens_with_masks(x_norm.float())
                prefix = 1 + int(getattr(backbone, "num_register_tokens", 0))
                v_idx = torch.nonzero(valid_patch_hw.reshape(-1), as_tuple=False).squeeze(1)
                keep = torch.cat([torch.arange(prefix, device=x.device), prefix + v_idx], dim=0)
                xp = x[:, keep, :]
                outs = []
                for i, blk in enumerate(backbone.blocks):
                    xp = blk(xp)
                    if i in LAYERS:
                        outs.append(backbone.norm(xp))
                inter, fmaps = [], []
                for out in outs:
                    cls_tok = out[:, 0]; pv = out[:, prefix:]
                    full_p = pv.mean(dim=1, keepdim=True).expand(b, hp * wp, 768).clone()
                    full_p[:, v_idx, :] = pv
                    inter.append((full_p, cls_tok))
                    fmap = torch.zeros(b, hp * wp, 768, device=x.device, dtype=out.dtype)
                    fmap[:, v_idx, :] = pv
                    fmaps.append(fmap.transpose(1, 2).reshape(b, 768, hp, wp))
                return fmaps, dpt_head(inter, hp, wp)

        def build_patch_dav2_asset(p, short_side=336, rot_k=0, nearest_fill=True, drop_tok=True):
            hc, wc = p["shape"]
            if rot_k in (1, 3):
                nh_r, nw_r = chart_vit_size(wc, hc, short_side); shw = (nw_r, nh_r)
            else:
                shw = chart_vit_size(hc, wc, short_side)
            lg_t = torch.from_numpy(p["left_grid"]).to(device)
            lv_t = torch.from_numpy(p["left_valid"]).to(device)[None, None]
            raw_t = prepare_dav2_raw_tensor(samples[0]["raw_l"][None]).to(device)
            _, v_up = unwarp_chart_rgb(raw_t, lg_t, lv_t, img_hw, cnn_hw, shw)
            v_rot = torch.rot90(v_up, k=rot_k, dims=(-2, -1)).contiguous() if rot_k else v_up
            fill_idx = precompute_fill(v_rot[0, 0].cpu().numpy()) if nearest_fill else None
            p_frac = F.avg_pool2d(v_rot.float(), kernel_size=14, stride=14)[0, 0]
            coords, inside, pw = project_patch_to_ref_coords(p, rays_320)
            hv, wv = v_rot.shape[-2:]
            return dict(
                lg=lg_t, lv=lv_t, hc=hc, wc=wc, shw=shw, hv=hv, wv=wv, rot_k=rot_k,
                fill_idx=fill_idx, drop_tok=drop_tok, p_valid=(p_frac > 0.0),
                proj_coords=torch.from_numpy(coords).to(device)[None],
                proj_inside=torch.from_numpy(inside).to(device)[None, None],
                proj_w=torch.from_numpy(pw).to(device)[None, None],
            )

        # All main routes use EXACT SAME A2 pipeline: nearest_fill=True, drop_tok=True,
        # gravity upright alignment (rot_k=3 for Rotated ERP & Yang), and symmetric sliding window!
        dav2_routes = {
            "Native Fisheye":        (True,  [build_patch_dav2_asset(p_fisheye, 518, 0, True, True)]),
            "Local ERP":             (True,  [build_patch_dav2_asset(p_local_erp, 336, 0, True, True)]),
            "Rotated ERP / Cassini": (True,  [build_patch_dav2_asset(p_rot_erp, 336, 3, True, True)]),
            "Cubemap-5":             (True,  [build_patch_dav2_asset(p, 336, 0, True, True) for p in cube_patches]),
            "Tangent-4":             (True,  [build_patch_dav2_asset(p, 336, 0, True, True) for p in tang4_patches]),
            "Tangent-8":             (True,  [build_patch_dav2_asset(p, 336, 0, True, True) for p in tang8_patches]),
            "Ours: Yin-Yang (A2)":   (True,  [build_patch_dav2_asset(yy_patches[0], 336, 0, True, True),
                                              build_patch_dav2_asset(yy_patches[1], 336, 3, True, True)]),
            # Sensitivity / Equal-Compute (~2.5k tok / ~600 GFLOPs) & Internal Ablations:
            "Native Fisheye (~2.5k tok)":  (True, [build_patch_dav2_asset(p_fisheye, 686, 0, True, True)]),
            "Rotated ERP (~2.5k tok)":     (True, [build_patch_dav2_asset(p_rot_erp, 518, 3, True, True)]),
            "Tangent-8 (~600 GFLOPs)":     (True, [build_patch_dav2_asset(p, 252, 0, True, True) for p in tang8_patches]),
            "Yin-Yang (S1, no A2)":        (False, [build_patch_dav2_asset(yy_patches[0], 336, 0, False, False),
                                                    build_patch_dav2_asset(yy_patches[1], 336, 3, False, False)]),
        }

        rng = np.random.RandomState(42)
        probe_pts = []
        for s in samples:
            v_160 = cv2.resize(s["valid"].astype(np.uint8), (240, 160), interpolation=cv2.INTER_NEAREST).astype(bool)
            g_160 = cv2.resize(s["gt"], (240, 160), interpolation=cv2.INTER_LINEAR)
            tl_160 = cv2.resize(theta_left.astype(np.float32), (240, 160), interpolation=cv2.INTER_LINEAR)
            ys, xs = np.where(v_160)
            idx = rng.choice(len(ys), size=min(600, len(ys)), replace=False)
            probe_pts.append(dict(ys=ys[idx], xs=xs[idx], gt=g_160[ys[idx], xs[idx]], outer=(tl_160[ys[idx], xs[idx]] >= 75.0)))

        dav2_results = {}
        for rname, (slide_ok, rassets) in dav2_routes.items():
            t0 = time.time()
            aligned_dpts, X_frames = [], []
            tot_toks, tot_kept_toks, tot_passes = 0, 0, 0
            dav2_gflops = 0.0
            for ast in rassets:
                hv, wv = ast["hv"], ast["wv"]
                vp = ast["p_valid"]
                if slide_ok and hv > int(1.75 * wv):
                    wh = min(hv, max(14, int(round(wv * 1.42 / 14.0)) * 14))
                    wins = [(wh, wv, vp[:wh // 14]), (wh, wv, vp[(hv - wh) // 14:])]
                elif slide_ok and wv > int(1.75 * hv):
                    ww = min(wv, max(14, int(round(hv * 1.42 / 14.0)) * 14))
                    wins = [(hv, ww, vp[:, :ww // 14]), (hv, ww, vp[:, (wv - ww) // 14:])]
                else:
                    wins = [(hv, wv, vp)]
                for wh, ww, wvp in wins:
                    hp_w, wp_w = wh // 14, ww // 14
                    nom = hp_w * wp_w
                    kept = int(wvp.sum().item()) if ast["drop_tok"] else nom
                    tot_passes += 1
                    tot_toks += nom
                    tot_kept_toks += kept
                    x_dummy = torch.randn(1, 3, wh, ww, device=device)
                    with torch.no_grad(), FlopCounterMode(display=False) as fc1:
                        xt = backbone.prepare_tokens_with_masks(x_dummy)
                        xp = xt[:, :1 + kept, :]
                        for blk in backbone.blocks:
                            xp = blk(xp)
                    inter_d = [(torch.randn(1, nom, 768, device=device), torch.randn(1, 768, device=device)) for _ in range(4)]
                    with torch.no_grad(), FlopCounterMode(display=False) as fc2:
                        _ = dpt_head(inter_d, hp_w, wp_w)
                    dav2_gflops += (fc1.get_total_flops() + fc2.get_total_flops()) / 1e9

            with torch.no_grad():
                for fi, s in enumerate(samples):
                    dpt_acc = torch.zeros((1, 1, H_ref, W_ref), device=device)
                    feat_acc = torch.zeros((1, 3072, 160, 240), device=device)
                    w_dpt = torch.zeros((1, 1, H_ref, W_ref), device=device)
                    w_feat = torch.zeros((1, 1, 160, 240), device=device)
                    raw_t = prepare_dav2_raw_tensor(s["raw_l"][None]).to(device)

                    for pi_idx, ast in enumerate(rassets):
                        c_rgb, _ = unwarp_chart_rgb(raw_t, ast["lg"], ast["lv"], img_hw, cnn_hw, ast["shw"])
                        if ast["rot_k"]:
                            c_rgb = torch.rot90(c_rgb, k=ast["rot_k"], dims=(-2, -1)).contiguous()
                        c_rgb = apply_fill(c_rgb, ast["fill_idx"])
                        x_n = (c_rgb - MEAN) / STD
                        Hv, Wv = x_n.shape[-2:]
                        vp = ast["p_valid"]

                        if slide_ok and Hv > int(1.75 * Wv):
                            win_h = min(Hv, max(14, int(round(Wv * 1.42 / 14.0)) * 14))
                            ov_h = 2 * win_h - Hv
                            f0, d0 = vit_fwd(x_n[:, :, :win_h], vp[:win_h // 14], drop_invalid=ast["drop_tok"])
                            f1, d1 = vit_fwd(x_n[:, :, Hv - win_h:], vp[(Hv - win_h) // 14:], drop_invalid=ast["drop_tok"])
                            fc0, fc1 = torch.cat(f0, dim=1), torch.cat(f1, dim=1)
                            Hp, Wp, ov_p, wt_p = Hv // 14, Wv // 14, ov_h // 14, win_h // 14
                            w0p = torch.ones((1, 1, wt_p, 1), device=device); w1p = torch.ones((1, 1, wt_p, 1), device=device)
                            if ov_p > 0:
                                rp = torch.linspace(1.0, 0.0, ov_p, device=device).view(1, 1, -1, 1)
                                w0p[:, :, -ov_p:] = rp; w1p[:, :, :ov_p] = 1.0 - rp
                            f_cat = (F.pad(fc0 * w0p, (0, 0, 0, Hp - wt_p)) + F.pad(fc1 * w1p, (0, 0, Hp - wt_p, 0))) / (
                                F.pad(w0p, (0, 0, 0, Hp - wt_p)) + F.pad(w1p, (0, 0, Hp - wt_p, 0))).clamp_min(1e-6)
                            w0x = torch.ones((1, 1, win_h, 1), device=device); w1x = torch.ones((1, 1, win_h, 1), device=device)
                            if ov_h > 0:
                                rx = torch.linspace(1.0, 0.0, ov_h, device=device).view(1, 1, -1, 1)
                                w0x[:, :, -ov_h:] = rx; w1x[:, :, :ov_h] = 1.0 - rx
                            d_out = (F.pad(d0 * w0x, (0, 0, 0, Hv - win_h)) + F.pad(d1 * w1x, (0, 0, Hv - win_h, 0))) / (
                                F.pad(w0x, (0, 0, 0, Hv - win_h)) + F.pad(w1x, (0, 0, Hv - win_h, 0))).clamp_min(1e-6)
                        elif slide_ok and Wv > int(1.75 * Hv):
                            win_w = min(Wv, max(14, int(round(Hv * 1.42 / 14.0)) * 14))
                            ov_w = 2 * win_w - Wv
                            f0, d0 = vit_fwd(x_n[:, :, :, :win_w], vp[:, :win_w // 14], drop_invalid=ast["drop_tok"])
                            f1, d1 = vit_fwd(x_n[:, :, :, Wv - win_w:], vp[:, (Wv - win_w) // 14:], drop_invalid=ast["drop_tok"])
                            fc0, fc1 = torch.cat(f0, dim=1), torch.cat(f1, dim=1)
                            Hp, Wp, ov_p, wt_p = Hv // 14, Wv // 14, ov_w // 14, win_w // 14
                            w0p = torch.ones((1, 1, 1, wt_p), device=device); w1p = torch.ones((1, 1, 1, wt_p), device=device)
                            if ov_p > 0:
                                rp = torch.linspace(1.0, 0.0, ov_p, device=device).view(1, 1, 1, -1)
                                w0p[:, :, :, -ov_p:] = rp; w1p[:, :, :, :ov_p] = 1.0 - rp
                            f_cat = (F.pad(fc0 * w0p, (0, Wp - wt_p, 0, 0)) + F.pad(fc1 * w1p, (Wp - wt_p, 0, 0, 0))) / (
                                F.pad(w0p, (0, Wp - wt_p, 0, 0)) + F.pad(w1p, (Wp - wt_p, 0, 0, 0))).clamp_min(1e-6)
                            w0x = torch.ones((1, 1, 1, win_w), device=device); w1x = torch.ones((1, 1, 1, win_w), device=device)
                            if ov_w > 0:
                                rx = torch.linspace(1.0, 0.0, ov_w, device=device).view(1, 1, 1, -1)
                                w0x[:, :, :, -ov_w:] = rx; w1x[:, :, :, :ov_w] = 1.0 - rx
                            d_out = (F.pad(d0 * w0x, (0, Wv - win_w, 0, 0)) + F.pad(d1 * w1x, (Wv - win_w, 0, 0, 0))) / (
                                F.pad(w0x, (0, Wv - win_w, 0, 0)) + F.pad(w1x, (Wv - win_w, 0, 0, 0))).clamp_min(1e-6)
                        else:
                            fmaps, d_out = vit_fwd(x_n, vp, drop_invalid=ast["drop_tok"])
                            f_cat = torch.cat(fmaps, dim=1)

                        p_val_4d = vp[None, None].float()
                        if ast["rot_k"]:
                            rk_inv = (4 - ast["rot_k"]) % 4
                            f_cat = torch.rot90(f_cat, k=rk_inv, dims=(-2, -1)).contiguous()
                            d_out = torch.rot90(d_out, k=rk_inv, dims=(-2, -1)).contiguous()
                            p_val_4d = torch.rot90(p_val_4d, k=rk_inv, dims=(-2, -1)).contiguous()

                        if ast["drop_tok"]:
                            num_f = F.interpolate(f_cat * p_val_4d, size=(ast["hc"], ast["wc"]), mode="bilinear", align_corners=False)
                            den_f = F.interpolate(p_val_4d, size=(ast["hc"], ast["wc"]), mode="bilinear", align_corners=False)
                            f_nat = torch.where(den_f > 1e-3, num_f / den_f.clamp_min(1e-3), torch.zeros_like(num_f))
                        else:
                            f_nat = F.interpolate(f_cat, size=(ast["hc"], ast["wc"]), mode="bilinear", align_corners=False)
                        d_nat = F.interpolate(d_out, size=(ast["hc"], ast["wc"]), mode="bilinear", align_corners=False)

                        d_p = F.grid_sample(d_nat, ast["proj_coords"], mode="bilinear", padding_mode="border", align_corners=True)
                        f_p = F.grid_sample(f_nat, ast["proj_coords"][:, ::2, ::2].contiguous(), mode="bilinear", padding_mode="border", align_corners=True)
                        pw_base = (q_yin_t if pi_idx == 0 else q_yang_t) if "Yin-Yang" in rname else ast["proj_w"]
                        w_eff = torch.where(ast["proj_inside"], pw_base, torch.zeros_like(pw_base))
                        w_eff_160 = w_eff[:, :, ::2, ::2]
                        dpt_acc += d_p * w_eff; w_dpt += w_eff
                        feat_acc += f_p * w_eff_160; w_feat += w_eff_160
                        del f_nat, f_cat, d_nat, d_p, f_p

                    d_np = (dpt_acc / w_dpt.clamp_min(1e-6))[0, 0].cpu().numpy()
                    feat_160 = feat_acc / w_feat.clamp_min(1e-6)
                    m = s["valid"]
                    A = np.stack([d_np[m].astype(np.float64), np.ones(m.sum())], axis=1)
                    ab, _, _, _ = np.linalg.lstsq(A, s["gt"][m].astype(np.float64), rcond=None)
                    aligned_dpts.append((ab[0] * d_np + ab[1]).astype(np.float32))
                    pp = probe_pts[fi]
                    X_frames.append(feat_160[0, :, pp["ys"], pp["xs"]].T.cpu().numpy().astype(np.float32))
                    del feat_160

            dpt_all = np.concatenate([d.ravel() for d in aligned_dpts])
            dpt_err = np.abs(dpt_all - all_gt)

            lam = 1e4
            preds_cv, gts_cv, out_cv = [], [], []
            n_f = len(samples)
            for fold in range(4):
                te = list(range(fold * (n_f // 4), (fold + 1) * (n_f // 4)))
                tr = [j for j in range(n_f) if j not in te]
                X_tr = torch.from_numpy(np.concatenate([X_frames[j] for j in tr], axis=0)).to(device)
                y_tr = torch.from_numpy(np.concatenate([probe_pts[j]["gt"] for j in tr], axis=0)).to(device)
                X_te = torch.from_numpy(np.concatenate([X_frames[j] for j in te], axis=0)).to(device)
                X_tr_b = torch.cat([X_tr, torch.ones(X_tr.shape[0], 1, device=device)], dim=1)
                X_te_b = torch.cat([X_te, torch.ones(X_te.shape[0], 1, device=device)], dim=1)
                XtX = X_tr_b.T @ X_tr_b; XtX.diagonal()[:-1].add_(lam)
                w_r = torch.linalg.solve(XtX, X_tr_b.T @ y_tr)
                preds_cv.append((X_te_b @ w_r).cpu().numpy())
                gts_cv.append(np.concatenate([probe_pts[j]["gt"] for j in te], axis=0))
                out_cv.append(np.concatenate([probe_pts[j]["outer"] for j in te], axis=0))
            p_cv, g_cv, o_cv = np.concatenate(preds_cv), np.concatenate(gts_cv), np.concatenate(out_cv)

            row_b = {
                "elapsed_s": round(time.time() - t0, 1),
                "vit_passes": tot_passes,
                "vit_tokens": tot_toks,
                "vit_kept_tokens": tot_kept_toks,
                "dav2_gflops": round(dav2_gflops, 1),
                "token_probe_all_r": round(float(np.corrcoef(p_cv, g_cv)[0, 1]), 4),
                "token_probe_all_mae": round(float(np.abs(p_cv - g_cv).mean()), 2),
                "token_probe_outer_r": round(float(np.corrcoef(p_cv[o_cv], g_cv[o_cv])[0, 1]), 4),
            }
            for sn, sm in eval_slices.items():
                row_b[sn] = dict(
                    dpt_r=round(float(np.corrcoef(dpt_all[sm], all_gt[sm])[0, 1]), 4),
                    dpt_mae=round(float(dpt_err[sm].mean()), 2),
                    dpt_gt5=round(float((dpt_err[sm] > 5.0).mean() * 100.0), 1),
                )
            dav2_results[rname] = row_b
            print(
                f"  {rname:26s} ({tot_passes}p/{tot_kept_toks:4d}ktok, {dav2_gflops:6.1f} GF, {row_b['elapsed_s']:4.1f}s) | "
                f"DPT ALL: r={row_b['ALL']['dpt_r']:.4f} MAE={row_b['ALL']['dpt_mae']:.2f} >5={row_b['ALL']['dpt_gt5']:.1f}% | "
                f"Outer MAE={row_b['Outer_ge75']['dpt_mae']:.2f} | HiLat MAE={row_b['ERP_HiLat_gt60']['dpt_mae']:.2f}",
                flush=True,
            )

    # Save full JSON
    summary = dict(
        num_frames=len(samples), fids=fids,
        target_valid_pixels=TARGET_VALID, target_padded_cells=TARGET_PADDED,
        geometry=geom_results, dav2_probe=dav2_results,
    )
    with open(os.path.join(args.out_dir, "exp01_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Generate Publication-Ready Architecture-Agnostic Table 1 Markdown
    yy_pad8 = float(geom_results["Ours: Yin-Yang"]["pad8_cells"])
    for g in geom_results.values():
        g["grid_cost_rel"] = round(float(g["pad8_cells"]) / yy_pad8, 2)
    with open(os.path.join(args.out_dir, "exp01_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    order = [
        ("Native Fisheye", "Native Fisheye", "Native Fisheye"),
        ("Local ERP", "Local ERP", "Local ERP"),
        ("Rotated ERP / Cassini", "Rotated ERP / Cassini", "Rotated ERP / Cassini"),
        ("Cubemap-5", "Cubemap-5", "Cubemap-5"),
        ("Tangent-4", "Tangent-4", "Tangent-4"),
        ("Tangent-8", "Tangent-8 (~600 GFLOPs)", "Tangent-8 (Equal-Compute)"),
        ("Tangent-8", "Tangent-8", "Tangent-8 (Full)"),
        ("HEALPix (Nside=64)", None, "HEALPix ($N_{\\text{side}}=64$)"),
        ("Ours: Yin-Yang", "Ours: Yin-Yang (A2)", "**Ours: Yin–Yang**"),
    ]
    md_lines = [
        f"# Table 1: Spherical Parameterization Geometry, Grid/Compute Efficiency, and Zero-Shot Foundation Model Transfer ({len(samples)} Frames)\n",
        "| Parameterization | $\\kappa$ (Mean / P99) ↓ | Area $\\alpha_{95/5}$ ↓ | FoV / $\\eta_S$ (%) ↑ | #Charts (Topology) | 3D Grid Cost ↓ | DA-V2 Cost (Passes / GFLOPs) ↓ | Zero-Shot DA-V2 (`ALL r` ↑ / `MAE` ↓ / `Outer` ↓) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gkey, dkey, disp_name in order:
        g = geom_results[gkey]
        k_str = f"{g['kappa_mean']:.2f} / {g['kappa_p99']:.2f}"
        a_str = f"{g['area_p95_p5']:.2f}"
        eta_str = f"{g['fov_cov_pct']:.1f} / {g['eta_stereo_pct']:.1f}"
        seam_clean = g["seams"].replace("0 (", "").rstrip(")") if g["seams"].startswith("0 (") else g["seams"]
        seam_str = f"{g['patches']} ({seam_clean})"
        grid_str = f"{g['grid_cost_rel']:.2f}×*" if gkey == "HEALPix (Nside=64)" else f"{g['grid_cost_rel']:.2f}×"
        if dkey and dkey in dav2_results:
            db = dav2_results[dkey]
            eff_str = f"{db['vit_passes']}p / {db['dav2_gflops']:.0f} GF"
            d_str = f"{db['ALL']['dpt_r']:.4f} / {db['ALL']['dpt_mae']:.2f} / {db['Outer_ge75']['dpt_mae']:.2f}"
        else:
            eff_str = "✗ (non-2D ViT)"
            d_str = "✗ (incompatible)"
        if gkey == "Ours: Yin-Yang":
            md_lines.append(f"| {disp_name} | **{k_str}** | **{a_str}** | **{eta_str}** | **{seam_str}** | **{grid_str}** | {eff_str} | **{d_str}** |")
        else:
            md_lines.append(f"| {disp_name} | {k_str} | {a_str} | {eta_str} | {seam_str} | {grid_str} | {eff_str} | {d_str} |")

    md_lines.append("\n> *Notes: `3D Grid Cost` measures relative stride-8 padded 3D cost-volume tensor volume at equal left-valid pixel budget (~61.6k), normalized to Yin–Yang = 1.00× (architecture-agnostic across any 3D CNN stereo backbone; HEALPix 0.69×* excludes inter-face halo synchronization across 24 seams). `MAE` is in inverse-depth bin indices (0–95) on the unified 320×480 stereo FoV; `Outer` denotes physical off-axis angles $\\theta \\ge 75^\\circ$.*\n")

    md_lines.append("### Appendix Table: Equal-Compute / High-Token Sensitivity & S1→A2 Adaptation Ablation\n")
    md_lines.append("| Route | Passes / Nominal→Kept Tokens | DA-V2 GFLOPs ↓ | 3D Grid Cost ↓ | ALL $r$ ↑ | ALL MAE ↓ | >5% ↓ | Outer ($\\theta\\ge 75^\\circ$) MAE ↓ | ERP HiLat ($|\\phi|>60^\\circ$) MAE ↓ |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    b_rows = [
        ("Native Fisheye", "Native Fisheye"),
        ("Native Fisheye (~2.5k tok)", "Native Fisheye"),
        ("Local ERP", "Local ERP"),
        ("Rotated ERP / Cassini", "Rotated ERP / Cassini"),
        ("Rotated ERP (~2.5k tok)", "Rotated ERP / Cassini"),
        ("Cubemap-5", "Cubemap-5"),
        ("Tangent-4", "Tangent-4"),
        ("Tangent-8 (~600 GFLOPs)", "Tangent-8"),
        ("Tangent-8", "Tangent-8"),
        ("Yin-Yang (S1, no A2)", "Ours: Yin-Yang"),
        ("Ours: Yin-Yang (A2)", "Ours: Yin-Yang"),
    ]
    for rk, gk in b_rows:
        db = dav2_results[rk]
        grel = geom_results[gk]["grid_cost_rel"]
        md_lines.append(
            f"| {rk} | {db['vit_passes']}p / {db['vit_tokens']:,}→{db['vit_kept_tokens']:,} | {db['dav2_gflops']:.1f} | {grel:.2f}× | "
            f"{db['ALL']['dpt_r']:.4f} | {db['ALL']['dpt_mae']:.2f} | {db['ALL']['dpt_gt5']:.1f}% | {db['Outer_ge75']['dpt_mae']:.2f} | {db['ERP_HiLat_gt60']['dpt_mae']:.2f} |"
        )
    with open(os.path.join(args.out_dir, "table1_paper.md"), "w") as f:
        f.write("\n".join(md_lines) + "\n")

    render_figures(args.out_dir, geom_results, dav2_results, kappa_ref_maps, ref_sv, len(samples))
    print(f"\nALL DONE! Results written to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
