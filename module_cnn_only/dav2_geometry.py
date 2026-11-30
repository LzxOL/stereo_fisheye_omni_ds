"""Frozen official DA-V2 ViT-B + pixel-aligned adapter with Scheme I & Scheme II (v1 / v2).

Only intermediate ViT tokens are used (blocks [2, 5, 8, 11]); no DPT depth head
or online scale fitting is added.
- Scheme I (yinyang_rot3): Unwarp left fisheye RGB onto low-distortion Yin and
  90-deg CW gravity-aligned Yang charts before running frozen ViT-B, then
  rotate Yang tokens back to native chart coordinates.
- Scheme II v1 (EntropyGatedGeometryContextFusion, legacy): 3-channel [H_1, H_z, H_4]
  gate kept intact for strict loading of 11-23 checkpoints.
- Scheme II v2 (M1 + M2 + M3):
  * M1: DAV2GEVGuideFusion injects F_DA into 3D GEV excitation guide +
        compute_gev_posterior calibrates softmax posterior P, soft-argmin d_0,
        and cross-branch consistent normalized entropy H_1 in [0, 1].
  * M2: DecoupledEntropyGeometryFusion separates always-on semantic/edge residual
        from monotonic bounded entropy-gated geometric completion (no gate_spatial,
        no H_z, no entropy concatenation into context/net).
  * M3: sample_posterior_at_depth extracts P(d_t) for iterative GRU arbitration,
        and calibrated H_1 feeds directly into Yin/Yang overlap routing.
"""
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DAV2_INPUT_MODES = ('raw_fisheye', 'yinyang_rot3', 'yinyang_a2')


def add_official_source(model_repo):
    directory = str(Path(model_repo).resolve())
    if not (Path(directory) / 'depth_anything_v2' / 'dinov2.py').is_file():
        raise FileNotFoundError(f'Official DA-V2 source checkout not found: {directory}')
    if directory not in sys.path:
        sys.path.insert(0, directory)


def prepare_dav2_rgb(rgb, model_repo, input_size=518):
    """Original RGB uint8 [B,H,W,3] -> official-normalized [B,3,Hv,Wv].

    Reuse the RGB arrays already returned by StereoDataset: during training
    these have the SAME photometric augmentation as the stereo CNN inputs.
    No grayscale replication or inversion of CNN normalization is involved.
    """
    add_official_source(model_repo)
    from depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet
    import cv2
    if torch.is_tensor(rgb):
        rgb = rgb.detach().cpu().numpy()
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError('DA-V2 requires original RGB uint8 [B,H,W,3], not normalized CNN inputs')
    resize = Resize(input_size, input_size, resize_target=False, keep_aspect_ratio=True,
                    ensure_multiple_of=14, resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC)
    normalize = NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225])
    prepare = PrepareForNet()
    # Official infer_image converts OpenCV BGR to RGB; dataset raw_imgs are
    # already RGB, so applying cvtColor here would incorrectly swap R and B.
    images = [prepare(normalize(resize({'image': image / 255.})))['image'] for image in rgb]
    return torch.from_numpy(np.stack(images))


def prepare_dav2_raw_tensor(rgb):
    """Original RGB uint8 [B,H,W,3] -> GPU-ready float32 [B,3,H,W] in [0, 1].

    Used by Scheme I (`yinyang_rot3`) so chart unwarping, valid-masking,
    ImageNet normalization and 90-deg Yang gravity alignment happen directly on
    GPU without redundant CPU OpenCV fisheye resizing.
    """
    if torch.is_tensor(rgb):
        if rgb.dtype != torch.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3:
            raise ValueError('DA-V2 raw tensor requires uint8 [B,H,W,3]')
        return rgb.permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError('DA-V2 raw tensor requires uint8 [B,H,W,3]')
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).float().div_(255.0)


def chart_vit_size(h_c, w_c, short_side):
    """Aspect-preserving (Hv, Wv) divisible by 14 with min side ~= short_side."""
    scale = float(short_side) / float(min(h_c, w_c))
    nh = max(14, int(round(h_c * scale / 14.0)) * 14)
    nw = max(14, int(round(w_c * scale / 14.0)) * 14)
    return nh, nw


def unwarp_chart_rgb(raw_rgb_01, left_grid, left_valid, image_size, cnn_size, target_hw):
    """Unwarp raw left fisheye RGB [B,3,H,W] in [0,1] onto a Yin/Yang chart.

    Uses valid-normalized bilinear upsampling of `left_grid` so out-of-FoV
    sentinel coordinates (2.0) never bleed across the fisheye circle boundary.
    """
    h_img, w_img = image_size
    hc, wc = cnn_size
    grid = left_grid.float()
    px_x = (grid[..., 0] + 1.0) * (wc - 1)
    px_y = (grid[..., 1] + 1.0) * (hc - 1)
    gx = ((px_x + 0.5) / float(w_img)) * 2.0 - 1.0
    gy = ((px_y + 0.5) / float(h_img)) * 2.0 - 1.0

    v = left_valid[0, 0].float()  # [H_c, W_c]
    packed = torch.stack([gx * v, gy * v, v], dim=0)[None]  # [1, 3, H_c, W_c]
    up = F.interpolate(packed, size=target_hw, mode='bilinear', align_corners=False)
    v_up = up[:, 2:3]
    safe_v = v_up.clamp_min(1e-6)
    gx_up = (up[:, 0] / safe_v[:, 0]).clamp(-1.0, 1.0)
    gy_up = (up[:, 1] / safe_v[:, 0]).clamp(-1.0, 1.0)
    grid_up = torch.stack([gx_up, gy_up], dim=-1).expand(raw_rgb_01.shape[0], -1, -1, -1)
    valid_up = v_up > 0.5

    sampled = F.grid_sample(raw_rgb_01.float(), grid_up, mode='bilinear',
                            padding_mode='zeros', align_corners=False)
    sampled = sampled.masked_fill(~valid_up, 0.0)
    return sampled, valid_up


def compute_gev_uncertainty(gev_volume, candidate_valid):
    """Compute detached 3-channel GEV matching uncertainty u_gev in FP32.

    Channels:
      0: H_1  - normalized Shannon entropy of softmax(gev_vol, dim=D) in [0, 1]
      1: H_z  - intra-branch standardized relative entropy clamped to [-3, 3]
                (invariant to logit scale across epochs; Q1 ~ -1, Q4 ~ +1)
      2: H_4  - sharpened-temperature entropy softmax(4 * gev_vol) in [0, 1]
    """
    with torch.no_grad(), torch.autocast(device_type=gev_volume.device.type, enabled=False):
        vol = gev_volume[:, 0].float() if gev_volume.ndim == 5 else gev_volume.float()  # [B, D, H, W]
        vm = candidate_valid[:, 0].bool() if candidate_valid.ndim == 5 else candidate_valid.bool()
        pix_valid = vm.any(dim=1, keepdim=True)  # [B, 1, H, W]
        log_cnt = vm.float().sum(dim=1, keepdim=True).clamp_min(2.0).log()

        def _norm_entropy(temp):
            logits = (vol * temp).masked_fill(~vm, -1e9)
            probs = F.softmax(logits, dim=1).masked_fill(~vm, 0.0)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
            ent = -(probs * probs.clamp_min(1e-9).log()).sum(dim=1, keepdim=True) / log_cnt
            return ent.clamp(0.0, 1.0).masked_fill(~pix_valid, 1.0)

        h1 = _norm_entropy(1.0)
        h4 = _norm_entropy(4.0)

        # Standardize H_1 across valid pixels per sample so gate contrast stays
        # active even when raw H_1 clusters in [0.85, 0.96] at temp=1.
        pv_f = pix_valid.float()
        denom = pv_f.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        mean = (h1 * pv_f).sum(dim=(2, 3), keepdim=True) / denom
        var = (((h1 - mean) ** 2) * pv_f).sum(dim=(2, 3), keepdim=True) / denom
        std = torch.sqrt(var + 1e-8)
        hz = ((h1 - mean) / std.clamp_min(1e-3)).clamp(-3.0, 3.0).masked_fill(~pix_valid, 0.0)
        return torch.cat([h1, hz, h4], dim=1)


def compute_gev_posterior(gev_volume, candidate_valid):
    """M1: Calibrated FP32 GEV posterior probability, soft-argmin d_0, and H_1.

    Returns:
      probs: [B, D, H, W] float32 posterior (differentiable w.r.t. gev_volume)
      d0:    [B, 1, H, W] float32 expected candidate index in [0, D-1] (differentiable)
      h1:    [B, 1, H, W] float32 normalized Shannon entropy in [0, 1] (detached)
    """
    with torch.autocast(device_type=gev_volume.device.type, enabled=False):
        vol = gev_volume[:, 0].float() if gev_volume.ndim == 5 else gev_volume.float()  # [B, D, H, W]
        vm = candidate_valid[:, 0].bool() if candidate_valid.ndim == 5 else candidate_valid.bool()
        pix_valid = vm.any(dim=1, keepdim=True)  # [B, 1, H, W]
        num_d = vol.shape[1]

        # Ensure invalid-all pixels never produce NaN in softmax backward.
        safe_logits = vol.masked_fill(~vm, -1e4)
        all_invalid = ~pix_valid
        safe_logits = torch.where(all_invalid, torch.zeros_like(safe_logits), safe_logits)
        probs = F.softmax(safe_logits, dim=1)
        probs = probs.masked_fill(~vm, 0.0)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)

        d_axis = torch.arange(num_d, device=vol.device, dtype=torch.float32).view(1, num_d, 1, 1)
        d0 = (probs * d_axis).sum(dim=1, keepdim=True).masked_fill(~pix_valid, 0.0)

        with torch.no_grad():
            p_det = probs.detach()
            log_cnt = vm.float().sum(dim=1, keepdim=True).clamp_min(2.0).log()
            h1 = -(p_det * p_det.clamp_min(1e-9).log()).sum(dim=1, keepdim=True) / log_cnt
            h1 = h1.clamp(0.0, 1.0).masked_fill(~pix_valid, 1.0)
    return probs, d0, h1


def sample_posterior_at_depth(probs, current_depth_idx, valid_mask=None):
    """M3: Detached 1D linear lookup of P(d_t) in [0, 1] at continuous depth index."""
    with torch.no_grad(), torch.autocast(device_type=probs.device.type, enabled=False):
        p = probs.detach().float()  # [B, D, H, W]
        num_d = p.shape[1]
        idx = current_depth_idx.detach().float().clamp(0.0, float(num_d - 1))  # [B, 1, H, W]
        k0 = idx.floor().long()
        k1 = (k0 + 1).clamp(max=num_d - 1)
        t = idx - k0.float()
        p0 = torch.gather(p, 1, k0)
        p1 = torch.gather(p, 1, k1)
        p_cur = ((1.0 - t) * p0 + t * p1).clamp(0.0, 1.0)
        if valid_mask is not None:
            p_cur = p_cur.masked_fill(~valid_mask.bool(), 0.0)
        return p_cur


def vit_sampling_grid(left_cnn_grid, image_size, cnn_size, vit_size):
    """CNN grid -> original pixel -> resized pixel -> ViT patch centre.

    Original CNN centres are pixels 2*j, addressed with align_corners=True.
    OpenCV resize maps u to (u+.5)*Wv/W-.5. A patch token is centred at
    14*j+6.5, not at pixel 14*j. Return align_corners=False token coordinates.
    Keeping these steps explicit avoids borrowing a CNN grid for patch tokens.
    """
    h, w = image_size
    hc, wc = cnn_size
    hv, wv = vit_size
    grid = left_cnn_grid.float()
    pixel = (grid + 1) * grid.new_tensor([wc - 1, hc - 1])  # stride 2 cancels /2
    resized = (pixel + .5) * grid.new_tensor([wv / w, hv / h]) - .5
    token = (resized + .5) / 14 - .5
    return 2 * (token + .5) / grid.new_tensor([wv // 14, hv // 14]) - 1


class ResidualRefine(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32))

    def forward(self, x):
        return F.relu(x + self.convs(x))


class DAV2GeometryContext(nn.Module):
    def __init__(self, model_repo, checkpoint):
        super().__init__()
        add_official_source(model_repo)
        from depth_anything_v2.dinov2 import DINOv2
        self.backbone = DINOv2(model_name='vitb')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        # Strictly load the official DA-V2 pretrained.* backbone. The unused
        # DPT depth_head is intentionally not constructed or registered.
        weights = {key[len('pretrained.'):]: value for key, value in state.items() if key.startswith('pretrained.')}
        self.backbone.load_state_dict(weights, strict=True)
        self.backbone.requires_grad_(False).eval()
        self.projections = nn.ModuleList([nn.Conv2d(768, 32, 1) for _ in range(4)])
        self.fuse = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 1))
        self.refine = ResidualRefine()
        self.register_buffer('_imagenet_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('_imagenet_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.last_shapes = {}
        self._a2_mask_cache = {}

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def extract_features(self, rgb):  # ViT与Adapter每次前向只计算一次，输出Patch特征。
        if rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.shape[-2] % 14 or rgb.shape[-1] % 14:
            raise ValueError('dav2_rgb must be official-preprocessed [B,3,Hv,Wv], with Hv/Wv divisible by 14')
        hv, wv = rgb.shape[-2:]
        # no_grad rather than inference_mode: adapter Conv backward must be
        # allowed to save the frozen activations. Keep the ViT in FP32 under AMP.
        with torch.no_grad(), torch.autocast(device_type=rgb.device.type, enabled=False):
            tokens = self.backbone.get_intermediate_layers(rgb.float(), [2, 5, 8, 11])
        maps = [token.transpose(1, 2).reshape(rgb.shape[0], 768, hv // 14, wv // 14) for token in tokens]
        projected = [proj(feat) for proj, feat in zip(self.projections, maps)]
        patch_feature = self.fuse(torch.cat(projected, dim=1))  # [B,32,Hv/14,Wv/14]
        self.last_shapes = dict(rgb=list(rgb.shape), tokens=[list(t.shape) for t in tokens],
                                patch_maps=[list(m.shape) for m in maps],
                                projected=[list(p.shape) for p in projected], patch_fused=list(patch_feature.shape))
        return patch_feature

    def align_features(self, patch_feature, left_grid, image_size, cnn_size, left_valid, vit_size):
        # 用同一份鱼眼Patch特征分别对齐Yin/Yang；每张网格各自做原ResidualRefine。
        hv, wv = vit_size
        grid = vit_sampling_grid(left_grid, image_size, cnn_size, (hv, wv))
        grid = grid[None].expand(patch_feature.shape[0], -1, -1, -1)
        # Border extension only interpolates the first/last patch centre. It
        # never turns an invalid original-image/FOV position into valid evidence.
        aligned = F.grid_sample(patch_feature, grid.to(patch_feature.dtype), align_corners=False,
                                mode='bilinear', padding_mode='border')
        aligned = torch.where(left_valid, aligned, 0.)
        geometry = torch.where(left_valid, self.refine(aligned), 0.)
        self.last_shapes['geometry_context'] = list(geometry.shape)
        return geometry

    def _get_a2_mask_assets(self, valid_rot):
        """Cache static nearest-valid-pixel fill indices and patch validity mask per chart geometry."""
        hv, wv = int(valid_rot.shape[-2]), int(valid_rot.shape[-1])
        vsum = int(valid_rot[0, 0].sum().item())
        key = (hv, wv, vsum, str(valid_rot.device))
        cached = self._a2_mask_cache.get(key)
        if cached is not None:
            return cached
        from scipy.ndimage import distance_transform_edt
        v_np = valid_rot[0, 0].detach().cpu().numpy().astype(bool)
        if v_np.any() and not v_np.all():
            _, indices = distance_transform_edt(~v_np, return_indices=True)
            flat = (indices[0] * wv + indices[1]).astype(np.int64)
            fill_idx = torch.from_numpy(flat).to(valid_rot.device)
        else:
            fill_idx = None
        p_frac = F.avg_pool2d(valid_rot[:1].float(), kernel_size=14, stride=14)[0, 0]
        p_valid = p_frac > 0.0
        cached = (fill_idx, p_valid)
        self._a2_mask_cache[key] = cached
        return cached

    def extract_features_masked(self, rgb, valid_patch_hw=None):
        """Route A2: Frozen ViT-B with pure-invalid token dropping before Transformer blocks."""
        if rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.shape[-2] % 14 or rgb.shape[-1] % 14:
            raise ValueError('dav2_rgb must be official-preprocessed [B,3,Hv,Wv], with Hv/Wv divisible by 14')
        B, _, hv, wv = rgb.shape
        hp, wp = hv // 14, wv // 14
        use_drop = (valid_patch_hw is not None) and bool(valid_patch_hw.any()) and (not bool(valid_patch_hw.all()))
        if not use_drop:
            feat = self.extract_features(rgb)
            if valid_patch_hw is not None:
                feat = feat * valid_patch_hw[None, None].to(feat.dtype)
            return feat

        with torch.no_grad(), torch.autocast(device_type=rgb.device.type, enabled=False):
            x = self.backbone.prepare_tokens_with_masks(rgb.float())  # [B, prefix + Hp*Wp, 768]
            prefix = 1 + int(getattr(self.backbone, 'num_register_tokens', 0))
            valid_idx = torch.nonzero(valid_patch_hw.reshape(-1), as_tuple=False).squeeze(1)
            keep = torch.cat([torch.arange(prefix, device=x.device), prefix + valid_idx], dim=0)
            xp = x[:, keep, :]
            blocks_to_take = (2, 5, 8, 11)
            maps = []
            for i, blk in enumerate(self.backbone.blocks):
                xp = blk(xp)
                if i in blocks_to_take:
                    out = self.backbone.norm(xp)
                    patch_valid = out[:, prefix:]  # [B, N_val, 768]
                    full = torch.zeros(B, hp * wp, patch_valid.shape[-1], device=x.device, dtype=out.dtype)
                    full[:, valid_idx, :] = patch_valid
                    maps.append(full.transpose(1, 2).reshape(B, 768, hp, wp))

        projected = [proj(feat) for proj, feat in zip(self.projections, maps)]
        patch_feature = self.fuse(torch.cat(projected, dim=1))  # [B, 32, Hp, Wp]
        patch_feature = patch_feature * valid_patch_hw[None, None].to(patch_feature.dtype)
        self.last_shapes = dict(rgb=list(rgb.shape), patch_maps=[list(m.shape) for m in maps],
                                projected=[list(p.shape) for p in projected],
                                patch_fused=list(patch_feature.shape),
                                valid_tokens=int(valid_idx.numel()), total_tokens=int(hp * wp))
        return patch_feature

    def extract_chart_geometry(self, raw_rgb_01, left_grid, image_size, cnn_size, left_valid,
                               chart_input_size=336, rot90_k=0, clean_a2=False):
        """Scheme I / Route A2: Unwarp raw left RGB to a Yin/Yang chart, optionally rotate
        for gravity alignment (Yang rot90_k=3), run frozen ViT-B + shared adapter,
        rotate back, and align to native chart resolution (H_c, W_c).

        When clean_a2=True (Route A2):
          1. Nearest-valid-pixel fill before ImageNet normalization (eliminates -2.1 black cliffs).
          2. Near-square 2-window overlap split for elongated Yang charts (Hv > 1.75 * Wv).
          3. Pure-invalid token dropping inside frozen ViT-B self-attention.
          4. Valid-normalized bilinear upsampling back to native chart resolution.
        """
        if raw_rgb_01.ndim != 4 or raw_rgb_01.shape[1] != 3:
            raise ValueError('Scheme I expects raw left RGB tensor [B,3,H,W] in [0,1]')
        h_c, w_c = left_grid.shape[:2]
        rot_k = int(rot90_k) % 4
        if rot_k in (1, 3):
            nh_rot, nw_rot = chart_vit_size(w_c, h_c, chart_input_size)
            sample_hw = (nw_rot, nh_rot)
        else:
            sample_hw = chart_vit_size(h_c, w_c, chart_input_size)

        chart_rgb, valid_up = unwarp_chart_rgb(raw_rgb_01, left_grid, left_valid, image_size, cnn_size, sample_hw)
        if not clean_a2:
            chart_norm = (chart_rgb - self._imagenet_mean) / self._imagenet_std
            if rot_k != 0:
                chart_norm = torch.rot90(chart_norm, k=rot_k, dims=(-2, -1)).contiguous()
            patch_feature = self.extract_features(chart_norm)
            if rot_k != 0:
                patch_feature = torch.rot90(patch_feature, k=(4 - rot_k) % 4, dims=(-2, -1)).contiguous()
            aligned = F.interpolate(patch_feature, size=(h_c, w_c), mode='bilinear', align_corners=False)
            aligned = torch.where(left_valid, aligned, 0.)
            geometry = torch.where(left_valid, self.refine(aligned), 0.)
            self.last_shapes['geometry_context'] = list(geometry.shape)
            self.last_shapes['rot90_k'] = rot_k
            return geometry

        # Route A2: rotate first so static mask assets match ViT input orientation.
        if rot_k != 0:
            chart_rgb = torch.rot90(chart_rgb, k=rot_k, dims=(-2, -1)).contiguous()
            valid_rot = torch.rot90(valid_up, k=rot_k, dims=(-2, -1)).contiguous()
        else:
            valid_rot = valid_up

        fill_idx, p_valid = self._get_a2_mask_assets(valid_rot)
        if fill_idx is not None:
            B_, C_, Hv, Wv = chart_rgb.shape
            chart_rgb = chart_rgb.reshape(B_, C_, Hv * Wv)[:, :, fill_idx].reshape(B_, C_, Hv, Wv)
        else:
            B_, _, Hv, Wv = chart_rgb.shape

        chart_norm = (chart_rgb - self._imagenet_mean) / self._imagenet_std
        Hp, Wp = Hv // 14, Wv // 14

        if Hv > int(1.75 * Wv):
            # Split elongated vertical chart (e.g. Yang 868x336) into 2 overlapping near-square windows.
            win_tok = min(Hp, max(1, int(round(Wv * 1.42 / 14.0))))
            win_h = win_tok * 14
            s0, e0 = 0, win_h
            s1, e1 = Hv - win_h, Hv
            ov_tok = (e0 - s1) // 14
            f0 = self.extract_features_masked(chart_norm[:, :, s0:e0], p_valid[s0 // 14:e0 // 14])
            f1 = self.extract_features_masked(chart_norm[:, :, s1:e1], p_valid[s1 // 14:e1 // 14])
            w0 = torch.ones(1, 1, win_tok, 1, device=f0.device, dtype=f0.dtype)
            w1 = torch.ones(1, 1, win_tok, 1, device=f0.device, dtype=f0.dtype)
            if ov_tok > 0:
                ramp = torch.linspace(1.0, 0.0, ov_tok, device=f0.device, dtype=f0.dtype).view(1, 1, -1, 1)
                w0[:, :, -ov_tok:] = ramp
                w1[:, :, :ov_tok] = 1.0 - ramp
            p0_top, p0_bot = s0 // 14, Hp - e0 // 14
            p1_top, p1_bot = s1 // 14, Hp - e1 // 14
            num_f = F.pad(f0 * w0, (0, 0, p0_top, p0_bot)) + F.pad(f1 * w1, (0, 0, p1_top, p1_bot))
            den_w = (F.pad(w0, (0, 0, p0_top, p0_bot)) + F.pad(w1, (0, 0, p1_top, p1_bot))).clamp_min(1e-3)
            patch_feature = num_f / den_w
        else:
            patch_feature = self.extract_features_masked(chart_norm, p_valid)

        p_valid_4d = p_valid[None, None].float()
        if rot_k != 0:
            rk_inv = (4 - rot_k) % 4
            patch_feature = torch.rot90(patch_feature, k=rk_inv, dims=(-2, -1)).contiguous()
            p_valid_4d = torch.rot90(p_valid_4d, k=rk_inv, dims=(-2, -1)).contiguous()

        # Valid-normalized bilinear upsampling in FP32 with safe denominator (1.0 where invalid -> zero FP16 NaN).
        with torch.autocast(device_type=patch_feature.device.type, enabled=False):
            pf_f = patch_feature.float()
            num = F.interpolate(pf_f * p_valid_4d, size=(h_c, w_c), mode='bilinear', align_corners=False)
            den_raw = F.interpolate(p_valid_4d, size=(h_c, w_c), mode='bilinear', align_corners=False)
            has_sup = den_raw > 1e-3
            safe_den = torch.where(has_sup, den_raw, torch.ones_like(den_raw))
            aligned = torch.where(has_sup, num / safe_den, torch.zeros_like(num)).to(patch_feature.dtype)
        aligned = torch.where(left_valid, aligned, 0.)
        geometry = torch.where(left_valid, self.refine(aligned), 0.)
        self.last_shapes['geometry_context'] = list(geometry.shape)
        self.last_shapes['rot90_k'] = rot_k
        self.last_shapes['clean_a2'] = True
        return geometry

    def forward(self, rgb, left_grid, image_size, cnn_size, left_valid, patch_feature=None):
        # 保留原单网格接口及计算顺序；双网格直接复用extract/align避免重复ViT。
        if patch_feature is None:
            patch_feature = self.extract_features(rgb)
        return self.align_features(patch_feature, left_grid, image_size, cnn_size, left_valid, rgb.shape[-2:])


class GeometryContextFusion(nn.Module):
    """F_CNN + alpha * phi([F_CNN,F_DA]), before both original 2D heads."""
    def __init__(self):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(64, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 1))
        # Small, NONZERO output: start close to the CNN context while allowing
        # adapter gradients on the very first update (a zero head blocks them).
        nn.init.normal_(self.residual[-1].weight, std=1e-3)
        nn.init.zeros_(self.residual[-1].bias)
        # 两者都非零：初始扰动很小，但不会阻断 Adapter 第一轮的梯度。
        self.alpha = nn.Parameter(torch.tensor(.1))

    def forward(self, cnn_reference, geometry, left_valid):
        enhanced = cnn_reference + self.alpha * self.residual(torch.cat([cnn_reference, geometry], dim=1))
        return torch.where(left_valid, enhanced, 0.)


class EntropyGatedGeometryContextFusion(nn.Module):
    """Scheme II: GEV matching-entropy gated DA-V2 context fusion.

    F_enh = F_CNN + alpha * gate(u_gev) * phi([F_CNN, F_DA, u_gev])
    Suppresses coarse monocular priors where stereo GEV matching is sharp and
    single-peak (low entropy), and opens the gate on ambiguous / textureless /
    occluded pixels (high entropy).
    """
    def __init__(self):
        super().__init__()
        self.gate_linear = nn.Conv2d(3, 1, 1)
        with torch.no_grad():
            # Monotonic cold-start on standardized entropy H_z:
            # low-entropy Q1 (H_z ~ -1.2) -> gate ~ 0.23; high-entropy Q4 (H_z ~ +1.2) -> gate ~ 0.77.
            self.gate_linear.weight.copy_(torch.tensor([[[[0.0]], [[1.0]], [[0.0]]]]))
            self.gate_linear.bias.zero_()
        self.gate_spatial = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.GroupNorm(4, 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1),
        )
        nn.init.normal_(self.gate_spatial[-1].weight, std=1e-3)
        nn.init.zeros_(self.gate_spatial[-1].bias)

        self.residual = nn.Sequential(
            nn.Conv2d(67, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 1))
        nn.init.normal_(self.residual[-1].weight, std=1e-3)
        nn.init.zeros_(self.residual[-1].bias)
        self.alpha = nn.Parameter(torch.tensor(0.2))
        self.last_gate_stats = {}

    def forward(self, cnn_reference, geometry, left_valid, gev_uncertainty):
        u = gev_uncertainty.to(cnn_reference.dtype)
        gate_logits = self.gate_linear(u) + self.gate_spatial(u)
        gate = torch.sigmoid(gate_logits.float()).to(cnn_reference.dtype)
        gate = torch.where(left_valid, gate, 0.)
        fused_in = torch.cat([cnn_reference, geometry, u], dim=1)
        enhanced = cnn_reference + self.alpha * gate * self.residual(fused_in)
        with torch.no_grad():
            vm = left_valid[:, 0]
            if vm.any():
                g_val = gate[:, 0][vm].float()
                hz_val = gev_uncertainty[:, 1][vm].float()
                q25 = torch.quantile(hz_val, 0.25)
                q75 = torch.quantile(hz_val, 0.75)
                self.last_gate_stats = {
                    'gate_mean': round(float(g_val.mean()), 4),
                    'gate_q1_low_ent': round(float(g_val[hz_val <= q25].mean()), 4),
                    'gate_q4_high_ent': round(float(g_val[hz_val >= q75].mean()), 4),
                    'alpha': round(float(self.alpha.detach()), 4),
                }
        return torch.where(left_valid, enhanced, 0.)


class DAV2GEVGuideFusion(nn.Module):
    """M1: Lightweight residual fusion injecting Scheme I F_DA into GEV 2D guide.

    guide_2d = guide_cnn + beta * phi([guide_cnn, F_DA])
    Feeds RegularizationNet3D._excite (channel gating broadcast over D), so DA-V2
    sharpens semantic/object boundaries for 3D cost aggregation without fabricating
    depth-specific monocular peaks.
    """
    def __init__(self, channels=32):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )
        nn.init.normal_(self.residual[-1].weight, std=1e-3)
        nn.init.zeros_(self.residual[-1].bias)
        self.beta = nn.Parameter(torch.tensor(0.1))

    def forward(self, guide_cnn, geometry, left_valid):
        fused = guide_cnn + self.beta * self.residual(torch.cat([guide_cnn, geometry], dim=1))
        return torch.where(left_valid, fused, 0.)


class DecoupledEntropyGeometryFusion(nn.Module):
    """M2: Semantic/Geometric decoupled context fusion with monotonic bounded gate.

    F_enh = F_CNN + alpha_sem * phi_sem([F_CNN, F_DA])
                  + alpha_geo * m(H_1) * phi_geo(F_DA)
    where m(H_1) = sigmoid(softplus(slope_raw) * (H_1 - tau)),
          tau = 0.25 + 0.50 * sigmoid(tau_raw) in (0.25, 0.75).

    Fixes all 3 v1 pathologies:
      1. Always-on semantic/boundary branch satisfies Q1 edge gradients (no gate pushback).
      2. Strictly monotonic, bounded, bias-free gate m(H_1) cannot saturate or invert.
      3. Never concatenates H_1 / H_z into MLP inputs, keeping state_proj -> net ->
         confidence_head completely clean across Yin and Yang branches.
    """
    def __init__(self, channels=32):
        super().__init__()
        self.sem_residual = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )
        nn.init.normal_(self.sem_residual[-1].weight, std=1e-3)
        nn.init.zeros_(self.sem_residual[-1].bias)
        self.alpha_sem = nn.Parameter(torch.tensor(0.1))

        self.geo_residual = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )
        nn.init.normal_(self.geo_residual[-1].weight, std=1e-3)
        nn.init.zeros_(self.geo_residual[-1].bias)
        self.alpha_geo = nn.Parameter(torch.tensor(0.15))

        # softplus(slope_raw) init = 4.0 > 0; tau init = 0.50 in (0.25, 0.75).
        self.slope_raw = nn.Parameter(torch.tensor(math.log(math.exp(4.0) - 1.0), dtype=torch.float32))
        self.tau_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.last_gate_stats = {}

    def forward(self, cnn_reference, geometry, left_valid, h1_entropy):
        with torch.autocast(device_type=cnn_reference.device.type, enabled=False):
            h1_f = h1_entropy.detach().float()
            k = F.softplus(self.slope_raw.float())
            tau = 0.25 + 0.50 * torch.sigmoid(self.tau_raw.float())
            m_f = torch.sigmoid(k * (h1_f - tau))
        m = m_f.to(cnn_reference.dtype)
        m = torch.where(left_valid, m, 0.)

        sem = self.sem_residual(torch.cat([cnn_reference, geometry], dim=1))
        geo = self.geo_residual(geometry)
        enhanced = cnn_reference + self.alpha_sem * sem + self.alpha_geo * m * geo

        with torch.no_grad():
            vm = left_valid[:, 0]
            if vm.any():
                mv = m_f[:, 0][vm]
                hv = h1_f[:, 0][vm]
                q25 = torch.quantile(hv, 0.25)
                q75 = torch.quantile(hv, 0.75)
                self.last_gate_stats = {
                    'm_mean': round(float(mv.mean()), 4),
                    'm_q1_low_ent': round(float(mv[hv <= q25].mean()), 4),
                    'm_q4_high_ent': round(float(mv[hv >= q75].mean()), 4),
                    'h1_mean': round(float(hv.mean()), 4),
                    'h1_q1': round(float(hv[hv <= q25].mean()), 4),
                    'h1_q4': round(float(hv[hv >= q75].mean()), 4),
                    'k': round(float(k.detach()), 4),
                    'tau': round(float(tau.detach()), 4),
                    'alpha_sem': round(float(self.alpha_sem.detach()), 4),
                    'alpha_geo': round(float(self.alpha_geo.detach()), 4),
                }
        return torch.where(left_valid, enhanced, 0.)
