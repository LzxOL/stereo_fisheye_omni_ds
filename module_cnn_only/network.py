# module_cnn_only/network.py
# 双目CNN/DA-V2主干 + 可选Yin-Yang匹配前端。
# 两种映射共用原Context/State投影、Similarity/GEV Lookup、UpdateBlock和凸上采样。
# Author: Adapted from ROmniStereo and BEVFormer

import torch
import torch.nn as nn
import torch.nn.functional as F
from module_cnn_only.featurelayer import FeatureLayers, Conv2D
# CNN-ONLY: import DINO attention lazily inside the unused DINO class.
from module_cnn_only.update import ConvGRU, DepthHead
from module_cnn_only.similarity_context import SimilarityContext, GEVModule
from module_cnn_only.sweep import spherical_sweep
from utils.common import *

try:
    autocast = torch.cuda.amp.autocast
except:
    class autocast:
        def __init__(self, enabled):
            pass
        def __enter__(self):
            pass
        def __exit__(self, *args):
            pass

class DINOFeatureExtractor(nn.Module):
    """
    DINO feature extractor using DINOv3 via timm.
    
    Supported models:
    - DINOv3 (patch 16): 'dinov3_vits16', 'dinov3_vitb16', 'dinov3_vitl16'
    
    Reference: https://huggingface.co/timm/vit_small_plus_patch16_dinov3.lvd1689m
    """
    def __init__(self, model_name='dinov3_vits16', output_dim=32, freeze=True):
        super().__init__()
        self.model_name = model_name
        self.output_dim = output_dim
        self.freeze = freeze
        
        try:
            import timm
        except ImportError:
            raise ImportError("Please install timm: pip install timm")
        
        # Map model names to timm model names
        timm_model_map = {
            'dinov3_vits16': 'vit_small_plus_patch16_dinov3.lvd1689m',
            'dinov3_vitb16': 'vit_base_patch16_dinov3.lvd1689m',
            'dinov3_vitl16': 'vit_large_patch16_dinov3.lvd1689m',
        }
        
        if model_name not in timm_model_map:
            raise ValueError(f"Unknown model: {model_name}. Supported: {list(timm_model_map.keys())}")
        
        timm_name = timm_model_map[model_name]
        print(f"Loading DINOv3 via timm: {timm_name}")
        
        # Get DINO output dimension
        if 'vits' in model_name:
            self.dino_dim = 384
        elif 'vitb' in model_name:
            self.dino_dim = 768
        elif 'vitl' in model_name:
            self.dino_dim = 1024
        else:
            self.dino_dim = 384
        
        # Create model with features_only=True for direct feature map output
        self.dino = timm.create_model(
            timm_name,
            pretrained=True,
            features_only=True,  # Returns feature maps directly [B, C, H, W]
        )
        print(f"Loaded DINOv3 model: {timm_name}")
        
        # Projection layer to match CNN feature dimension
        self.proj = nn.Sequential(
            nn.Conv2d(self.dino_dim, output_dim * 2, 1),
            nn.BatchNorm2d(output_dim * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_dim * 2, output_dim, 3, padding=1),
            nn.BatchNorm2d(output_dim),
        )
        
        if freeze:
            self._freeze_dino()
    
    def _freeze_dino(self):
        """Freeze DINO backbone weights."""
        for param in self.dino.parameters():
            param.requires_grad = False
        self.dino.eval()
    
    def train(self, mode=True):
        """Override train to keep DINO frozen."""
        super().train(mode)
        if self.freeze:
            self.dino.eval()
        return self
    
    def forward(self, x, target_size=None):
        """
        Extract DINO features.
        
        Args:
            x: [B, C, H, W] - input image (RGB)
            target_size: (H, W) - target feature map size
        Returns:
            feat: [B, output_dim, H_out, W_out]
        """
        B, C, H, W = x.shape
        # Get feature maps (features_only=True returns list of feature maps)
        if target_size is None:
            H_out, W_out = H // 2, W // 2
        else:
            H_out, W_out = target_size

        with torch.no_grad() if self.freeze else torch.enable_grad():
            features = self.dino(x)  # List of [B, C, H, W] feature maps
            feat = features[-1]  # Use last feature map
        
        # Project to target dimension
        feat = self.proj(feat)
        
        # Resize to target size if specified
        feat = F.interpolate(feat, size=(H_out, W_out), mode='bilinear', align_corners=False)
        
        return feat


class DINOERPExtractor(nn.Module):
    """
    Extract DINO features from fisheye cameras and project to ERP space using cross-attention.
    Same structure as CNN feature extraction for consistency.
    Includes distortion-aware positional embedding for better texture handling at image edges.
    
    Usage:
        1. extract_features(imgs) - Run DINO backbone once
        2. forward(dino_feats, grids, inv_depth_idx) - Cross-attention (can be called multiple times)
    """
    def __init__(self, dino_model_name='dinov3_vits16', output_dim=32,
                 equi_h=80, equi_w=320, num_cams=4, freeze_dino=True,
                 num_heads=4, num_points=4, num_cross_attn_layers=1,
                 fish_h=384, fish_w=400, no_cross_attn=False):
        super().__init__()
        self.equi_h = equi_h
        self.equi_w = equi_w
        self.num_cams = num_cams
        self.output_dim = output_dim
        self.fish_h = fish_h
        self.fish_w = fish_w

        # DINO feature extractor (shared for all cameras)
        self.dino_backbone = DINOFeatureExtractor(
            model_name=dino_model_name,
            output_dim=output_dim,
            freeze=freeze_dino,
        )

        # DINO feature extractor is used directly without LoRA adaptation.

        # Distortion-aware positional embedding
        # Encodes distance from image center and distortion angle
        # self.distortion_embed = nn.Sequential(
        #     nn.Linear(2, output_dim // 4),  # (normalized_distance, normalized_theta)
        #     nn.ReLU(inplace=True),
        #     nn.Linear(output_dim // 4, output_dim // 2),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(output_dim // 2, output_dim)
        # )

        # Cross-attention to project DINO features to ERP space
        # When no_cross_attn=True, use fixed grid sampling instead (ablation baseline)
        if no_cross_attn:
            self.erp_cross_attn = None
        else:
            from module_cnn_only.erp_cross_attention import IterativeERPExtractor
            self.erp_cross_attn = IterativeERPExtractor(
                embed_dims=output_dim,
                equi_h=equi_h,
                equi_w=equi_w,
                num_cams=num_cams,
                num_heads=num_heads,
                num_points=num_points,
                num_layers=num_cross_attn_layers,
                use_geom_bias=True
            )

    def extract_features(self, imgs):
        """
        Extract DINO features from all cameras (run once).
        
        Args:
            imgs: list of 4 fisheye images [B, C, H, W]
        Returns:
            dino_feats_stacked: [B, num_cams, C, H, W]
        """
        dino_feats = []
        for img in imgs:
            # Ensure 3 channels for DINO
            if img.shape[1] == 1:
                img = img.repeat(1, 3, 1, 1)
            
            # Extract features (no target_size, keep original resolution)
            feat = self.dino_backbone(img, target_size=None)
            dino_feats.append(feat)
        
        # Stack features: [B, num_cams, C, H, W]
        dino_feats_stacked = torch.stack(dino_feats, dim=1)
        return dino_feats_stacked
    
    def _sample_dino_grid(self, dino_feats_stacked, grids_tensor, inv_depth_idx):
        """Fixed grid sampling fallback for DINO→ERP projection (ablation baseline).

        Uses depth-index interpolation of the per-camera LUT and averages the
        sampled features. This legacy DINO helper is not used by CNN-only.

        Args:
            dino_feats_stacked: [B, num_cams, C, H_dino, W_dino]
            grids_tensor: list of num_cams tensors, each [H, W, D, 2]
            inv_depth_idx: [B, 1, H, W]
        Returns:
            dino_erp: [B, C, H, W]
        """
        B, num_cams, C, _, _ = dino_feats_stacked.shape
        H, W = inv_depth_idx.shape[2], inv_depth_idx.shape[3]
        device = inv_depth_idx.device
        dtype = dino_feats_stacked.dtype
        idx_flat = inv_depth_idx.view(B, -1)  # [B, H*W]

        per_cam = []
        for cam_idx, grid_lut in enumerate(grids_tensor):
            grid_lut = grid_lut.to(device=device, dtype=dtype)  # [H, W, D, 2]
            D = grid_lut.shape[2]

            idx_floor = idx_flat.long().clamp(0, D - 1)
            idx_ceil = (idx_floor + 1).clamp(0, D - 1)
            w = (idx_flat - idx_floor.float()).unsqueeze(-1)  # [B, H*W, 1]

            grid_flat = grid_lut.view(-1, D, 2).unsqueeze(0).expand(B, -1, -1, -1)
            idx_floor_exp = idx_floor.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 2)
            idx_ceil_exp = idx_ceil.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 2)

            g0 = torch.gather(grid_flat, 2, idx_floor_exp).squeeze(2)
            g1 = torch.gather(grid_flat, 2, idx_ceil_exp).squeeze(2)
            grid = ((1 - w) * g0 + w * g1).view(B, H, W, 2)

            feat = F.grid_sample(
                dino_feats_stacked[:, cam_idx], grid,
                mode='bilinear', padding_mode='zeros', align_corners=True,
            )
            per_cam.append(feat)

        return torch.stack(per_cam, dim=0).mean(dim=0)  # [B, C, H, W]

    def forward(self, dino_feats_stacked, reference_points, inv_depth_idx,
                grids_tensor=None):
        """
        Project DINO features to ERP using cross-attention (can be called every iteration).
        When ``self.erp_cross_attn is None`` (ablation), falls back to fixed grid sampling.

        Args:
            dino_feats_stacked: [B, num_cams, C, H, W] - pre-extracted DINO features
            reference_points: [B, H*W, num_cams, 2] - reference points from grids (normalized [0, 1])
            inv_depth_idx: [B, 1, H, W] - current depth estimate
            grids_tensor: (optional) list of num_cams LUT tensors [H, W, D, 2], required when
                          using grid sampling mode (no_cross_attn)
        Returns:
            dino_erp: [B, output_dim, H, W]
        """
        if self.erp_cross_attn is None:
            return self._sample_dino_grid(dino_feats_stacked, grids_tensor, inv_depth_idx)

        # Cross-attention to ERP space with distortion embedding added to value
        dino_erp = self.erp_cross_attn(
            dino_feats_stacked, reference_points, inv_depth_idx
        )
        return dino_erp


# --------------------------------------------------------------------
# Fuse DINO(context) + CNN(detail) in ERP space
# Multiple fusion strategies available for speed vs quality tradeoff
# --------------------------------------------------------------------

class ERPContextFusionPointwise(nn.Module):
    """
    Fast pointwise fusion: O(N) complexity.
    Same spatial location fused via 1x1 conv - semantically correct for ERP alignment.
    ~400x faster than full attention.
    """
    def __init__(self, embed_dims: int, hidden_dims: int = 64):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dims * 2, hidden_dims, 1),
            nn.GroupNorm(8, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dims, embed_dims, 1),
        )

    def forward(self, dino_erp: torch.Tensor, cnn_erp: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] concat -> [B, 2C, H, W] -> [B, C, H, W]
        combined = torch.cat([dino_erp, cnn_erp], dim=1)
        return dino_erp + self.fuse(combined)

class ERPContextFusionGated(nn.Module):
    """
    Gated fusion: Adaptive per-pixel weighting between DINO and CNN.
    O(N) complexity, ~400x faster than full attention.
    """
    def __init__(self, embed_dims: int, hidden_dims: int = 32):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(embed_dims * 2, hidden_dims, 3, padding=1),
            nn.GroupNorm(8, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dims, 1, 1),
            nn.Sigmoid(),
        )
        # Feature transform before gating
        self.dino_proj = nn.Conv2d(embed_dims, embed_dims, 1)
        self.cnn_proj = nn.Conv2d(embed_dims, embed_dims, 1)

    def forward(self, dino_erp: torch.Tensor, cnn_erp: torch.Tensor) -> torch.Tensor:
        gate = self.gate(torch.cat([dino_erp, cnn_erp], dim=1))  # [B, 1, H, W]
        dino_feat = self.dino_proj(dino_erp)
        cnn_feat = self.cnn_proj(cnn_erp)
        return gate * dino_feat + (1 - gate) * cnn_feat

class ERPContextFusionLocalConv(nn.Module):
    """
    Local conv fusion: Pointwise + local spatial context.
    O(N) complexity with 3x3 receptive field.
    """
    def __init__(self, embed_dims: int, hidden_dims: int = 64):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dims * 2, hidden_dims, 1),
            nn.GroupNorm(8, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dims, hidden_dims, 3, padding=1, groups=hidden_dims),  # depthwise
            nn.Conv2d(hidden_dims, embed_dims, 1),  # pointwise
        )

    def forward(self, dino_erp: torch.Tensor, cnn_erp: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([dino_erp, cnn_erp], dim=1)
        return dino_erp + self.fuse(combined)

class ERPContextFusionAttention(nn.Module):
    """
    Original full attention fusion: O(N²) complexity.
    Most powerful but SLOW - use only if quality is critical.
    """
    def __init__(self, embed_dims: int, num_heads: int = 4, ffn_dims: int = 128, dropout: float = 0.0):
        super().__init__()
        import inspect
        mha_kwargs = dict(embed_dim=embed_dims, num_heads=num_heads, dropout=dropout)
        if 'batch_first' in inspect.signature(nn.MultiheadAttention).parameters:
            mha_kwargs['batch_first'] = True
            self._batch_first = True
        else:
            self._batch_first = False
        self.attn = nn.MultiheadAttention(**mha_kwargs)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_dims),
            nn.ReLU(inplace=True),
            nn.Linear(ffn_dims, embed_dims),
        )
        self.norm2 = nn.LayerNorm(embed_dims)

    def forward(self, dino_erp: torch.Tensor, cnn_erp: torch.Tensor) -> torch.Tensor:
        B, C, H, W = dino_erp.shape
        if self._batch_first:
            q = dino_erp.flatten(2).permute(0, 2, 1)
            k = cnn_erp.flatten(2).permute(0, 2, 1)
            v = k
            attn_out, _ = self.attn(q, k, v, need_weights=False)
            x = self.norm1(q + attn_out)
            x = self.norm2(x + self.ffn(x))
            return x.permute(0, 2, 1).view(B, C, H, W)

        q = dino_erp.flatten(2).permute(2, 0, 1)
        k = cnn_erp.flatten(2).permute(2, 0, 1)
        v = k
        attn_out, _ = self.attn(q, k, v, need_weights=False)
        x = self.norm1(q + attn_out)
        x = self.norm2(x + self.ffn(x))
        x = x.permute(1, 2, 0).contiguous().view(B, C, H, W)
        return x


class MotionEncoder(nn.Module):
    """
    Motion encoder with separate similarity, DINO and GEV inputs.
    sim(36) → 64, dino(32) → 64, gev(18) → 64, depth(1) → 32
    concat: 224 → 127 + depth(1) = 128
    """
    def __init__(self, sim_context_dims, dino_dims, gev_dims, hidden_channels=128,
                 use_entropy_arbitration=False):
        super().__init__()
        # Similarity context encoder (matching signal from corr branch)
        self.conv_sim1 = nn.Conv2d(sim_context_dims, 64, 1)
        self.conv_sim2 = nn.Conv2d(64, 64, 3, padding=1)

        # DINO feature encoder (scene context)
        self.conv_dino1 = nn.Conv2d(dino_dims, 64, 3, padding=1)
        self.conv_dino2 = nn.Conv2d(64, 64, 3, padding=1)

        # GEV feature encoder (geometry encoding)
        self.conv_gev1 = nn.Conv2d(gev_dims, 64, 1)
        self.conv_gev2 = nn.Conv2d(64, 64, 3, padding=1)

        # Depth encoder
        self.conv_depth1 = nn.Conv2d(1, 32, 7, padding=3)
        self.conv_depth2 = nn.Conv2d(32, 32, 3, padding=1)

        # Combine: sim(64) + dino(64) + gev(64) + depth(32) = 224 → hidden-1
        self.conv_out = nn.Conv2d(64 + 64 + 64 + 32, hidden_channels - 1, 3, padding=1)

        # M3: Optional iterative stereo-vs-context arbitration head conditioned on [H_1, P(d_t)].
        self.use_entropy_arbitration = bool(use_entropy_arbitration)
        if self.use_entropy_arbitration:
            self.arbitration_head = nn.Sequential(
                nn.Conv2d(2, 16, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 2, 1),
            )
            # Zero-init final layer -> 1.0 + 0.5 * tanh(0) == (1.0, 1.0) exact identity cold-start.
            nn.init.zeros_(self.arbitration_head[-1].weight)
            nn.init.zeros_(self.arbitration_head[-1].bias)

    def forward(self, sim_context, dino_feat, gev_feat, depth, arb_in=None):  # 共用原主干：把Similarity、增强Context、GEV和当前索引编码为128通道运动特征。
        sim = F.relu(self.conv_sim1(sim_context))
        sim = F.relu(self.conv_sim2(sim))

        dino = F.relu(self.conv_dino1(dino_feat))
        dino = F.relu(self.conv_dino2(dino))

        gev = F.relu(self.conv_gev1(gev_feat))
        gev = F.relu(self.conv_gev2(gev))

        if self.use_entropy_arbitration and arb_in is not None:
            scales = 1.0 + 0.5 * torch.tanh(self.arbitration_head(arb_in.to(sim.dtype)))
            stereo_scale = scales[:, 0:1]
            ctx_scale = scales[:, 1:2]
            sim = sim * stereo_scale
            gev = gev * stereo_scale
            dino = dino * ctx_scale

        dep = F.relu(self.conv_depth1(depth))
        dep = F.relu(self.conv_depth2(dep))

        out = F.relu(self.conv_out(torch.cat([sim, dino, gev, dep], dim=1)))
        return torch.cat([out, depth], dim=1)


class CrossChartProposalProj(nn.Module):
    """Project cross-chart proposal GEV lookup + discrepancy into a zero-init MotionEncoder residual."""
    def __init__(self, in_channels=10, out_channels=127):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, prop_in, has_partner):
        return self.net(prop_in) * has_partner.to(prop_in.dtype)


class CrossChartStateGate(nn.Module):
    """Quality- and entropy-gated cross-chart hidden-state passing at scheduled Schwarz steps."""
    def __init__(self, hidden_dim=64):
        super().__init__()
        in_ch = hidden_dim * 2 + 4  # [net_self, net_cross, d_prop - d_self, h1_self, h1_cross, q_cross]
        self.gate = nn.Sequential(
            nn.Conv2d(in_ch, 32, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )
        self.delta = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 1),
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, net_self, net_cross, diff_d, h1_self, h1_cross, q_cross, has_partner):
        m = has_partner.to(net_self.dtype)
        inp = torch.cat([net_self, net_cross, diff_d, h1_self, h1_cross, q_cross], dim=1)
        g = torch.sigmoid(self.gate(inp).float()).to(net_self.dtype) * m
        return net_self + g * self.delta(inp)


class UpdateBlock(nn.Module):
    """
    Update block with separate similarity context, DINO context and GEV features.
    Similarity profile is looked up internally at each iteration.
    """
    def __init__(self, sim_context_dims, dino_dims, gev_dims, hidden_dim,
                 num_downsample=1, similarity_context=None,
                 use_entropy_arbitration=False):
        super().__init__()
        self.num_downsample = num_downsample
        self.similarity_context = similarity_context  # For lookup
        self.use_checkpoint = False

        # Motion encoder with separate sim, dino, gev inputs
        self.encoder = MotionEncoder(sim_context_dims, dino_dims, gev_dims,
                                     hidden_channels=128,
                                     use_entropy_arbitration=use_entropy_arbitration)
        encoder_output_dim = 128

        # GRU for hidden state update
        # Input: dino_feat (context) + motion_feat
        self.gru = ConvGRU(hidden_dim, encoder_output_dim + dino_dims)

        # Depth prediction head
        self.depth_head = DepthHead(hidden_dim, hidden_dim=128, output_dim=1)

        # Upsampling mask
        factor = 2 ** num_downsample
        self.mask = nn.Sequential(
            nn.Conv2d(hidden_dim, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, (factor ** 2) * 9, 1, padding=0)
        )

    def forward(self, net, similarity_profile, dino_feat, gev_feat, inv_depth,
                no_upsample=False, arb_in=None, proposal_feat=None):  # 执行一轮共用GRU更新，返回Hidden、索引增量和上采样权重。
        """
        Args:
            net: [B, hidden_dim, H, W] - hidden state
            similarity_profile: [B, Ds, H, W] - reused similarity profile
            dino_feat: [B, C_dino, H, W] - DINO context feature
            gev_feat: [B, gev_dims, H, W] - GEV lookup feature
            inv_depth: [B, 1, H, W] - current inverse depth estimate
            arb_in: optional [B, 2, H, W] detached [H_1, P(d_t)] for M3 arbitration
            proposal_feat: optional [B, 127, H, W] cross-chart proposal residual
        """
        # Lookup similarity context at current depth (corr branch)
        sim_context = self.similarity_context.lookup_context(similarity_profile, inv_depth)

        # 只重计算无状态的卷积/GRU，不重做Lookup，也不读取另一分支的体缓存。
        if self.use_checkpoint and self.training:
            from torch.utils.checkpoint import checkpoint
            if arb_in is None and proposal_feat is None:
                return checkpoint(self._update, net, sim_context, dino_feat, gev_feat, inv_depth,
                                  no_upsample, use_reentrant=False)
            return checkpoint(self._update, net, sim_context, dino_feat, gev_feat, inv_depth,
                              no_upsample, arb_in, proposal_feat, use_reentrant=False)
        return self._update(net, sim_context, dino_feat, gev_feat, inv_depth, no_upsample, arb_in, proposal_feat)

    def _update(self, net, sim_context, dino_feat, gev_feat, inv_depth, no_upsample, arb_in=None, proposal_feat=None):
        """原MotionEncoder→ConvGRU→DepthHead/凸上采样权重；无BN及体缓存副作用。"""

        # Encode motion with all three signals
        motion_feat = self.encoder(sim_context, dino_feat, gev_feat, inv_depth, arb_in=arb_in)
        if proposal_feat is not None:
            motion_feat = torch.cat([motion_feat[:, :-1] + proposal_feat, motion_feat[:, -1:]], dim=1)

        # Combine DINO context and motion features
        inp = torch.cat([dino_feat, motion_feat], dim=1)

        # GRU update
        net = self.gru(net, inp)

        # Predict depth update
        delta_depth = self.depth_head(net)

        if no_upsample:
            return net, delta_depth, None

        mask = 0.25 * self.mask(net)
        return net, delta_depth, mask


class OmniDS(nn.Module):
    """双目CNN入口：左参考Context仅初始化一次，所有GRU迭代共用。

    use_yinyang=True只增加双网格匹配前端；两种模式共用原DA-V2 Context和GRU。
    两条路径都只初始化一次静态Context，不按当前深度刷新。
    原始四目OmniDS使用module/network.py，不在此类中执行。
    """

    def __init__(self, varargin=None, grid_package=None):  # 构造原CNN/DA-V2及GRU主干，可追加Yin-Yang匹配前端。
        super().__init__()
        opts = Edict()
        opts.use_rgb = False
        opts.base_channel = 32
        opts.num_downsample = 1
        opts.equi_h = 320
        opts.equi_w = 480
        opts.num_invdepth = 96
        opts.phi_deg = 45.0
        opts.num_heads = 4
        opts.num_points = 4
        opts.num_cross_attn_layers = 1
        opts.mixed_precision = False
        opts.fix_bn = False
        # DINO options
        opts.dino_model = 'dinov3_vits16'  # DINOv3 (patch 16)
        opts.freeze_dino = True
        opts.use_dino_sim = False
        # Similarity context options
        opts.num_depth_samples = 96  # Sparse sampling for similarity profile
        opts.sim_radius = 4
        opts.sim_levels = 4
        opts.similarity_type = 'correlation'
        # Distillation: build the lightweight student encoder (see --distilled)
        opts.use_student = False
        opts.use_group_variance = False
        opts.num_cams = 2
        opts.use_yinyang = False  # 在DA-V2/原GRU主干前增加双网格匹配前端。
        opts.use_geometry_refiner = True  # 设为False时跳过Geometry Refiner，直接用原始球面扫描特征构建代价体。
        opts.use_shallow_skip = False  # 设为True时给FeatureLayers增加浅层高频门控残差融合。
        opts.yinyang_reproj_mode = 'bilinear'
        opts.yinyang_bilateral_tau = 2.0
        opts.yinyang_overlap_mode = 'q_soft'
        opts.yinyang_disagree_delta = 3.0
        opts.yinyang_disagree_gamma = 0.8
        opts.yinyang_disagree_beta_max = 4.0
        opts.gru_iters = 12
        opts.yinyang_output = 'native'
        opts.gradient_checkpointing = False
        opts.use_dav2_geometry = False
        opts.dav2_input_mode = 'raw_fisheye'   # 'raw_fisheye' (legacy), 'yinyang_rot3' (Scheme I), or 'yinyang_a2' (Route A2)
        opts.dav2_chart_input_size = 336       # short side (multiple of 14) for Scheme I / Route A2 Yin/Yang charts
        opts.dav2_entropy_gate = False         # Scheme II v1 (legacy): 3-ch [H_1, H_z, H_4] gate
        opts.dav2_gev_guide = False            # M1: inject F_DA into 3D GEV excitation guide
        opts.gev_explicit_mask = False         # M1-v2: concat candidate_valid as 9th input ch to 3D GEV UNet
        opts.gev_init_disp = False             # M1: initialize GRU depth from calibrated GEV soft-argmin d_0
        opts.gev_soft_init = False             # M1-v2: H_1 + valid_ratio soft fallback toward valid-depth midpoint
        opts.gev_clean_init = False            # V5: pure GEV d0 init (disables gev_soft_init & d_safe reset)
        opts.gev_init_perturb_prob = 0.0       # M1-v2: train-only spatially coherent block init perturbation prob
        opts.gev_init_loss_weight = 0.0        # M1: auxiliary L_init supervision weight for GEV posterior
        opts.dav2_decoupled_fusion = False     # M2: semantic/geometric decoupled fusion with monotonic bounded gate
        opts.gru_entropy_arbitration = False   # M3: iterative [H_1, P(d_t)] stereo-vs-context modulation in MotionEncoder
        opts.yinyang_entropy_overlap = False   # M3: cross-branch calibrated H_1 term in Yin/Yang overlap routing
        opts.yinyang_bottleneck_couple = False # V5: 3D GEV 1/8-scale spherical bottleneck coupling
        opts.yinyang_closed_loop = False       # V5: Schwarz synchronized Yin-Yang loop + cross-chart proposal/state passing
        self.opts = argparse(opts, varargin)
        if self.opts.num_cams != 2:
            raise ValueError('CNN-only now uses stereo static context; use module.network.OmniDS for four cameras')
        if self.opts.num_cams == 2 and self.opts.num_invdepth != self.opts.num_depth_samples:
            raise ValueError('Stereo uses one complete candidate axis: num_invdepth == num_depth_samples')
        # CNN-ONLY: reject incompatible paths, including direct Python callers.
        if self.opts.use_dino_sim or self.opts.use_student:
            raise ValueError("CNN-only does not support use_dino_sim or the distilled student")
        self.opts.cnn_only = True
        # CNN feature extractor (for similarity/matching)
        self.encoder = FeatureLayers(
            self.opts.base_channel, 
            self.opts.use_rgb,
            getattr(self.opts, 'encoder_downsample_twice', False),
            use_shallow_skip=self.opts.use_shallow_skip,
        )
        
        # Compute downsampled ERP size
        factor = 2 ** self.opts.num_downsample
        self.erp_h = self.opts.equi_h // factor
        self.erp_w = self.opts.equi_w // factor
        
        cnn_dims = self.opts.base_channel
        dino_dims = self.opts.base_channel  # CNN-ONLY: legacy name for context channels.
        hidden_dim = self.opts.base_channel * 2
        
        # Similarity context module (CNN features → matching signal)
        self.similarity_context = SimilarityContext(
            num_depth_samples=self.opts.num_depth_samples,
            num_invdepth=self.opts.num_invdepth,
            embed_dims=cnn_dims,
            radius=self.opts.sim_radius,
            num_levels=self.opts.sim_levels,
            similarity_type=self.opts.similarity_type,
            # Spatial aggregation options
            use_spatial_aggregation=getattr(self.opts, 'use_spatial_aggregation', True),
            spatial_agg_type=getattr(self.opts, 'spatial_agg_type', 'conv'),
            spatial_hidden_dim=getattr(self.opts, 'spatial_hidden_dim', 32),
            spatial_num_layers=getattr(self.opts, 'spatial_num_layers', 2),
            num_cams=self.opts.num_cams,
        )
        sim_context_dims = self.similarity_context.output_dim
        
        # CNN-ONLY: reuse original heads; context=32, initial hidden=64 (base_channel=32).
        self.context_proj = Conv2D(dino_dims, dino_dims, 1, pad=0, relu=False)
        self.state_proj = Conv2D(dino_dims, hidden_dim, 1, pad=0, relu=False)
        
        # Independent GEV branch: 3D UNet (RegularizationNet3D) with guided
        # excitation over GWC + multi-view variance, exposed as a depth pyramid.
        self._gev_radius = getattr(self.opts, 'gev_radius', 4)
        self.gev_module = GEVModule(
            in_channels=cnn_dims,
            num_groups=getattr(self.opts, 'gev_num_groups', 8),
            reg_channels=getattr(self.opts, 'gev_reg_channels', (16, 32, 48)),
            num_pyramid_levels=getattr(self.opts, 'gev_num_pyramid_levels', 2),
            use_spatial_downsample=getattr(self.opts, 'gev_use_spatial_downsample', True),
            use_group_variance=self.opts.use_group_variance,
            use_explicit_mask=self.opts.gev_explicit_mask,
        )

        # Update block; similarity_context is passed in for per-iteration lookup
        self.update_block = UpdateBlock(
            sim_context_dims=sim_context_dims,
            dino_dims=dino_dims,
            gev_dims=self.gev_module.lookup_dim(radius=self._gev_radius),
            hidden_dim=hidden_dim,
            num_downsample=self.opts.num_downsample,
            similarity_context=self.similarity_context,
            use_entropy_arbitration=self.opts.gru_entropy_arbitration,
        )
        self.update_block.use_checkpoint = self.opts.gradient_checkpointing

        # Student encoder for DINO distillation. Built only when requested:
        # registering it unconditionally would add feature_student.* to
        # state_dict and break strict loading of checkpoints trained without
        # it, and would force the FoundationStereo import chain on every run.
        if self.opts.use_student:
            from module_cnn_only.network_student import FeatureStudent_mobilenetv2_deconv
            self.feature_student = FeatureStudent_mobilenetv2_deconv()
        else:
            self.feature_student = None

        # Register new parameters ONLY when enabled, after all baseline layers:
        # old state_dict keys and seeded baseline initialization remain intact.
        if self.opts.use_dav2_geometry:
            if (self.opts.num_cams != 2 or self.opts.base_channel != 32 or
                    not (self.opts.use_yinyang or self.opts.get('reference_grid') == 'left_fisheye')):
                raise ValueError('DA-V2 geometry requires stereo, base_channel=32 and reference_grid=left_fisheye')
            if self.opts.get('dav2_fusion_target', 'context') != 'context':
                raise ValueError('This model uses DA-V2 Context fusion, not the previous GEV Guide fusion')
            if self.opts.dav2_entropy_gate and self.opts.dav2_decoupled_fusion:
                raise ValueError('Cannot enable both legacy --dav2_entropy_gate and M2 --dav2_decoupled_fusion')
            self.opts.dav2_fusion_target = 'context'
            from module_cnn_only.dav2_geometry import (
                DAV2_INPUT_MODES, DAV2GeometryContext,
                GeometryContextFusion, EntropyGatedGeometryContextFusion,
                DAV2GEVGuideFusion, DecoupledEntropyGeometryFusion,
            )
            if self.opts.dav2_input_mode not in DAV2_INPUT_MODES:
                raise ValueError(f'Unknown dav2_input_mode: {self.opts.dav2_input_mode!r}; expected {DAV2_INPUT_MODES}')
            if self.opts.dav2_input_mode in ('yinyang_rot3', 'yinyang_a2') and not self.opts.use_yinyang:
                raise ValueError(f'dav2_input_mode={self.opts.dav2_input_mode} requires use_yinyang=True')
            self.dav2_geometry = DAV2GeometryContext(self.opts.dav2_model_repo, self.opts.dav2_checkpoint)
            if self.opts.dav2_decoupled_fusion:
                self.geometry_fusion = DecoupledEntropyGeometryFusion(channels=self.opts.base_channel)
            elif self.opts.dav2_entropy_gate:
                self.geometry_fusion = EntropyGatedGeometryContextFusion()
            else:
                self.geometry_fusion = GeometryContextFusion()
            if self.opts.dav2_gev_guide:
                self.gev_guide_fusion = DAV2GEVGuideFusion(channels=self.opts.base_channel)
            else:
                self.gev_guide_fusion = None
        else:
            if self.opts.dav2_gev_guide or self.opts.dav2_decoupled_fusion:
                raise ValueError('dav2_gev_guide and dav2_decoupled_fusion require use_dav2_geometry=True')
            self.gev_guide_fusion = None

        if self.opts.use_yinyang:
            self._init_yinyang(grid_package)
        self.init_branch_predictions = None
        self.init_branch_valid = None
        self.debug_outputs = {}

    def _init_yinyang(self, grid_package):  # 只增加几何匹配前端，Context/GEV/UpdateBlock仍用已训练主干。
        from module_cnn_only.cross_grid_warp import BidirectionalCrossGridWarp
        from module_cnn_only.geometry_aware_fusion import GeometryAwareFeatureFusion

        self.grid_package = grid_package
        axis = torch.tensor(grid_package.metadata['inverse_depth_candidates'], dtype=torch.float32)
        if len(axis) != self.opts.num_invdepth or self.opts.use_group_variance:
            raise ValueError('Yin-Yang uses the same D-axis as the baseline and fused GWC without variance')
        self.register_buffer('inverse_depth_candidates', axis)
        self.depth_chunk = self.opts.get('depth_chunk', 8)
        if self.opts.use_geometry_refiner:
            from module_cnn_only.geometry_refiner import GeometryAwareFeatureEnhancer
            self.enhancer = GeometryAwareFeatureEnhancer(self.opts.base_channel, depth_chunk=self.depth_chunk)
            self.enhancer.local_refiner.use_checkpoint = self.opts.gradient_checkpointing
        else:
            self.enhancer = None
        self.warp = BidirectionalCrossGridWarp(grid_package, self.depth_chunk)
        self.fusion = GeometryAwareFeatureFusion(self.gev_module.num_groups)
        self.fusion.use_checkpoint = self.opts.gradient_checkpointing
        if self.opts.get('training_geometry', False):
            from module_cnn_only.yinyang_training import YinYangTrainingGeometry
            self.training_geometry = YinYangTrainingGeometry(
                grid_package, 2**self.opts.num_downsample,
                reproj_mode=self.opts.yinyang_reproj_mode,
                bilateral_tau=self.opts.yinyang_bilateral_tau,
                overlap_mode=self.opts.yinyang_overlap_mode,
                disagree_delta=self.opts.yinyang_disagree_delta,
                disagree_gamma=self.opts.yinyang_disagree_gamma,
                disagree_beta_max=self.opts.yinyang_disagree_beta_max,
                use_entropy_overlap=self.opts.yinyang_entropy_overlap,
            )
        if self.opts.yinyang_overlap_mode == 'confidence_disagree':
            hidden_dim = self.opts.base_channel * 2
            self.confidence_head = nn.Sequential(
                nn.Conv2d(hidden_dim, self.opts.base_channel, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.opts.base_channel, 1, 1),
            )
            # 末层零初始化：冷启动退化为已离线验证的 Q / (1 + spread) 几何先验。
            nn.init.zeros_(self.confidence_head[-1].weight)
            nn.init.zeros_(self.confidence_head[-1].bias)
        else:
            self.confidence_head = None
        if self.opts.yinyang_bottleneck_couple:
            from module_cnn_only.similarity_context import SphericalBottleneckCoupler
            reg_ch = getattr(self.opts, 'gev_reg_channels', (16, 32, 48))
            self.bottleneck_coupler = SphericalBottleneckCoupler(channels=reg_ch[-1])
        else:
            self.bottleneck_coupler = None
        if self.opts.yinyang_closed_loop:
            prop_in_ch = self.gev_module.lookup_dim(radius=1) + 4  # [gev_prop(6), d_prop-d_self, has_partner, h1_self, h1_cross]
            self.cross_proposal_proj = CrossChartProposalProj(in_channels=prop_in_ch, out_channels=127)
            self.cross_state_gate = CrossChartStateGate(hidden_dim=self.opts.base_channel * 2)
        else:
            self.cross_proposal_proj = None
            self.cross_state_gate = None

    def load_baseline_weights(self, state_dict):  # 显式继承DA-V2主干权重，新增双网格模块保留自身初始化。
        state = {key.removeprefix('module.'): value for key, value in state_dict.items()}
        current = self.state_dict()
        added = ('enhancer.', 'warp.', 'fusion.', 'confidence_head.',
                 'training_geometry.spread_raw', 'training_geometry.ent_raw',
                 'encoder.shallow_proj.', 'encoder.shallow_gate.',
                 'gev_guide_fusion.', 'update_block.encoder.arbitration_head.',
                 'bottleneck_coupler.', 'cross_proposal_proj.', 'cross_state_gate.',
                 'inverse_depth_candidates')
        if self.opts.dav2_entropy_gate or self.opts.dav2_decoupled_fusion:
            added = added + ('geometry_fusion.',)
        shared = {key for key in current if not key.startswith(added)}
        unused = {'view_weight_head.0.weight', 'view_weight_head.0.bias',
                  'view_weight_head.2.weight', 'view_weight_head.2.bias'}
        if not self.opts.use_geometry_refiner:
            unused |= {k for k in state if k.startswith('enhancer.')}
        if self.opts.dav2_entropy_gate or self.opts.dav2_decoupled_fusion:
            unused |= {k for k in state if k.startswith('geometry_fusion.')}
        missing = shared - state.keys()
        unexpected = state.keys() - shared - unused
        if missing or unexpected:
            raise ValueError(f'Baseline architecture differs: missing={sorted(missing)}, unexpected={sorted(unexpected)}')
        # 只允许明确列出的旧闲置权重；其他键和所有Tensor Shape均严格校验。
        current.update({key: state[key] for key in shared})
        self.load_state_dict(current, strict=True)
        return dict(inherited_keys=len(shared), initialized_keys=sorted(current.keys()-shared),
                    removed_unused_keys=sorted(state.keys() & unused))

    def index_to_depth(self, indices, valid):
        """连续候选索引→(径向逆深度1/m,径向距离m)，无效像素均返回0。

        直接在几何包候选轴上线性插值，兼容实际96层的终点而不误用原192轴。
        第0层使用包中的有限EPS，对应远场近似，不能视作0米深度。
        """
        idx = indices.float().clamp(0, len(self.inverse_depth_candidates) - 1)
        low = idx.floor().long()
        high = (low + 1).clamp(max=len(self.inverse_depth_candidates) - 1)
        axis = self.inverse_depth_candidates.float()
        rho = axis[low] + (idx - low.float()) * (axis[high] - axis[low])
        radial = rho.reciprocal()
        return rho.masked_fill(~valid, 0.), radial.masked_fill(~valid, 0.)

    def _extract_dav2_branch(self, name, dav2_rgb, left_grid, image_size, cnn_size, left_valid, patch_feature=None):
        if self.opts.dav2_input_mode in ('yinyang_rot3', 'yinyang_a2'):
            rot_k = 3 if name == 'yang' else 0
            return self.dav2_geometry.extract_chart_geometry(
                dav2_rgb, left_grid, image_size, cnn_size,
                left_valid, chart_input_size=self.opts.dav2_chart_input_size, rot90_k=rot_k,
                clean_a2=(self.opts.dav2_input_mode == 'yinyang_a2'))
        return self.dav2_geometry(
            dav2_rgb, left_grid, image_size, cnn_size,
            left_valid, patch_feature=patch_feature)

    def _build_yinyang_volumes(self, features, yang_to_yin_quality, yin_to_yang_quality,
                               dav2_rgb=None, image_size=None, patch_feature=None):  # 双网格只准备匹配体和左Context，不在这里做最终深度预测。
        from experiments.local_spherical_grid.adaptive_local_grid_v1 import sweep_patch, sample_reference
        from module_cnn_only.similarity_context import groupwise_correlation_volume

        branches, costs, masks = {}, {}, {}
        for name in ('yin', 'yang'):
            patch = self.training_geometry.patch(name) if hasattr(self, 'training_geometry') else getattr(self.grid_package, name)
            left, right, mask = sweep_patch(features, patch, self.depth_chunk)
            if self.enhancer is not None:
                left, right = self.enhancer(left, right, patch.rays_ref, mask, patch.padding_valid)
            else:
                left = left.masked_fill(~mask, 0.)
                right = right.masked_fill(~mask, 0.)
            # 原Similarity接口使用[B,C,H,W,D]；代价融合接口使用[B,G,D,H,W]。
            ref, target = [v.permute(0, 1, 3, 4, 2) for v in (left, right)]
            lg = torch.as_tensor(patch.left_grid, device=left.device, dtype=torch.float32)
            rg = torch.as_tensor(patch.right_grid, device=left.device, dtype=torch.float32).permute(1, 2, 0, 3)
            grids = [lg[:, :, None].expand(-1, -1, self.opts.num_invdepth, -1), rg]
            profile = self.similarity_context.build_profile(grids=grids, spherical_volumes=[ref, target], valid_mask=mask)
            costs[name] = groupwise_correlation_volume(ref, target, self.gev_module.num_groups).permute(0, 1, 4, 2, 3).contiguous()
            masks[name] = mask
            context, left_valid = sample_reference(features[0], patch)
            branches[name] = dict(profile=profile, profile_valid=mask, context=context, left_valid=left_valid,
                                  left_grid=lg, guide=left.mean(dim=2))

        if yang_to_yin_quality is None:
            batch = features[0].shape[0]
            yang_to_yin_quality = self.training_geometry.cross_quality('yin', batch, self.opts.num_invdepth)
            yin_to_yang_quality = self.training_geometry.cross_quality('yang', batch, self.opts.num_invdepth)
        warped = self.warp(costs['yin'], costs['yang'], masks['yin'], masks['yang'])
        fused = self.fusion.forward_bidirectional(costs['yin'], costs['yang'], masks['yin'], masks['yang'],
                                                 warped, yang_to_yin_quality, yin_to_yang_quality)
        valids, guides = {}, {}
        for name, branch in branches.items():
            valid = fused[name+'_valid'] & branch['left_valid'].unsqueeze(2)
            guide = branch.pop('guide')
            if self.gev_guide_fusion is not None and dav2_rgb is not None:
                # M1: Extract F_DA before GEV 3D UNet (reused in Stage 3; zero extra ViT passes).
                geometry = self._extract_dav2_branch(
                    name, dav2_rgb, branch['left_grid'], image_size, features[0].shape[-2:],
                    branch['left_valid'], patch_feature=patch_feature)
                guide = self.gev_guide_fusion(guide, geometry, branch['left_valid'])
                branch['dav2_geometry'] = geometry
            valids[name] = valid
            guides[name] = guide

        if self.bottleneck_coupler is not None:
            enc = {n: self.gev_module.encode_bottleneck(fused['fused_' + n], guides[n], valids[n])
                   for n in ('yin', 'yang')}
            w3d = self.warp.warp_3d_bottleneck(enc['yin'][2], enc['yang'][2])
            s2_coupled = {
                'yin': self.bottleneck_coupler(enc['yin'][2], w3d['yang_to_yin'], w3d['yang_to_yin_valid']),
                'yang': self.bottleneck_coupler(enc['yang'][2], w3d['yin_to_yang'], w3d['yin_to_yang_valid']),
            }
            for name in ('yin', 'yang'):
                self.gev_module.decode_bottleneck(enc[name][0], enc[name][1], s2_coupled[name], valids[name])
                branches[name].update(
                    candidate_valid=valids[name], gev_pyramid=self.gev_module._gev_pyramid,
                    gev_valid=self.gev_module._valid_pyramid, fusion_weights=fused[name + '_weights'],
                )
        else:
            for name, branch in branches.items():
                self.gev_module.build_from_cost_volume(fused['fused_' + name], guides[name], valids[name])
                # 两套缓存仅保存Tensor引用，共用同一GEV权重，不能让Yang覆盖Yin的查询体。
                branch.update(candidate_valid=valids[name], gev_pyramid=self.gev_module._gev_pyramid,
                              gev_valid=self.gev_module._valid_pyramid, fusion_weights=fused[name + '_weights'])
        return branches

    def _build_single_volume(self, features, grids, valid_mask, left_valid_mask):  # 原DA-V2双目前端，计算保持不变。
        # 球面扫描前，整理特征和采样坐标，并确定哪些候选点、哪些像素可以参与后续计算。
        batch = features[0].shape[0]
        grids = [torch.as_tensor(g, device=features[0].device, dtype=torch.float32) for g in grids]
        valid_mask = valid_mask.to(features[0].device)
        for grid in grids:
            visible = (torch.isfinite(grid).all(-1) & (grid.abs() <= 1).all(-1)).permute(2, 0, 1)
            valid_mask = valid_mask & visible[None, None]
        grids = [torch.where(torch.isfinite(g), g, 2.) for g in grids]
        left_grid = grids[0][:, :, 0]
        left_valid = (left_grid.abs() <= 1).all(-1)[None, None].expand(batch, -1, -1, -1)
        if left_valid_mask is not None:
            left_valid = left_valid & left_valid_mask.to(left_valid.device)
            valid_mask = valid_mask & left_valid.unsqueeze(2)
        volumes = spherical_sweep(features, grids)
        profile, ref, target, camera_volumes = self.similarity_context.build_profile(
            grids=grids, spherical_volumes=volumes, return_volumes=True, valid_mask=valid_mask,
            use_triton=self.opts.get('use_triton', False))
        self.gev_module.build(ref, target, camera_volumes, valid_mask=valid_mask,
                              use_triton=self.opts.get('use_triton', False))
        grid = left_grid[None].expand(batch, -1, -1, -1)
        context = F.grid_sample(features[0], grid.to(features[0].dtype), padding_mode='zeros', align_corners=True)
        context = context.masked_fill(~left_valid, 0.)
        return dict(left=dict(profile=profile, profile_valid=valid_mask, context=context, left_valid=left_valid,
                              left_grid=left_grid, candidate_valid=valid_mask,
                              gev_pyramid=self.gev_module._gev_pyramid, gev_valid=self.gev_module._valid_pyramid))

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    
    def upsample_depth(self, depth, mask, valid_pixels=None):  # 共用凸上采样：用3×3邻域恢复空间尺寸，不放大候选索引值。
        """Upsample depth using convex combination."""
        B, C, H, W = depth.shape
        factor = 2 ** self.opts.num_downsample
        mask = mask.view(B, 1, 9, factor, factor, H, W)
        
        if self.opts.num_cams == 2:
            # Stereo: indices remain in [0,D-1]; only the spatial grid is upsampled.
            up_depth = F.unfold(depth, [3, 3], padding=1)
            # Exclude missing neighbours and padded borders from the convex combination.
            # This also preserves a constant index field at the image boundary.
            support = torch.ones_like(depth) if valid_pixels is None else valid_pixels.to(depth.dtype)
            support = F.unfold(support, [3, 3], padding=1).view(B, 1, 9, 1, 1, H, W)
            mask = mask.masked_fill(support == 0, torch.finfo(mask.dtype).min)
            mask = torch.softmax(mask, dim=2) * support
        else:
            mask = torch.softmax(mask, dim=2)
            up_depth = F.unfold(factor * depth, [3, 3], padding=1)
        up_depth = up_depth.view(B, C, 9, 1, 1, H, W)
        
        up_depth = torch.sum(mask * up_depth, dim=2)
        up_depth = up_depth.permute(0, 1, 4, 2, 5, 3)
        return up_depth.reshape(B, C, factor * H, factor * W)
    


    def forward(self, imgs, grids=None, iters=None, test_mode=False, ocams=None, distilled=False,
                valid_mask=None, left_valid_mask=None, dav2_rgb=None,
                yang_to_yin_quality=None, yin_to_yang_quality=None):  # 匹配前端之后统一执行DA-V2融合、原Context/State投影和原GRU。
        """双网格只改变前端映射和代价融合，后半部分沿用DA-V2 Baseline。

        dav2_rgb为真实左RGB的官方预处理结果。Yin/Yang返回各自原生网格的
        2倍空间预测；索引单位始终[0,D-1]。单网格训练/推理接口不变。
        """
        iters = self.opts.gru_iters if iters is None else iters
        device_type = imgs[0].device.type
        enabled = self.opts.mixed_precision or torch.is_autocast_enabled(device_type)
        with torch.autocast(device_type=device_type, enabled=enabled):
            features = self.encoder(imgs)
            if not self.opts.mixed_precision and not torch.is_autocast_enabled(device_type):
                features = [feature.float() for feature in features]
            patch_feature = None
            if (self.opts.use_dav2_geometry and self.opts.use_yinyang
                    and self.opts.dav2_input_mode == 'raw_fisheye'):
                patch_feature = self.dav2_geometry.extract_features(dav2_rgb)
            # 这里仅准备前端数据；两种模式都继续执行下面同一套DA-V2/GRU主干。
            if self.opts.use_yinyang:
                branches = self._build_yinyang_volumes(
                    features, yang_to_yin_quality, yin_to_yang_quality,
                    dav2_rgb=dav2_rgb, image_size=imgs[0].shape[-2:], patch_feature=patch_feature)
            else:
                branches = self._build_single_volume(features, grids, valid_mask, left_valid_mask)

            need_gev_posterior = (
                self.opts.gev_init_disp
                or self.opts.gev_init_loss_weight > 0
                or self.opts.dav2_decoupled_fusion
                or self.opts.gru_entropy_arbitration
                or self.opts.yinyang_entropy_overlap
            )
            if need_gev_posterior:
                from module_cnn_only.dav2_geometry import compute_gev_posterior, sample_posterior_at_depth

            result = {}
            self.debug_outputs = {}
            states = {}
            for name, branch in branches.items():
                cnn_context = branch['context']
                left_valid = branch['left_valid']
                candidate_valid = branch['candidate_valid']
                pixels = candidate_valid.any(dim=2)
                gate_stats = None
                probs, d0, h1 = (None, None, None)
                if need_gev_posterior:
                    probs, d0, h1 = compute_gev_posterior(branch['gev_pyramid'][0], candidate_valid)

                if self.opts.use_dav2_geometry:
                    geometry = branch.pop('dav2_geometry', None)
                    if geometry is None:
                        geometry = self._extract_dav2_branch(
                            name, dav2_rgb, branch['left_grid'], imgs[0].shape[-2:], features[0].shape[-2:],
                            left_valid, patch_feature=patch_feature)
                    if self.opts.dav2_decoupled_fusion:
                        cnn_context = self.geometry_fusion(cnn_context, geometry, left_valid, h1)
                        gate_stats = dict(self.geometry_fusion.last_gate_stats)
                    elif self.opts.dav2_entropy_gate:
                        from module_cnn_only.dav2_geometry import compute_gev_uncertainty
                        u_gev = compute_gev_uncertainty(branch['gev_pyramid'][0], candidate_valid)
                        cnn_context = self.geometry_fusion(cnn_context, geometry, left_valid, u_gev)
                        gate_stats = dict(self.geometry_fusion.last_gate_stats)
                    else:
                        cnn_context = self.geometry_fusion(cnn_context, geometry, left_valid)

                # 恢复已训练的两路投影：同一增强Context同时初始化Context和Hidden。
                context = torch.relu(self.context_proj(cnn_context)).masked_fill(~left_valid, 0.)
                net = torch.tanh(self.state_proj(cnn_context)).masked_fill(~left_valid, 0.)
                if self.opts.gev_init_disp and d0 is not None:
                    initial = d0.detach().clamp(0, self.opts.num_invdepth - 1).to(features[0].dtype)
                    use_soft = self.opts.gev_soft_init and (not self.opts.gev_clean_init)
                    if use_soft or (self.training and self.opts.gev_init_perturb_prob > 0):
                        with torch.no_grad():
                            vm_f = candidate_valid.float()  # [B, 1, D, H, W]
                            vcnt = vm_f.sum(dim=2).clamp_min(1.0)  # [B, 1, H, W]
                            d_ax = torch.arange(
                                self.opts.num_invdepth, device=initial.device, dtype=torch.float32
                            ).view(1, 1, -1, 1, 1)
                            d_safe = ((d_ax * vm_f).sum(dim=2) / vcnt).clamp(0.0, float(self.opts.num_invdepth - 1))
                            if use_soft and h1 is not None:
                                valid_ratio = (vm_f.sum(dim=2) / float(self.opts.num_invdepth)).clamp(0.0, 1.0)
                                lam_ent = torch.sigmoid(12.0 * (h1.detach().float() - 0.42))
                                lam_trunc = ((0.75 - valid_ratio) / 0.50).clamp(0.0, 0.70)
                                lam = torch.maximum(lam_ent, lam_trunc).clamp(0.0, 0.90)
                                initial = ((1.0 - lam) * initial.float() + lam * d_safe).to(features[0].dtype)
                            if self.training and self.opts.gev_init_perturb_prob > 0:
                                # Spatially coherent ~8x8 block perturbation so ConvGRU retains
                                # long-range escape via the existing 4-level SimilarityContext (+-32).
                                B_, _, H_, W_ = initial.shape
                                bh, bw = max(1, (H_ + 7) // 8), max(1, (W_ + 7) // 8)
                                blk_mask = F.interpolate(
                                    (torch.rand((B_, 1, bh, bw), device=initial.device) < self.opts.gev_init_perturb_prob).float(),
                                    size=(H_, W_), mode='nearest'
                                ) > 0.5
                                if blk_mask.any():
                                    sign = torch.where(
                                        torch.rand((B_, 1, bh, bw), device=initial.device) < 0.5, -1.0, 1.0
                                    )
                                    mag = 6.0 + 18.0 * torch.rand((B_, 1, bh, bw), device=initial.device)
                                    delta_blk = F.interpolate(sign * mag, size=(H_, W_), mode='nearest')
                                    shifted = (initial.float() + delta_blk).clamp(0.0, float(self.opts.num_invdepth - 1))
                                    if self.opts.gev_clean_init:
                                        perturbed = shifted.to(features[0].dtype)
                                    else:
                                        is_reset = F.interpolate(
                                            (torch.rand((B_, 1, bh, bw), device=initial.device) < 0.5).float(),
                                            size=(H_, W_), mode='nearest'
                                        ) > 0.5
                                        perturbed = torch.where(is_reset, d_safe, shifted).to(features[0].dtype)
                                    initial = torch.where(blk_mask, perturbed, initial)
                    initial = initial.masked_fill(~pixels, 0.)
                else:
                    initial = torch.full((imgs[0].shape[0], 1, *context.shape[-2:]), self.opts.num_invdepth / 2,
                                         device=context.device, dtype=features[0].dtype)
                states[name] = dict(
                    branch=branch, context=context, net=net, initial=initial, current=initial,
                    pixels=pixels, candidate_valid=candidate_valid, probs=probs, d0=d0, h1=h1,
                    gate_stats=gate_stats, predictions=[], native_predictions=[],
                    conf_logits=[] if (self.opts.use_yinyang and self.confidence_head is not None) else None,
                    output_valid=None,
                )

            if self.opts.use_yinyang and self.opts.yinyang_closed_loop and ('yin' in states and 'yang' in states):
                # Synchronized Schwarz Alternating Loop across Yin and Yang
                h1_warped = self.warp.warp_2d(
                    states['yin']['h1'] if states['yin']['h1'] is not None else torch.zeros_like(states['yin']['current']),
                    states['yang']['h1'] if states['yang']['h1'] is not None else torch.zeros_like(states['yang']['current']),
                )
                for itr in range(iters):
                    d_warped = self.warp.warp_2d(states['yin']['current'].detach(), states['yang']['current'].detach())
                    net_warped = None
                    if itr in (3, 6, 9):
                        net_warped = self.warp.warp_2d(states['yin']['net'], states['yang']['net'])

                    for name in ('yin', 'yang'):
                        st = states[name]
                        partner = 'yang' if name == 'yin' else 'yin'
                        w_key = f'{partner}_to_{name}'
                        d_prop = d_warped[w_key]
                        has_p = d_warped[w_key + '_valid'] & st['pixels']
                        h1_self = st['h1'] if st['h1'] is not None else torch.zeros_like(st['current'])
                        h1_cross = h1_warped[w_key]

                        if net_warped is not None:
                            q_cross = self.training_geometry.cross_quality(name, st['net'].shape[0], 1).squeeze(2).to(st['net'].dtype)
                            st['net'] = self.cross_state_gate(
                                st['net'], net_warped[w_key], d_prop - st['current'].detach(),
                                h1_self.to(st['net'].dtype), h1_cross.to(st['net'].dtype),
                                q_cross, has_p,
                            ).masked_fill(~st['pixels'], 0.)

                        self.gev_module._gev_pyramid = st['branch']['gev_pyramid']
                        self.gev_module._valid_pyramid = st['branch']['gev_valid']
                        self.similarity_context._candidate_valid = st['branch']['profile_valid']

                        cur = st['current'].detach()
                        gev_feature = self.gev_module.lookup(cur, radius=self._gev_radius)
                        gev_prop = self.gev_module.lookup(d_prop.clamp(0, self.opts.num_invdepth - 1), radius=1)
                        prop_in = torch.cat([
                            gev_prop, (d_prop - cur).clamp(-20.0, 20.0) / 10.0,
                            has_p.to(cur.dtype), h1_self.to(cur.dtype), h1_cross.to(cur.dtype),
                        ], dim=1)
                        prop_feat = self.cross_proposal_proj(prop_in, has_p)

                        arb_in = None
                        if self.opts.gru_entropy_arbitration and st['probs'] is not None and st['h1'] is not None:
                            p_cur = sample_posterior_at_depth(st['probs'], cur, st['pixels'])
                            arb_in = torch.cat([st['h1'], p_cur], dim=1)

                        net, delta, up_mask = self.update_block(
                            st['net'], st['branch']['profile'], st['context'], gev_feature, cur,
                            no_upsample=test_mode and itr < iters - 1, arb_in=arb_in, proposal_feat=prop_feat,
                        )
                        cur_next = (cur + delta).clamp(0, self.opts.num_invdepth - 1).masked_fill(~st['pixels'], 0.)
                        st['current'] = cur_next
                        st['net'] = net.masked_fill(~st['pixels'], 0.)
                        st['native_predictions'].append(cur_next)
                        if up_mask is not None:
                            pred = self.upsample_depth(cur_next, up_mask, st['pixels']).clamp(0, self.opts.num_invdepth - 1)
                            ov = F.interpolate(st['pixels'].float(), scale_factor=2 ** self.opts.num_downsample, mode='nearest').bool()
                            st['output_valid'] = ov
                            st['predictions'].append(pred.masked_fill(~ov, 0.))
                            if st['conf_logits'] is not None:
                                cn = self.confidence_head(st['net']).masked_fill(~st['pixels'], 0.)
                                cu = F.interpolate(cn, scale_factor=2 ** self.opts.num_downsample, mode='nearest')
                                st['conf_logits'].append(cu.masked_fill(~ov, 0.))
            else:
                for name, st in states.items():
                    self.gev_module._gev_pyramid = st['branch']['gev_pyramid']
                    self.gev_module._valid_pyramid = st['branch']['gev_valid']
                    self.similarity_context._candidate_valid = st['branch']['profile_valid']
                    for itr in range(iters):
                        cur = st['current'].detach()
                        gev_feature = self.gev_module.lookup(cur, radius=self._gev_radius)
                        arb_in = None
                        if self.opts.gru_entropy_arbitration and st['probs'] is not None and st['h1'] is not None:
                            p_cur = sample_posterior_at_depth(st['probs'], cur, st['pixels'])
                            arb_in = torch.cat([st['h1'], p_cur], dim=1)
                        net, delta, up_mask = self.update_block(
                            st['net'], st['branch']['profile'], st['context'], gev_feature, cur,
                            no_upsample=test_mode and itr < iters - 1, arb_in=arb_in,
                        )
                        cur_next = (cur + delta).clamp(0, self.opts.num_invdepth - 1).masked_fill(~st['pixels'], 0.)
                        st['current'] = cur_next
                        st['net'] = net.masked_fill(~st['pixels'], 0.)
                        st['native_predictions'].append(cur_next)
                        if up_mask is not None:
                            pred = self.upsample_depth(cur_next, up_mask, st['pixels']).clamp(0, self.opts.num_invdepth - 1)
                            ov = F.interpolate(st['pixels'].float(), scale_factor=2 ** self.opts.num_downsample, mode='nearest').bool()
                            st['output_valid'] = ov
                            st['predictions'].append(pred.masked_fill(~ov, 0.))
                            if st['conf_logits'] is not None:
                                cn = self.confidence_head(st['net']).masked_fill(~st['pixels'], 0.)
                                cu = F.interpolate(cn, scale_factor=2 ** self.opts.num_downsample, mode='nearest')
                                st['conf_logits'].append(cu.masked_fill(~ov, 0.))

            for name, st in states.items():
                branch = st['branch']
                pixels = st['pixels']
                output_valid = st['output_valid']
                predictions = st['predictions']
                native_predictions = st['native_predictions']
                conf_logits = st['conf_logits']
                d0, h1, initial = st['d0'], st['h1'], st['initial']
                gate_stats = st['gate_stats']
                row = dict(predictions=predictions, native_predictions=native_predictions,
                           init_depth_idx=initial.masked_fill(~pixels, 0.), final_depth_idx=predictions[-1],
                           valid=output_valid, native_valid=pixels, candidate_valid=st['candidate_valid'],
                           gev_volume=branch['gev_pyramid'][0])
                if d0 is not None and self.opts.gev_init_loss_weight > 0 and not test_mode:
                    d0_2x = F.interpolate(d0, scale_factor=2**self.opts.num_downsample, mode='bilinear', align_corners=False)
                    row['init_pred_2x'] = d0_2x.masked_fill(~output_valid, 0.)
                if h1 is not None and self.opts.yinyang_entropy_overlap:
                    h1_2x = F.interpolate(h1, scale_factor=2**self.opts.num_downsample, mode='bilinear', align_corners=False)
                    row['entropy_map'] = h1_2x.masked_fill(~output_valid, 1.0)
                if conf_logits is not None:
                    row['conf_logits'] = conf_logits
                if self.opts.use_yinyang:
                    row['inverse_depth'], row['radial_depth'] = self.index_to_depth(row['final_depth_idx'], output_valid)
                    row['fusion_weights'] = branch['fusion_weights']
                result[name] = row
                self.debug_outputs[name] = dict(context=list(st['context'].shape), hidden=list(st['net'].shape),
                                                gev=list(branch['gev_pyramid'][0].shape), prediction=list(predictions[-1].shape))
                if gate_stats is not None:
                    if self.gev_guide_fusion is not None:
                        gate_stats['beta_gev'] = round(float(self.gev_guide_fusion.beta.detach()), 4)
                    if hasattr(self, 'training_geometry') and getattr(self.training_geometry, 'use_entropy_overlap', False):
                        gate_stats['w_ent'] = round(float(F.softplus(self.training_geometry.ent_raw.detach())), 4)
                    self.debug_outputs[name]['dav2_gate'] = gate_stats

        self.gev_module.clear_cache()
        self.similarity_context._candidate_valid = None
        if self.opts.use_yinyang and self.opts.yinyang_output == 'left_fisheye':
            if test_mode:
                predictions, self.output_valid = self.training_geometry.project(result)
                self.branch_predictions = None
                self.branch_valid = None
                self.init_branch_predictions = None
                self.init_branch_valid = None
                return predictions[-1]
            predictions, self.output_valid, self.branch_predictions, self.branch_valid = self.training_geometry.project(
                result, return_branches=True
            )
            if self.opts.gev_init_loss_weight > 0:
                self.init_branch_predictions, self.init_branch_valid = self.training_geometry.project_init(result)
            else:
                self.init_branch_predictions = None
                self.init_branch_valid = None
            return predictions
        if self.opts.use_yinyang:
            return {name: row['final_depth_idx'] for name, row in result.items()} if test_mode else result
        return result['left']['final_depth_idx'] if test_mode else result['left']['predictions']
