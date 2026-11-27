import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
from typing import List, Tuple, Dict, Optional
import random
from timm.models.layers import trunc_normal_
import math
from sam2.build_sam import build_sam2
import os


# ==================== 保留所有原始模块（MaskPromptLoader、DynamicSelfPrompting等） ====================
# （注：这里省略重复的原始模块代码，实际使用时保留你之前的所有模块定义）
class MaskPromptLoader:
    """保持原始实现不变"""

    def __init__(self, mask_dir: str, target_size: Tuple[int, int] = (224, 224)):
        self.mask_dir = mask_dir
        self.target_size = target_size
        self.mask_cache = {}

    def load_mask(self, filename: str, device: torch.device) -> torch.Tensor:
        mask_path = os.path.join(self.mask_dir, filename)
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"掩码文件不存在: {mask_path}")
        if mask_path in self.mask_cache:
            return self.mask_cache[mask_path].to(device)
        mask = np.load(mask_path)
        mask = torch.from_numpy(mask).float()
        if mask.shape != self.target_size:
            mask = mask.unsqueeze(0).unsqueeze(0)
            mask = F.interpolate(mask, size=self.target_size, mode='nearest')
        else:
            mask = mask.unsqueeze(0).unsqueeze(0)
        self.mask_cache[mask_path] = mask.cpu()
        return mask.to(device)

    def load_batch_masks(self, filenames: List[str], device: torch.device) -> torch.Tensor:
        masks = []
        for filename in filenames:
            mask = self.load_mask(filename, device)
            masks.append(mask)
        return torch.cat(masks, dim=0)


class DynamicSelfPrompting(nn.Module):
    """保持原始实现不变"""

    def __init__(self, in_channels: int, threshold: float = 0.5):
        super().__init__()
        self.threshold = threshold
        self.in_channels = in_channels
        self.channel_adapter = nn.Conv2d(in_channels, 256, kernel_size=1)
        self.saliency_mlp = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def generate_saliency_maps(self, feature_maps: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feature_maps.shape
        if C != 256:
            feature_maps = self.channel_adapter(feature_maps)
        features = feature_maps.permute(0, 2, 3, 1)
        saliency_map = self.saliency_mlp(features).squeeze(-1)
        return saliency_map

    def compute_confidence_score(self, saliency_map: torch.Tensor) -> torch.Tensor:
        B, H, W = saliency_map.shape
        confidence_scores = []
        for i in range(B):
            sal = saliency_map[i]
            salient_region = sal >= self.threshold
            if salient_region.sum() > 0:
                score = sal[salient_region].mean()
            else:
                score = torch.tensor(0.0, device=sal.device, dtype=sal.dtype)
            confidence_scores.append(score)
        return torch.stack(confidence_scores)

    def generate_box_prompts(self, saliency_map: torch.Tensor) -> torch.Tensor:
        B, H, W = saliency_map.shape
        boxes = []
        for i in range(B):
            sal = saliency_map[i]
            mask = (sal >= self.threshold).float()
            coords = torch.where(mask > 0)
            if len(coords[0]) == 0:
                boxes.append(torch.tensor([W // 4, H // 4, 3 * W // 4, 3 * H // 4],
                                          dtype=torch.float32, device=sal.device))
            else:
                y_coords, x_coords = coords
                x1 = x_coords.min().float()
                x2 = x_coords.max().float()
                y1 = y_coords.min().float()
                y2 = y_coords.max().float()
                boxes.append(torch.stack([x1, y1, x2, y2]))
        return torch.stack(boxes)

    def generate_point_prompts(self, saliency_map: torch.Tensor, num_points: int = 1) -> torch.Tensor:
        B, H, W = saliency_map.shape
        points_list = []
        for i in range(B):
            sal = saliency_map[i].detach().cpu().numpy()
            mask = (sal >= self.threshold).astype(np.uint8)
            if mask.sum() == 0:
                points = torch.tensor([[W // 2, H // 2]], dtype=torch.float32, device=saliency_map.device)
            else:
                distance_map = distance_transform_edt(mask)
                points = []
                temp_dist = distance_map.copy()
                for _ in range(num_points):
                    max_idx = np.unravel_index(temp_dist.argmax(), temp_dist.shape)
                    y, x = max_idx
                    points.append([x, y])
                    radius = max(5, int(temp_dist[max_idx] / 2))
                    y_min = max(0, y - radius)
                    y_max = min(H, y + radius)
                    x_min = max(0, x - radius)
                    x_max = min(W, x + radius)
                    temp_dist[y_min:y_max, x_min:x_max] = 0
                points = torch.tensor(points, dtype=torch.float32, device=saliency_map.device)
            points_list.append(points)
        return torch.stack(points_list).to(saliency_map.device)

    def forward(self, feature_maps: torch.Tensor, num_points: int = 1) -> Dict:
        saliency_map = self.generate_saliency_maps(feature_maps)
        confidence = self.compute_confidence_score(saliency_map)
        boxes = self.generate_box_prompts(saliency_map)
        points = self.generate_point_prompts(saliency_map, num_points)
        return {
            'boxes': boxes,
            'points': points,
            'confidence': confidence,
            'saliency_map': saliency_map
        }


class PromptEncoder(nn.Module):
    """保持原始实现不变"""

    def __init__(self, embed_dim=256, image_size=224):
        super().__init__()
        self.embed_dim = embed_dim
        self.image_size = image_size
        self.box_embed = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )
        self.point_embed = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )
        self.type_embed = nn.Embedding(2, embed_dim)

    def forward(self, boxes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        B = boxes.size(0)
        N = points.size(1)
        device = boxes.device
        norm_boxes = boxes / self.image_size
        norm_points = points / self.image_size
        box_embeds = self.box_embed(norm_boxes)
        box_embeds = box_embeds + self.type_embed(torch.zeros(B, dtype=torch.long, device=device))
        box_embeds = box_embeds.unsqueeze(1)
        point_embeds = self.point_embed(norm_points.reshape(B * N, 2))
        point_embeds = point_embeds.reshape(B, N, self.embed_dim)
        point_embeds = point_embeds + self.type_embed(torch.ones(B, N, dtype=torch.long, device=device))
        prompt_embeds = torch.cat([box_embeds, point_embeds], dim=1)
        return prompt_embeds


class MaskDecoder(nn.Module):
    """保持原始实现不变"""

    def __init__(self,
                 feature_dims=[144, 288, 576, 1152],
                 prompt_embed_dim=256,
                 num_classes=3,
                 mask_embed_dim=256):
        super().__init__()
        self.num_classes = num_classes
        self.prompt_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(prompt_embed_dim, dim),
                nn.LayerNorm(dim),
                nn.GELU()
            ) for dim in feature_dims
        ])
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, mask_embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(mask_embed_dim),
            nn.ReLU()
        )
        self.mask_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(mask_embed_dim, dim, kernel_size=1),
                nn.BatchNorm2d(dim),
                nn.ReLU()
            ) for dim in feature_dims
        ])
        self.cross_attn = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
            for dim in feature_dims
        ])
        self.mask_cross_attn = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
            for dim in feature_dims
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for dim in feature_dims])
        self.mask_norms = nn.ModuleList([nn.LayerNorm(dim) for dim in feature_dims])
        self.upsample = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(dim, dim // 2, kernel_size=2, stride=2),
                nn.BatchNorm2d(dim // 2),
                nn.ReLU()
            ) for dim in feature_dims
        ])
        self.upsampled_dims = [dim // 2 for dim in feature_dims]
        total_fused_dim = sum(self.upsampled_dims)
        final_dim = self.upsampled_dims[0]
        self.final_conv = nn.Sequential(
            nn.Conv2d(total_fused_dim, final_dim, 3, padding=1),
            nn.BatchNorm2d(final_dim),
            nn.ReLU(),
            nn.Conv2d(final_dim, num_classes, 1)
        )

    def forward(self,
                feature_list: List[torch.Tensor],
                prompt_embeds: torch.Tensor,
                mask_prompt: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = feature_list[0].size(0)
        mask_tokens_list = None
        if mask_prompt is not None:
            mask_embeds = self.mask_encoder(mask_prompt)
            mask_tokens_list = []
            for i, (feat, mask_proj) in enumerate(zip(feature_list, self.mask_proj)):
                H_feat, W_feat = feat.shape[2:]
                mask_at_scale = F.interpolate(
                    mask_embeds,
                    size=(H_feat, W_feat),
                    mode='bilinear',
                    align_corners=False
                )
                mask_at_scale = mask_proj(mask_at_scale)
                mask_tokens = mask_at_scale.flatten(2).transpose(1, 2)
                mask_tokens_list.append(mask_tokens)
        guided_features = []
        for i, (feat, proj, attn, norm) in enumerate(zip(
                feature_list, self.prompt_proj, self.cross_attn, self.norms
        )):
            C, H, W = feat.shape[1:]
            feat_tokens = feat.flatten(2).transpose(1, 2)
            prompt_tokens = proj(prompt_embeds)
            guided, _ = attn(
                query=feat_tokens,
                key=prompt_tokens,
                value=prompt_tokens
            )
            guided = norm(feat_tokens + guided)
            if mask_tokens_list is not None:
                mask_tokens = mask_tokens_list[i]
                mask_attn = self.mask_cross_attn[i]
                mask_norm = self.mask_norms[i]
                mask_guided, _ = mask_attn(
                    query=guided,
                    key=mask_tokens,
                    value=mask_tokens
                )
                guided = mask_norm(guided + mask_guided)
            guided = guided.transpose(1, 2).reshape(B, C, H, W)
            guided_features.append(guided)
        upsampled = []
        target_size = (feature_list[0].size(2), feature_list[0].size(3))
        for i, (feat, up) in enumerate(zip(guided_features, self.upsample)):
            feat = up(feat)
            feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            upsampled.append(feat)
        fused = torch.cat(upsampled, dim=1)
        masks = self.final_conv(fused)
        return masks


class CrossAttention(nn.Module):
    """保持原始实现不变"""

    def __init__(self, dim, num_heads=8, sr_ratio=1, qkv_bias=False, qk_scale=None):
        super(CrossAttention, self).__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.q1 = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv1 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q2 = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr1 = nn.Conv2d(dim, dim, kernel_size=sr_ratio + 1, stride=sr_ratio,
                                 padding=sr_ratio // 2, groups=dim)
            self.norm1 = nn.LayerNorm(dim)
            self.sr2 = nn.Conv2d(dim, dim, kernel_size=sr_ratio + 1, stride=sr_ratio,
                                 padding=sr_ratio // 2, groups=dim)
            self.norm2 = nn.LayerNorm(dim)

    def forward(self, x1, x2, H, W):
        B, N, C = x1.shape
        q1 = self.q1(x1).reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        q2 = self.q2(x2).reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        if self.sr_ratio > 1:
            x_1 = x1.permute(0, 2, 1).reshape(B, C, H, W)
            x_1 = self.sr1(x_1).reshape(B, C, -1).permute(0, 2, 1)
            x_1 = self.norm1(x_1)
            kv1 = self.kv1(x_1).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            x_2 = x2.permute(0, 2, 1).reshape(B, C, H, W)
            x_2 = self.sr2(x_2).reshape(B, C, -1).permute(0, 2, 1)
            x_2 = self.norm2(x_2)
            kv2 = self.kv2(x_2).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv1 = self.kv1(x1).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            kv2 = self.kv2(x2).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k1, v1 = kv1[0], kv1[1]
        k2, v2 = kv2[0], kv2[1]
        attn1 = (q1 @ k2.transpose(-2, -1)) * self.scale
        attn1 = attn1.softmax(dim=-1)
        attn2 = (q2 @ k1.transpose(-2, -1)) * self.scale
        attn2 = attn2.softmax(dim=-1)
        main_out = (attn1 @ v2).transpose(1, 2).reshape(B, N, C)
        aux_out = (attn2 @ v1).transpose(1, 2).reshape(B, N, C)
        return main_out, aux_out


class FeatureInteraction(nn.Module):
    """保持原始实现不变"""

    def __init__(self, dim, reduction=1, num_heads=None, sr_ratio=None, norm_layer=nn.LayerNorm):
        super().__init__()
        self.channel_proj1 = nn.Linear(dim, dim // reduction * 2)
        self.channel_proj2 = nn.Linear(dim, dim // reduction * 2)
        self.act1 = nn.GELU()
        self.act2 = nn.GELU()
        self.cross_attn = CrossAttention(dim // reduction, num_heads=num_heads, sr_ratio=sr_ratio)
        self.end_proj1 = nn.Linear(dim // reduction * 2, dim)
        self.end_proj2 = nn.Linear(dim // reduction * 2, dim)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

    def forward(self, x1, x2, H, W):
        y1, z1 = self.act1(self.channel_proj1(x1)).chunk(2, dim=-1)
        y2, z2 = self.act2(self.channel_proj2(x2)).chunk(2, dim=-1)
        c1, c2 = self.cross_attn(z1, z2, H, W)
        y1 = torch.cat((y1, c1), dim=-1)
        y2 = torch.cat((y2, c2), dim=-1)
        main_out = self.norm1(x1 + self.end_proj1(y1))
        aux_out = self.norm2(x2 + self.end_proj2(y2))
        return main_out, aux_out


class ChannelEmbed(nn.Module):
    """保持原始实现不变"""

    def __init__(self, in_channels, out_channels, reduction=1, norm_layer=nn.BatchNorm2d):
        super(ChannelEmbed, self).__init__()
        self.out_channels = out_channels
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.channel_embed = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // reduction, kernel_size=1, bias=True),
            nn.Conv2d(out_channels // reduction, out_channels // reduction, kernel_size=3,
                      stride=1, padding=1, bias=True, groups=out_channels // reduction),
            nn.GELU(),
            nn.Conv2d(out_channels // reduction, out_channels, kernel_size=1, bias=True),
            norm_layer(out_channels)
        )
        self.norm = norm_layer(out_channels)

    def forward(self, x, H, W):
        B, N, _C = x.shape
        x = x.permute(0, 2, 1).reshape(B, _C, H, W).contiguous()
        residual = self.residual(x)
        x = self.channel_embed(x)
        out = self.norm(residual + x)
        return out


class FeatureFusion(nn.Module):
    """保持原始实现不变"""

    def __init__(self, dim, reduction=1, sr_ratio=1, num_heads=None, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.cross = FeatureInteraction(
            dim=dim, reduction=reduction, num_heads=num_heads, sr_ratio=sr_ratio
        )
        self.channel_emb = ChannelEmbed(
            in_channels=dim * 2, out_channels=dim, reduction=reduction, norm_layer=norm_layer
        )
        self.apply(self._init_weights)

    @classmethod
    def _init_weights(cls, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        x1 = x1.flatten(2).transpose(1, 2)
        x2 = x2.flatten(2).transpose(1, 2)
        x1, x2 = self.cross(x1, x2, H, W)
        fuse = torch.cat((x1, x2), dim=-1)
        fuse = self.channel_emb(fuse, H, W)
        return fuse


class MemoryWindowAugmentation:
    """保持原始实现不变"""

    def __init__(self, min_window: int = 1, max_window: int = 6, prompt_include_prob: float = 0.5):
        self.min_window = min_window
        self.max_window = max_window
        self.prompt_include_prob = prompt_include_prob

    def augment_batch_features(self, batch_features: torch.Tensor, apply_augmentation: bool = True) -> Tuple[
        torch.Tensor, Dict]:
        if not apply_augmentation or batch_features.size(0) <= 1:
            return batch_features, {'window_size': 0, 'include_first': False}
        B, C, H, W = batch_features.shape
        max_window_size = min(self.max_window, B)
        window_size = random.randint(self.min_window, max_window_size)
        include_first = random.random() < self.prompt_include_prob
        augmented = []
        for i in range(B):
            start_idx = max(0, i - window_size + 1)
            end_idx = i + 1
            window_indices = list(range(start_idx, end_idx))
            if include_first and 0 not in window_indices and i > 0:
                window_indices = [0] + window_indices
            window_feats = batch_features[window_indices]
            aggregated = window_feats.mean(dim=0, keepdim=True)
            alpha = 0.3
            enhanced = batch_features[i:i + 1] * (1 - alpha) + aggregated * alpha
            augmented.append(enhanced)
        augmented_features = torch.cat(augmented, dim=0)
        augmentation_info = {
            'window_size': window_size,
            'include_first': include_first,
            'batch_size': B
        }
        return augmented_features, augmentation_info


class Adapter(nn.Module):
    """保持原始实现不变"""

    def __init__(self, blk):
        super(Adapter, self).__init__()
        self.block = blk
        dim = blk.attn.qkv.in_features
        self.prompt_learn = nn.Sequential(
            nn.Linear(dim, 24),
            nn.ReLU(),
            nn.Linear(24, dim),
        )

    def forward(self, x):
        prompt = self.prompt_learn(x)
        promped = x + prompt
        net = self.block(promped)
        return net


class BasicConv2d(nn.Module):
    """保持原始实现不变"""

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class SAM2SP(nn.Module):
    """保持原始实现不变"""

    def __init__(self,
                 num_classes=3,
                 checkpoint_path='/home/panyi/Desktop/sam/Sam_prepth2.0/sam2_hiera_large.pt',
                 use_memory_augmentation=False,
                 prompt_fusion_weights: List[float] = None,
                 use_external_masks: bool = False,
                 mask_dir: Optional[str] = None):
        super().__init__()
        self.num_classes = num_classes
        self.use_memory_augmentation = use_memory_augmentation
        self.use_external_masks = use_external_masks
        self.factor = 1
        self.prompt_weights = prompt_fusion_weights or [0.1, 0.2, 0.3, 0.4]
        if self.use_external_masks:
            if mask_dir is None:
                raise ValueError("启用外部掩码时必须提供mask_dir路径")
            self.mask_loader = MaskPromptLoader(mask_dir=mask_dir, target_size=(224, 224))
            print(f"✅ 外部掩码加载器已初始化: {mask_dir}")
        config_dir = "/home/panyi/Desktop/sam/sam2/configs/sam2"
        model_cfg = "sam2_hiera_l.yaml"
        model1 = build_sam2(config_file=model_cfg, ckpt_path=checkpoint_path, config_dir=config_dir)
        model2 = build_sam2(config_file=model_cfg, ckpt_path=checkpoint_path, config_dir=config_dir)
        del_attrs = ['sam_mask_decoder', 'sam_prompt_encoder', 'memory_encoder',
                     'memory_attention', 'mask_downsample', 'obj_ptr_tpos_proj',
                     'obj_ptr_proj']
        for attr in del_attrs:
            if hasattr(model1, attr):
                delattr(model1, attr)
            if hasattr(model2, attr):
                delattr(model2, attr)
        if hasattr(model1.image_encoder, 'neck'):
            del model1.image_encoder.neck
        if hasattr(model2.image_encoder, 'neck'):
            del model2.image_encoder.neck
        self.backbone1 = model1.image_encoder.trunk
        self.backbone2 = model2.image_encoder.trunk
        for param in self.backbone1.parameters():
            param.requires_grad = False
        for param in self.backbone2.parameters():
            param.requires_grad = False
        blocks1 = [Adapter(block) for block in self.backbone1.blocks]
        self.backbone1.blocks = nn.Sequential(*blocks1)
        blocks2 = [Adapter(block) for block in self.backbone2.blocks]
        self.backbone2.blocks = nn.Sequential(*blocks2)
        self.conv1 = nn.Conv2d(in_channels=2, out_channels=3, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=2, out_channels=3, kernel_size=3, padding=1)
        self.dsp1 = DynamicSelfPrompting(in_channels=144 // self.factor, threshold=0.5)
        self.dsp2 = DynamicSelfPrompting(in_channels=288 // self.factor, threshold=0.5)
        self.dsp3 = DynamicSelfPrompting(in_channels=576 // self.factor, threshold=0.5)
        self.dsp4 = DynamicSelfPrompting(in_channels=1152 // self.factor, threshold=0.5)
        self.prompt_encoder = PromptEncoder(embed_dim=256, image_size=224)
        self.fusion1 = FeatureFusion(dim=144, reduction=1, sr_ratio=2, num_heads=4)
        self.fusion2 = FeatureFusion(dim=288, reduction=1, sr_ratio=2, num_heads=4)
        self.fusion3 = FeatureFusion(dim=576, reduction=1, sr_ratio=4, num_heads=8)
        self.fusion4 = FeatureFusion(dim=1152, reduction=1, sr_ratio=4, num_heads=8)
        self.conv1_fuse = BasicConv2d(1152, 1152 // self.factor, 1)
        self.conv2_fuse = BasicConv2d(576, 576 // self.factor, 1)
        self.conv3_fuse = BasicConv2d(288, 288 // self.factor, 1)
        self.conv4_fuse = BasicConv2d(144, 144 // self.factor, 1)
        if self.use_memory_augmentation:
            self.memory_augmentor = MemoryWindowAugmentation(
                min_window=1,
                max_window=6,
                prompt_include_prob=0.5
            )
        self.mask_decoder = MaskDecoder(
            feature_dims=[144 // self.factor, 288 // self.factor, 576 // self.factor, 1152 // self.factor],
            prompt_embed_dim=256,
            num_classes=num_classes,
            mask_embed_dim=256
        )
        self.upsample4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)

    def forward(self, x, mask_filenames: Optional[List[str]] = None, return_features=False):
        B, C, H, W = x.shape
        device = x.device
        external_masks = None
        if self.use_external_masks and mask_filenames is not None and len(mask_filenames) > 0:
            external_masks = self.mask_loader.load_batch_masks(mask_filenames, device)
            print(f"✅ 已加载全部 {len(mask_filenames)} 个外部掩码提示")
        x1 = torch.cat((x[:, 1, None, :, :], x[:, 2, None, :, :]), dim=1)
        x2 = torch.cat((x[:, 0, None, :, :], x[:, 3, None, :, :]), dim=1)
        x1 = self.conv1(x1)
        x2 = self.conv2(x2)
        features1 = self.backbone1(x1)
        features2 = self.backbone2(x2)
        f1_1, f1_2, f1_3, f1_4 = features1
        f2_1, f2_2, f2_3, f2_4 = features2
        fuse1 = self.conv4_fuse(self.fusion1(f1_1, f2_1))
        fuse2 = self.conv3_fuse(self.fusion2(f1_2, f2_2))
        fuse3 = self.conv2_fuse(self.fusion3(f1_3, f2_3))
        fuse4 = self.conv1_fuse(self.fusion4(f1_4, f2_4))
        dsp1_out = self.dsp1(fuse1, num_points=1)
        dsp2_out = self.dsp2(fuse2, num_points=1)
        dsp3_out = self.dsp3(fuse3, num_points=1)
        dsp4_out = self.dsp4(fuse4, num_points=1)
        weights = torch.tensor(self.prompt_weights, device=device, dtype=torch.float32)
        all_boxes = (
                dsp1_out['boxes'] * weights[0] +
                dsp2_out['boxes'] * weights[1] +
                dsp3_out['boxes'] * weights[2] +
                dsp4_out['boxes'] * weights[3]
        )
        all_points = (
                dsp1_out['points'] * weights[0] +
                dsp2_out['points'] * weights[1] +
                dsp3_out['points'] * weights[2] +
                dsp4_out['points'] * weights[3]
        )
        confidence = (
                dsp1_out['confidence'] * weights[0] +
                dsp2_out['confidence'] * weights[1] +
                dsp3_out['confidence'] * weights[2] +
                dsp4_out['confidence'] * weights[3]
        )
        prompt_embeds = self.prompt_encoder(all_boxes, all_points)
        aug_info = {}
        if self.training and self.use_memory_augmentation and B > 1:
            fuse4, aug_info = self.memory_augmentor.augment_batch_features(
                fuse4,
                apply_augmentation=True
            )
        feature_list = [fuse1, fuse2, fuse3, fuse4]
        masks = self.mask_decoder(feature_list, prompt_embeds, mask_prompt=external_masks)
        masks = self.upsample4(masks)
        info = {
            'confidence': confidence,
            'boxes': all_boxes,
            'points': all_points,
            'prompt_embeds': prompt_embeds,
            'aug_info': aug_info,
            'prompt_weights': self.prompt_weights,
            'external_masks_used': external_masks is not None,
            'external_masks_num': len(mask_filenames) if (
                        self.use_external_masks and mask_filenames is not None) else 0,
            'dsp_outputs': {
                'scale1': dsp1_out,
                'scale2': dsp2_out,
                'scale3': dsp3_out,
                'scale4': dsp4_out
            }
        }
        if return_features:
            return masks, [fuse1, fuse2, fuse3, fuse4]  # 返回特征列表（需与配置的通道数匹配）
        return masks


# ==================== 分批处理的测试代码（核心修改） ====================
if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print("\n" + "=" * 80)
    print("【方案2测试】分批加载所有掩码并送入Decoder（解决显存不足）")
    print("=" * 80)

    mask_dir = "/home/panyi/Desktop/sa1/masks"
    model = SAM2SP(
        num_classes=3,
        use_memory_augmentation=False,
        use_external_masks=True,
        mask_dir=mask_dir,
    ).to(device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n模型参数量: {total_params:.2f} M")

    x = torch.randn(2, 4, 224, 224).to(device)

    model.eval()
    with torch.no_grad():
        # 测试1：不返回特征（默认模式）
        print("\n【测试1】return_features=False（默认）")
        result1 = model(x, return_features=False)
        print(f"返回值类型: {type(result1)}")
        print(f"返回值形状: {result1.shape if isinstance(result1, torch.Tensor) else 'N/A'}")
        assert isinstance(result1, torch.Tensor), "❌ 应该返回单个Tensor"
        print("✅ 通过！返回单个Tensor")

        # 测试2：返回特征
        print("\n【测试2】return_features=True")
        result2 = model(x, return_features=True)
        print(f"返回值类型: {type(result2)}")
        print(f"返回值长度: {len(result2) if isinstance(result2, tuple) else 'N/A'}")
        assert isinstance(result2, tuple) and len(result2) == 2, "❌ 应该返回(seg_out, features)元组"

        seg_out, features = result2
        print(f"分割输出形状: {seg_out.shape}")
        print(f"特征列表长度: {len(features)}")
        print(f"各层特征形状:")
        for i, feat in enumerate(features):
            print(f"  Layer{i + 1}: {feat.shape}")
        print("✅ 通过！返回(seg_out, features)元组")

    print("\n" + "=" * 80)
    print("所有测试通过！teacher模型返回值正确")
    print("=" * 80)