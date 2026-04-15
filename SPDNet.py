from __future__ import annotations
from einops import rearrange, repeat
from typing import Optional, List, Tuple
import math
import numpy as np
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from monai.networks.blocks.convolutions import Convolution
from monai.networks.blocks.upsample import UpSample
from monai.utils import InterpolateMode, UpsampleMode
from torch.nn import Dropout, Softmax, Linear, LayerNorm
import copy


# ==================== CSC核心模块（空间下采样版本） ====================
def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish": swish}


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_attention_heads = config.transformer["num_heads"]
        self.n_class = config.n_classes

        assert config.n_patches % self.num_attention_heads == 0, \
            f"n_patches({config.n_patches})必须能被num_heads({self.num_attention_heads})整除！"

        self.attention_head_size = config.n_patches // self.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(config.n_patches, self.all_head_size)
        self.key = Linear(config.n_patches, self.all_head_size)
        self.value = Linear(config.n_patches, self.all_head_size)
        self.out = Linear(self.all_head_size, config.n_patches)

        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["dropout_rate"])
        self.softmax = Softmax(dim=-1)

        self.position_embeddings = nn.Parameter(
            torch.randn(1, self.num_attention_heads, config.n_classes, config.n_classes)
        )

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores + self.position_embeddings
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        attention_probs = self.softmax(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output


class Mlp(nn.Module):
    def __init__(self, config):
        super().__init__()
        mlp_ratio = 2
        hidden_size = config.n_patches * mlp_ratio

        self.fc1 = Linear(config.n_patches, hidden_size)
        self.fc2 = Linear(hidden_size, config.n_patches)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = Dropout(config.transformer["dropout_rate"])

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = LayerNorm(config.n_patches, eps=1e-6)
        self.ffn_norm = LayerNorm(config.n_patches, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = Attention(config)

    def forward(self, x):
        h = x
        x = self.attention_norm(x)
        x = self.attn(x)
        x = x + h

        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h
        return x


class SelfUpdateBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_layers = 1
        self.layers = nn.ModuleList()
        self.norm = LayerNorm(config.n_patches, eps=1e-6)

        for _ in range(self.num_layers):
            block = Block(config)
            self.layers.append(copy.deepcopy(block))

    def forward(self, x):
        for blk in self.layers:
            x = blk(x)
        out = self.norm(x)
        return out


class CrossUpdateBlock(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.softmax = Softmax(dim=-1)

    def forward(self, shape_prior, feature):
        B, C, H, W = feature.shape

        feat_flat = feature.flatten(2)
        prior_flat = shape_prior.flatten(2)

        attn = torch.matmul(feat_flat, prior_flat.transpose(-1, -2))
        attn = attn / math.sqrt(self.num_classes)
        attn = self.softmax(attn)

        fused_feat = torch.einsum("bcn, bnhw->bchw", attn, shape_prior)
        fused_feat = feature + fused_feat

        return fused_feat


class Conv2dbn(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, use_batchnorm=True):
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                         bias=not use_batchnorm)
        bn = nn.BatchNorm2d(out_channels)
        super().__init__(conv, bn)


class Conv2dReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, use_batchnorm=True):
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                         bias=not use_batchnorm)
        relu = nn.ReLU(inplace=True)
        bn = nn.BatchNorm2d(out_channels)
        super().__init__(conv, bn, relu)


class DecoderResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_batchnorm=True):
        super().__init__()
        self.conv1 = Conv2dReLU(in_channels, out_channels, kernel_size=1, padding=0, use_batchnorm=use_batchnorm)
        self.conv2 = Conv2dReLU(out_channels, out_channels, kernel_size=3, padding=1, use_batchnorm=use_batchnorm)
        self.conv3 = Conv2dbn(in_channels, out_channels, kernel_size=1, padding=0, use_batchnorm=use_batchnorm)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        feature_in = self.conv3(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = x + feature_in
        x = self.relu(x)
        return x


class CSC(nn.Module):
    def __init__(self, config, in_channel, scale, pool_ratio=1):
        super().__init__()
        self.scale = scale
        self.pool_ratio = pool_ratio

        self.pooled_h = config.h // pool_ratio
        self.pooled_w = config.w // pool_ratio
        self.pooled_patches = self.pooled_h * self.pooled_w

        valid_heads_options = [1, 2, 4, 8, 16]
        pooled_num_heads = CSCConfig._find_valid_heads(
            n_patches=self.pooled_patches,
            preferred_heads=config.transformer["num_heads"],
            valid_options=valid_heads_options
        )

        pooled_config = type('Config', (), {
            'h': self.pooled_h,
            'w': self.pooled_w,
            'n_patches': self.pooled_patches,
            'n_classes': config.n_classes,
            'transformer': {
                "num_heads": pooled_num_heads,
                "attention_dropout_rate": config.transformer["attention_dropout_rate"],
                "dropout_rate": config.transformer["dropout_rate"]
            }
        })()

        self.self_update = SelfUpdateBlock(pooled_config)
        self.cross_update = CrossUpdateBlock(config.n_classes)

        self.resblock1 = DecoderResBlock(in_channel, in_channel)
        self.resblock2 = DecoderResBlock(in_channel, config.n_classes)

        self.h = config.h
        self.w = config.w
        self.n_patches = config.n_patches
        self.dim = in_channel
        self.n_classes = config.n_classes
        self.softmax = Softmax(dim=-1)

    def forward(self, feature, refined_shape_prior):
        b, n_class, n_patches_input = refined_shape_prior.size()

        if n_patches_input != self.n_patches:
            refined_shape_prior_2d = refined_shape_prior.view(b, n_class, -1)
            refined_shape_prior_2d = refined_shape_prior_2d[:, :, :self.n_patches]
            if refined_shape_prior_2d.size(-1) < self.n_patches:
                pad = torch.zeros(b, n_class, self.n_patches - refined_shape_prior_2d.size(-1)).to(
                    refined_shape_prior.device)
                refined_shape_prior_2d = torch.cat([refined_shape_prior_2d, pad], dim=-1)
            refined_shape_prior = refined_shape_prior_2d

        refined_shape_prior_2d = refined_shape_prior.view(b, n_class, self.h, self.w)

        if self.pool_ratio > 1:
            refined_shape_prior_pooled = F.avg_pool2d(
                refined_shape_prior_2d,
                kernel_size=self.pool_ratio,
                stride=self.pool_ratio
            )
        else:
            refined_shape_prior_pooled = refined_shape_prior_2d

        refined_shape_prior_flat = refined_shape_prior_pooled.flatten(2)
        refined_shape_prior_processed = self.self_update(refined_shape_prior_flat)
        previous_class_center = refined_shape_prior_processed

        refined_shape_prior_upsampled = refined_shape_prior_processed.view(
            b, n_class, self.pooled_h, self.pooled_w
        )
        if self.pool_ratio > 1:
            refined_shape_prior_2d = F.interpolate(
                refined_shape_prior_upsampled,
                size=(self.h, self.w),
                mode='bilinear', align_corners=True
            )
        else:
            refined_shape_prior_2d = refined_shape_prior_upsampled

        refined_shape_prior = F.interpolate(
            refined_shape_prior_2d,
            scale_factor=self.scale,
            mode="bilinear", align_corners=True
        )

        feature = self.resblock1(feature)
        feature = F.interpolate(
            feature,
            size=refined_shape_prior.shape[2:],
            mode="bilinear", align_corners=True
        )

        class_feature = self.cross_update(refined_shape_prior, feature)

        refined_shape_prior_out = F.interpolate(
            self.resblock2(class_feature),
            scale_factor=(1.0 / self.scale),
            mode="bilinear", align_corners=True
        )

        if self.pool_ratio > 1:
            refined_shape_prior_out_pooled = F.avg_pool2d(
                refined_shape_prior_out,
                kernel_size=self.pool_ratio,
                stride=self.pool_ratio
            ).flatten(2)
        else:
            refined_shape_prior_out_pooled = refined_shape_prior_out.flatten(2)

        refined_shape_prior_final = refined_shape_prior_out_pooled + previous_class_center

        refined_shape_prior_final_2d = refined_shape_prior_final.view(
            b, n_class, self.pooled_h, self.pooled_w
        )
        if self.pool_ratio > 1:
            refined_shape_prior_final_2d = F.interpolate(
                refined_shape_prior_final_2d,
                size=(self.h, self.w),
                mode='bilinear', align_corners=True
            )

        return class_feature, refined_shape_prior_final_2d.flatten(2)


# ==================== 配置类 ====================
class CSCConfig:
    def __init__(self, h, w, n_classes=3, num_heads=8):
        self.h = h
        self.w = w
        self.n_patches = h * w
        self.n_classes = n_classes

        valid_options = [1, 2, 4, 8, 16]
        self.transformer = {
            "num_heads": self._find_valid_heads(self.n_patches, num_heads, valid_options),
            "attention_dropout_rate": 0.1,
            "dropout_rate": 0.1
        }

    @staticmethod
    def _find_valid_heads(n_patches, preferred_heads, valid_options):
        valid_heads = [h for h in valid_options if h <= preferred_heads and n_patches % h == 0]
        if valid_heads:
            return max(valid_heads)
        else:
            return 1


# ==================== 内部工具：单层CSC精炼 ====================
class SingleCSCRefine(nn.Module):
    def __init__(self, h: int, w: int, in_channels: int, class_nums: int, pool_ratio: int = 1):
        super().__init__()
        config = CSCConfig(h=h, w=w, n_classes=class_nums, num_heads=8)
        self.csc = CSC(config, in_channels, scale=1, pool_ratio=pool_ratio)
        self.n_classes = class_nums

    def forward(self, feature: Tensor, edge_att: Tensor) -> Tensor:
        b, c, h, w = feature.shape
        edge_resized = F.interpolate(edge_att, size=(h, w), mode='bilinear', align_corners=False)
        shape_prior  = edge_resized.expand(-1, self.n_classes, -1, -1).flatten(2)
        refined, _   = self.csc(feature, shape_prior)
        return refined


# ==================== CSC精炼模块一：双分支融合 + 边缘检测 ====================
class DeepFusionEdgeRefiner(nn.Module):
    def __init__(self, n_channels: int):
        super().__init__()
        n = n_channels

        self.hidden_fusion = nn.Conv2d(n * 8 * 2, n * 8, kernel_size=1, bias=False)
        self.skip_fusions  = nn.ModuleList([
            nn.Conv2d(n * 2, n,     1, bias=False),
            nn.Conv2d(n * 4, n * 2, 1, bias=False),
            nn.Conv2d(n * 8, n * 4, 1, bias=False),
        ])

        self.sobel_x1, self.sobel_y1 = get_sobel(n * 8, 1)
        self.sobel_x2, self.sobel_y2 = get_sobel(n * 4, 1)
        self.sobel_x3, self.sobel_y3 = get_sobel(n * 2, 1)
        self.sobel_x4, self.sobel_y4 = get_sobel(n * 1, 1)

        self.ibd = IBD(base_channels=n_channels)

    def forward(
        self,
        deep1: Tensor, deep2: Tensor,
        skips1: tuple, skips2: tuple,
    ):
        deep_fused = self.hidden_fusion(torch.cat([deep1, deep2], dim=1))
        skip0 = self.skip_fusions[0](torch.cat([skips1[0], skips2[0]], dim=1))
        skip1 = self.skip_fusions[1](torch.cat([skips1[1], skips2[1]], dim=1))
        skip2 = self.skip_fusions[2](torch.cat([skips1[2], skips2[2]], dim=1))

        e1 = run_sobel(self.sobel_x1, self.sobel_y1, deep_fused)
        e2 = run_sobel(self.sobel_x2, self.sobel_y2, skip2)
        e3 = run_sobel(self.sobel_x3, self.sobel_y3, skip1)
        e4 = run_sobel(self.sobel_x4, self.sobel_y4, skip0)
        edge_atts = [torch.sigmoid(a) for a in self.ibd(e1, e2, e3, e4)]

        return deep_fused, [skip0, skip1, skip2], edge_atts


# ==================== CSC精炼模块二：deep + skip 全量CSC精炼 ====================
class AllFeatureCSCRefiner(nn.Module):
    def __init__(self, n_channels: int, class_nums: int):
        super().__init__()
        n = n_channels
        self.csc_deep  = SingleCSCRefine(28, 28, n * 8, class_nums, pool_ratio=2)
        self.csc_skip2 = SingleCSCRefine(56, 56, n * 4, class_nums, pool_ratio=4)
        self.csc_skip1 = SingleCSCRefine(112, 112, n * 2, class_nums, pool_ratio=8)
        self.skip0_ds   = 4
        self.csc_skip0  = SingleCSCRefine(56, 56, n * 1, class_nums, pool_ratio=4)

    def forward(self, deep_fused: Tensor, fused_skips: list, edge_atts: list):
        skip0, skip1, skip2 = fused_skips

        deep_refined = self.csc_deep (deep_fused, edge_atts[0])
        skip2        = self.csc_skip2(skip2,      edge_atts[1])
        skip1        = self.csc_skip1(skip1,      edge_atts[2])

        B, C, H, W   = skip0.shape
        skip0_ds      = F.avg_pool2d(skip0, kernel_size=self.skip0_ds, stride=self.skip0_ds)
        skip0_refined = self.csc_skip0(skip0_ds, edge_atts[3])
        skip0_refined = F.interpolate(skip0_refined, size=(H, W), mode='bilinear', align_corners=True)
        skip0         = skip0 + skip0_refined

        return deep_refined, [skip0, skip1, skip2]


# ==================== 基础模块 ====================
class ConvBNReLU(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, stride=1, padding=1, activation=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU()
        self.activation = activation

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if self.activation:
            x = self.relu(x)
        return x


class Conv2dRe(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True):
        super().__init__()
        self.bcr = nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                      dilation=dilation, groups=groups, bias=bias),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.bcr(x)


def get_sobel(in_chan, out_chan):
    filter_x = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]]).astype(np.float32)
    filter_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]).astype(np.float32)
    filter_x = filter_x.reshape((1, 1, 3, 3))
    filter_x = np.repeat(filter_x, in_chan, axis=1)
    filter_x = np.repeat(filter_x, out_chan, axis=0)

    filter_y = filter_y.reshape((1, 1, 3, 3))
    filter_y = np.repeat(filter_y, in_chan, axis=1)
    filter_y = np.repeat(filter_y, out_chan, axis=0)

    filter_x = torch.from_numpy(filter_x)
    filter_y = torch.from_numpy(filter_y)
    filter_x = nn.Parameter(filter_x, requires_grad=False)
    filter_y = nn.Parameter(filter_y, requires_grad=False)
    conv_x = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_x.weight = filter_x
    conv_y = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_y.weight = filter_y
    sobel_x = nn.Sequential(conv_x, nn.BatchNorm2d(out_chan))
    sobel_y = nn.Sequential(conv_y, nn.BatchNorm2d(out_chan))
    return sobel_x, sobel_y


def run_sobel(conv_x, conv_y, input):
    g_x = conv_x(input)
    g_y = conv_y(input)
    g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2))
    return torch.sigmoid(g) * input


class IBD(nn.Module):
    def __init__(self, base_channels=32):
        super().__init__()
        self.ch1 = base_channels * 8
        self.ch2 = base_channels * 4
        self.ch3 = base_channels * 2
        self.ch4 = base_channels * 1

        self.conv1 = Conv2dRe(self.ch1, self.ch2)
        self.conv2 = Conv2dRe(self.ch2, self.ch3)
        self.conv3 = Conv2dRe(self.ch3, self.ch4)

        self.cr1 = nn.Sequential(
            nn.Conv2d(self.ch1, self.ch2, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(self.ch2, self.ch2, kernel_size=3, padding=1)
        )
        self.cr2 = nn.Sequential(
            nn.Conv2d(self.ch2, self.ch3, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(self.ch3, self.ch3, kernel_size=3, padding=1)
        )
        self.cr3 = nn.Sequential(
            nn.Conv2d(self.ch3, self.ch4, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(self.ch4, self.ch4, kernel_size=3, padding=1)
        )

        self.conv_out_1 = nn.Conv2d(1, 1, kernel_size=3, padding=1)
        self.conv_out_2 = nn.Conv2d(2, 1, kernel_size=3, padding=1)
        self.conv_out_3 = nn.Conv2d(2, 1, kernel_size=3, padding=1)
        self.conv_out_4 = nn.Conv2d(2, 1, kernel_size=3, padding=1)

        self.up1 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.up2 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.up3 = nn.UpsamplingBilinear2d(scale_factor=2)

    def forward(self, x1, x2, x3, x4):
        x1x = self.up1(x1)
        x1x = self.cr1(x1x)
        out = torch.cat((x1x, x2), dim=1)
        out1 = self.conv1(out)

        out2 = self.up2(out1)
        out2 = self.cr2(out2)
        out2 = torch.cat((out2, x3), dim=1)
        out2 = self.conv2(out2)

        out3 = self.up3(out2)
        out3 = self.cr3(out3)
        out3 = torch.cat((out3, x4), dim=1)
        out3 = self.conv3(out3)

        s1 = self.conv_out_1(torch.mean(x1, dim=1, keepdim=True))
        s2 = self.conv_out_2(
            torch.cat([torch.mean(x2, dim=1, keepdim=True), torch.mean(out1, dim=1, keepdim=True)], dim=1))
        s3 = self.conv_out_3(
            torch.cat([torch.mean(x3, dim=1, keepdim=True), torch.mean(out2, dim=1, keepdim=True)], dim=1))
        s4 = self.conv_out_4(
            torch.cat([torch.mean(x4, dim=1, keepdim=True), torch.mean(out3, dim=1, keepdim=True)], dim=1))

        return [s1, s2, s3, s4]


class LayerNormCustom(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, input_x):
        if self.data_format == "channels_last":
            return F.layer_norm(input_x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            dim = 1
            u = input_x.mean(dim, keepdim=True)
            s = (input_x - u).pow(2).mean(dim, keepdim=True)
            input_x = (input_x - u) / torch.sqrt(s + self.eps)
            weight_shape = [1] * input_x.dim()
            weight_shape[dim] = self.weight.shape[0]
            weight = self.weight.view(weight_shape)
            bias = self.bias.view(weight_shape)
            input_x = weight * input_x + bias
            return input_x
        return None


class GroupedMultiAxisAttn(nn.Module):
    def __init__(self, dim_in, x=8, y=8):
        super().__init__()
        self.c_dim_in = dim_in // 4
        k_size = 3
        pad = (k_size - 1) // 2

        self.params_xy = nn.Parameter(torch.Tensor(1, self.c_dim_in, x, y), requires_grad=True)
        nn.init.ones_(self.params_xy)
        self.conv_xy = nn.Sequential(
            nn.Conv2d(self.c_dim_in, self.c_dim_in, kernel_size=k_size, padding=pad, groups=self.c_dim_in),
            nn.GELU(),
            nn.Conv2d(self.c_dim_in, self.c_dim_in, 1)
        )
        self.params_x = nn.Parameter(torch.Tensor(1, self.c_dim_in, x), requires_grad=True)
        nn.init.ones_(self.params_x)
        self.conv_x = nn.Sequential(
            nn.Conv1d(self.c_dim_in, self.c_dim_in, kernel_size=k_size, padding=pad, groups=self.c_dim_in),
            nn.GELU(),
            nn.Conv1d(self.c_dim_in, self.c_dim_in, 1)
        )
        self.params_y = nn.Parameter(torch.Tensor(1, self.c_dim_in, y), requires_grad=True)
        nn.init.ones_(self.params_y)
        self.conv_y = nn.Sequential(
            nn.Conv1d(self.c_dim_in, self.c_dim_in, kernel_size=k_size, padding=pad, groups=self.c_dim_in),
            nn.GELU(),
            nn.Conv1d(self.c_dim_in, self.c_dim_in, 1)
        )
        self.dw = nn.Sequential(
            nn.Conv2d(self.c_dim_in, self.c_dim_in, 1),
            nn.GELU(),
            nn.Conv2d(self.c_dim_in, self.c_dim_in, kernel_size=3, padding=1, groups=self.c_dim_in)
        )
        self.norm1 = LayerNormCustom(dim_in, eps=1e-6, data_format='channels_first')
        self.norm2 = LayerNormCustom(dim_in, eps=1e-6, data_format='channels_first')
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_in, 1),
        )

    def forward(self, x):
        x = self.norm1(x)
        if x.dim() == 3:
            x = x.unsqueeze(-1)
        B, C, H, W = x.shape

        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)

        params_xy = F.interpolate(self.params_xy, size=(H, W), mode='bilinear', align_corners=False)
        x1 = x1 * self.conv_xy(params_xy)

        x2_reshaped = rearrange(x2, "b c h w -> (b w) c h")
        params_x = F.interpolate(self.params_x, size=(H,), mode='linear', align_corners=False)
        x2_conv = self.conv_x(params_x)
        x2 = x2_reshaped * x2_conv
        x2 = rearrange(x2, "(b w) c h -> b c h w", b=B, w=W)

        x3_reshaped = rearrange(x3, "b c h w -> (b h) c w")
        params_y = F.interpolate(self.params_y, size=(W,), mode='linear', align_corners=False)
        x3_conv = self.conv_y(params_y)
        x3 = x3_reshaped * x3_conv
        x3 = rearrange(x3, "(b h) c w -> b c h w", b=B, h=H)

        x4 = self.dw(x4)

        x = torch.cat([x1, x2, x3, x4], dim=1)
        x = self.norm2(x)
        x = self.ldw(x)

        if x.shape[-1] == 1 and x.dim() == 4:
            x = x.squeeze(-1)
        return x


class MlpChannel(nn.Module):
    def __init__(self, in_channels, expr=1, out_channels=None):
        if out_channels is None:
            out_channels = in_channels
        super().__init__()
        self.fc1 = nn.Conv2d(in_channels, in_channels * expr, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(in_channels * expr, out_channels, 1)

    def forward(self, input_x):
        input_x = self.fc1(input_x)
        input_x = self.act(input_x)
        input_x = self.fc2(input_x)
        return input_x


class FeatureRefineBlock(nn.Module):
    def __init__(self, in_channels, expr):
        super().__init__()
        self.half_channels = in_channels // 2
        self.attn = GroupedMultiAxisAttn(self.half_channels, x=8, y=8)
        self.norm2 = nn.InstanceNorm2d(in_channels)
        self.mlp = MlpChannel(in_channels, expr)

    def forward(self, input_x: Tensor):
        input_x, x_residual = torch.chunk(input_x, 2, dim=1)
        norm_layer = nn.InstanceNorm2d(self.half_channels).to(input_x.device)
        input_x = norm_layer(input_x)
        B, C, H, W = input_x.shape
        random_direction = torch.randint(0, 2, (1,)).item() if self.training else 0

        if random_direction == 0:
            x_reshaped = rearrange(input_x, "b c h w -> (b h) c w")
            attn_out = self.attn(x_reshaped)
            attn_out = rearrange(attn_out, "(b h) c w -> b c h w", b=B)

            x_re = rearrange(input_x.flip(2), "b c h w -> (b h) c w")
            attn_re = self.attn(x_re)
            attn_re = rearrange(attn_re, "(b h) c w -> b c h w", b=B).flip(2)
            attn_out = attn_out + attn_re
        elif random_direction == 1:
            x_reshaped = rearrange(input_x, "b c h w -> (b w) c h")
            attn_out = self.attn(x_reshaped)
            attn_out = rearrange(attn_out, "(b w) c h -> b c h w", b=B)

            x_re = rearrange(input_x.flip(3), "b c h w -> (b w) c h")
            attn_re = self.attn(x_re)
            attn_re = rearrange(attn_re, "(b w) c h -> b c h w", b=B).flip(3)
            attn_out = attn_out + attn_re
        else:
            raise NotImplementedError

        input_x = torch.cat((attn_out, x_residual), dim=1)
        input_x = self.norm2(input_x)
        input_x = self.mlp(input_x)
        return input_x


class NormDownsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm = nn.InstanceNorm2d(in_channels)
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, input):
        return self.proj(self.norm(input))


class LearnableUpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, spatial_dims=2):
        super().__init__()
        self.up = UpSample(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            scale_factor=2,
            mode=UpsampleMode.NONTRAINABLE,
            interp_mode=InterpolateMode.LINEAR,
            align_corners=False,
        )
        self.conv = ConvBNReLU(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.up(x)
        x = self.conv(x)
        return x


def block_creator(coder_str, depths_unidirectional, in_channels, out_channels=0):
    if out_channels == 0:
        out_channels = in_channels
    if coder_str == "NormDownsample":
        block = NormDownsample(in_channels, out_channels)
    elif coder_str == "FeatureRefineBlock":
        block = nn.Sequential(*[FeatureRefineBlock(in_channels, expr=2) for _ in range(depths_unidirectional)])
    elif coder_str == "LearnableUpBlock":
        block = LearnableUpBlock(in_channels, out_channels)
    else:
        raise NotImplementedError
    return block


# ==================== 编码器 ====================
class Encoder(nn.Module):
    def __init__(self, in_channels, n_channels=32, class_nums=4, checkpoint_style="", expr=2):
        super().__init__()
        self.depths_unidirectional = [1, 1, 2, 2]

        self.repr_block_0 = block_creator("FeatureRefineBlock", self.depths_unidirectional[0], n_channels)
        self.dwn_block_0 = block_creator("NormDownsample", 1, n_channels, n_channels * 2)

        self.repr_block_1 = block_creator("FeatureRefineBlock", self.depths_unidirectional[1], n_channels * 2)
        self.dwn_block_1 = block_creator("NormDownsample", 1, n_channels * 2, n_channels * 4)

        self.repr_block_2 = block_creator("FeatureRefineBlock", self.depths_unidirectional[2], n_channels * 4)
        self.dwn_block_2 = block_creator("NormDownsample", 1, n_channels * 4, n_channels * 8)

        self.emb_block = block_creator("FeatureRefineBlock", self.depths_unidirectional[3], n_channels * 8)

    def forward(self, input: Tensor):
        skips = []
        x = self.repr_block_0(input)
        skips.append(x)
        x = self.dwn_block_0(x)

        x = self.repr_block_1(x)
        skips.append(x)
        x = self.dwn_block_1(x)

        x = self.repr_block_2(x)
        skips.append(x)
        x = self.dwn_block_2(x)

        x = self.emb_block(x)
        return x, tuple(skips)


# ==================== 解码器 ====================
class Decoder(nn.Module):
    def __init__(self, n_channels: int = 32, class_nums: int = 3, expr: int = 2):
        super().__init__()
        n = n_channels

        self.up1   = LearnableUpBlock(n * 8, n * 4)
        self.fuse1 = DecoderResBlock(n * 8,   n * 4)

        self.up2   = LearnableUpBlock(n * 4, n * 2)
        self.fuse2 = DecoderResBlock(n * 4,   n * 2)

        self.up3   = LearnableUpBlock(n * 2, n)
        self.fuse3 = DecoderResBlock(n * 2,   n)

        self.norm           = nn.GroupNorm(min(n_channels, 32), n_channels)
        self.proj           = MlpChannel(n_channels, expr, class_nums)
        self.final_upsample = nn.UpsamplingBilinear2d(scale_factor=1)

    def forward(self, deep_fused: Tensor, skips: list) -> Tensor:
        skip0, skip1, skip2 = skips

        x = self.up1(deep_fused)
        x = torch.cat([x, skip2], dim=1)
        x = self.fuse1(x)

        x = self.up2(x)
        x = torch.cat([x, skip1], dim=1)
        x = self.fuse2(x)

        x = self.up3(x)
        x = torch.cat([x, skip0], dim=1)
        x = self.fuse3(x)

        x = self.norm(x)
        x = self.proj(x)
        x = self.final_upsample(x)
        return x


# ==================== 最终模型 ====================
class SpatialPriorDNet(nn.Module):
    def __init__(self, init_channels=4, n_channels=8, class_nums=3,
                 checkpoint_style="", expr=2):
        super().__init__()
        self.n_channels = n_channels
        self.class_nums = class_nums

        self.conv1 = nn.Conv2d(2, n_channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(2, n_channels, kernel_size=1, bias=False)

        self.shared_encoder = Encoder(
            in_channels=n_channels,
            n_channels=n_channels,
            class_nums=class_nums,
            checkpoint_style=checkpoint_style,
            expr=expr
        )

        self.csc_refiner_1 = DeepFusionEdgeRefiner(n_channels)
        self.csc_refiner_2 = AllFeatureCSCRefiner(n_channels, class_nums)
        self.decoder = Decoder(
            n_channels=n_channels,
            class_nums=class_nums,
            expr=expr
        )

    def forward(self, input: Tensor, return_features: bool = False):
        B, C, H, W = input.shape
        assert C == 4, f"输入必须是4通道，当前是{C}通道"

        x1 = self.conv1(torch.cat((input[:, 1:2], input[:, 2:3]), dim=1))
        x2 = self.conv2(torch.cat((input[:, 0:1], input[:, 3:4]), dim=1))
        deep1, skips1 = self.shared_encoder(x1)
        deep2, skips2 = self.shared_encoder(x2)

        deep_fused, fused_skips, edge_atts = self.csc_refiner_1(deep1, deep2, skips1, skips2)
        deep_refined, refined_skips = self.csc_refiner_2(deep_fused, fused_skips, edge_atts)
        seg_out = self.decoder(deep_refined, refined_skips)

        if return_features:
            skip0, skip1, skip2 = refined_skips
            features = [skip0, skip1, skip2, deep_refined]
            return seg_out, features
        return seg_out


# ==================== 测试 ====================
if __name__ == '__main__':
    device = torch.device('cpu')
    model = SpatialPriorDNet(
        init_channels=4,
        n_channels=32,
        class_nums=3
    ).to(device)

    x = torch.randn(1, 4, 224, 224).to(device)
    out = model(x)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n模型参数量: {total_params:.2f} M")
    print("Output shape:", out.shape)
