# coding=utf-8
"""
频率感知 ViT (Frequency-Aware Vision Transformer)
针对发电机槽楔声学诊断的专用架构

核心创新：
1. 频率感知位置编码 (Frequency-Aware Position Embedding)
   - 为梅尔频谱的频率维度（垂直方向）和时间维度（水平方向）设计不同的位置编码
   - 为底部低中频区域（0-2000Hz, 50%）设置适度权重增强（1.2x）
   
2. 频率引导注意力偏置 (Frequency-Guided Attention Bias)
   - 为底部低中频patches添加小的正偏置（0.05）
   - 引导模型关注物理上重要的频率范围，同时保持模型灵活性
   
3. 物理约束的架构设计
   - 基于领域知识设计的软约束
   - 保持模型的学习能力和泛化性
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import math

import torch
import torch.nn as nn
import numpy as np

from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair

try:
    import models.configs as configs
except ModuleNotFoundError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import models.configs as configs

logger = logging.getLogger(__name__)

ACT2FN = {
    "gelu": torch.nn.functional.gelu, 
    "relu": torch.nn.functional.relu,
}


# ========================================
# 1. 频率感知位置编码
# ========================================

class FrequencyAwarePositionEmbedding(nn.Module):
    """
    频率感知位置编码
    
    关键思想：
    - 梅尔频谱的垂直方向 = 频率维度（关键诊断信息）
    - 梅尔频谱的水平方向 = 时间维度（次要信息）
    - 为底部低中频区域（50%，约0-2000Hz）设置适度权重增强（1.2x）
    - 扩大频率范围以覆盖基频和主要谐波成分
    
    实现：
    - 为频率维度和时间维度使用可学习的分离编码
    - 为关键频率区域添加额外的可学习权重
    """
    
    def __init__(self, config, num_patches, hidden_size):
        super(FrequencyAwarePositionEmbedding, self).__init__()
        
        self.config = config
        self.num_patches = num_patches
        self.hidden_size = hidden_size
        
        # 计算patch网格尺寸
        # 对于64x64图像，patch_size=16，得到4x4=16个patches
        self.grid_size = int(math.sqrt(num_patches))
        
        # 标准位置编码（作为基线）
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, num_patches + 1, hidden_size)  # +1 for cls token
        )
        
        # 频率维度编码（可学习）
        self.frequency_embeddings = nn.Parameter(
            torch.zeros(1, self.grid_size, hidden_size)
        )
        
        # 时间维度编码（可学习）
        self.time_embeddings = nn.Parameter(
            torch.zeros(1, self.grid_size, hidden_size)
        )
        
        # 关键频率区域权重（软约束）
        # 扩大到50%配置：底部50%区域权重1.2（从1行扩大到2行）
        # 理由：0-2000Hz覆盖基频和主要谐波，包含更多诊断信息
        # 基于v1.1 (93.84%, 25%) 的扩展版本
        self.critical_freq_weight = nn.Parameter(
            torch.ones(1, self.grid_size, 1)  # shape: [1, grid_size, 1]
        )
        
        # 初始化关键频率权重（扩大到50%）
        with torch.no_grad():
            # 为底部50%的频率区域设置更高初始权重
            # 从1行(25%)扩大到2行(50%)，覆盖0-2000Hz范围
            critical_region_size = max(1, int(math.ceil(self.grid_size * 0.50)))  # 向上取整
            self.critical_freq_weight[0, :critical_region_size, :] = 1.2
        
        self.dropout = Dropout(config.transformer["dropout_rate"])
        
        # 初始化
        nn.init.trunc_normal_(self.position_embeddings, std=0.02)
        # 频率编码使用标准初始化（v1.1最优配置）
        nn.init.trunc_normal_(self.frequency_embeddings, std=0.02)  # v1.1最优值
        nn.init.trunc_normal_(self.time_embeddings, std=0.02)
        
    def forward(self, x):
        """
        Args:
            x: [batch_size, num_patches, hidden_size]
            
        Returns:
            [batch_size, num_patches, hidden_size]
        """
        B, N, D = x.shape
        
        # 1. 标准位置编码（不包含cls token）
        pos_embed = self.position_embeddings[:, 1:, :]  # [1, num_patches, hidden_size]
        
        # 2. 构建2D频率-时间编码
        # 将patches重排为2D网格：[batch, grid_size, grid_size, hidden_size]
        x_2d = x.view(B, self.grid_size, self.grid_size, D)
        
        # 频率编码（沿行广播）
        freq_embed = self.frequency_embeddings.unsqueeze(2)  # [1, grid_size, 1, hidden_size]
        freq_embed = freq_embed.expand(-1, -1, self.grid_size, -1)  # [1, grid_size, grid_size, hidden_size]
        
        # 时间编码（沿列广播）
        time_embed = self.time_embeddings.unsqueeze(1)  # [1, 1, grid_size, hidden_size]
        time_embed = time_embed.expand(-1, self.grid_size, -1, -1)  # [1, grid_size, grid_size, hidden_size]
        
        # 关键频率权重（沿行应用）
        freq_weight = self.critical_freq_weight.unsqueeze(2)  # [1, grid_size, 1, 1]
        freq_weight = freq_weight.expand(-1, -1, self.grid_size, D)  # [1, grid_size, grid_size, hidden_size]
        
        # 3. 组合编码
        # 基础位置编码 + 加权的频率编码 + 时间编码
        freq_time_embed = freq_weight * freq_embed + time_embed
        freq_time_embed = freq_time_embed.view(1, N, D)  # 展平回1D
        
        # 最终编码 = 标准位置编码 + 频率-时间编码
        # 使用适度的混合因子（v1.1最优配置）
        embeddings = pos_embed + 0.3 * freq_time_embed  # v1.1最优值
        embeddings = self.dropout(embeddings)
        
        return embeddings


# ========================================
# 2. 频率引导注意力机制
# ========================================

class FrequencyGuidedAttention(nn.Module):
    """
    频率引导注意力机制
    
    关键思想：
    - 为关键频率区域的token添加注意力偏置
    - 增强模型对诊断相关频率范围的关注
    - 通过soft bias实现，保持可学习性
    """
    
    def __init__(self, config, vis):
        super(FrequencyGuidedAttention, self).__init__()
        
        self.vis = vis
        self.num_attention_heads = config.transformer["num_heads"]
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.query = Linear(config.hidden_size, self.all_head_size)
        self.key = Linear(config.hidden_size, self.all_head_size)
        self.value = Linear(config.hidden_size, self.all_head_size)
        
        self.out = Linear(config.hidden_size, config.hidden_size)
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])
        
        self.softmax = Softmax(dim=-1)
        
        # 频率注意力偏置（可学习）
        # 为每个注意力头学习一个频率偏置向量
        num_patches = config.patches["num_patches"]
        self.frequency_bias = nn.Parameter(
            torch.zeros(self.num_attention_heads, num_patches + 1)  # +1 for cls token
        )
        
        # 初始化频率偏置（扩大到50%）
        # 为底部patches（关键频率区域）设置正偏置
        with torch.no_grad():
            grid_size = int(math.sqrt(num_patches))
            critical_region_size = max(1, int(math.ceil(grid_size * 0.50)))  # 向上取整到2行
            
            # 为关键频率区域的patches设置适度偏置
            # 扩大到50%以覆盖0-2000Hz频率范围
            for row in range(critical_region_size):
                for col in range(grid_size):
                    patch_idx = row * grid_size + col + 1  # +1因为第0个是cls token
                    if patch_idx < num_patches + 1:
                        self.frequency_bias[:, patch_idx] = 0.05
        
    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, hidden_states):
        """
        Args:
            hidden_states: [batch_size, num_tokens, hidden_size]
            
        Returns:
            attention_output: [batch_size, num_tokens, hidden_size]
            weights: attention weights (if vis=True)
        """
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        
        # 计算注意力分数
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        # 【关键创新】添加频率引导偏置
        # frequency_bias: [num_heads, num_tokens]
        # attention_scores: [batch, num_heads, num_tokens, num_tokens]
        
        # 方法1：为key添加偏置（影响被关注的位置）
        freq_bias_expanded = self.frequency_bias.unsqueeze(0).unsqueeze(2)  # [1, num_heads, 1, num_tokens]
        attention_scores = attention_scores + freq_bias_expanded
        
        # Softmax归一化
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)
        
        # 计算加权输出
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        
        return attention_output, weights


# ========================================
# 3. MLP模块（保持不变）
# ========================================

class Mlp(nn.Module):
    def __init__(self, config):
        super(Mlp, self).__init__()
        self.fc1 = Linear(config.hidden_size, config.transformer["mlp_dim"])
        self.fc2 = Linear(config.transformer["mlp_dim"], config.hidden_size)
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


# ========================================
# 4. Transformer Block
# ========================================

class Block(nn.Module):
    """频率感知Transformer Block"""
    
    def __init__(self, config, vis):
        super(Block, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = FrequencyGuidedAttention(config, vis)
    
    def forward(self, x):
        h = x
        x = self.attention_norm(x)
        x, weights = self.attn(x)
        x = x + h
        
        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h
        
        return x, weights


# ========================================
# 5. Encoder
# ========================================

class Encoder(nn.Module):
    def __init__(self, config, vis):
        super(Encoder, self).__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        
        for _ in range(config.transformer["num_layers"]):
            layer = Block(config, vis)
            self.layer.append(copy.deepcopy(layer))
    
    def forward(self, hidden_states):
        attn_weights = []
        for layer_block in self.layer:
            hidden_states, weights = layer_block(hidden_states)
            if self.vis:
                attn_weights.append(weights)
        
        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights


# ========================================
# 6. Embeddings（Patch + Position）
# ========================================

class CNNPatchEmbedding(nn.Module):
    """
    CNN-based Patch Embedding (优化版v2.0)
    受CNN在小数据集上强归纳偏置的启发
    
    关键改进：
    1. 使用GroupNorm替代BatchNorm（小数据集更稳定，不依赖batch size）
    2. 4个stage，每个stride=2（总stride=16），平滑降采样，减少信息损失
    3. 渐进式特征提取：低层→中层→高层特征
    
    架构设计：
    - Stage 1: 64x64 → 32x32 (提取低层纹理特征)
    - Stage 2: 32x32 → 16x16 (提取中层结构特征)  
    - Stage 3: 16x16 → 8x8  (提取高层语义特征)
    - Stage 4: 8x8  → 4x4  (最终patch表示)
    
    优势：
    - GroupNorm对小数据集友好，统计量更稳定
    - 渐进降采样避免信息突变，梯度流动更顺畅
    - 参数量适中（~241K vs 标准Conv2d的98K）
    """
    def __init__(self, in_channels, out_channels, patch_size, img_size):
        super(CNNPatchEmbedding, self).__init__()
        
        # 通道数配置
        hidden_dim1 = out_channels // 4  # 32 (for out_channels=128)
        hidden_dim2 = out_channels // 2  # 64
        
        # 4-stage CNN，每个stage stride=2，总降采样16倍
        self.conv_layers = nn.Sequential(
            # Stage 1: 64x64 → 32x32 (提取低层特征)
            nn.Conv2d(in_channels, hidden_dim1, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, hidden_dim1),  # 4 groups，对小batch友好
            nn.ReLU(inplace=True),
            
            # Stage 2: 32x32 → 16x16 (提取中层特征)
            nn.Conv2d(hidden_dim1, hidden_dim2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim2),  # 8 groups
            nn.ReLU(inplace=True),
            
            # Stage 3: 16x16 → 8x8 (提取高层特征)
            nn.Conv2d(hidden_dim2, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, out_channels),  # 16 groups
            nn.ReLU(inplace=True),
            
            # Stage 4: 8x8 → 4x4 (最终patch表示)
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, out_channels),  # 16 groups
            nn.ReLU(inplace=True)
        )
        
        # 验证输出尺寸（仅在初始化时）
        self._verify_output_size(in_channels, out_channels, patch_size, img_size)
    
    def _verify_output_size(self, in_channels, out_channels, patch_size, img_size):
        """验证输出尺寸是否正确"""
        with torch.no_grad():
            test_input = torch.randn(1, in_channels, img_size, img_size)
            test_output = self.conv_layers(test_input)
            expected_size = img_size // patch_size
            
            if test_output.shape[2] != expected_size or test_output.shape[3] != expected_size:
                raise ValueError(
                    f"CNNPatchEmbedding输出尺寸错误！"
                    f"期望: [{1}, {out_channels}, {expected_size}, {expected_size}], "
                    f"实际: {test_output.shape}"
                )
    
    def forward(self, x):
        """
        Args:
            x: [B, in_channels, H, W] (e.g., [B, 3, 64, 64])
        Returns:
            x: [B, out_channels, grid_size, grid_size] (e.g., [B, 128, 4, 4])
        """
        return self.conv_layers(x)


class Embeddings(nn.Module):
    """构建Patch Embeddings + Frequency-Aware Position Embeddings"""
    
    def __init__(self, config, img_size, in_channels=3, use_cnn_patch_embed=False):
        super(Embeddings, self).__init__()
        
        img_size = _pair(img_size)
        patch_size = _pair(config.patches["size"])
        
        n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
        
        # 选择patch embedding方法
        if use_cnn_patch_embed:
            # 使用CNN-based patch embedding（强归纳偏置）
            self.patch_embeddings = CNNPatchEmbedding(
                in_channels=in_channels,
                out_channels=config.hidden_size,
                patch_size=patch_size[0],  # 假设是方形patch
                img_size=img_size[0]
            )
        else:
            # 使用标准的Conv2d patch embedding
            self.patch_embeddings = Conv2d(
                in_channels=in_channels,
                out_channels=config.hidden_size,
                kernel_size=patch_size,
                stride=patch_size
            )
        
        # 【关键】使用频率感知位置编码
        self.position_embeddings = FrequencyAwarePositionEmbedding(
            config, n_patches, config.hidden_size
        )
        
        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        
        self.dropout = Dropout(config.transformer["dropout_rate"])
        
        # 初始化
        nn.init.trunc_normal_(self.cls_token, std=0.02)
    
    def forward(self, x):
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embeddings(x)  # [B, hidden_size, grid_size, grid_size]
        x = x.flatten(2)  # [B, hidden_size, num_patches]
        x = x.transpose(-1, -2)  # [B, num_patches, hidden_size]
        
        # 添加频率感知位置编码
        x = x + self.position_embeddings(x)
        
        # 添加CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        x = self.dropout(x)
        
        return x


# ========================================
# 7. Frequency-Aware Vision Transformer
# ========================================

class FrequencyAwareVisionTransformer(nn.Module):
    """
    频率感知视觉Transformer
    
    专为发电机槽楔声学诊断设计的ViT变体
    融合物理先验知识，提升小数据集性能
    """
    
    def __init__(self, config, img_size=64, num_classes=3, zero_head=False, vis=False, use_cnn_patch_embed=False):
        super(FrequencyAwareVisionTransformer, self).__init__()
        
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.classifier = config.classifier
        
        # Embeddings（含频率感知位置编码）
        self.embeddings = Embeddings(config, img_size=img_size, in_channels=3, use_cnn_patch_embed=use_cnn_patch_embed)
        
        # Encoder（含频率引导注意力）
        self.encoder = Encoder(config, vis)
        
        # Classification Head
        self.head = Linear(config.hidden_size, num_classes)
        
    def forward(self, x, labels=None):
        # Embedding
        x = self.embeddings(x)
        
        # Encoding
        x, attn_weights = self.encoder(x)
        
        # Classification（使用CLS token）
        logits = self.head(x[:, 0])
        
        if labels is not None:
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_classes), labels.view(-1))
            return loss, logits
        else:
            # 返回元组以保持与标准ViT一致的接口
            return logits, attn_weights
    
    def load_from(self, weights):
        """加载预训练权重（如果有）"""
        with torch.no_grad():
            # 这里可以添加预训练权重加载逻辑
            pass


# ========================================
# 8. 配置和构建函数
# ========================================

CONFIGS = {
    'FA-ViT-M_16': configs.get_m16_config(),  # 使用ViT-M_16的基础配置
    'FA-ViT-M_8': configs.get_fa_m8_config(),  # 使用FA-ViT-M_8的配置 (8x8 patch)
    'FA-ViT-M_4': configs.get_fa_m4_config(),  # 使用FA-ViT-M_4的配置 (4x4 patch)
    'FA-ViT-T_16': configs.get_fa_t16_config(),  # 使用FA-ViT-T_16的配置
}


def build_frequency_aware_vit(model_name='FA-ViT-M_16', img_size=64, num_classes=3, use_cnn_patch_embed=False):
    """
    构建频率感知ViT模型
    
    Args:
        model_name: 模型名称
        img_size: 输入图像尺寸
        num_classes: 分类类别数
        use_cnn_patch_embed: 是否使用CNN patch embedding（受CNN在小数据集上强归纳偏置的启发）
        
    Returns:
        model: FrequencyAwareVisionTransformer实例
    """
    config = CONFIGS[model_name]
    
    # 根据模型名称确定patch size
    if '_8' in model_name:
        patch_size = 8
        config.patches["size"] = (8, 8)
    elif '_4' in model_name:
        patch_size = 4
        config.patches["size"] = (4, 4)
    else:  # 默认 _16
        patch_size = 16
        config.patches["size"] = (16, 16)
    
    n_patches = (img_size // patch_size) * (img_size // patch_size)
    config.patches["num_patches"] = n_patches
    
    model = FrequencyAwareVisionTransformer(
        config,
        img_size=img_size,
        num_classes=num_classes,
        zero_head=False,
        vis=False,
        use_cnn_patch_embed=use_cnn_patch_embed
    )
    
    return model


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("频率感知ViT模型测试")
    print("=" * 80)
    
    # 构建模型
    model = build_frequency_aware_vit(
        model_name='FA-ViT-M_16',
        img_size=64,
        num_classes=3
    )
    
    # 测试前向传播
    batch_size = 4
    x = torch.randn(batch_size, 3, 64, 64)
    labels = torch.randint(0, 3, (batch_size,))
    
    print(f"\n输入shape: {x.shape}")
    print(f"标签shape: {labels.shape}")
    
    # 前向传播
    loss, logits = model(x, labels)
    
    print(f"\n输出logits shape: {logits.shape}")
    print(f"损失: {loss.item():.4f}")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"参数量(M): {total_params / 1e6:.2f}M")
    
    print("\n" + "=" * 80)
    print("✓ 模型测试通过！")
    print("=" * 80)

