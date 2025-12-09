"""
ViT with Frequency-Guided Attention Bias

在标准 ViT-M_16 基础上仅添加频率引导注意力偏置
用于消融实验，验证单独使用注意力偏置的效果
"""

import math
import torch
import torch.nn as nn
from torch.nn import Dropout, Softmax, Linear, LayerNorm

from models.modeling import Embeddings, Mlp, ACT2FN


class FrequencyGuidedAttention(nn.Module):
    """
    频率引导注意力机制
    
    关键思想：
    - 为关键频率区域的token添加注意力偏置
    - 增强模型对诊断相关频率范围的关注
    - 通过soft bias实现，保持可学习性
    """
    
    def __init__(self, config, vis, num_patches):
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
        self.frequency_bias = nn.Parameter(
            torch.zeros(self.num_attention_heads, num_patches + 1)  # +1 for cls token
        )
        
        # 初始化频率偏置（扩大到50%）
        # 为底部patches（关键频率区域）设置正偏置
        with torch.no_grad():
            grid_size = int(math.sqrt(num_patches))
            critical_region_size = max(1, int(math.ceil(grid_size * 0.50)))  # 50%频率范围
            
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
        
        # 为key添加偏置（影响被关注的位置）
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


class Block(nn.Module):
    """ViT Block with Frequency-Guided Attention"""
    
    def __init__(self, config, vis, num_patches):
        super(Block, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = FrequencyGuidedAttention(config, vis, num_patches)
    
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


class Encoder(nn.Module):
    """ViT Encoder with Frequency-Guided Attention"""
    
    def __init__(self, config, vis, num_patches):
        super(Encoder, self).__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        for _ in range(config.transformer["num_layers"]):
            layer = Block(config, vis, num_patches)
            self.layer.append(layer)
    
    def forward(self, hidden_states):
        attn_weights = []
        for layer_block in self.layer:
            hidden_states, weights = layer_block(hidden_states)
            if self.vis:
                attn_weights.append(weights)
        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights


class AttnBiasViT(nn.Module):
    """
    ViT with Frequency-Guided Attention Bias
    
    在标准 ViT-M_16 基础上仅添加频率引导注意力偏置
    """
    
    def __init__(self, config, img_size=64, num_classes=3, vis=False):
        super(AttnBiasViT, self).__init__()
        self.num_classes = num_classes
        self.classifier = config.classifier
        
        # 标准 Patch Embedding（与ViT-M_16相同）
        self.embeddings = Embeddings(config, img_size=img_size)
        
        # 计算 num_patches
        patch_size = config.patches["size"][0]
        num_patches = (img_size // patch_size) ** 2
        
        # Encoder with Frequency-Guided Attention
        self.encoder = Encoder(config, vis, num_patches)
        
        # Classification Head
        self.head = Linear(config.hidden_size, num_classes)
    
    def forward(self, x, labels=None):
        x = self.embeddings(x)
        x, attn_weights = self.encoder(x)
        
        logits = self.head(x[:, 0])  # 使用cls token
        
        if labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_classes), labels.view(-1))
            return loss
        else:
            return logits, attn_weights


def build_attn_bias_vit(model_type='ViT-M_16', img_size=64, num_classes=3, vis=False):
    """
    构建带频率引导注意力偏置的ViT模型
    
    Args:
        model_type: 模型类型（默认ViT-M_16）
        img_size: 输入图像尺寸
        num_classes: 分类类别数
        vis: 是否可视化注意力
    """
    from models.modeling import CONFIGS
    
    if model_type not in CONFIGS:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    config = CONFIGS[model_type]
    model = AttnBiasViT(config, img_size=img_size, num_classes=num_classes, vis=vis)
    
    return model

