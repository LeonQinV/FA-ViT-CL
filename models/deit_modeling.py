"""
DeiT (Data-efficient Image Transformer) 模型实现
基于论文: Training data-efficient image transformers & distillation through attention
"""

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
import numpy as np
from scipy import ndimage
import models.configs as configs


class Attention(nn.Module):
    def __init__(self, config, vis):
        super(Attention, self).__init__()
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
        attention_scores = attention_scores / np.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output, weights


class Mlp(nn.Module):
    def __init__(self, config):
        super(Mlp, self).__init__()
        self.fc1 = Linear(config.hidden_size, config.transformer["mlp_dim"])
        self.fc2 = Linear(config.transformer["mlp_dim"], config.hidden_size)
        self.act_fn = nn.GELU()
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


class Embeddings(nn.Module):
    """Construct the embeddings from patch, position embeddings."""
    def __init__(self, config, img_size, in_channels=3):
        super(Embeddings, self).__init__()
        self.hybrid = None
        patch_size = config.patches["size"]
        n_patches = (img_size // patch_size[0]) * (img_size // patch_size[1])

        self.patch_embeddings = Conv2d(in_channels=in_channels,
                                       out_channels=config.hidden_size,
                                       kernel_size=patch_size,
                                       stride=patch_size)
        # DeiT使用两个token: CLS token 和 Distillation token
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches + 2, config.hidden_size))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

        self.dropout = Dropout(config.transformer["dropout_rate"])

    def forward(self, x):
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        dist_tokens = self.dist_token.expand(B, -1, -1)
        
        x = self.patch_embeddings(x)
        x = x.flatten(2)
        x = x.transpose(-1, -2)
        
        # 拼接 CLS token, Distillation token 和 patch embeddings
        x = torch.cat((cls_tokens, dist_tokens, x), dim=1)
        
        embeddings = x + self.position_embeddings
        embeddings = self.dropout(embeddings)
        return embeddings


class Block(nn.Module):
    def __init__(self, config, vis):
        super(Block, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = Attention(config, vis)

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
    def __init__(self, config, vis):
        super(Encoder, self).__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        for _ in range(config.transformer["num_layers"]):
            layer = Block(config, vis)
            self.layer.append(layer)

    def forward(self, hidden_states):
        attn_weights = []
        for layer_block in self.layer:
            hidden_states, weights = layer_block(hidden_states)
            if self.vis:
                attn_weights.append(weights)
        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights


class Transformer(nn.Module):
    def __init__(self, config, img_size, vis):
        super(Transformer, self).__init__()
        self.embeddings = Embeddings(config, img_size=img_size)
        self.encoder = Encoder(config, vis)

    def forward(self, input_ids):
        embedding_output = self.embeddings(input_ids)
        encoded, attn_weights = self.encoder(embedding_output)
        return encoded, attn_weights


class DeiT(nn.Module):
    """
    DeiT模型
    支持两种训练模式:
    1. 标准模式: 只使用CLS token进行分类
    2. 蒸馏模式: 同时使用CLS token和Distillation token
    """
    def __init__(self, config, img_size=64, num_classes=3, zero_head=False, vis=False, use_distillation=False):
        super(DeiT, self).__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.classifier = config.classifier
        self.config = config
        self.use_distillation = use_distillation

        self.vis = vis
        self.transformer = Transformer(config, img_size, vis)
        
        # 分类头
        self.head = Linear(config.hidden_size, num_classes)
        
        # 蒸馏头(可选)
        if use_distillation:
            self.head_dist = Linear(config.hidden_size, num_classes)

    def forward(self, x, labels=None, teacher_logits=None):
        """
        Args:
            x: 输入图像 [B, C, H, W]
            labels: 真实标签 [B]
            teacher_logits: 教师模型的logits [B, num_classes] (仅蒸馏模式使用)
        """
        x, attn_weights = self.transformer(x)
        
        # CLS token的输出
        logits = self.head(x[:, 0])
        
        # Distillation token的输出
        if self.use_distillation:
            logits_dist = self.head_dist(x[:, 1])
        else:
            logits_dist = None

        if labels is not None:
            loss_fct = CrossEntropyLoss()
            
            if self.use_distillation and teacher_logits is not None:
                # 蒸馏损失: 结合硬标签和软标签
                loss_ce = loss_fct(logits, labels)  # 硬标签损失
                loss_dist = loss_fct(logits_dist, labels)  # distillation head的硬标签损失
                
                # 软标签损失 (Knowledge Distillation)
                T = 3.0  # 温度参数
                soft_loss = nn.KLDivLoss(reduction='batchmean')(
                    nn.functional.log_softmax(logits_dist / T, dim=-1),
                    nn.functional.softmax(teacher_logits / T, dim=-1)
                ) * (T * T)
                
                # 总损失 = 硬标签损失 + 蒸馏损失 + 软标签损失
                loss = 0.5 * loss_ce + 0.25 * loss_dist + 0.25 * soft_loss
            else:
                # 标准训练: 只使用CLS token的硬标签损失
                loss = loss_fct(logits, labels)
            
            return loss, logits, logits_dist, attn_weights
        
        return logits, logits_dist, attn_weights

    def load_from(self, weights):
        """从预训练权重加载"""
        with torch.no_grad():
            if self.zero_head:
                nn.init.zeros_(self.head.weight)
                nn.init.zeros_(self.head.bias)
                if self.use_distillation:
                    nn.init.zeros_(self.head_dist.weight)
                    nn.init.zeros_(self.head_dist.bias)
            
            # 加载patch embedding
            self.transformer.embeddings.patch_embeddings.weight.copy_(
                self._np2th(weights["embedding/kernel"], conv=True))
            self.transformer.embeddings.patch_embeddings.bias.copy_(
                self._np2th(weights["embedding/bias"]))
            
            # 加载CLS token
            self.transformer.embeddings.cls_token.copy_(
                self._np2th(weights["cls"]))
            
            # 加载encoder norm
            self.transformer.encoder.encoder_norm.weight.copy_(
                self._np2th(weights["Transformer/encoder_norm/scale"]))
            self.transformer.encoder.encoder_norm.bias.copy_(
                self._np2th(weights["Transformer/encoder_norm/bias"]))

            # 加载position embeddings (需要调整大小以容纳distillation token)
            posemb = self._np2th(weights["Transformer/posembed_input/pos_embedding"])
            posemb_new = self.transformer.embeddings.position_embeddings
            
            if posemb.size(1) != posemb_new.size(1):
                # 插值position embeddings
                posemb_tok, posemb_grid = posemb[:, :1], posemb[0, 1:]
                gs_old = int(np.sqrt(len(posemb_grid)))
                gs_new = int(np.sqrt(posemb_new.size(1) - 2))
                
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)
                zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                posemb_grid = ndimage.zoom(posemb_grid, zoom, order=1)
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)
                
                # 为distillation token初始化position embedding
                dist_token_pe = posemb_tok.clone()
                posemb = np.concatenate([posemb_tok, dist_token_pe, posemb_grid], axis=1)
                self.transformer.embeddings.position_embeddings.copy_(self._np2th(posemb))
            else:
                self.transformer.embeddings.position_embeddings.copy_(posemb)

    def _np2th(self, weights, conv=False):
        """Convert numpy array to torch tensor"""
        if conv:
            weights = weights.transpose([3, 2, 0, 1])
        return torch.from_numpy(weights)


def get_deit_config(model_type="DeiT-S"):
    """获取DeiT配置"""
    if model_type == "DeiT-N":
        # DeiT-Nano (超超轻量级, ~0.9M参数)
        config = configs.ml_collections.ConfigDict()
        config.patches = configs.ml_collections.ConfigDict({'size': (16, 16)})
        config.hidden_size = 128
        config.transformer = configs.ml_collections.ConfigDict()
        config.transformer.mlp_dim = 512
        config.transformer.num_heads = 4
        config.transformer.num_layers = 4
        config.transformer.attention_dropout_rate = 0.0
        config.transformer.dropout_rate = 0.1
        config.classifier = 'token'
        config.representation_size = None
    elif model_type == "DeiT-M":
        # DeiT-Micro (超轻量级, ~1.3M参数)
        config = configs.ml_collections.ConfigDict()
        config.patches = configs.ml_collections.ConfigDict({'size': (16, 16)})
        config.hidden_size = 128
        config.transformer = configs.ml_collections.ConfigDict()
        config.transformer.mlp_dim = 512
        config.transformer.num_heads = 4
        config.transformer.num_layers = 6
        config.transformer.attention_dropout_rate = 0.0
        config.transformer.dropout_rate = 0.1
        config.classifier = 'token'
        config.representation_size = None
    elif model_type == "DeiT-S":
        # DeiT-Small
        config = configs.ml_collections.ConfigDict()
        config.patches = configs.ml_collections.ConfigDict({'size': (16, 16)})
        config.hidden_size = 384
        config.transformer = configs.ml_collections.ConfigDict()
        config.transformer.mlp_dim = 1536
        config.transformer.num_heads = 6
        config.transformer.num_layers = 12
        config.transformer.attention_dropout_rate = 0.0
        config.transformer.dropout_rate = 0.1
        config.classifier = 'token'
        config.representation_size = None
    elif model_type == "DeiT-B":
        # DeiT-Base (与ViT-B相同)
        config = configs.get_b16_config()
    elif model_type == "DeiT-T":
        # DeiT-Tiny
        config = configs.ml_collections.ConfigDict()
        config.patches = configs.ml_collections.ConfigDict({'size': (16, 16)})
        config.hidden_size = 192
        config.transformer = configs.ml_collections.ConfigDict()
        config.transformer.mlp_dim = 768
        config.transformer.num_heads = 3
        config.transformer.num_layers = 12
        config.transformer.attention_dropout_rate = 0.0
        config.transformer.dropout_rate = 0.1
        config.classifier = 'token'
        config.representation_size = None
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return config


DEIT_CONFIGS = {
    'DeiT-N': get_deit_config('DeiT-N'),
    'DeiT-M': get_deit_config('DeiT-M'),
    'DeiT-T': get_deit_config('DeiT-T'),
    'DeiT-S': get_deit_config('DeiT-S'),
    'DeiT-B': get_deit_config('DeiT-B'),
}

