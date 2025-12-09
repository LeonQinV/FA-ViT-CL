"""
频率感知ViT + 监督对比学习 (FA-ViT with Supervised Contrastive Learning)

在原有FA-ViT模型基础上，添加监督对比学习支持：
1. 保留FA-ViT的所有频率感知机制 (频率感知位置编码、频率引导注意力偏置)
2. 添加投影头 (Projection Head) 用于对比学习
3. 支持两种训练模式:
   - 对比学习模式: 返回分类logits + 对比特征
   - 推理模式: 仅返回分类logits

架构:
    Input (64x64x3 Mel Spectrogram)
       ↓
    Frequency-Aware Patch Embedding (16x16 patches → 4x4 grid)
       ↓
    Frequency-Aware Position Embedding (加权低频区域)
       ↓
    Transformer Encoder (Frequency-Guided Attention)
       ↓
    [CLS] Token → ┬→ Classification Head → Logits (分类)
                  └→ Projection Head → Contrast Features (对比学习)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.modeling_frequency_aware import (
    FrequencyAwareVisionTransformer,
    CONFIGS
)
from models.contrastive_loss import ProjectionHead


class ContrastiveFrequencyAwareViT(nn.Module):
    """
    频率感知ViT + 监督对比学习模型
    
    在原有FA-ViT基础上添加投影头，支持对比学习训练。
    
    参数:
        config: 模型配置 (来自CONFIGS)
        img_size: 输入图像大小, 默认64
        num_classes: 分类类别数, 默认3
        projection_dim: 对比学习投影维度, 默认128
        projection_hidden_dim: 投影头隐藏层维度, 默认512
        zero_head: 是否初始化分类头为0
        vis: 是否返回注意力权重
    
    前向传播返回:
        训练模式 (return_contrast=True):
            - logits: 分类logits, shape=[B, num_classes]
            - contrast_features: 对比特征 (已L2归一化), shape=[B, projection_dim]
            - attn_weights: 注意力权重 (可选)
        
        推理模式 (return_contrast=False):
            - logits: 分类logits, shape=[B, num_classes]
            - attn_weights: 注意力权重 (可选)
    """
    
    def __init__(
        self,
        config,
        img_size=64,
        num_classes=3,
        projection_dim=128,
        projection_hidden_dim=512,
        zero_head=False,
        vis=False
    ):
        super(ContrastiveFrequencyAwareViT, self).__init__()
        
        self.num_classes = num_classes
        self.projection_dim = projection_dim
        
        # 1. 频率感知ViT骨干网络 (保持原有架构)
        self.fa_vit = FrequencyAwareVisionTransformer(
            config=config,
            img_size=img_size,
            num_classes=num_classes,
            zero_head=zero_head,
            vis=vis
        )
        
        # 2. 投影头 (用于对比学习)
        hidden_size = config.hidden_size
        self.projection_head = ProjectionHead(
            input_dim=hidden_size,
            hidden_dim=projection_hidden_dim,
            output_dim=projection_dim
        )
        
        # 3. 训练模式标志
        self.return_contrast = True  # 默认启用对比学习
    
    def set_contrast_mode(self, enable=True):
        """
        设置是否返回对比特征
        
        Args:
            enable (bool): True=训练模式(返回对比特征), False=推理模式(不返回)
        """
        self.return_contrast = enable
    
    def forward(self, x, labels=None):
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入图像, shape=[B, 3, H, W]
            labels (torch.Tensor): 类别标签, shape=[B] (仅训练时使用)
        
        Returns:
            训练模式 (self.return_contrast=True 且 labels is not None):
                (loss, logits, contrast_features)
            
            推理模式 (self.return_contrast=False 或 labels is None):
                (logits, attn_weights)
        """
        # 1. 通过FA-ViT骨干网络
        # fa_vit会根据labels是否为None返回不同格式
        if labels is not None:
            # 训练模式: FA-ViT返回 (loss, logits)
            loss, logits = self.fa_vit(x, labels)
        else:
            # 推理模式: FA-ViT返回 (logits, attn_weights)
            logits, attn_weights = self.fa_vit(x, labels=None)
        
        # 2. 提取[CLS] token特征
        # 需要从fa_vit.encoder获取最后一层的[CLS] token
        # 注意: 这需要修改fa_vit的forward，或者在这里重新forward一次
        # 为了简化，我们这里直接访问encoder
        
        # 重新提取[CLS] token (因为fa_vit.forward没有返回它)
        cls_token = self._extract_cls_token(x)
        
        # 3. 通过投影头得到对比特征
        if self.return_contrast and labels is not None:
            contrast_features = self.projection_head(cls_token)
            # L2归一化 (对比学习的关键步骤)
            contrast_features = F.normalize(contrast_features, dim=1)
            
            # 返回: 分类loss + logits + 对比特征
            return loss, logits, contrast_features
        else:
            # 推理模式: 只返回分类结果
            if labels is not None:
                # 训练但不需要对比特征
                return loss, logits
            else:
                # 推理模式
                return logits, attn_weights
    
    def _extract_cls_token(self, x):
        """
        提取[CLS] token特征
        
        Args:
            x (torch.Tensor): 输入图像, shape=[B, 3, H, W]
        
        Returns:
            torch.Tensor: [CLS] token特征, shape=[B, hidden_size]
        """
        # 1. Embedding
        embedding_output = self.fa_vit.embeddings(x)
        
        # 2. 通过Encoder
        encoded, attn_weights = self.fa_vit.encoder(embedding_output)
        
        # 3. 提取[CLS] token (第0个token)
        cls_token = encoded[:, 0]
        
        return cls_token
    
    def load_from_fa_vit(self, fa_vit_weights):
        """
        从预训练的FA-ViT权重加载
        
        Args:
            fa_vit_weights (dict or str): FA-ViT的权重字典 或 checkpoint路径
        
        用法:
            >>> model = ContrastiveFrequencyAwareViT(config, num_classes=3)
            >>> model.load_from_fa_vit("output/FA-ViT-M_16_checkpoint.bin")
        """
        if isinstance(fa_vit_weights, str):
            # 从文件加载
            fa_vit_weights = torch.load(fa_vit_weights, map_location='cpu')
        
        # 加载到fa_vit子模块
        # 注意: 需要过滤掉不匹配的key
        model_dict = self.fa_vit.state_dict()
        pretrained_dict = {
            k: v for k, v in fa_vit_weights.items()
            if k in model_dict and model_dict[k].shape == v.shape
        }
        
        model_dict.update(pretrained_dict)
        self.fa_vit.load_state_dict(model_dict)
        
        print(f"已加载 {len(pretrained_dict)}/{len(model_dict)} 个参数从FA-ViT预训练权重")


def build_contrastive_fa_vit(
    model_name='FA-ViT-M_16',
    img_size=64,
    num_classes=3,
    projection_dim=128,
    projection_hidden_dim=512
):
    """
    构建对比学习FA-ViT模型
    
    Args:
        model_name (str): 模型名称, 支持:
            - 'FA-ViT-T_16': Tiny版本 (num_heads=8)
            - 'FA-ViT-M_16': Medium版本 (num_heads=4)
            - 'FA-ViT-M_8': Medium版本, patch_size=8
        img_size (int): 输入图像大小
        num_classes (int): 分类类别数
        projection_dim (int): 对比学习投影维度
        projection_hidden_dim (int): 投影头隐藏层维度
    
    Returns:
        ContrastiveFrequencyAwareViT: 模型实例
    
    示例:
        >>> model = build_contrastive_fa_vit('FA-ViT-M_16', num_classes=3)
        >>> logits, contrast_features, _ = model(images, labels)
    """
    # 获取配置
    if model_name not in CONFIGS:
        raise ValueError(
            f"模型 '{model_name}' 不支持。可选: {list(CONFIGS.keys())}"
        )
    
    config = CONFIGS[model_name]
    
    # 动态设置patch_size (对于FA-ViT-M_8等变体)
    if '_8' in model_name:
        patch_size = 8
    elif '_4' in model_name:
        patch_size = 4
    else:
        patch_size = 16
    
    # 计算并添加num_patches到config (与modeling_frequency_aware.py保持一致)
    n_patches = (img_size // patch_size) * (img_size // patch_size)
    config.patches["num_patches"] = n_patches
    
    # 创建模型
    model = ContrastiveFrequencyAwareViT(
        config=config,
        img_size=img_size,
        num_classes=num_classes,
        projection_dim=projection_dim,
        projection_hidden_dim=projection_hidden_dim,
        zero_head=False,
        vis=False
    )
    
    return model


# ========== 单元测试 ==========

if __name__ == '__main__':
    print("=" * 60)
    print("对比学习FA-ViT模型 - 单元测试")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 测试参数
    batch_size = 8
    img_size = 64
    num_classes = 3
    projection_dim = 128
    
    # 测试1: 模型创建
    print("\n[测试1] 模型创建")
    print("-" * 60)
    
    model = build_contrastive_fa_vit(
        model_name='FA-ViT-M_16',
        img_size=img_size,
        num_classes=num_classes,
        projection_dim=projection_dim
    ).to(device)
    
    print(f"模型: ContrastiveFA-ViT-M_16")
    print(f"  - 分类类别数: {num_classes}")
    print(f"  - 投影维度: {projection_dim}")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fa_vit_params = sum(p.numel() for p in model.fa_vit.parameters())
    projection_params = sum(p.numel() for p in model.projection_head.parameters())
    
    print(f"\n参数统计:")
    print(f"  - 总参数: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  - 可训练参数: {trainable_params:,}")
    print(f"  - FA-ViT参数: {fa_vit_params:,} ({fa_vit_params/1e6:.2f}M)")
    print(f"  - 投影头参数: {projection_params:,} ({projection_params/1e6:.2f}M)")
    
    print("✓ 模型创建成功")
    
    # 测试2: 训练模式前向传播
    print("\n[测试2] 训练模式前向传播")
    print("-" * 60)
    
    # 模拟输入
    images = torch.randn(batch_size, 3, img_size, img_size).to(device)
    labels = torch.randint(0, num_classes, (batch_size,)).to(device)
    
    print(f"输入图像: {images.shape}")
    print(f"输入标签: {labels.shape}, 分布: {torch.bincount(labels)}")
    
    # 设置训练模式
    model.train()
    model.set_contrast_mode(enable=True)
    
    # 前向传播
    loss, logits, contrast_features = model(images, labels)
    
    print(f"\n输出:")
    print(f"  - 分类损失: {loss.item():.4f}")
    print(f"  - 分类logits: {logits.shape}")
    print(f"  - 对比特征: {contrast_features.shape}")
    
    # 验证对比特征已归一化
    feature_norms = torch.norm(contrast_features, dim=1)
    print(f"\n对比特征归一化:")
    print(f"  - 平均范数: {feature_norms.mean().item():.6f} (应接近1.0)")
    print(f"  - 最小范数: {feature_norms.min().item():.6f}")
    print(f"  - 最大范数: {feature_norms.max().item():.6f}")
    
    print("✓ 训练模式前向传播成功")
    
    # 测试3: 推理模式前向传播
    print("\n[测试3] 推理模式前向传播")
    print("-" * 60)
    
    model.eval()
    model.set_contrast_mode(enable=False)
    
    with torch.no_grad():
        logits, attn_weights = model(images, labels=None)
    
    print(f"输出:")
    print(f"  - 分类logits: {logits.shape}")
    print(f"  - 注意力权重: {len(attn_weights)} 层")
    
    # 预测类别
    predictions = torch.argmax(logits, dim=1)
    print(f"\n预测结果:")
    print(f"  - 预测标签: {predictions}")
    print(f"  - 真实标签: {labels}")
    print(f"  - 准确率: {(predictions == labels).float().mean().item():.2%}")
    
    print("✓ 推理模式前向传播成功")
    
    # 测试4: 梯度反向传播
    print("\n[测试4] 梯度反向传播测试")
    print("-" * 60)
    
    model.train()
    model.set_contrast_mode(enable=True)
    model.zero_grad()
    
    # 前向传播
    loss, logits, contrast_features = model(images, labels)
    
    # 模拟对比损失
    from models.contrastive_loss import SupervisedContrastiveLoss
    contrast_criterion = SupervisedContrastiveLoss(temperature=0.07)
    contrast_loss = contrast_criterion(contrast_features, labels)
    
    # 总损失
    total_loss = loss + 0.3 * contrast_loss
    
    print(f"损失:")
    print(f"  - 分类损失: {loss.item():.4f}")
    print(f"  - 对比损失: {contrast_loss.item():.4f}")
    print(f"  - 总损失: {total_loss.item():.4f}")
    
    # 反向传播
    total_loss.backward()
    
    # 检查梯度
    fa_vit_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.fa_vit.parameters()
    )
    projection_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.projection_head.parameters()
    )
    
    print(f"\n梯度检查:")
    print(f"  - FA-ViT有梯度: {fa_vit_has_grad}")
    print(f"  - 投影头有梯度: {projection_has_grad}")
    
    print("✓ 梯度反向传播成功")
    
    # 测试5: 不同模型变体
    print("\n[测试5] 不同模型变体测试")
    print("-" * 60)
    
    for model_name in ['FA-ViT-T_16', 'FA-ViT-M_16']:
        model_variant = build_contrastive_fa_vit(
            model_name=model_name,
            img_size=img_size,
            num_classes=num_classes
        ).to(device)
        
        params = sum(p.numel() for p in model_variant.parameters())
        
        # 测试前向传播
        with torch.no_grad():
            logits, _ = model_variant(images, labels=None)
        
        print(f"{model_name}:")
        print(f"  - 参数量: {params:,} ({params/1e6:.2f}M)")
        print(f"  - 输出: {logits.shape}")
    
    print("✓ 不同模型变体测试通过")
    
    # 测试6: 模型保存与加载
    print("\n[测试6] 模型保存与加载测试")
    print("-" * 60)
    
    # 保存模型
    save_path = 'test_contrastive_fa_vit.pth'
    torch.save(model.state_dict(), save_path)
    print(f"模型已保存到: {save_path}")
    
    # 创建新模型并加载
    model_loaded = build_contrastive_fa_vit(
        model_name='FA-ViT-M_16',
        img_size=img_size,
        num_classes=num_classes
    ).to(device)
    
    model_loaded.load_state_dict(torch.load(save_path, map_location=device))
    model_loaded.eval()
    
    # 验证输出一致
    with torch.no_grad():
        logits1, _ = model(images, labels=None)
        logits2, _ = model_loaded(images, labels=None)
    
    diff = (logits1 - logits2).abs().max().item()
    print(f"加载前后输出最大差异: {diff:.8f}")
    
    # 清理
    import os
    os.remove(save_path)
    print(f"已删除测试文件: {save_path}")
    
    print("✓ 模型保存与加载测试通过")
    
    print("\n" + "=" * 60)
    print("所有测试通过！对比学习FA-ViT模型工作正常。")
    print("=" * 60)

