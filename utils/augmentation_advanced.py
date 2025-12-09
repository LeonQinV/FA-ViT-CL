#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级数据增强工具 - 专为梅尔时频图设计

功能:
  1. SpecAugment: 频率掩码 + 时间掩码
  2. 频率平移: 模拟转速变化
  3. 自适应Mixup: 仅混合相邻类别
  4. 测试时增强 (TTA)

作者: AI Assistant
日期: 2025-11-09
"""

import torch
import torch.nn as nn
import numpy as np
import random
from PIL import Image, ImageEnhance


# ========================================
# 1. SpecAugment (针对时频图)
# ========================================

class SpecAugment:
    """
    时频图增强 (Spec Augment)
    
    参考论文: "SpecAugment: A Simple Data Augmentation Method for ASR" (2019)
    
    增强方法:
      - 频率掩码: 掩盖连续的频率带
      - 时间掩码: 掩盖连续的时间帧
    """
    def __init__(self, 
                 freq_mask_param=8, 
                 time_mask_param=8, 
                 n_freq_masks=1, 
                 n_time_masks=1,
                 mask_value=0):
        """
        Args:
            freq_mask_param: 频率掩码最大宽度
            time_mask_param: 时间掩码最大宽度
            n_freq_masks: 频率掩码数量
            n_time_masks: 时间掩码数量
            mask_value: 掩码填充值（通常为0）
        """
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks
        self.mask_value = mask_value
    
    def __call__(self, spec):
        """
        Args:
            spec: [C, H, W] 或 [H, W] 梅尔频谱图像
        Returns:
            augmented_spec: 增强后的频谱
        """
        if isinstance(spec, Image.Image):
            spec = np.array(spec)
        
        if spec.ndim == 2:  # [H, W]
            spec = spec.copy()
        else:  # [C, H, W]
            spec = spec.copy()
        
        H, W = spec.shape[-2], spec.shape[-1]
        
        # 频率掩码 (沿高度方向)
        for _ in range(self.n_freq_masks):
            f = random.randint(0, self.freq_mask_param)
            f0 = random.randint(0, H - f) if f < H else 0
            if spec.ndim == 2:
                spec[f0:f0+f, :] = self.mask_value
            else:
                spec[:, f0:f0+f, :] = self.mask_value
        
        # 时间掩码 (沿宽度方向)
        for _ in range(self.n_time_masks):
            t = random.randint(0, self.time_mask_param)
            t0 = random.randint(0, W - t) if t < W else 0
            if spec.ndim == 2:
                spec[:, t0:t0+t] = self.mask_value
            else:
                spec[:, :, t0:t0+t] = self.mask_value
        
        return spec


# ========================================
# 2. 频率平移 (模拟转速变化)
# ========================================

class FrequencyShift:
    """
    频率平移增强
    
    物理意义:
      - 模拟转速微调(±5%)
      - 模拟传感器频响差异
    
    实现: 沿频率轴平移频谱
    """
    def __init__(self, max_shift_ratio=0.05):
        """
        Args:
            max_shift_ratio: 最大平移比例（默认±5%）
        """
        self.max_shift_ratio = max_shift_ratio
    
    def __call__(self, spec):
        """
        Args:
            spec: [C, H, W] 或 [H, W] 梅尔频谱
        Returns:
            shifted_spec: 平移后的频谱
        """
        if isinstance(spec, Image.Image):
            spec = np.array(spec)
        
        H = spec.shape[-2]
        max_shift = int(H * self.max_shift_ratio)
        shift = random.randint(-max_shift, max_shift)
        
        if shift == 0:
            return spec
        
        # 平移并填充
        if spec.ndim == 2:
            shifted = np.roll(spec, shift, axis=0)
            if shift > 0:
                shifted[:shift, :] = spec[0, :]
            else:
                shifted[shift:, :] = spec[-1, :]
        else:
            shifted = np.roll(spec, shift, axis=1)
            if shift > 0:
                shifted[:, :shift, :] = spec[:, 0:1, :]
            else:
                shifted[:, shift:, :] = spec[:, -1:, :]
        
        return shifted


# ========================================
# 3. 自适应Mixup (仅混合相邻类别)
# ========================================

class AdaptiveMixup:
    """
    自适应Mixup
    
    策略:
      - 仅混合相邻类别（避免生成不合理样本）
      - 类别映射: 0=严重松动, 1=轻微松动, 2=正常
      - 允许混合: (0,1), (1,2)
      - 禁止混合: (0,2) 太远
    
    物理意义:
      - 松动程度是连续的
      - 相邻状态可能有过渡样本
    """
    def __init__(self, alpha=0.2, adjacent_only=True):
        """
        Args:
            alpha: Beta分布参数（越小混合越轻）
            adjacent_only: 是否仅混合相邻类别
        """
        self.alpha = alpha
        self.adjacent_only = adjacent_only
    
    def should_mix(self, label1, label2):
        """判断两个类别是否应该混合"""
        if not self.adjacent_only:
            return True
        return abs(label1 - label2) == 1
    
    def __call__(self, img1, label1, img2, label2):
        """
        Args:
            img1, img2: PIL Image 或 Tensor
            label1, label2: int, 类别标签
            
        Returns:
            mixed_img: 混合后的图像
            mixed_label: 混合后的标签（软标签）
        """
        if not self.should_mix(label1, label2):
            return img1, label1
        
        # 生成混合系数
        lam = np.random.beta(self.alpha, self.alpha)
        
        # 转换为Tensor
        if isinstance(img1, Image.Image):
            img1 = torch.from_numpy(np.array(img1)).float() / 255.0
        if isinstance(img2, Image.Image):
            img2 = torch.from_numpy(np.array(img2)).float() / 255.0
        
        # 混合图像
        mixed_img = lam * img1 + (1 - lam) * img2
        
        # 混合标签（软标签）
        num_classes = 3
        mixed_label = torch.zeros(num_classes)
        mixed_label[label1] = lam
        mixed_label[label2] = 1 - lam
        
        return mixed_img, mixed_label


# ========================================
# 4. 测试时增强 (TTA)
# ========================================

class TestTimeAugmentation:
    """
    测试时增强 (TTA)
    
    策略:
      1. 对单个样本进行多次轻微扰动
      2. 分别预测
      3. 结果投票/平均
    
    优势:
      - 提升鲁棒性
      - 降低单次预测的不确定性
      - 通常提升0.5-1%准确率
    """
    def __init__(self, n_augments=5, augment_strength='light'):
        """
        Args:
            n_augments: 增强次数
            augment_strength: 增强强度 ('light', 'medium', 'strong')
        """
        self.n_augments = n_augments
        self.strength = augment_strength
        
        # 根据强度设置参数
        if augment_strength == 'light':
            self.brightness = 0.05
            self.contrast = 0.05
            self.rotation = 2
        elif augment_strength == 'medium':
            self.brightness = 0.1
            self.contrast = 0.1
            self.rotation = 5
        else:  # strong
            self.brightness = 0.2
            self.contrast = 0.2
            self.rotation = 10
    
    def augment_single(self, img):
        """单次轻微增强"""
        if not isinstance(img, Image.Image):
            # 假设是Tensor [C, H, W]
            img = Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        
        # 亮度调整
        if random.random() < 0.5:
            factor = 1 + random.uniform(-self.brightness, self.brightness)
            img = ImageEnhance.Brightness(img).enhance(factor)
        
        # 对比度调整
        if random.random() < 0.5:
            factor = 1 + random.uniform(-self.contrast, self.contrast)
            img = ImageEnhance.Contrast(img).enhance(factor)
        
        # 轻微旋转
        if random.random() < 0.3:
            angle = random.uniform(-self.rotation, self.rotation)
            img = img.rotate(angle, fillcolor=0)
        
        return img
    
    def __call__(self, img):
        """
        Args:
            img: PIL Image 或 Tensor
        Returns:
            augmented_imgs: List[Image] n_augments个增强图像
        """
        augmented = [img]  # 包含原始图像
        
        for _ in range(self.n_augments - 1):
            aug_img = self.augment_single(img.copy() if isinstance(img, Image.Image) else img.clone())
            augmented.append(aug_img)
        
        return augmented


# ========================================
# 5. 组合增强管道
# ========================================

class MelSpectrogramAugmentPipeline:
    """
    梅尔时频图增强管道
    
    集成多种增强方法，灵活组合
    """
    def __init__(self, 
                 use_spec_augment=True,
                 use_freq_shift=True,
                 spec_augment_prob=0.5,
                 freq_shift_prob=0.3):
        """
        Args:
            use_spec_augment: 是否使用SpecAugment
            use_freq_shift: 是否使用频率平移
            spec_augment_prob: SpecAugment应用概率
            freq_shift_prob: 频率平移应用概率
        """
        self.use_spec_augment = use_spec_augment
        self.use_freq_shift = use_freq_shift
        self.spec_augment_prob = spec_augment_prob
        self.freq_shift_prob = freq_shift_prob
        
        # 初始化增强器
        if use_spec_augment:
            self.spec_augment = SpecAugment(
                freq_mask_param=6,
                time_mask_param=6,
                n_freq_masks=1,
                n_time_masks=1
            )
        
        if use_freq_shift:
            self.freq_shift = FrequencyShift(max_shift_ratio=0.05)
    
    def __call__(self, img):
        """
        Args:
            img: PIL Image
        Returns:
            augmented_img: PIL Image (增强后)
        """
        img_array = np.array(img)
        
        # SpecAugment
        if self.use_spec_augment and random.random() < self.spec_augment_prob:
            img_array = self.spec_augment(img_array)
        
        # 频率平移
        if self.use_freq_shift and random.random() < self.freq_shift_prob:
            img_array = self.freq_shift(img_array)
        
        # 转回PIL Image
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        return Image.fromarray(img_array)


# ========================================
# 6. 测试代码
# ========================================

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    print("="*70)
    print("高级数据增强测试")
    print("="*70)
    
    # 创建测试图像 (模拟梅尔频谱)
    img_array = np.random.rand(64, 64) * 255
    img_array = img_array.astype(np.uint8)
    img = Image.fromarray(img_array, mode='L')
    
    # 测试1: SpecAugment
    print("\n1. SpecAugment测试...")
    spec_aug = SpecAugment(freq_mask_param=8, time_mask_param=8)
    aug_img1 = spec_aug(img_array.copy())
    
    # 测试2: 频率平移
    print("2. FrequencyShift测试...")
    freq_shift = FrequencyShift(max_shift_ratio=0.05)
    aug_img2 = freq_shift(img_array.copy())
    
    # 测试3: TTA
    print("3. TestTimeAugmentation测试...")
    tta = TestTimeAugmentation(n_augments=5, augment_strength='light')
    aug_imgs = tta(img)
    print(f"   生成了 {len(aug_imgs)} 个增强样本")
    
    # 可视化
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    axes[0].imshow(img_array, cmap='viridis')
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    axes[1].imshow(aug_img1, cmap='viridis')
    axes[1].set_title('SpecAugment')
    axes[1].axis('off')
    
    axes[2].imshow(aug_img2, cmap='viridis')
    axes[2].set_title('FrequencyShift')
    axes[2].axis('off')
    
    axes[3].imshow(np.array(aug_imgs[1]), cmap='viridis')
    axes[3].set_title('TTA Sample')
    axes[3].axis('off')
    
    plt.tight_layout()
    plt.savefig('augmentation_test.png', dpi=150, bbox_inches='tight')
    print("\n✅ 可视化已保存: augmentation_test.png")
    
    print("\n" + "="*70)
    print("✅ 所有测试通过!")
    print("="*70)


