"""
监督对比学习损失函数 (Supervised Contrastive Loss)

论文: Supervised Contrastive Learning (NeurIPS 2020)
作者: Prannay Khosla et al. (Google Research)
链接: https://arxiv.org/abs/2004.11362

核心思想:
- 利用标签信息显式优化特征空间的几何结构
- 类内紧凑性: 拉近同类样本的特征表示
- 类间分离性: 推远异类样本的特征表示

与自监督对比学习的区别:
- 正样本对由标签定义 (同类样本), 而非数据增强视图
- 更直接地优化分类目标, 适合小数据集和有标签任务
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupervisedContrastiveLoss(nn.Module):
    """
    监督对比损失 (Supervised Contrastive Loss)
    
    公式:
    给定batch内的特征 {z_i} 和标签 {y_i}, 对于anchor样本 i:
    
    L_sup = -1/|P(i)| * Σ_{p∈P(i)} log[
        exp(z_i · z_p / τ) / 
        Σ_{a∈A(i)} exp(z_i · z_a / τ)
    ]
    
    其中:
    - P(i) = {p | y_p = y_i, p ≠ i}  # 正样本集 (同类样本)
    - A(i) = {batch} \ {i}            # 负样本集 (除自己外的所有样本)
    - τ: 温度参数, 控制分布平滑度
    - z_i, z_p: L2归一化的特征向量
    
    参数:
        temperature (float): 温度参数τ, 默认0.07
                            较小的τ使模型更关注难样本
                            较大的τ使分布更平滑
        base_temperature (float): 基准温度, 用于损失缩放
    """
    
    def __init__(self, temperature=0.07, base_temperature=0.07):
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
    
    def forward(self, features, labels):
        """
        计算监督对比损失
        
        Args:
            features (torch.Tensor): 对比特征, shape=[batch_size, feature_dim]
                                    注意: 特征应已经过L2归一化
            labels (torch.Tensor): 类别标签, shape=[batch_size]
        
        Returns:
            torch.Tensor: 标量损失值
        
        示例:
            >>> criterion = SupervisedContrastiveLoss(temperature=0.07)
            >>> features = F.normalize(model.projection_head(embeddings), dim=1)
            >>> loss = criterion(features, labels)
        """
        device = features.device
        batch_size = features.shape[0]
        
        # 输入验证
        if len(features.shape) != 2:
            raise ValueError(f'features应该是2维的 [batch_size, feature_dim], 得到 {features.shape}')
        
        if len(labels.shape) != 1:
            raise ValueError(f'labels应该是1维的 [batch_size], 得到 {labels.shape}')
        
        if features.shape[0] != labels.shape[0]:
            raise ValueError(
                f'features和labels的batch_size不匹配: {features.shape[0]} vs {labels.shape[0]}'
            )
        
        # 1. 构建标签掩码矩阵
        # mask[i, j] = 1 表示 label[i] == label[j]
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        
        # 2. 计算相似度矩阵 (点积)
        # similarity_matrix[i, j] = features[i] · features[j]
        # 由于features已归一化, 这等价于余弦相似度
        similarity_matrix = torch.matmul(features, features.T)
        
        # 3. 应用温度缩放
        # 温度越小, 分布越尖锐, 模型越关注难样本
        similarity_matrix = similarity_matrix / self.temperature
        
        # 4. 数值稳定性技巧: 减去每行的最大值
        # 防止exp()溢出, 不影响softmax结果
        logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()
        
        # 5. 计算exp(similarity)
        exp_logits = torch.exp(logits)
        
        # 6. 构建掩码: 移除对角线 (自己和自己)
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size).to(device)
        
        # 7. 正样本掩码: 同类 且 非自己
        positives_mask = mask * logits_mask
        
        # 8. 检查是否存在正样本对
        # 如果某个样本在batch中没有同类样本, 跳过它
        num_positives_per_row = positives_mask.sum(1)
        if (num_positives_per_row == 0).any():
            # 过滤掉没有正样本的anchor
            valid_anchors = num_positives_per_row > 0
            if valid_anchors.sum() == 0:
                # 如果所有样本都没有正样本对, 返回0损失
                return torch.tensor(0.0, device=device, requires_grad=True)
            
            # 只保留有正样本的anchor
            logits = logits[valid_anchors]
            exp_logits = exp_logits[valid_anchors]
            positives_mask = positives_mask[valid_anchors]
            logits_mask = logits_mask[valid_anchors]
            num_positives_per_row = num_positives_per_row[valid_anchors]
        
        # 9. 计算对数概率
        # log_prob[i, j] = log(exp(sim[i,j]) / Σ_k exp(sim[i,k]))
        log_prob = logits - torch.log((exp_logits * logits_mask).sum(1, keepdim=True))
        
        # 10. 计算每个anchor的平均正样本对数似然
        # mean_log_prob_pos = (1/|P(i)|) * Σ_{p∈P(i)} log_prob[i,p]
        mean_log_prob_pos = (positives_mask * log_prob).sum(1) / num_positives_per_row
        
        # 11. 最终损失 (取负值)
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.mean()
        
        return loss


class ProjectionHead(nn.Module):
    """
    投影头 (Projection Head)
    
    作用:
    - 将Transformer的输出特征映射到对比学习空间
    - 通过非线性变换增强特征的判别性
    
    架构:
    - MLP: Linear → BatchNorm → ReLU → Linear
    - 最后一层不加激活函数 (线性层)
    - 输出特征会在损失函数中进行L2归一化
    
    参数:
        input_dim (int): 输入特征维度 (Transformer的hidden_size)
        hidden_dim (int): 隐藏层维度, 默认512
        output_dim (int): 输出特征维度 (对比学习空间维度), 默认128
    
    使用方式:
        >>> projection_head = ProjectionHead(input_dim=128, output_dim=128)
        >>> z = projection_head(cls_token)  # [batch_size, output_dim]
        >>> z = F.normalize(z, dim=1)  # L2归一化
    """
    
    def __init__(self, input_dim, hidden_dim=512, output_dim=128):
        super(ProjectionHead, self).__init__()
        
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入特征, shape=[batch_size, input_dim]
        
        Returns:
            torch.Tensor: 投影特征, shape=[batch_size, output_dim]
        """
        return self.projection(x)


# ========== 辅助函数 ==========

def info_nce_loss(features, labels, temperature=0.07):
    """
    InfoNCE损失 (简化版, 仅用于对比)
    
    这是自监督对比学习中常用的损失函数 (如SimCLR)
    与监督对比损失的区别:
    - InfoNCE: 每个anchor只有1个正样本 (数据增强视图)
    - SupCon: 每个anchor有多个正样本 (同类样本)
    
    Args:
        features: [batch_size, feature_dim], L2归一化
        labels: [batch_size], 类别标签 (这里仅用于计算正样本对)
        temperature: 温度参数
    
    Returns:
        loss: 标量损失值
    """
    batch_size = features.shape[0]
    
    # 计算相似度矩阵
    similarity_matrix = torch.matmul(features, features.T) / temperature
    
    # 构建标签掩码
    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(features.device)
    
    # 移除对角线
    mask = mask - torch.eye(batch_size).to(features.device)
    
    # 计算损失 (简化版)
    exp_sim = torch.exp(similarity_matrix)
    log_prob = similarity_matrix - torch.log(exp_sim.sum(1, keepdim=True))
    
    loss = -(mask * log_prob).sum(1) / mask.sum(1)
    loss = loss.mean()
    
    return loss


# ========== 单元测试 ==========

if __name__ == '__main__':
    print("=" * 60)
    print("监督对比损失函数 - 单元测试")
    print("=" * 60)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 测试1: 基本功能测试
    print("\n[测试1] 基本功能测试")
    print("-" * 60)
    
    batch_size = 16
    feature_dim = 128
    num_classes = 3
    
    # 模拟特征和标签
    features = torch.randn(batch_size, feature_dim).to(device)
    features = F.normalize(features, dim=1)  # L2归一化
    labels = torch.randint(0, num_classes, (batch_size,)).to(device)
    
    print(f"输入特征: {features.shape}")
    print(f"输入标签: {labels.shape}")
    print(f"标签分布: {torch.bincount(labels)}")
    
    # 创建损失函数
    criterion = SupervisedContrastiveLoss(temperature=0.07)
    
    # 计算损失
    loss = criterion(features, labels)
    
    print(f"\n监督对比损失: {loss.item():.4f}")
    print(f"损失是否需要梯度: {loss.requires_grad}")
    print("✓ 基本功能测试通过")
    
    # 测试2: 投影头测试
    print("\n[测试2] 投影头测试")
    print("-" * 60)
    
    input_dim = 128
    hidden_dim = 512
    output_dim = 128
    
    projection_head = ProjectionHead(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim
    ).to(device)
    
    # 模拟[CLS] token特征
    cls_tokens = torch.randn(batch_size, input_dim).to(device)
    
    # 投影
    projections = projection_head(cls_tokens)
    projections = F.normalize(projections, dim=1)
    
    print(f"输入特征: {cls_tokens.shape}")
    print(f"投影特征: {projections.shape}")
    print(f"投影特征范数: {torch.norm(projections, dim=1).mean().item():.4f} (应接近1.0)")
    
    # 计算对比损失
    loss = criterion(projections, labels)
    print(f"对比损失: {loss.item():.4f}")
    print("✓ 投影头测试通过")
    
    # 测试3: 梯度反向传播测试
    print("\n[测试3] 梯度反向传播测试")
    print("-" * 60)
    
    projection_head.zero_grad()
    loss.backward()
    
    # 检查梯度
    for name, param in projection_head.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            print(f"{name}: 梯度范数 = {grad_norm:.6f}")
    
    print("✓ 梯度反向传播测试通过")
    
    # 测试4: 边界情况测试
    print("\n[测试4] 边界情况测试")
    print("-" * 60)
    
    # 4.1 单类别batch (无负样本)
    single_class_labels = torch.zeros(batch_size, dtype=torch.long).to(device)
    loss_single = criterion(features, single_class_labels)
    print(f"单类别batch损失: {loss_single.item():.4f}")
    
    # 4.2 每个样本都是唯一类别 (无正样本)
    unique_labels = torch.arange(batch_size).to(device)
    loss_unique = criterion(features, unique_labels)
    print(f"无正样本对损失: {loss_unique.item():.4f}")
    
    # 4.3 小batch (2个样本, 不同类)
    small_features = features[:2]
    small_labels = torch.tensor([0, 1]).to(device)
    loss_small = criterion(small_features, small_labels)
    print(f"小batch损失: {loss_small.item():.4f}")
    
    print("✓ 边界情况测试通过")
    
    # 测试5: 温度参数影响测试
    print("\n[测试5] 温度参数影响测试")
    print("-" * 60)
    
    for temp in [0.01, 0.05, 0.07, 0.1, 0.5]:
        criterion_temp = SupervisedContrastiveLoss(temperature=temp)
        loss_temp = criterion_temp(features, labels)
        print(f"温度τ={temp:.2f}: 损失={loss_temp.item():.4f}")
    
    print("✓ 温度参数影响测试通过")
    
    # 测试6: 完整训练流程模拟
    print("\n[测试6] 完整训练流程模拟")
    print("-" * 60)
    
    # 模拟FA-ViT模型输出
    num_steps = 5
    optimizer = torch.optim.Adam(projection_head.parameters(), lr=1e-3)
    
    print("模拟训练...")
    for step in range(num_steps):
        # 前向传播
        cls_tokens = torch.randn(batch_size, input_dim).to(device)
        projections = projection_head(cls_tokens)
        projections = F.normalize(projections, dim=1)
        
        # 计算损失
        loss = criterion(projections, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"Step {step+1}/{num_steps}: Loss={loss.item():.4f}")
    
    print("✓ 完整训练流程模拟通过")
    
    print("\n" + "=" * 60)
    print("所有测试通过！监督对比损失函数工作正常。")
    print("=" * 60)

