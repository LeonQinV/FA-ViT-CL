#!/usr/bin/env python3
"""
ViT with Frequency-Guided Attention Bias - K-fold训练脚本

在标准 ViT-M_16 基础上仅添加频率引导注意力偏置
用于消融实验
"""

import argparse
import os
import re
import subprocess
import sys
from statistics import mean, pstdev
from typing import Tuple


def calculate_vit_complexity(img_size=64) -> Tuple[float, float]:
    """
    计算ViT-M_16模型参数量和GFLOPS
    
    Args:
        img_size: 输入图像尺寸
    
    Returns:
        (params_millions, gflops)
    """
    # ViT-M_16 配置（与标准ViT-M_16相同）
    hidden_size = 128
    mlp_dim = 512
    num_heads = 4
    num_layers = 6
    patch_size = 16
    num_classes = 3
    
    # 计算参数量
    # Patch Embedding
    patch_embed_params = 3 * hidden_size * patch_size * patch_size
    
    # Position Embedding
    num_patches = (img_size // patch_size) ** 2
    pos_embed_params = (num_patches + 1) * hidden_size  # +1 for CLS token
    
    # CLS Token
    cls_token_params = hidden_size
    
    # Single Transformer Layer (标准 ViT with Attention Bias)
    qkv_params = 3 * hidden_size * hidden_size
    attn_out_params = hidden_size * hidden_size
    mlp1_params = hidden_size * mlp_dim
    mlp2_params = mlp_dim * hidden_size
    ln_params = 2 * hidden_size * 2  # 2 LayerNorms
    
    # 频率引导注意力偏置参数
    freq_bias_params = num_heads * (num_patches + 1)
    
    single_layer_params = qkv_params + attn_out_params + mlp1_params + mlp2_params + ln_params + freq_bias_params
    total_transformer_params = single_layer_params * num_layers
    
    # Final LayerNorm and Classification Head
    final_ln_params = hidden_size * 2
    head_params = hidden_size * num_classes
    
    total_params = (patch_embed_params + pos_embed_params + cls_token_params +
                   total_transformer_params + final_ln_params + head_params)
    params_millions = total_params / 1e6
    
    # 计算GFLOPS（与标准ViT相同，注意力偏置计算量可忽略）
    seq_len = num_patches + 1  # 包含CLS token
    
    # Patch Embedding FLOPS
    patch_embed_flops = (3 * patch_size * patch_size) * hidden_size * num_patches
    
    # Transformer Layers FLOPS
    layer_flops = 0
    for _ in range(num_layers):
        # QKV projection
        qkv_flops = seq_len * hidden_size * 3 * hidden_size
        
        # Attention computation
        head_dim = hidden_size // num_heads
        qk_flops = num_heads * seq_len * seq_len * head_dim
        av_flops = num_heads * seq_len * seq_len * head_dim
        
        # Attention output projection
        attn_out_flops = seq_len * hidden_size * hidden_size
        
        # MLP FLOPS
        mlp1_flops = seq_len * hidden_size * mlp_dim
        mlp2_flops = seq_len * mlp_dim * hidden_size
        
        layer_flops += (qkv_flops + qk_flops + av_flops + attn_out_flops + 
                       mlp1_flops + mlp2_flops)
    
    # Classification Head FLOPS
    head_flops = hidden_size * num_classes
    
    total_flops = patch_embed_flops + layer_flops + head_flops
    gflops = total_flops / 1e9
    
    return params_millions, gflops


def parse_test_summary(summary_file):
    """解析测试结果文件"""
    if not os.path.exists(summary_file):
        return None
    
    try:
        with open(summary_file, 'r', encoding='utf-8') as f:
            content = f.read()
    except:
        try:
            with open(summary_file, 'r', encoding='gbk') as f:
                content = f.read()
        except:
            return None
    
    # 解析准确率
    acc_match = re.search(r'Test Accuracy:\s*(\d+\.\d+)%', content)
    # 解析损失
    loss_match = re.search(r'Test Loss:\s*(\d+\.\d+)', content)
    # 解析F1-Score
    f1_match = re.search(r'Weighted F1-Score:\s*(\d+\.\d+)%', content)
    # 解析推理延迟
    latency_match = re.search(r'Inference Latency:\s*(\d+\.\d+)\s*ms/sample', content)
    
    if acc_match and loss_match and f1_match:
        result = {
            'accuracy': float(acc_match.group(1)),
            'loss': float(loss_match.group(1)),
            'f1_score': float(f1_match.group(1)),
            'latency': float(latency_match.group(1)) if latency_match else 0.0
        }
        return result
    return None


def main():
    parser = argparse.ArgumentParser(description='AttnBias-ViT K-fold训练')
    parser.add_argument('--kfold_root', default='kfold_gs_05_mel_simple',
                       help='K-fold数据根目录')
    parser.add_argument('--output_root', default='output_kfold_attn_bias_vit',
                       help='输出根目录')
    parser.add_argument('--folds', type=int, default=5,
                       help='fold数量')
    parser.add_argument('--model_type', type=str, default='ViT-M_16',
                       help='模型类型')
    parser.add_argument('--img_size', type=int, default=64,
                       help='输入图像尺寸')
    parser.add_argument('--num_classes', type=int, default=3,
                       help='分类类别数')
    parser.add_argument('--num_epochs', type=int, default=150,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=3e-3,
                       help='学习率')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    print("=" * 100)
    print("AttnBias-ViT-M_16 K-Fold交叉验证")
    print("=" * 100)
    print(f"模型: ViT-M_16 + 频率引导注意力偏置")
    print(f"数据集: {args.kfold_root}")
    print(f"Fold数: {args.folds}")
    print(f"训练轮数: {args.num_epochs}")
    print(f"学习率: {args.learning_rate}")
    print(f"批次大小: {args.batch_size}")
    print("=" * 100)
    
    # 存储测试结果
    test_results = []
    
    # 对每个fold进行训练和测试
    for fold_idx in range(1, args.folds + 1):
        print(f"\n{'=' * 100}")
        print(f"Fold {fold_idx}/{args.folds}")
        print("=" * 100)
        
        fold_dir = os.path.join(args.kfold_root, f"fold_{fold_idx}")
        output_dir = os.path.join(args.output_root, f"fold_{fold_idx}")
        
        # 训练
        print(f"\n训练 Fold {fold_idx}...")
        train_cmd = [
            'python', 'train_attn_bias_vit.py',
            '--name', f'attn_bias_vit_fold_{fold_idx}',
            '--data_dir', fold_dir,
            '--output_dir', output_dir,
            '--model_type', args.model_type,
            '--img_size', str(args.img_size),
            '--num_classes', str(args.num_classes),
            '--num_epochs', str(args.num_epochs),
            '--train_batch_size', str(args.batch_size),
            '--eval_batch_size', str(args.batch_size),
            '--learning_rate', str(args.learning_rate),
            '--seed', str(args.seed)
        ]
        
        result = subprocess.run(train_cmd)
        if result.returncode != 0:
            print(f"✗ Fold {fold_idx} 训练失败")
            continue
        
        # 测试
        print(f"\n测试 Fold {fold_idx}...")
        test_cmd = [
            'python', 'test_attn_bias_vit.py',
            '--name', f'attn_bias_vit_fold_{fold_idx}',
            '--data_dir', fold_dir,
            '--checkpoint', os.path.join(output_dir, f'attn_bias_vit_fold_{fold_idx}_checkpoint.bin'),
            '--model_type', args.model_type,
            '--img_size', str(args.img_size),
            '--num_classes', str(args.num_classes),
            '--output_dir', output_dir
        ]
        
        result = subprocess.run(test_cmd)
        if result.returncode != 0:
            print(f"✗ Fold {fold_idx} 测试失败")
            continue
        
        # 解析测试结果
        summary_file = os.path.join(output_dir, 'test_summary.txt')
        result_data = parse_test_summary(summary_file)
        
        if result_data:
            result_data['fold'] = fold_idx
            test_results.append(result_data)
            print(f"✓ Fold {fold_idx} 完成 - Acc: {result_data['accuracy']:.2f}%, F1: {result_data['f1_score']:.2f}%")
        else:
            print(f"✗ Fold {fold_idx} 无法解析测试结果")
    
    # 统计结果
    print("\n" + "=" * 100)
    print("K-Fold交叉验证结果汇总")
    print("=" * 100)
    
    if not test_results:
        print("\n✗ 没有成功的测试结果")
        return
    
    # 打印每个fold的结果
    print(f"\n{'Fold':<10}{'Accuracy':<20}{'Loss':<20}{'F1-Score':<20}")
    print("-" * 100)
    
    for result in test_results:
        print(
            f"{result['fold']:<10}"
            f"{result['accuracy']:.2f}%{'':<13}"
            f"{result['loss']:.4f}{'':<15}"
            f"{result['f1_score']:.2f}%{'':<13}"
        )
    
    # 计算平均值和标准差
    accuracies = [r['accuracy'] for r in test_results]
    losses = [r['loss'] for r in test_results]
    f1_scores = [r['f1_score'] for r in test_results]
    latencies = [r['latency'] for r in test_results]
    
    mean_acc = mean(accuracies)
    std_acc = pstdev(accuracies) if len(accuracies) > 1 else 0.0
    mean_loss = mean(losses)
    std_loss = pstdev(losses) if len(losses) > 1 else 0.0
    mean_f1 = mean(f1_scores)
    std_f1 = pstdev(f1_scores) if len(f1_scores) > 1 else 0.0
    mean_latency = mean(latencies) if latencies and all(l > 0 for l in latencies) else 0.0
    std_latency = pstdev(latencies) if len(latencies) > 1 and all(l > 0 for l in latencies) else 0.0
    
    print("-" * 100)
    print(
        f"{'平均值':<10}"
        f"{mean_acc:.2f}%{'':<13}"
        f"{mean_loss:.4f}{'':<15}"
        f"{mean_f1:.2f}%{'':<13}"
    )
    print(
        f"{'标准差':<10}"
        f"{std_acc:.2f}%{'':<13}"
        f"{std_loss:.4f}{'':<15}"
        f"{std_f1:.2f}%{'':<13}"
    )
    
    # 计算模型复杂度
    params_millions, gflops = calculate_vit_complexity(args.img_size)
    
    # 最终汇总
    print("\n" + "=" * 80)
    print("K-FOLD 交叉验证汇总")
    print("=" * 80)
    
    print("\n【模型信息】")
    print("-" * 40)
    print(f"模型类型: ViT-M_16 + 频率引导注意力偏置")
    print(f"输入尺寸: {args.img_size}×{args.img_size}")
    print(f"参数量: {params_millions:.2f}M")
    print(f"GFLOPS: {gflops:.2f}G")
    print(f"数据集: {args.kfold_root}")
    
    print("\n【交叉验证结果】")
    print("-" * 40)
    print(f"完成Fold数: {len(test_results)}/{args.folds}")
    print("")
    
    # 每个fold的详细结果
    print("各Fold详细结果:")
    for result in test_results:
        if result['latency'] > 0:
            print(f"  Fold {result['fold']}: Acc={result['accuracy']:.2f}%, Loss={result['loss']:.4f}, "
                  f"F1={result['f1_score']:.2f}%, Latency={result['latency']:.2f}ms")
        else:
            print(f"  Fold {result['fold']}: Acc={result['accuracy']:.2f}%, Loss={result['loss']:.4f}, F1={result['f1_score']:.2f}%")
    
    print("")
    print("统计结果:")
    print(f"  准确率 (Accuracy):    {mean_acc:.2f}% ± {std_acc:.2f}%")
    print(f"  损失 (Loss):          {mean_loss:.4f} ± {std_loss:.4f}")
    print(f"  F1分数 (F1-Score):    {mean_f1:.2f}% ± {std_f1:.2f}%")
    if mean_latency > 0:
        print(f"  推理延迟 (Latency):   {mean_latency:.2f} ± {std_latency:.2f} ms/sample")
    print(f"  训练参数:             epochs={args.num_epochs}, lr={args.learning_rate}, batch_size={args.batch_size}")
    print("=" * 80)
    
    # 保存汇总结果
    os.makedirs(args.output_root, exist_ok=True)
    summary_output = os.path.join(args.output_root, 'attn_bias_vit_summary.txt')
    
    with open(summary_output, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("AttnBias-ViT-M_16 K-Fold交叉验证汇总\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("【模型信息】\n")
        f.write("-" * 40 + "\n")
        f.write(f"模型类型: ViT-M_16 + 频率引导注意力偏置\n")
        f.write(f"输入尺寸: {args.img_size}×{args.img_size}\n")
        f.write(f"参数量: {params_millions:.2f}M\n")
        f.write(f"GFLOPS: {gflops:.2f}G\n")
        f.write(f"数据集: {args.kfold_root}\n\n")
        
        f.write("【交叉验证结果】\n")
        f.write("-" * 40 + "\n")
        f.write(f"完成Fold数: {len(test_results)}/{args.folds}\n\n")
        
        f.write("各Fold详细结果:\n")
        for result in test_results:
            if result['latency'] > 0:
                f.write(f"  Fold {result['fold']}: Acc={result['accuracy']:.2f}%, Loss={result['loss']:.4f}, "
                       f"F1={result['f1_score']:.2f}%, Latency={result['latency']:.2f}ms\n")
            else:
                f.write(f"  Fold {result['fold']}: Acc={result['accuracy']:.2f}%, Loss={result['loss']:.4f}, F1={result['f1_score']:.2f}%\n")
        
        f.write("\n统计结果:\n")
        f.write(f"  准确率 (Accuracy):    {mean_acc:.2f}% ± {std_acc:.2f}%\n")
        f.write(f"  损失 (Loss):          {mean_loss:.4f} ± {std_loss:.4f}\n")
        f.write(f"  F1分数 (F1-Score):    {mean_f1:.2f}% ± {std_f1:.2f}%\n")
        if mean_latency > 0:
            f.write(f"  推理延迟 (Latency):   {mean_latency:.2f} ± {std_latency:.2f} ms/sample\n")
        f.write(f"  训练参数:             epochs={args.num_epochs}, lr={args.learning_rate}, batch_size={args.batch_size}\n")
    
    print(f"\n汇总已保存到: {summary_output}")
    print("\n" + "=" * 80)
    print("✓ AttnBias-ViT K-Fold交叉验证完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()

