#!/usr/bin/env python3
"""
ViT K-fold交叉验证训练脚本
支持所有ViT版本：N_16, M_16, S_16, B_16, B_32, L_16, L_32, H_14
"""

import argparse
import os
import re
import subprocess
import sys
from datetime import datetime
from statistics import mean, pstdev
from typing import Dict, List, Tuple, TextIO


def log_print(message: str, log_file: TextIO = None) -> None:
    """同时打印到控制台和日志文件"""
    print(message)
    if log_file:
        log_file.write(message + "\n")
        log_file.flush()


def calculate_vit_complexity(model_type: str = "ViT-B_16", img_size: int = 64) -> Tuple[float, float]:
    """
    计算ViT模型参数量和GFLOPS
    
    Args:
        model_type: 模型类型
        img_size: 输入图像尺寸
    
    Returns:
        (params_millions, gflops)
    """
    # ViT配置
    configs = {
        # Patch size 32x32 variants
        'ViT-N_32': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 4,
            'num_layers': 4,
            'patch_size': 32,
        },
        'ViT-M_32': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 4,
            'num_layers': 6,
            'patch_size': 32,
        },
        'ViT-T_32': {
            'hidden_size': 192,
            'mlp_dim': 768,
            'num_heads': 3,
            'num_layers': 12,
            'patch_size': 32,
        },
        # Patch size 16x16 variants
        'ViT-N_16': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 4,
            'num_layers': 4,
            'patch_size': 16,
        },
        'ViT-N_16_NoAttn': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 0,  # 无注意力头
            'num_layers': 4,
            'patch_size': 16,
            'token_kernel_size': 3,  # Token-mixing 卷积核大小
            'no_attention': True,  # 标记为无注意力模型
        },
        'ViT-M_16_NoAttn': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 0,  # 无注意力头
            'num_layers': 6,  # Micro版本，6层
            'patch_size': 16,
            'token_kernel_size': 3,  # Token-mixing 卷积核大小
            'no_attention': True,  # 标记为无注意力模型
        },
        'ViT-M_16': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 4,  # 修改为2个注意力头
            'num_layers': 6,  
            'patch_size': 16,
        },
        'ViT-T_16': {
            'hidden_size': 192,
            'mlp_dim': 768,
            'num_heads': 3,
            'num_layers': 12,
            'patch_size': 16,
        },
        'ViT-B_16': {
            'hidden_size': 768,
            'mlp_dim': 3072,
            'num_heads': 12,
            'num_layers': 12,
            'patch_size': 16,
        },
        'ViT-B_32': {
            'hidden_size': 768,
            'mlp_dim': 3072,
            'num_heads': 12,
            'num_layers': 12,
            'patch_size': 32,
        },
        'ViT-L_16': {
            'hidden_size': 1024,
            'mlp_dim': 4096,
            'num_heads': 16,
            'num_layers': 24,
            'patch_size': 16,
        },
        'ViT-L_32': {
            'hidden_size': 1024,
            'mlp_dim': 4096,
            'num_heads': 16,
            'num_layers': 24,
            'patch_size': 32,
        },
        'ViT-H_14': {
            'hidden_size': 1280,
            'mlp_dim': 5120,
            'num_heads': 16,
            'num_layers': 32,
            'patch_size': 14,
        },
        # Patch size 8x8 variants
        'ViT-N_8': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 4,
            'num_layers': 4,
            'patch_size': 8,
        },
        'ViT-M_8': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 4,
            'num_layers': 6,
            'patch_size': 8,
        },
        'ViT-T_8': {
            'hidden_size': 192,
            'mlp_dim': 768,
            'num_heads': 3,
            'num_layers': 12,
            'patch_size': 8,
        },
        'ViT-B_8': {
            'hidden_size': 768,
            'mlp_dim': 3072,
            'num_heads': 12,
            'num_layers': 12,
            'patch_size': 8,
        },
        'ViT-L_8': {
            'hidden_size': 1024,
            'mlp_dim': 4096,
            'num_heads': 16,
            'num_layers': 24,
            'patch_size': 8,
        },
        # Patch size 4x4 variants
        'ViT-N_4': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 4,
            'num_layers': 4,
            'patch_size': 4,
        },
        'ViT-M_4': {
            'hidden_size': 128,
            'mlp_dim': 512,
            'num_heads': 4,
            'num_layers': 6,
            'patch_size': 4,
        },
        'ViT-T_4': {
            'hidden_size': 192,
            'mlp_dim': 768,
            'num_heads': 3,
            'num_layers': 12,
            'patch_size': 4,
        },
        'ViT-B_4': {
            'hidden_size': 768,
            'mlp_dim': 3072,
            'num_heads': 12,
            'num_layers': 12,
            'patch_size': 4,
        },
        'ViT-L_4': {
            'hidden_size': 1024,
            'mlp_dim': 4096,
            'num_heads': 16,
            'num_layers': 24,
            'patch_size': 4,
        },
    }
    
    if model_type not in configs:
        return 0.0, 0.0
    
    config = configs[model_type]
    hidden_size = config['hidden_size']
    mlp_dim = config['mlp_dim']
    num_heads = config['num_heads']
    num_layers = config['num_layers']
    patch_size = config['patch_size']
    num_classes = 3
    
    # 计算参数量
    # Patch Embedding
    patch_embed_params = 3 * hidden_size * patch_size * patch_size
    
    # Position Embedding
    num_patches = (img_size // patch_size) ** 2
    pos_embed_params = (num_patches + 1) * hidden_size  # +1 for CLS token
    
    # CLS Token
    cls_token_params = hidden_size
    
    # 检查是否是无注意力模型
    is_no_attention = config.get('no_attention', False) or num_heads == 0
    
    # Single Transformer Layer
    if is_no_attention:
        # 无注意力模型: Token-Mixing Conv1d + Channel-Mixing MLP
        token_kernel_size = config.get('token_kernel_size', 3)
        # Conv1d (depthwise): hidden_size * token_kernel_size
        token_mixing_params = hidden_size * token_kernel_size
        # Channel-Mixing MLP
        mlp1_params = hidden_size * mlp_dim
        mlp2_params = mlp_dim * hidden_size
        # 2 LayerNorms (token_mixing_norm + channel_mixing_norm)
        ln_params = 2 * hidden_size * 2
        
        single_layer_params = token_mixing_params + mlp1_params + mlp2_params + ln_params
    else:
        # 标准 ViT: Self-Attention + MLP
        qkv_params = 3 * hidden_size * hidden_size
        attn_out_params = hidden_size * hidden_size
        mlp1_params = hidden_size * mlp_dim
        mlp2_params = mlp_dim * hidden_size
        ln_params = 2 * hidden_size * 2  # 2 LayerNorms
        
        single_layer_params = qkv_params + attn_out_params + mlp1_params + mlp2_params + ln_params
    
    total_transformer_params = single_layer_params * num_layers
    
    # Final LayerNorm and Classification Head
    final_ln_params = hidden_size * 2
    head_params = hidden_size * num_classes
    
    total_params = (patch_embed_params + pos_embed_params + cls_token_params +
                   total_transformer_params + final_ln_params + head_params)
    params_millions = total_params / 1e6
    
    # 计算GFLOPS
    seq_len = num_patches + 1  # 包含CLS token
    
    # Patch Embedding FLOPS
    patch_embed_flops = (3 * patch_size * patch_size) * hidden_size * num_patches
    
    # Transformer Layers FLOPS
    layer_flops = 0
    for _ in range(num_layers):
        if is_no_attention:
            # 无注意力模型: Token-Mixing Conv1d + Channel-Mixing MLP
            token_kernel_size = config.get('token_kernel_size', 3)
            # Conv1d FLOPS: seq_len * hidden_size * token_kernel_size
            token_mixing_flops = seq_len * hidden_size * token_kernel_size
            
            # Channel-Mixing MLP FLOPS
            mlp1_flops = seq_len * hidden_size * mlp_dim
            mlp2_flops = seq_len * mlp_dim * hidden_size
            
            layer_flops += token_mixing_flops + mlp1_flops + mlp2_flops
        else:
            # 标准 ViT: Self-Attention + MLP
            # QKV projection
            qkv_flops = seq_len * hidden_size * 3 * hidden_size
            
            # Attention computation
            head_dim = hidden_size // num_heads
            qk_flops = num_heads * seq_len * seq_len * head_dim
            av_flops = num_heads * seq_len * seq_len * head_dim
            
            # Attention output projection
            attn_out_flops = seq_len * hidden_size * hidden_size
            
            # MLP
            mlp1_flops = seq_len * hidden_size * mlp_dim
            mlp2_flops = seq_len * mlp_dim * hidden_size
            
            layer_flops += qkv_flops + qk_flops + av_flops + attn_out_flops + mlp1_flops + mlp2_flops
    
    # Classification Head FLOPS
    head_flops = 1 * hidden_size * num_classes  # 只有CLS token用于分类
    
    total_flops = patch_embed_flops + layer_flops + head_flops
    gflops = total_flops / 1e9
    
    return params_millions, gflops


def gather_folds(kfold_root: str, num_folds: int) -> List[str]:
    """收集所有fold目录"""
    fold_dirs = []
    for i in range(1, num_folds + 1):
        fold_name = f"fold_{i}"
        fold_path = os.path.join(kfold_root, fold_name)
        if not os.path.isdir(fold_path):
            raise FileNotFoundError(f"Fold directory not found: {fold_path}")
        fold_dirs.append(fold_path)
    return fold_dirs


def parse_test_summary(summary_path: str) -> Tuple[float, float, float, float]:
    """
    解析test_summary.txt获取准确率、损失、F1-Score和推理延迟
    
    Returns:
        (accuracy, loss, f1_score, latency_ms)
    """
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"Test summary not found: {summary_path}")
    
    with open(summary_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 解析准确率（test.py输出的是小数，需要转换为百分比）
    acc_match = re.search(r'Test Accuracy:\s*([\d.]+)', content)
    accuracy = float(acc_match.group(1)) * 100 if acc_match else 0.0
    
    # 解析损失
    loss_match = re.search(r'Test Loss:\s*([\d.]+)', content)
    loss = float(loss_match.group(1)) if loss_match else 0.0
    
    # 解析F1-Score
    f1_match = re.search(r'Macro F1-Score:\s*([\d.]+)', content)
    f1_score = float(f1_match.group(1)) * 100 if f1_match else 0.0  # 转换为百分比
    
    # 解析推理延迟（test.py输出"Avg"而不是"Average"）
    latency_match = re.search(r'Avg Inference Time per Sample:\s*([\d.]+)\s*ms', content)
    latency = float(latency_match.group(1)) if latency_match else 0.0
    
    return accuracy, loss, f1_score, latency


def run_fold_training(
    fold_idx: int,
    fold_path: str,
    model_type: str,
    python_bin: str,
    train_script: str,
    train_args: str,
    output_root: str,
    name_prefix: str,
    log_file: TextIO = None,
) -> bool:
    """运行单个fold的训练"""
    fold_name = f"fold_{fold_idx}"
    output_dir = os.path.join(output_root, fold_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # 构建训练命令
    train_data_dir = fold_path
    checkpoint_name = f"{name_prefix}_{fold_name}"
    
    cmd = f'{python_bin} {train_script} --data_dir "{train_data_dir}" ' \
          f'--model_type {model_type} ' \
          f'--output_dir "{output_dir}" --name "{checkpoint_name}" {train_args}'
    
    log_print(f"\n[FOLD {fold_idx}] 训练命令:", log_file)
    log_print(f"  {cmd}", log_file)
    log_print(f"[FOLD {fold_idx}] 开始训练...", log_file)
    
    try:
        result = subprocess.run(cmd, shell=True, check=True)
        log_print(f"[FOLD {fold_idx}] 训练完成 ✓", log_file)
        return True
    except subprocess.CalledProcessError as e:
        log_print(f"[FOLD {fold_idx}] 训练失败: {e}", log_file)
        return False


def run_fold_testing(
    fold_idx: int,
    fold_path: str,
    model_type: str,
    python_bin: str,
    test_script: str,
    test_args: str,
    output_root: str,
    results_root: str,
    name_prefix: str,
    log_file: TextIO = None,
) -> Tuple[bool, float, float, float, float]:
    """
    运行单个fold的测试
    
    Returns:
        (success, accuracy, loss, f1_score, latency)
    """
    fold_name = f"fold_{fold_idx}"
    output_dir = os.path.join(output_root, fold_name)
    results_dir = os.path.join(results_root, fold_name)
    os.makedirs(results_dir, exist_ok=True)
    
    # 构建测试命令
    test_data_dir = fold_path
    checkpoint_name = f"{name_prefix}_{fold_name}"
    checkpoint_path = os.path.join(output_dir, f"{checkpoint_name}_checkpoint.bin")
    
    if not os.path.exists(checkpoint_path):
        log_print(f"[FOLD {fold_idx}] Checkpoint不存在: {checkpoint_path}", log_file)
        return False, 0.0, 0.0, 0.0, 0.0
    
    # test.py使用--output_dir和--name来自动构造checkpoint路径（与DeiT/Swin不同）
    cmd = f'{python_bin} {test_script} --data_dir "{test_data_dir}" ' \
          f'--model_type {model_type} ' \
          f'--output_dir "{output_dir}" --name "{checkpoint_name}" ' \
          f'--results_dir "{results_dir}" {test_args}'
    
    log_print(f"\n[FOLD {fold_idx}] 测试命令:", log_file)
    log_print(f"  {cmd}", log_file)
    log_print(f"[FOLD {fold_idx}] 开始测试...", log_file)
    
    try:
        result = subprocess.run(cmd, shell=True, check=True)
        log_print(f"[FOLD {fold_idx}] 测试完成 ✓", log_file)
        
        # 解析结果（test.py输出固定名称test_summary.txt，与DeiT/Swin不同）
        summary_path = os.path.join(results_dir, "test_summary.txt")
        accuracy, loss, f1_score, latency = parse_test_summary(summary_path)
        
        log_print(f"[FOLD {fold_idx}] 结果: Acc={accuracy:.2f}%, Loss={loss:.4f}, " \
                 f"F1={f1_score:.2f}%, Latency={latency:.2f}ms", log_file)
        
        return True, accuracy, loss, f1_score, latency
    
    except subprocess.CalledProcessError as e:
        log_print(f"[FOLD {fold_idx}] 测试失败: {e}", log_file)
        return False, 0.0, 0.0, 0.0, 0.0


def main(argv: List[str]) -> None:
    parser = argparse.ArgumentParser(
        description="ViT K-fold交叉验证训练脚本"
    )
    
    # K-fold参数
    parser.add_argument("--kfold_root", type=str, default="kfold_gs_05_mel_simple",
                        help="K-fold数据集根目录")
    parser.add_argument("--folds", type=int, default=5,
                        help="K-fold数量")
    
    # 模型参数
    parser.add_argument("--model_type", type=str, default="ViT-N_16",
                        choices=['ViT-N_32', 'ViT-M_32', 'ViT-T_32',
                                'ViT-N_16', 'ViT-N_16_NoAttn', 'ViT-M_16', 'ViT-M_16_NoAttn', 'ViT-T_16', 'ViT-B_16', 'ViT-B_32', 
                                'ViT-L_16', 'ViT-L_32', 'ViT-H_14',
                                'ViT-N_8', 'ViT-M_8', 'ViT-T_8', 'ViT-B_8', 'ViT-L_8',
                                'ViT-N_4', 'ViT-M_4', 'ViT-T_4', 'ViT-B_4', 'ViT-L_4'],
                        help="ViT模型类型")
    parser.add_argument("--img_size", type=int, default=64,
                        help="输入图像尺寸")
    
    # 脚本路径
    parser.add_argument("--python_bin", type=str, default=sys.executable,
                        help="Python可执行文件路径")
    parser.add_argument("--train_script", type=str, default="train.py",
                        help="训练脚本路径")
    parser.add_argument("--test_script", type=str, default="test.py",
                        help="测试脚本路径")
    
    # 输出路径
    parser.add_argument("--output_root", type=str, default="output_kfold_vit",
                        help="模型输出根目录")
    parser.add_argument("--results_root", type=str, default="kfold_results_vit",
                        help="测试结果根目录")
    parser.add_argument("--name_prefix", type=str, default="vit_kfold",
                        help="模型名称前缀")
    
    # 训练和测试参数
    parser.add_argument("--train_args", type=str, default="--num_epochs 150 --train_batch_size 32 --eval_batch_size 32 --learning_rate 3e-3",
                        help="额外的训练参数")
    parser.add_argument("--test_args", type=str, default="--eval_batch_size 32",
                        help="额外的测试参数")
    
    # 流程控制
    parser.add_argument("--skip_train", action="store_true",
                        help="跳过训练，仅测试")
    
    # 日志
    parser.add_argument("--log_dir", type=str, default="logs",
                        help="日志保存目录")
    
    args = parser.parse_args(argv)
    
    # 创建日志文件
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(args.log_dir, f"vit_kfold_{args.model_type}_{timestamp}.log")
    
    with open(log_filename, "w", encoding="utf-8") as log_file:
        log_print("=" * 80, log_file)
        log_print(f"ViT K-Fold交叉验证", log_file)
        log_print("=" * 80, log_file)
        log_print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_file)
        log_print(f"日志文件: {log_filename}", log_file)
        log_print(f"参数配置: {vars(args)}", log_file)
        log_print("=" * 80, log_file)
        
        # 计算模型复杂度
        log_print("\n" + "=" * 80, log_file)
        log_print("模型复杂度分析", log_file)
        log_print("=" * 80, log_file)
        
        params_millions, gflops = calculate_vit_complexity(args.model_type, args.img_size)
        
        log_print(f"模型类型: {args.model_type}", log_file)
        log_print(f"输入尺寸: {args.img_size}×{args.img_size}", log_file)
        log_print(f"参数量: {params_millions:.2f}M", log_file)
        log_print(f"GFLOPS: {gflops:.2f}G", log_file)
        
        # 收集fold目录
        log_print("\n" + "=" * 80, log_file)
        log_print("数据集准备", log_file)
        log_print("=" * 80, log_file)
        
        try:
            fold_dirs = gather_folds(args.kfold_root, args.folds)
            log_print(f"找到 {len(fold_dirs)} 个fold:", log_file)
            for i, fold_dir in enumerate(fold_dirs, 1):
                log_print(f"  Fold {i}: {fold_dir}", log_file)
        except FileNotFoundError as e:
            log_print(f"错误: {e}", log_file)
            return
        
        # 创建输出目录
        os.makedirs(args.output_root, exist_ok=True)
        os.makedirs(args.results_root, exist_ok=True)
        
        # 训练和测试循环
        acc_list: List[float] = []
        loss_list: List[float] = []
        f1_list: List[float] = []
        latency_list: List[float] = []
        
        for fold_idx, fold_path in enumerate(fold_dirs, 1):
            log_print("\n" + "=" * 80, log_file)
            log_print(f"Fold {fold_idx}/{args.folds}", log_file)
            log_print("=" * 80, log_file)
            
            # 训练
            if not args.skip_train:
                success = run_fold_training(
                    fold_idx, fold_path, args.model_type,
                    args.python_bin, args.train_script, args.train_args,
                    args.output_root, args.name_prefix, log_file
                )
                if not success:
                    log_print(f"[FOLD {fold_idx}] 训练失败，跳过该fold", log_file)
                    continue
            
            # 测试
            success, acc, loss, f1, latency = run_fold_testing(
                fold_idx, fold_path, args.model_type,
                args.python_bin, args.test_script, args.test_args,
                args.output_root, args.results_root, args.name_prefix, log_file
            )
            
            if success:
                acc_list.append(acc)
                loss_list.append(loss)
                f1_list.append(f1)
                latency_list.append(latency)
        
        # 计算统计量
        if not acc_list:
            log_print("\n错误: 没有成功的fold", log_file)
            return
        
        acc_mean = mean(acc_list)
        acc_std = pstdev(acc_list) if len(acc_list) > 1 else 0.0
        
        loss_mean = mean(loss_list)
        loss_std = pstdev(loss_list) if len(loss_list) > 1 else 0.0
        
        f1_mean = mean(f1_list)
        f1_std = pstdev(f1_list) if len(f1_list) > 1 else 0.0
        
        latency_mean = mean(latency_list)
        latency_std = pstdev(latency_list) if len(latency_list) > 1 else 0.0
        
        # 最终汇总
        log_print("\n" + "=" * 80, log_file)
        log_print("K-FOLD 交叉验证汇总", log_file)
        log_print("=" * 80, log_file)
        
        log_print("\n【模型信息】", log_file)
        log_print("-" * 40, log_file)
        log_print(f"模型类型: {args.model_type}", log_file)
        log_print(f"输入尺寸: {args.img_size}×{args.img_size}", log_file)
        log_print(f"参数量: {params_millions:.2f}M", log_file)
        log_print(f"GFLOPS: {gflops:.2f}G", log_file)
        
        log_print("\n【交叉验证结果】", log_file)
        log_print("-" * 40, log_file)
        log_print(f"完成Fold数: {len(acc_list)}/{args.folds}", log_file)
        log_print("", log_file)
        
        # 每个fold的详细结果
        log_print("各Fold详细结果:", log_file)
        for i in range(len(acc_list)):
            log_print(f"  Fold {i+1}: Acc={acc_list[i]:.2f}%, Loss={loss_list[i]:.4f}, " \
                     f"F1={f1_list[i]:.2f}%, Latency={latency_list[i]:.2f}ms", log_file)
        
        log_print("", log_file)
        log_print("统计结果:", log_file)
        log_print(f"  准确率 (Accuracy):    {acc_mean:.2f}% ± {acc_std:.2f}%", log_file)
        log_print(f"  损失 (Loss):          {loss_mean:.4f} ± {loss_std:.4f}", log_file)
        log_print(f"  F1分数 (F1-Score):    {f1_mean:.2f}% ± {f1_std:.2f}%", log_file)
        log_print(f"  推理延迟 (Latency):   {latency_mean:.2f} ± {latency_std:.2f} ms/sample", log_file)
        
        # 保存汇总文件
        summary_file = os.path.join(args.results_root, f"{args.model_type}_summary.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"ViT K-Fold交叉验证汇总\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("【模型信息】\n")
            f.write("-" * 40 + "\n")
            f.write(f"模型类型: {args.model_type}\n")
            f.write(f"输入尺寸: {args.img_size}×{args.img_size}\n")
            f.write(f"参数量: {params_millions:.2f}M\n")
            f.write(f"GFLOPS: {gflops:.2f}G\n\n")
            
            f.write("【交叉验证结果】\n")
            f.write("-" * 40 + "\n")
            f.write(f"完成Fold数: {len(acc_list)}/{args.folds}\n\n")
            
            f.write("各Fold详细结果:\n")
            for i in range(len(acc_list)):
                f.write(f"  Fold {i+1}: Acc={acc_list[i]:.2f}%, Loss={loss_list[i]:.4f}, " \
                       f"F1={f1_list[i]:.2f}%, Latency={latency_list[i]:.2f}ms\n")
            
            f.write("\n统计结果:\n")
            f.write(f"  准确率 (Accuracy):    {acc_mean:.2f}% ± {acc_std:.2f}%\n")
            f.write(f"  损失 (Loss):          {loss_mean:.4f} ± {loss_std:.4f}\n")
            f.write(f"  F1分数 (F1-Score):    {f1_mean:.2f}% ± {f1_std:.2f}%\n")
            f.write(f"  推理延迟 (Latency):   {latency_mean:.2f} ± {latency_std:.2f} ms/sample\n")
        
        log_print(f"\n汇总已保存到: {summary_file}", log_file)
        
        log_print("\n" + "=" * 80, log_file)
        log_print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_file)
        log_print(f"日志已保存: {log_filename}", log_file)
        log_print("=" * 80, log_file)


if __name__ == "__main__":
    main(sys.argv[1:])

