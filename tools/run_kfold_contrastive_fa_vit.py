#!/usr/bin/env python3
"""
对比学习增强的频率感知ViT K-fold交叉验证训练脚本

用于训练和测试 Frequency-Aware Vision Transformer with Supervised Contrastive Learning (FA-ViT + SupCon)
基于监督对比学习增强特征判别性，改善类内紧凑性和类间分离性
"""

import argparse
import os
import re
import subprocess
import sys
import random
import numpy as np
import torch
from datetime import datetime
from statistics import mean, pstdev
from typing import Dict, List, Tuple, TextIO


def set_seed(seed: int = 42):
    """
    设置所有随机种子以确保可重现性
    
    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def log_print(message: str, log_file: TextIO = None) -> None:
    """同时打印到控制台和日志文件"""
    print(message)
    if log_file:
        log_file.write(message + "\n")
        log_file.flush()


def calculate_fa_vit_complexity(model_type: str = 'FA-ViT-M_16') -> Tuple[float, float]:
    """
    计算频率感知ViT模型的参数量和GFLOPS
    
    Args:
        model_type: 模型类型 ('FA-ViT-M_16', 'FA-ViT-M_8', 或 'FA-ViT-T_16')
    
    Returns:
        (params_millions, gflops)
    """
    # 模型配置
    if model_type == 'FA-ViT-T_16':
        # FA-ViT-T_16配置
        hidden_size = 192
        mlp_dim = 768
        num_heads = 8
        num_layers = 12
        patch_size = 16
    elif model_type == 'FA-ViT-M_8':
        # FA-ViT-M_8配置（8x8 patch）
        hidden_size = 128
        mlp_dim = 512
        num_heads = 4
        num_layers = 6
        patch_size = 8  # 关键区别：patch更小
    else:
        # FA-ViT-M_16配置（默认）
        hidden_size = 128
        mlp_dim = 512
        num_heads = 4
        num_layers = 6
        patch_size = 16
    
    img_size = 64
    num_classes = 3
    
    # 计算patches数量
    num_patches = (img_size // patch_size) ** 2  # 16 patches for 64x64
    seq_len = num_patches + 1  # +1 for cls token
    
    # 1. Patch Embedding
    patch_embed_params = 3 * hidden_size * patch_size * patch_size + hidden_size
    
    # 2. Position Embedding（频率感知版本，额外参数）
    # 标准位置编码
    position_params = seq_len * hidden_size
    # 频率维度编码
    grid_size = int(num_patches ** 0.5)  # 4
    freq_embed_params = grid_size * hidden_size
    # 时间维度编码
    time_embed_params = grid_size * hidden_size
    # 关键频率权重
    critical_freq_params = grid_size
    # CLS token
    cls_token_params = hidden_size
    
    embedding_params = (patch_embed_params + position_params + 
                       freq_embed_params + time_embed_params + 
                       critical_freq_params + cls_token_params)
    
    # 3. Transformer Encoder
    # 每个Block的参数
    # - Attention (含频率偏置)
    qkv_params = 3 * hidden_size * hidden_size + 3 * hidden_size
    attn_out_params = hidden_size * hidden_size + hidden_size
    freq_bias_params = num_heads * seq_len  # 频率引导偏置
    attn_params = qkv_params + attn_out_params + freq_bias_params
    
    # - MLP
    mlp_params = (hidden_size * mlp_dim + mlp_dim +
                 mlp_dim * hidden_size + hidden_size)
    
    # - LayerNorm (2个)
    ln_params = 2 * (hidden_size + hidden_size)
    
    block_params = attn_params + mlp_params + ln_params
    encoder_params = num_layers * block_params + hidden_size * 2  # +encoder_norm
    
    # 4. Classification Head
    head_params = hidden_size * num_classes + num_classes
    
    # 总参数
    total_params = embedding_params + encoder_params + head_params
    params_millions = total_params / 1e6
    
    # 估算GFLOPS（与标准ViT类似）
    # 主要计算来自：
    # 1. Attention: 4 * batch * seq_len^2 * hidden_size
    # 2. MLP: 2 * batch * seq_len * hidden_size * mlp_dim
    batch = 1
    attn_flops = num_layers * 4 * batch * seq_len * seq_len * hidden_size
    mlp_flops = num_layers * 2 * batch * seq_len * hidden_size * mlp_dim
    total_flops = (attn_flops + mlp_flops) / 1e9
    
    return params_millions, total_flops


def parse_train_log(log_path: str) -> Dict[str, float]:
    """
    解析训练日志，提取最佳验证指标
    
    Returns:
        dict: {"best_acc": float, "best_loss": float}
    """
    best_acc = 0.0
    best_loss = float('inf')
    
    if not os.path.exists(log_path):
        return {"best_acc": 0.0, "best_loss": 0.0}
    
    # 尝试多种编码方式，并忽略无法解码的字符
    encodings = ['utf-8', 'gbk', 'latin-1']
    for encoding in encodings:
        try:
            with open(log_path, 'r', encoding=encoding, errors='ignore') as f:
                for line in f:
                    # 查找 "Best Accuracy" 行
                    if "Best Accuracy" in line:
                        match = re.search(r'Best Accuracy:\s*([0-9.]+)', line)
                        if match:
                            best_acc = float(match.group(1))
                    
                    # 查找最小loss
                    if "Valid Loss" in line:
                        match = re.search(r'Valid Loss:\s*([0-9.]+)', line)
                        if match:
                            loss = float(match.group(1))
                            best_loss = min(best_loss, loss)
            break  # 成功读取，跳出循环
        except (UnicodeDecodeError, UnicodeError):
            continue  # 尝试下一个编码
    
    return {"best_acc": best_acc, "best_loss": best_loss}


def parse_test_summary(summary_path: str) -> Tuple[float, float, float, float]:
    """
    解析test_summary.txt文件
    
    Returns:
        (accuracy, loss, f1_score, latency) - 准确率和F1都转换为百分比
    """
    accuracy = 0.0
    loss = 0.0
    f1_score = 0.0
    latency = 0.0
    
    if not os.path.exists(summary_path):
        return accuracy, loss, f1_score, latency
    
    # 尝试多种编码方式，并忽略无法解码的字符
    encodings = ['utf-8', 'gbk', 'latin-1']
    for encoding in encodings:
        try:
            with open(summary_path, 'r', encoding=encoding, errors='ignore') as f:
                for line in f:
                    if "Test Accuracy:" in line or "测试准确率" in line:
                        # 格式: "Test Accuracy: 0.8140" (小数格式)
                        match = re.search(r'Test Accuracy:\s*([0-9.]+)', line)
                        if match:
                            accuracy = float(match.group(1)) * 100  # 转换为百分比
                    
                    elif "Test Loss:" in line or "测试损失" in line:
                        # 格式: "Test Loss: 0.5261"
                        match = re.search(r'Test Loss:\s*([0-9.]+)', line)
                        if match:
                            loss = float(match.group(1))
                    
                    elif "Macro F1-Score:" in line or "F1得分" in line:
                        # 格式: "Macro F1-Score: 0.7946" (小数格式)
                        match = re.search(r'Macro F1-Score:\s*([0-9.]+)', line)
                        if match:
                            f1_score = float(match.group(1)) * 100  # 转换为百分比
                    
                    elif "Avg Inference Time per Batch:" in line or "推理延时" in line:
                        # 格式: "Avg Inference Time per Batch: 28.17 ms"
                        match = re.search(r'([0-9.]+)\s*ms', line)
                        if match:
                            latency = float(match.group(1))
            break  # 成功读取，跳出循环
        except (UnicodeDecodeError, UnicodeError):
            continue  # 尝试下一个编码
    
    return accuracy, loss, f1_score, latency


def run_single_fold_train(
    fold_idx: int,
    fold_path: str,
    output_root: str,
    python_bin: str,
    train_script: str,
    model_type: str,
    name_prefix: str,
    train_args: str,
    log_file: TextIO,
    use_cnn_patch_embed: bool = False
) -> bool:
    """
    运行单个fold的训练
    
    Returns:
        bool: 是否成功
    """
    fold_name = f"fold_{fold_idx}"
    output_dir = os.path.join(output_root, fold_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # 构建训练命令
    train_data_dir = fold_path
    model_name = f"{name_prefix}_{fold_name}"
    
    # 添加CNN patch embedding标志（如果启用）
    cnn_flag = ""
    if use_cnn_patch_embed and '--use_cnn_patch_embed' not in train_args:
        cnn_flag = " --use_cnn_patch_embed"
    
    cmd = f'{python_bin} {train_script} --data_dir "{train_data_dir}" ' \
          f'--model_type {model_type} ' \
          f'--output_dir "{output_dir}" --name "{model_name}" ' \
          f'{train_args}{cnn_flag}'
    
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


def run_single_fold_test(
    fold_idx: int,
    fold_path: str,
    output_root: str,
    results_root: str,
    python_bin: str,
    test_script: str,
    model_type: str,
    name_prefix: str,
    test_args: str,
    log_file: TextIO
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
        
        # 解析结果
        summary_path = os.path.join(results_dir, "test_summary.txt")
        accuracy, loss, f1_score, latency = parse_test_summary(summary_path)
        
        log_print(f"[FOLD {fold_idx}] 结果: Acc={accuracy:.2f}%, Loss={loss:.4f}, " \
                 f"F1={f1_score:.2f}%, Latency={latency:.2f}ms", log_file)
        log_print("=" * 60, log_file)
        
        return True, accuracy, loss, f1_score, latency
    
    except subprocess.CalledProcessError as e:
        log_print(f"[FOLD {fold_idx}] 测试失败: {e}", log_file)
        return False, 0.0, 0.0, 0.0, 0.0


def main(argv: List[str]) -> None:
    parser = argparse.ArgumentParser(
        description="频率感知ViT K-fold交叉验证训练脚本"
    )
    
    # K-fold参数
    parser.add_argument("--kfold_root", type=str, default="kfold_gs_05_mel_simple",
                        help="K-fold数据集根目录")
    parser.add_argument("--folds", type=int, default=5,
                        help="K-fold数量")
    
    # 模型参数
    parser.add_argument("--model_type", type=str, default="FA-ViT-M_16",
                        choices=['FA-ViT-M_16', 'FA-ViT-M_8', 'FA-ViT-T_16'],
                        help="频率感知ViT模型类型")
    parser.add_argument("--img_size", type=int, default=64,
                        help="输入图像尺寸")
    parser.add_argument("--use_cnn_patch_embed", action="store_true",
                        help="使用CNN网络进行patch embedding")
    # 注意：action="store_true" 表示默认False，只有加上此参数时才变为True
    
    # 脚本路径
    parser.add_argument("--python_bin", type=str, default=sys.executable,
                        help="Python可执行文件路径")
    parser.add_argument("--train_script", type=str, default="train_contrastive_fa_vit.py",
                       help="训练脚本路径（对比学习版本）")
    parser.add_argument("--test_script", type=str, default="test_contrastive_fa_vit.py",
                       help="测试脚本路径（对比学习版本）")
    
    # 输出路径
    parser.add_argument("--output_root", type=str, default="output_kfold_contrastive_fa_vit",
                        help="模型输出根目录（对比学习版本）")
    parser.add_argument("--results_root", type=str, default="kfold_results_contrastive_fa_vit",
                        help="测试结果根目录（对比学习版本）")
    parser.add_argument("--name_prefix", type=str, default="fa_vit_kfold",
                        help="模型名称前缀")
    
    # 训练和测试参数
    parser.add_argument("--train_args", type=str, 
                        default="--num_epochs 150 --train_batch_size 32 --eval_batch_size 32 --learning_rate 3e-3 --projection_dim 128 --contrast_temperature 0.07 --contrast_weight 0.3",
                        help="额外的训练参数（包含对比学习参数）")
    parser.add_argument("--test_args", type=str, default="--eval_batch_size 32",
                        help="额外的测试参数")
    
    # 流程控制
    parser.add_argument("--skip_train", action="store_true",
                        help="跳过训练，仅测试")
    
    # 随机种子
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子，用于可重现性")
    
    # 日志
    parser.add_argument("--log_dir", type=str, default="logs",
                        help="日志保存目录")
    
    args = parser.parse_args(argv)
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建日志目录
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.log_dir, f"fa_vit_kfold_seed{args.seed}_{timestamp}.log")
    
    with open(log_path, 'w', encoding='utf-8') as log_file:
        # 打印配置
        log_print("=" * 100, log_file)
        log_print("频率感知ViT K-Fold交叉验证（对比学习增强）", log_file)
        log_print("=" * 100, log_file)
        log_print(f"\n配置参数:", log_file)
        log_print(f"  K-Fold数据集: {args.kfold_root}", log_file)
        log_print(f"  Folds数量: {args.folds}", log_file)
        log_print(f"  模型类型: {args.model_type}", log_file)
        log_print(f"  图像尺寸: {args.img_size}x{args.img_size}", log_file)
        log_print(f"  随机种子: {args.seed}", log_file)
        log_print(f"  CNN Patch Embedding: {'✓ 启用（强归纳偏置）' if args.use_cnn_patch_embed else '✗ 禁用（标准Conv2d）'}", log_file)
        log_print(f"  输出目录: {args.output_root}", log_file)
        log_print(f"  结果目录: {args.results_root}", log_file)
        log_print(f"  训练参数: {args.train_args}", log_file)
        log_print(f"  测试参数: {args.test_args}", log_file)
        log_print(f"  跳过训练: {args.skip_train}", log_file)
        
        # 计算模型复杂度
        params_m, gflops = calculate_fa_vit_complexity(args.model_type)
        log_print(f"\n模型复杂度:", log_file)
        log_print(f"  参数量: {params_m:.2f}M", log_file)
        log_print(f"  GFLOPs: {gflops:.2f}", log_file)
        
        # 检查数据集
        log_print(f"\n检查数据集...", log_file)
        if not os.path.exists(args.kfold_root):
            log_print(f"✗ 错误: K-Fold数据集不存在: {args.kfold_root}", log_file)
            return
        
        fold_paths = []
        for i in range(1, args.folds + 1):
            fold_path = os.path.join(args.kfold_root, f"fold_{i}")
            if os.path.exists(fold_path):
                fold_paths.append(fold_path)
                log_print(f"  ✓ Fold {i}: {fold_path}", log_file)
            else:
                log_print(f"  ✗ Fold {i}: 不存在", log_file)
        
        if len(fold_paths) != args.folds:
            log_print(f"\n✗ 错误: 只找到 {len(fold_paths)}/{args.folds} 个folds", log_file)
            return
        
        # 训练和测试循环
        log_print("\n" + "=" * 100, log_file)
        log_print("开始 K-Fold 训练和测试", log_file)
        log_print("=" * 100, log_file)
        
        test_results = []
        
        for i, fold_path in enumerate(fold_paths, start=1):
            log_print("\n" + "=" * 100, log_file)
            log_print(f"Fold {i}/{args.folds}", log_file)
            log_print("=" * 100, log_file)
            
            # 训练
            if not args.skip_train:
                success = run_single_fold_train(
                    fold_idx=i,
                    fold_path=fold_path,
                    output_root=args.output_root,
                    python_bin=args.python_bin,
                    train_script=args.train_script,
                    model_type=args.model_type,
                    name_prefix=args.name_prefix,
                    train_args=args.train_args,
                    log_file=log_file,
                    use_cnn_patch_embed=args.use_cnn_patch_embed
                )
                if not success:
                    log_print(f"[FOLD {i}] 训练失败，跳过该fold", log_file)
                    continue
            
            # 测试
            success, acc, loss, f1, latency = run_single_fold_test(
                fold_idx=i,
                fold_path=fold_path,
                output_root=args.output_root,
                results_root=args.results_root,
                python_bin=args.python_bin,
                test_script=args.test_script,
                model_type=args.model_type,
                name_prefix=args.name_prefix,
                test_args=args.test_args,
                log_file=log_file
            )
            
            if success:
                test_results.append({
                    'fold': i,
                    'accuracy': acc,
                    'loss': loss,
                    'f1_score': f1,
                    'latency': latency
                })
        
        # 统计结果
        log_print("\n" + "=" * 100, log_file)
        log_print("K-Fold交叉验证结果汇总", log_file)
        log_print("=" * 100, log_file)
        
        if not test_results:
            log_print("\n✗ 没有成功的测试结果", log_file)
            return
        
        # 打印每个fold的结果
        log_print(f"\n{'Fold':<10}{'Accuracy':<15}{'Loss':<15}{'F1-Score':<15}{'Latency(ms)':<15}", log_file)
        log_print("-" * 100, log_file)
        
        for result in test_results:
            log_print(
                f"{result['fold']:<10}"
                f"{result['accuracy']:.2f}%{'':<8}"
                f"{result['loss']:.4f}{'':<10}"
                f"{result['f1_score']:.2f}%{'':<8}"
                f"{result['latency']:.2f}{'':<12}",
                log_file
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
        mean_latency = mean(latencies)
        std_latency = pstdev(latencies) if len(latencies) > 1 else 0.0
        
        log_print("-" * 100, log_file)
        log_print(
            f"{'平均值':<10}"
            f"{mean_acc:.2f}%{'':<8}"
            f"{mean_loss:.4f}{'':<10}"
            f"{mean_f1:.2f}%{'':<8}"
            f"{mean_latency:.2f}{'':<12}",
            log_file
        )
        log_print(
            f"{'标准差':<10}"
            f"{std_acc:.2f}%{'':<8}"
            f"{std_loss:.4f}{'':<10}"
            f"{std_f1:.2f}%{'':<8}"
            f"{std_latency:.2f}{'':<12}",
            log_file
        )
        
        log_print("\n" + "=" * 100, log_file)
        log_print("最终结果", log_file)
        log_print("=" * 100, log_file)
        log_print(f"  模型: {args.model_type}", log_file)
        log_print(f"  数据集: {args.kfold_root}", log_file)
        log_print(f"  成功Folds: {len(test_results)}/{args.folds}", log_file)
        log_print(f"  测试准确率: {mean_acc:.2f}% ± {std_acc:.2f}%", log_file)
        log_print(f"  测试损失: {mean_loss:.4f} ± {std_loss:.4f}", log_file)
        log_print(f"  F1得分: {mean_f1:.2f}% ± {std_f1:.2f}%", log_file)
        log_print(f"  推理延时: {mean_latency:.2f}ms ± {std_latency:.2f}ms", log_file)
        log_print(f"  参数量: {params_m:.2f}M", log_file)
        log_print(f"  GFLOPs: {gflops:.2f}", log_file)
        log_print("=" * 100, log_file)
        
        # 保存汇总结果
        summary_path = os.path.join(args.results_root, "kfold_summary.txt")
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f"频率感知ViT K-Fold交叉验证结果\n")
            f.write(f"{'=' * 80}\n\n")
            f.write(f"模型: {args.model_type}\n")
            f.write(f"数据集: {args.kfold_root}\n")
            f.write(f"Folds: {len(test_results)}/{args.folds}\n\n")
            f.write(f"测试准确率: {mean_acc:.2f}% ± {std_acc:.2f}%\n")
            f.write(f"测试损失: {mean_loss:.4f} ± {std_loss:.4f}\n")
            f.write(f"F1得分: {mean_f1:.2f}% ± {std_f1:.2f}%\n")
            f.write(f"推理延时: {mean_latency:.2f}ms ± {std_latency:.2f}ms\n")
            f.write(f"参数量: {params_m:.2f}M\n")
            f.write(f"GFLOPs: {gflops:.2f}\n")
        
        log_print(f"\n汇总结果已保存至: {summary_path}", log_file)
        log_print(f"完整日志已保存至: {log_path}", log_file)


if __name__ == "__main__":
    main(sys.argv[1:])

