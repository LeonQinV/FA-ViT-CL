import logging

import torch
import os
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, RandomSampler, DistributedSampler, SequentialSampler


logger = logging.getLogger(__name__)


def get_loader(args):
    # 禁用数据增强 - 训练集和验证集使用相同的变换
    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        # transforms.RandomHorizontalFlip(),  # 已禁用数据增强
        # transforms.RandomVerticalFlip(),    # 已禁用数据增强
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    # 加载数据集
    train_dataset = datasets.ImageFolder(
        os.path.join(args.data_dir, "train"),
        transform=train_transform
    )
    val_dataset = datasets.ImageFolder(
        os.path.join(args.data_dir, "valid"),
        transform=val_transform
    )

    # 分布式训练采样器（如果启用）
    if args.local_rank != -1:
        train_sampler = DistributedSampler(train_dataset)
    else:
        train_sampler = None

    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        num_workers=0,
        pin_memory=True,
        shuffle=False
    )

    return train_loader, val_loader
