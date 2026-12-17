from typing import List, Tuple
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, random_split
import torch


def get_dataloaders(
    batch_size: int = 128,
    img_size: int = 32,
    mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: Tuple[float, float, float] = (0.2023, 0.1994, 0.2010),
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ops: List = [
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
    ]
    eval_ops: List = []

    if img_size != 32:
        train_ops.append(T.Resize((img_size, img_size), antialias=True))
        eval_ops.append(T.Resize((img_size, img_size), antialias=True))

    train_ops += [T.ToTensor(), T.Normalize(mean, std)]
    eval_ops += [T.ToTensor(), T.Normalize(mean, std)]

    train_transform = T.Compose(train_ops)
    eval_transform = T.Compose(eval_ops)

    full_train_aug = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    full_train_clean = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=False, transform=eval_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=eval_transform
    )

    generator = torch.Generator().manual_seed(seed)
    train_idx, val_idx = random_split(
        range(len(full_train_aug)), [45000, 5000], generator=generator
    )

    train_loader = DataLoader(
        Subset(full_train_aug, train_idx.indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        Subset(full_train_clean, val_idx.indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
