import os
import time
from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import sync_device
from data import get_dataloaders
from models import build_pretrained_resnet18, set_backbone_trainable


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * targets.size(0)
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)

    return total_loss / total, correct / total


def train_one_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device: torch.device,
    epochs: int,
    patience: int,
    ckpt_path: str,
    best_val_acc: float,
    no_improve_count: int,
    stage_name: str,
    history: Dict[str, List[float]],
) -> Tuple[float, int, bool]:
    epoch_bar = tqdm(range(1, epochs + 1), desc=stage_name, unit="epoch")
    for epoch in epoch_bar:
        sync_device(device)
        start_t = time.perf_counter()

        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * targets.size(0)
            train_correct += (outputs.argmax(dim=1) == targets).sum().item()
            train_total += targets.size(0)

        scheduler.step()
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        sync_device(device)
        elapsed = time.perf_counter() - start_t

        train_loss = running_loss / train_total
        train_acc = train_correct / train_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc * 100.0)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc * 100.0)
        history["epoch_sec"].append(elapsed)

        improved_flag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve_count = 0
            torch.save(model.state_dict(), ckpt_path)
            improved_flag = "*"
        else:
            no_improve_count += 1

        epoch_bar.set_postfix(
            t_loss=f"{train_loss:.3f}",
            t_acc=f"{train_acc*100:.1f}%",
            v_loss=f"{val_loss:.3f}",
            v_acc=f"{val_acc*100:.2f}%{improved_flag}",
            sec=f"{elapsed:.1f}s",
        )

        if no_improve_count >= patience:
            tqdm.write(f"[{stage_name}] 早停触发（连续 {patience} 个 epoch 无提升）。")
            epoch_bar.close()
            return best_val_acc, no_improve_count, True

    epoch_bar.close()
    return best_val_acc, no_improve_count, False


def run_from_scratch_exp(
    group_name: str,
    model: nn.Module,
    device: torch.device,
    ckpt_dir: str,
    epochs: int,
    patience: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    optimizer_type: str = "sgd",
    lr: float = 0.1,
) -> Dict[str, Any]:
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=batch_size,
        img_size=32,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    if optimizer_type.lower() == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    safe_name = group_name.replace(" ", "_").replace(":", "")
    ckpt_path = os.path.join(ckpt_dir, f"{safe_name}_best.pt")

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_sec": [],
    }

    sync_device(device)
    t0 = time.perf_counter()
    best_val_acc, _, _ = train_one_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=epochs,
        patience=patience,
        ckpt_path=ckpt_path,
        best_val_acc=0.0,
        no_improve_count=0,
        stage_name=group_name,
        history=history,
    )
    sync_device(device)
    total_time = time.perf_counter() - t0

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6

    return {
        "group": group_name,
        "best_val_acc": best_val_acc * 100,
        "test_acc": test_acc * 100,
        "test_loss": test_loss,
        "params_m": param_count,
        "train_sec": total_time,
        "history": history,
    }


def run_two_stage_pretrained_exp(
    group_name: str,
    device: torch.device,
    ckpt_dir: str,
    img_size: int,
    stage1_epochs: int,
    stage2_epochs: int,
    patience: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> Dict[str, Any]:
    model, mean, std = build_pretrained_resnet18(num_classes=10)
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=batch_size,
        img_size=img_size,
        mean=mean,
        std=std,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    safe_name = group_name.replace(" ", "_").replace(":", "")
    ckpt_path = os.path.join(ckpt_dir, f"{safe_name}_best.pt")

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_sec": [],
    }

    sync_device(device)
    t0 = time.perf_counter()

    # 阶段一：冻结骨干
    set_backbone_trainable(model, trainable=False)
    head_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_s1 = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-4)
    scheduler_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_s1, T_max=stage1_epochs)

    best_val_acc, no_improve, early_stopped = train_one_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer_s1,
        scheduler=scheduler_s1,
        device=device,
        epochs=stage1_epochs,
        patience=patience,
        ckpt_path=ckpt_path,
        best_val_acc=0.0,
        no_improve_count=0,
        stage_name=f"{group_name}-Stage1",
        history=history,
    )

    # 阶段二：解冻微调
    if not early_stopped:
        set_backbone_trainable(model, trainable=True)
        optimizer_s2 = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_s2, T_max=stage2_epochs)

        best_val_acc, _, _ = train_one_stage(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer_s2,
            scheduler=scheduler_s2,
            device=device,
            epochs=stage2_epochs,
            patience=patience,
            ckpt_path=ckpt_path,
            best_val_acc=best_val_acc,
            no_improve_count=no_improve,
            stage_name=f"{group_name}-Stage2",
            history=history,
        )

    sync_device(device)
    total_time = time.perf_counter() - t0

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6

    return {
        "group": group_name,
        "best_val_acc": best_val_acc * 100,
        "test_acc": test_acc * 100,
        "test_loss": test_loss,
        "params_m": param_count,
        "train_sec": total_time,
        "history": history,
    }
