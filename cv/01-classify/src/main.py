import os
import random
from typing import Any, Dict, List
import torch

from config import get_device, get_device_config
from engine import run_from_scratch_exp, run_two_stage_pretrained_exp
from models import SimpleCNN,ImprovedSimpleCNN,ResNetEnhancedCNN,SEResNetEnhancedCNN, ECACIFARResNet,build_cifar_resnet18, build_cifar_resnet20
from plotting import plot_experiment_curves


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_summary_table(results: List[Dict[str, Any]], device: torch.device) -> None:
    print("\n" + "=" * 96)
    print(f"CIFAR-10 实验最终测试集结果汇总（设备: {device.type.upper()} | 最佳验证集权重评估）")
    print("=" * 96)
    header = (
        f"{'实验组':<26} | {'参数量(M)':>10} | {'最佳验证Acc':>11} | "
        f"{'测试集Acc':>10} | {'测试Loss':>9} | {'总耗时(s)':>9}"
    )
    print(header)
    print("-" * 96)
    for r in results:
        print(
            f"{str(r['group']):<26} | {float(r['params_m']):>10.2f} | "
            f"{float(r['best_val_acc']):>10.2f}% | {float(r['test_acc']):>9.2f}% | "
            f"{float(r['test_loss']):>9.4f} | {float(r['train_sec']):>9.1f}"
        )
    print("=" * 96)


def main() -> None:
    set_seed(42)
    device = get_device()
    cfg = get_device_config(device)

    ckpt_dir = "./checkpoints"
    out_dir = "./outputs"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    print(f"运行设备: {device} | 批次大小: {cfg['batch_size']}")

    results: List[Dict[str, Any]] = []

    results.append(
        run_from_scratch_exp(
            group_name="Group A: SimpleCNN",
            model=SimpleCNN(num_classes=10),
            device=device,
            ckpt_dir=ckpt_dir,
            epochs=int(cfg["cnn_epochs"]),
            patience=int(cfg["cnn_patience"]),
            batch_size=int(cfg["batch_size"]),
            num_workers=int(cfg["num_workers"]),
            pin_memory=bool(cfg["pin_memory"]),
            optimizer_type=str(cfg["cnn_optimizer"]),
            lr=float(cfg["cnn_lr"]),
        )
    )

    # results.append(
    #     run_from_scratch_exp(
    #         group_name="Group C: ResNetEnhancedCNN",
    #         model=ResNetEnhancedCNN(num_classes=10),
    #         device=device,
    #         ckpt_dir=ckpt_dir,
    #         epochs=int(cfg["cnn_epochs"]),
    #         patience=int(cfg["cnn_patience"]),
    #         batch_size=int(cfg["batch_size"]),
    #         num_workers=int(cfg["num_workers"]),
    #         pin_memory=bool(cfg["pin_memory"]),
    #         optimizer_type=str(cfg["cnn_optimizer"]),
    #         lr=float(cfg["cnn_lr"]),
    #     )
    # )

    # results.append(
    #     run_from_scratch_exp(
    #         group_name="Group D: ECACIFARResNet",
    #         model=ECACIFARResNet(num_classes=10),
    #         device=device,
    #         ckpt_dir=ckpt_dir,
    #         epochs=int(cfg["cnn_epochs"]),
    #         patience=int(cfg["cnn_patience"]),
    #         batch_size=int(cfg["batch_size"]),
    #         num_workers=int(cfg["num_workers"]),
    #         pin_memory=bool(cfg["pin_memory"]),
    #         optimizer_type=str(cfg["cnn_optimizer"]),
    #         lr=float(cfg["cnn_lr"]),
    #     )
    # )

    # if cfg["res_arch"] == "resnet20":
    #     res_model = build_cifar_resnet20(num_classes=10)
    #     res_label = "Group C: ResNet20-Scratch"
    # else:
    #     res_model = build_cifar_resnet18(num_classes=10)
    #     res_label = "Group C: ResNet18-Scratch"

    # results.append(
    #     run_from_scratch_exp(
    #         group_name=res_label,
    #         model=res_model,
    #         device=device,
    #         ckpt_dir=ckpt_dir,
    #         epochs=int(cfg["res_epochs"]),
    #         patience=int(cfg["res_patience"]),
    #         batch_size=int(cfg["batch_size"]),
    #         num_workers=int(cfg["num_workers"]),
    #         pin_memory=bool(cfg["pin_memory"]),
    #         optimizer_type="sgd",
    #         lr=float(cfg["res_lr"]),
    #     )
    # )

    # results.append(
    #     run_two_stage_pretrained_exp(
    #         group_name=f"Group D: Pretrain({cfg['pre_img_size']}px)",
    #         device=device,
    #         ckpt_dir=ckpt_dir,
    #         img_size=int(cfg["pre_img_size"]),
    #         stage1_epochs=int(cfg["pre_s1_epochs"]),
    #         stage2_epochs=int(cfg["pre_s2_epochs"]),
    #         patience=int(cfg["pre_patience"]),
    #         batch_size=int(cfg["batch_size"]),
    #         num_workers=int(cfg["num_workers"]),
    #         pin_memory=bool(cfg["pin_memory"]),
    #     )
    # )

    print_summary_table(results, device)
    plot_experiment_curves(results, out_dir=out_dir)


if __name__ == "__main__":
    main()
