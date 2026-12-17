from typing import Any, Dict
import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def get_device_config(device: torch.device) -> Dict[str, Any]:
    if device.type == "cuda":
        return {
            "batch_size": 128,
            "num_workers": 4,
            "pin_memory": True,
            "cnn_optimizer": "sgd",
            "cnn_lr": 0.1,
            "cnn_epochs": 75,
            "cnn_patience": 15,
            "res_arch": "resnet18",
            "res_lr": 0.1,
            "res_epochs": 150,
            "res_patience": 25,
            "pre_img_size": 96,
            "pre_s1_epochs": 5,
            "pre_s2_epochs": 25,
            "pre_patience": 8,
        }
    if device.type == "mps":
        return {
            "batch_size": 128,
            "num_workers": 0,
            "pin_memory": False,
            "cnn_optimizer": "sgd",
            "cnn_lr": 0.1,
            "cnn_epochs": 40,
            "cnn_patience": 8,
            "res_arch": "resnet18",
            "res_lr": 0.1,
            "res_epochs": 55,
            "res_patience": 10,
            "pre_img_size": 64,
            "pre_s1_epochs": 3,
            "pre_s2_epochs": 10,
            "pre_patience": 4,
        }
    return {
        "batch_size": 128,
        "num_workers": 0,
        "pin_memory": False,
        "cnn_optimizer": "adamw",
        "cnn_lr": 1e-3,
        "cnn_epochs": 40,
        "cnn_patience": 8,
        "res_arch": "resnet20",
        "res_lr": 0.1,
        "res_epochs": 55,
        "res_patience": 10,
        "pre_img_size": 64,
        "pre_s1_epochs": 3,
        "pre_s2_epochs": 10,
        "pre_patience": 4,
    }
