import matplotlib.pyplot as plt
import torch
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ExponentialLR,
    LinearLR,
    MultiStepLR,
    ReduceLROnPlateau,
    SequentialLR,
    StepLR,
)


def simulate_lr(scheduler_fn, epochs=50, init_lr=1e-2, metrics=None):
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=init_lr)
    scheduler = scheduler_fn(optimizer)
    lrs = []
    for epoch in range(epochs):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(metrics[epoch])
        else:
            scheduler.step()
    return lrs


# 统一超参数设置
epochs = 50
init_lr = 1e-2
step_size = 10
milestones = [15, 30, 40]
eta_min = 1e-6
min_lr = 1e-6
warmup_epochs = 8
start_factor = 0.1

# 构造一段前期下降、后期平台震荡的模拟 val_loss
val_losses = [max(0.2, 1.0 - 0.08 * e) if e < 12 else 0.35 + 0.005 * (e % 3) for e in range(epochs)]

curves = {
    "StepLR": simulate_lr(lambda opt: StepLR(opt, step_size=step_size, gamma=0.5), epochs, init_lr),
    "MultiStepLR": simulate_lr(lambda opt: MultiStepLR(opt, milestones=milestones, gamma=0.2), epochs, init_lr),
    "ExponentialLR": simulate_lr(lambda opt: ExponentialLR(opt, gamma=0.94), epochs, init_lr),
    "CosineAnnealingLR": simulate_lr(lambda opt: CosineAnnealingLR(opt, T_max=epochs, eta_min=eta_min), epochs, init_lr),
    "ReduceLROnPlateau": simulate_lr(
        lambda opt: ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4, min_lr=min_lr),
        epochs,
        init_lr,
        metrics=val_losses,
    ),
    "Warmup + Cosine": simulate_lr(
        lambda opt: SequentialLR(
            opt,
            schedulers=[
                LinearLR(opt, start_factor=start_factor, end_factor=1.0, total_iters=warmup_epochs),
                CosineAnnealingLR(opt, T_max=epochs - warmup_epochs, eta_min=eta_min),
            ],
            milestones=[warmup_epochs],
        ),
        epochs,
        init_lr,
    ),
}

# 2×3 独立子图（精确标注各自超参数标度线）
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for idx, (name, lrs) in enumerate(curves.items()):
    ax = axes[idx]
    ax.plot(range(epochs), lrs, marker="o", markersize=2.5, color=f"C{idx}", label=name)
    ax.axhline(init_lr, color="gray", linestyle="--", linewidth=0.9, alpha=0.7, label=f"init_lr={init_lr:g}")

    if name == "StepLR":
        for i, s in enumerate(range(step_size, epochs, step_size)):
            ax.axvline(
                s,
                color="C0",
                linestyle=":",
                linewidth=1,
                alpha=0.7,
                label=f"step_size={step_size}" if i == 0 else None,
            )
    elif name == "MultiStepLR":
        for i, m in enumerate(milestones):
            ax.axvline(
                m,
                color="C1",
                linestyle="--",
                linewidth=1,
                alpha=0.7,
                label=f"milestones={milestones}" if i == 0 else None,
            )
    elif name == "CosineAnnealingLR":
        ax.axhline(eta_min, color="C3", linestyle=":", linewidth=1.2, alpha=0.8, label=f"eta_min={eta_min:g}")
        ax.axvline(epochs, color="C3", linestyle="--", linewidth=1, alpha=0.6, label=f"T_max={epochs}")
    elif name == "ReduceLROnPlateau":
        ax.axhline(min_lr, color="C4", linestyle=":", linewidth=1.2, alpha=0.8, label=f"min_lr={min_lr:g}")
    elif name == "Warmup + Cosine":
        ax.axvline(
            warmup_epochs,
            color="C5",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
            label=f"warmup_epochs={warmup_epochs}",
        )
        ax.axhline(eta_min, color="C5", linestyle=":", linewidth=1.2, alpha=0.8, label=f"eta_min={eta_min:g}")
        ax.axhline(
            init_lr * start_factor,
            color="black",
            linestyle="-.",
            linewidth=0.9,
            alpha=0.6,
            label=f"start_lr={init_lr * start_factor:g}",
        )

    ax.set_title(name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
# plt.show()
plt.savefig(
    "lr_scheduler.png",
    dpi=300,              # 分辨率，默认 100；论文/印刷常用 300
    bbox_inches="tight",  # 裁剪掉多余白边
    transparent=False,    # True 则背景透明（PNG 支持 alpha）
    pad_inches=0.1,       # 配合 tight 使用，留白边距
    facecolor="white",    # 背景色
)
plt.close()
