from typing import List, Tuple
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T



class CNNBlock(nn.Module):
    """面向 32x32 图像的基础残差块，支持 stride 下采样与残差 BN 零初始化"""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, zero_init_last_bn: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.pool(out)
        return out


class SimpleCNN(nn.Module):
    """面向 32x32 CIFAR-10 优化的无残差卷积网络（每阶段双 3x3 卷积 + 池化 + GAP）"""

    def __init__(self, num_classes: int = 10,channels: tuple[int, int, int] = (32, 64, 128), dropout: float = 0.3) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.stage1 = CNNBlock(3,c1)
        self.stage2 = CNNBlock(c1,c2)
        self.stage3 = CNNBlock(c2,c3)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3, num_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


class ResidualBlock(nn.Module):
    """面向 32x32 图像的基础残差块，支持 stride 下采样与残差 BN 零初始化"""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, zero_init_last_bn: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

        if zero_init_last_bn:
            nn.init.zeros_(self.bn2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ResNetEnhancedCNN(nn.Module):
    """
    在 ImprovedSimpleCNN 基础上引入残差阶段与 Zero-Init Residual 的优化网络。
    输入 32x32 -> Stage1(32x32) -> Stage2(16x16) -> Stage3(8x8) -> GAP -> Linear
    """

    def __init__(
        self,
        num_classes: int = 10,
        channels: tuple[int, int, int] = (32, 64, 128),
        blocks_per_stage: tuple[int, int, int] = (2, 2, 2),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        b1, b2, b3 = blocks_per_stage

        # 保留 32x32 分辨率的 3x3 起始卷积
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )

        self.stage1 = self._make_stage(c1, c1, num_blocks=b1, first_stride=1)  # 32x32
        self.stage2 = self._make_stage(c1, c2, num_blocks=b2, first_stride=2)  # 16x16
        self.stage3 = self._make_stage(c2, c3, num_blocks=b3, first_stride=2)  # 8x8

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    @staticmethod
    def _make_stage(in_c: int, out_c: int, num_blocks: int, first_stride: int) -> nn.Sequential:
        layers = [ResidualBlock(in_c, out_c, stride=first_stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_c, out_c, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


class SEBlock(nn.Module):
    """通道注意力模块：Squeeze (GAP) -> Excitation (FC-ReLU-FC-Sigmoid) -> Scale"""

    def __init__(self, channels: int, reduction: int = 8, min_hidden: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, min_hidden)
        self.fc1 = nn.Linear(channels, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, channels, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = F.adaptive_avg_pool2d(x, 1).flatten(1)
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True))).view(b, c, 1, 1)
        return x * w


class SEResidualBlock(nn.Module):
    """支持可选 SE 通道注意力的基础残差块"""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        stride: int = 1,
        use_se: bool = True,
        se_reduction: int = 8,
        zero_init_last_bn: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c, reduction=se_reduction) if use_se else nn.Identity()

        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

        if zero_init_last_bn:
            nn.init.zeros_(self.bn2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class SEResNetEnhancedCNN(nn.Module):
    """
    面向 32x32 图像的残差增强 CNN，支持通过 use_se 控制是否启用 SE 通道注意力。
    输入 32x32 -> Stage1(32x32) -> Stage2(16x16) -> Stage3(8x8) -> GAP -> Linear
    """

    def __init__(
        self,
        num_classes: int = 10,
        channels: Tuple[int, int, int] = (32, 64, 128),
        blocks_per_stage: Tuple[int, int, int] = (2, 2, 2),
        use_se: bool = True,
        se_reduction: int = 8,
        dropout: float = 0.25,
        zero_init_last_bn: bool = True,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        b1, b2, b3 = blocks_per_stage

        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )

        self.stage1 = self._make_stage(
            c1, c1, num_blocks=b1, first_stride=1,
            use_se=use_se, se_reduction=se_reduction, zero_init_last_bn=zero_init_last_bn,
        )
        self.stage2 = self._make_stage(
            c1, c2, num_blocks=b2, first_stride=2,
            use_se=use_se, se_reduction=se_reduction, zero_init_last_bn=zero_init_last_bn,
        )
        self.stage3 = self._make_stage(
            c2, c3, num_blocks=b3, first_stride=2,
            use_se=use_se, se_reduction=se_reduction, zero_init_last_bn=zero_init_last_bn,
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    @staticmethod
    def _make_stage(
        in_c: int,
        out_c: int,
        num_blocks: int,
        first_stride: int,
        use_se: bool,
        se_reduction: int,
        zero_init_last_bn: bool,
    ) -> nn.Sequential:
        layers = [
            SEResidualBlock(
                in_c, out_c, stride=first_stride,
                use_se=use_se, se_reduction=se_reduction, zero_init_last_bn=zero_init_last_bn,
            )
        ]
        for _ in range(1, num_blocks):
            layers.append(
                SEResidualBlock(
                    out_c, out_c, stride=1,
                    use_se=use_se, se_reduction=se_reduction, zero_init_last_bn=zero_init_last_bn,
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)

def calc_eca_kernel_size(channels: int, gamma: int = 2, b: int = 1) -> int:
    """根据通道数 C 自适应计算奇数 1D 卷积核大小 k"""
    if channels <= 0:
        raise ValueError("channels 必须为正整数。")
    t = int(abs((math.log2(channels) + b) / gamma))
    k = t if t % 2 == 1 else t + 1
    return max(k, 3)


class ECABlock(nn.Module):
    """Efficient Channel Attention：GAP -> 自适应 1D 卷积 -> Sigmoid 通道重标定"""

    def __init__(
        self,
        channels: int,
        kernel_size: int | None = None,
        gamma: int = 2,
        b: int = 1,
    ) -> None:
        super().__init__()
        if kernel_size is None:
            kernel_size = calc_eca_kernel_size(channels, gamma=gamma, b=b)
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError("kernel_size 必须为正奇数。")

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, 1, C] -> Conv1d -> [B, C, 1, 1]
        y = self.avg_pool(x).squeeze(-1).transpose(1, 2)
        weights = torch.sigmoid(self.conv1d(y)).transpose(1, 2).unsqueeze(-1)
        return x * weights


class ECAResidualBlock(nn.Module):
    """集成 ECA 通道注意力的 CIFAR 残差块"""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        stride: int = 1,
        use_eca: bool = True,
        gamma: int = 2,
        b: int = 1,
        zero_init_last_bn: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.eca = ECABlock(out_c, gamma=gamma, b=b) if use_eca else nn.Identity()

        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

        if zero_init_last_bn:
            nn.init.zeros_(self.bn2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.eca(out)
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ECACIFARResNet(nn.Module):
    """
    面向 CIFAR-10 (32x32) 的高效 3 阶段 ECA 残差网络：
    Stem(32x32) -> Stage1(32x32) -> Stage2(16x16) -> Stage3(8x8) -> GAP -> Linear
    """

    def __init__(
        self,
        num_classes: int = 10,
        channels: Tuple[int, int, int] = (32, 64, 128),
        blocks_per_stage: Tuple[int, int, int] = (2, 2, 2),
        use_eca: bool = True,
        gamma: int = 2,
        b: int = 1,
        dropout: float = 0.1,
        zero_init_last_bn: bool = True,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        b1, b2, b3 = blocks_per_stage

        # 32x32 小图专用 Stem：保持原始分辨率，不做 7x7 步长卷积或 MaxPool
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )

        self.stage1 = self._make_stage(
            c1, c1, num_blocks=b1, first_stride=1,
            use_eca=use_eca, gamma=gamma, b=b, zero_init_last_bn=zero_init_last_bn,
        )
        self.stage2 = self._make_stage(
            c1, c2, num_blocks=b2, first_stride=2,
            use_eca=use_eca, gamma=gamma, b=b, zero_init_last_bn=zero_init_last_bn,
        )
        self.stage3 = self._make_stage(
            c2, c3, num_blocks=b3, first_stride=2,
            use_eca=use_eca, gamma=gamma, b=b, zero_init_last_bn=zero_init_last_bn,
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c3, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    @staticmethod
    def _make_stage(
        in_c: int,
        out_c: int,
        num_blocks: int,
        first_stride: int,
        use_eca: bool,
        gamma: int,
        b: int,
        zero_init_last_bn: bool,
    ) -> nn.Sequential:
        layers = [
            ECAResidualBlock(
                in_c, out_c, stride=first_stride,
                use_eca=use_eca, gamma=gamma, b=b, zero_init_last_bn=zero_init_last_bn,
            )
        ]
        for _ in range(1, num_blocks):
            layers.append(
                ECAResidualBlock(
                    out_c, out_c, stride=1,
                    use_eca=use_eca, gamma=gamma, b=b, zero_init_last_bn=zero_init_last_bn,
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)





def build_cifar_resnet20(num_classes: int = 10) -> nn.Module:
    return ResNetEnhancedCNN(10)


def build_cifar_resnet18(num_classes: int = 10) -> nn.Module:
    model = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def build_pretrained_resnet18(num_classes: int = 10) -> Tuple[nn.Module, Tuple[float, ...], Tuple[float, ...]]:
    weights = torchvision.models.ResNet18_Weights.DEFAULT
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    default_mean = (0.485, 0.456, 0.406)
    default_std = (0.229, 0.224, 0.225)
    mean, std = default_mean, default_std

    preprocess = weights.transforms()
    transforms_list = getattr(preprocess, "transforms", None)
    if transforms_list:
        for tf in transforms_list:
            if isinstance(tf, T.Normalize):
                mean = tuple(float(x) for x in tf.mean)
                std = tuple(float(x) for x in tf.std)
                break

    return model, mean, std


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for name, param in model.named_parameters():
        if not name.startswith("fc."):
            param.requires_grad = trainable
