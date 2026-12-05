"""
Lightweight dual-branch FC classification head used by MobileViT-Lite.

It replaces MobileViT's original head (1x1 conv expanding 80 -> 320 channels,
global pooling, linear layer) with:

    1x1 conv (no expansion) -> global average pooling
    -> branch 1: Linear + BN + ReLU   (width max(32, C // 3))
    -> branch 2: Linear + ReLU        (width max(16, C // 6))
    -> concat -> Dropout -> Linear classifier
"""


import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Union, Tuple


class ConvLayer(nn.Module):
    """Conv2d + BatchNorm + SiLU (same as ``ConvLayer`` in the model files)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Optional[Union[int, Tuple[int, int]]] = 1,
        groups: Optional[int] = 1,
        bias: Optional[bool] = False,
        use_norm: Optional[bool] = True,
        use_act: Optional[bool] = True,
    ) -> None:
        super().__init__()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)

        padding = (int((kernel_size[0] - 1) / 2), int((kernel_size[1] - 1) / 2))

        block = nn.Sequential()
        conv_layer = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            padding=padding,
            bias=bias
        )
        block.add_module(name="conv", module=conv_layer)

        if use_norm:
            norm_layer = nn.BatchNorm2d(num_features=out_channels, momentum=0.1)
            block.add_module(name="norm", module=norm_layer)
        if use_act:
            act_layer = nn.SiLU()
            block.add_module(name="act", module=act_layer)

        self.block = block

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class FNNHead(nn.Module):
    """
    Args:
        in_channels (int): input channels
        num_classes (int): number of classes
        dropout (float): dropout before the classifier
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 1000,
        dropout: float = 0.2
    ):
        super().__init__()

        self.conv_1x1 = ConvLayer(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=1,
            use_norm=True,
            use_act=True
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()

        path1_dim = max(32, in_channels // 3)
        path2_dim = max(16, in_channels // 6)

        self.path1 = nn.Sequential(
            nn.Linear(in_channels, path1_dim),
            nn.BatchNorm1d(path1_dim),
            nn.ReLU(inplace=True)
        )

        self.path2 = nn.Linear(in_channels, path2_dim)

        concat_dim = path1_dim + path2_dim

        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(concat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_1x1(x)
        x = self.global_pool(x)
        x = self.flatten(x)

        out1 = self.path1(x)
        out2 = nn.functional.relu(self.path2(x))

        out = torch.cat([out1, out2], dim=1)
        out = self.dropout(out)
        out = self.classifier(out)

        return out

def test_fnn_head():
    """Shape and parameter-count check."""
    batch_size = 4
    channels = 80
    height = 7
    width = 7
    x = torch.randn(batch_size, channels, height, width)

    model = FNNHead(
        in_channels=channels,
        num_classes=3,
        dropout=0.2
    )

    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params}")

    return model


if __name__ == "__main__":
    test_fnn_head()
