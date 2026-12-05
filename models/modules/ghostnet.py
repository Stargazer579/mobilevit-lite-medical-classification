"""
Ghost bottleneck, used in MobileViT-Lite in place of every MV2 inverted residual block.

Reference: Han et al., "GhostNet: More Features from Cheap Operations", CVPR 2020.

A ``GhostModule`` produces half of its output channels with an ordinary 1x1
convolution and the other half with a cheap 3x3 depthwise convolution applied to
the first half, then concatenates them.

``GhostBottleneck`` mirrors the MV2 block: Ghost expansion -> (depthwise conv,
only when stride > 1) -> Ghost projection, plus a residual connection. It does not
include the DFC attention from GhostNetV2.
"""

import math

import torch
import torch.nn as nn


class GhostModule(nn.Module):
    """
    1x1 primary convolution + 3x3 depthwise "cheap operation", concatenated, followed by BN (and optional ReLU).

    Args:
        in_channels (int): input channels
        out_channels (int): output channels
        kernel_size (int): kernel size of the primary convolution. Default: 1
        ratio (int): output channels / primary channels. Default: 2
        relu (bool): apply ReLU after BN; False for the projection module
    """

    def __init__(self, in_channels, out_channels, kernel_size=1, ratio=2, relu=True):
        super().__init__()
        self.oup = out_channels
        init_channels = math.ceil(out_channels / ratio)
        new_channels = init_channels * (ratio - 1)
        self.primary_conv = nn.Conv2d(in_channels, init_channels, kernel_size, bias=False)
        self.cheap_operation = nn.Conv2d(init_channels, new_channels, 3, 1, 1, groups=init_channels, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return self.relu(self.bn(out[:, :self.oup, :, :]))


class GhostBottleneck(nn.Module):
    """
    Ghost bottleneck: ghost1 (expand) -> depthwise conv (stride > 1 only) -> ghost2 (project) + shortcut.

    The shortcut is the identity when stride == 1 and in_chs == out_chs;
    otherwise it is a depthwise conv + 1x1 conv that matches the output shape.

    Args:
        in_chs (int): input channels
        mid_chs (int): expanded channels
        out_chs (int): output channels
        dw_kernel_size (int): depthwise kernel size. Default: 3
        stride (int): 1 or 2
    """

    def __init__(self, in_chs, mid_chs, out_chs, dw_kernel_size=3, stride=1):
        super().__init__()
        self.stride = stride
        self.ghost1 = GhostModule(in_chs, mid_chs, relu=True)
        self.conv_dw = nn.Conv2d(mid_chs, mid_chs, dw_kernel_size, stride, (dw_kernel_size-1)//2, groups=mid_chs, bias=False) if stride > 1 else nn.Identity()
        self.bn_dw = nn.BatchNorm2d(mid_chs) if stride > 1 else nn.Identity()
        self.ghost2 = GhostModule(mid_chs, out_chs, relu=False)

        if stride == 1 and in_chs == out_chs:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_chs, in_chs, dw_kernel_size, stride, (dw_kernel_size-1)//2, groups=in_chs, bias=False),
                nn.BatchNorm2d(in_chs),
                nn.Conv2d(in_chs, out_chs, 1, bias=False),
                nn.BatchNorm2d(out_chs),
            )

    def forward(self, x):
        residual = x
        x = self.ghost1(x)
        x = self.bn_dw(self.conv_dw(x))
        x = self.ghost2(x)
        x += self.shortcut(residual)
        return x


if __name__ == "__main__":
    # Shape check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(2, 32, 16, 16).to(device)
    model = GhostBottleneck(
        in_chs=32,
        mid_chs=64,
        out_chs=64,
        dw_kernel_size=3,
        stride=1,
    ).to(device)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
