"""
Dynamic convolution, used as the stem of MobileViT-Lite.

Reference: Chen et al., "Dynamic Convolution: Attention over Convolution Kernels", CVPR 2020.

The layer keeps K convolution kernels. A small attention branch
(global average pooling -> 1x1 conv -> ReLU -> 1x1 conv -> softmax) predicts one
weight per kernel for each input image, and the K kernels are aggregated into a
single per-sample kernel. Compared with a static convolution this adds K-1 extra
kernels plus the attention branch, so the parameter count increases slightly.

To apply a different kernel to every sample in one call, the batch is folded
into the channel dimension and a grouped convolution with groups=batch_size is used.

Note: ``update_temperature`` implements the temperature annealing from Chen et al. (2020),
but the training script does not call it, so the temperature stays at its
initial value (34) during training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from torch import Tensor


class KernelAttention(nn.Module):
    """
    Attention branch of dynamic convolution: predicts K kernel weights per sample (summing to 1).

    For 3-channel inputs the hidden width is K; otherwise it is ``int(in_planes * ratios) + 1``.
    The softmax is applied to ``logits / temperature``; a larger temperature gives flatter weights.
    """

    def __init__(self, in_planes, ratios, K, temperature, init_weight=True):
        super(KernelAttention, self).__init__()
        assert temperature%3==1
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        if in_planes!=3:
            hidden_planes = int(in_planes*ratios)+1
        else:
            hidden_planes = K
        self.fc1 = nn.Conv2d(in_planes, hidden_planes, 1, bias=False)
        self.fc2 = nn.Conv2d(hidden_planes, K, 1, bias=True)
        self.temperature = temperature
        if init_weight:
            self._initialize_weights()


    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            if isinstance(m ,nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def update_temperature(self):
        """Lower the temperature by 3 (down to 1)."""
        if self.temperature!=1:
            self.temperature -=3
            print('Change temperature to:', str(self.temperature))


    def forward(self, x):
        x = self.avgpool(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x).view(x.size(0), -1)
        return F.softmax(x/self.temperature, 1)


class DynamicConv2d(nn.Module):
    """
    Dynamic 2D convolution: K kernels aggregated per sample by ``KernelAttention``.

    Args:
        in_planes (int): input channels
        out_planes (int): output channels
        kernel_size (int): square kernel size
        ratio (float): hidden width ratio of the attention branch. Default: 0.25
        stride, padding, dilation, groups: same as ``nn.Conv2d``
        bias (bool): learn one bias vector per kernel. Default: False
        K (int): number of kernels. Default: 4
        temperature (int): initial softmax temperature; must satisfy ``temperature % 3 == 1``. Default: 34
    """

    def __init__(self, in_planes, out_planes, kernel_size, ratio=0.25, stride=1, padding=0, dilation=1, groups=1, bias=False, K=4,temperature=34, init_weight=True):
        super(DynamicConv2d, self).__init__()
        assert in_planes%groups==0
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.K = K
        self.attention = KernelAttention(in_planes, ratio, K, temperature)

        self.weight = nn.Parameter(torch.randn(K, out_planes, in_planes//groups, kernel_size, kernel_size), requires_grad=True)
        if bias:
            self.bias = nn.Parameter(torch.zeros(K, out_planes))
        else:
            self.bias = None
        if init_weight:
            self._initialize_weights()

    def _initialize_weights(self):
        for i in range(self.K):
            nn.init.kaiming_uniform_(self.weight[i])


    def update_temperature(self):
        self.attention.update_temperature()

    def forward(self, x):
        softmax_attention = self.attention(x)
        batch_size, in_planes, height, width = x.size()
        x = x.view(1, -1, height, width)  # [B, C, H, W] -> [1, B*C, H, W]
        weight = self.weight.view(self.K, -1)

        # [B, K] x [K, kernel params] -> one kernel per sample, reshaped for the grouped convolution
        aggregate_weight = torch.mm(softmax_attention, weight).view(batch_size*self.out_planes, self.in_planes//self.groups, self.kernel_size, self.kernel_size)
        if self.bias is not None:
            aggregate_bias = torch.mm(softmax_attention, self.bias).view(-1)
            output = F.conv2d(x, weight=aggregate_weight, bias=aggregate_bias, stride=self.stride, padding=self.padding,
                              dilation=self.dilation, groups=self.groups*batch_size)
        else:
            output = F.conv2d(x, weight=aggregate_weight, bias=None, stride=self.stride, padding=self.padding,
                              dilation=self.dilation, groups=self.groups * batch_size)

        output = output.view(batch_size, self.out_planes, output.size(-2), output.size(-1))
        return output


class DynamicConvLayer(nn.Module):
    """
    Dynamic convolution + BatchNorm + SiLU, with the same interface as MobileViT's ``ConvLayer``.

    Only square kernels and equal strides/padding along both axes are supported.
    """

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
        K: Optional[int] = 4,
        temperature: Optional[int] = 34,
    ) -> None:
        super().__init__()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)

        if isinstance(stride, int):
            stride = (stride, stride)

        assert isinstance(kernel_size, Tuple)
        assert isinstance(stride, Tuple)

        padding = (
            int((kernel_size[0] - 1) / 2),
            int((kernel_size[1] - 1) / 2),
        )

        block = nn.Sequential()

        dynamic_conv = DynamicConv2d(
            in_planes=in_channels,
            out_planes=out_channels,
            kernel_size=kernel_size[0],
            stride=stride[0],
            padding=padding[0],
            groups=groups,
            bias=bias,
            K=K,
            temperature=temperature
        )
        block.add_module(name="dynamic_conv", module=dynamic_conv)

        if use_norm:
            norm_layer = nn.BatchNorm2d(num_features=out_channels, momentum=0.1)
            block.add_module(name="norm", module=norm_layer)

        if use_act:
            act_layer = nn.SiLU()
            block.add_module(name="act", module=act_layer)

        self.block = block

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DynamicInitialConv(nn.Module):
    """Stem of MobileViT-Lite: 3x3 dynamic convolution with stride 2 (3x224x224 -> 16x112x112)."""

    def __init__(self, in_channels=3, out_channels=16, K=4, temperature=34):
        super().__init__()
        self.conv = DynamicConvLayer(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            K=K,
            temperature=temperature
        )

    def forward(self, x):
        return self.conv(x)
