"""
SimAM: a parameter-free attention module.

Reference: Yang et al., "SimAM: A Simple, Parameter-Free Attention Module for
Convolutional Neural Networks", ICML 2021.

For every channel, the squared deviation of each position from the channel mean
is divided by the channel variance to get an "energy" term; its sigmoid is used as
the attention weight. Statistics are computed over the H x W extent of the input.
The module has no learnable parameters.

In MobileViT-Lite the input to SimAM is a single patch (patch_h x patch_w), so the
statistics are computed inside each patch; see ``MobileViTBlock`` in
``models/mobilevit_lite.py``.
"""

import torch
import torch.nn as nn
from torch import Tensor


class SimAM(nn.Module):
    """
    Args:
        channels (int): number of input channels (not used in the computation; kept for interface symmetry)
        e_lambda (float): regulariser added to the variance. Default: 1e-4

    Shape:
        - Input: (B, C, H, W)
        - Output: (B, C, H, W)
    """

    def __init__(self, channels: int, e_lambda: float = 1e-4):
        super(SimAM, self).__init__()
        self.e_lambda = e_lambda
        self.activation = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.size()
        n = h * w - 1

        # (x - mu)^2 and the inverse energy: (x - mu)^2 / (4 * (var + lambda)) + 0.5
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5

        y = self.activation(y)
        return x * y


def test_simam():
    """Shape check; the parameter count should be 0."""
    model = SimAM(channels=32)

    batch_size = 2
    channels = 32
    height = 16
    width = 16
    x = torch.randn(batch_size, channels, height, width)

    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params}")

    return model


if __name__ == "__main__":
    test_simam()
