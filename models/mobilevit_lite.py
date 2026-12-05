"""
MobileViT-Lite: MobileViT-XXS with four modifications.

1. Stem: the 3x3 stride-2 convolution is replaced by a dynamic convolution (DynamicInitialConv);
2. Every MV2 inverted residual block is replaced by a Ghost bottleneck (GhostBottleneck);
3. Inside each MobileViT block, the Transformer layers are replaced by
   pairs of [SimAM, LayerNorm] (SimAM itself has no parameters);
4. The head (1x1 conv expansion + pooling + linear) is replaced by FNNHead.

The MobileViT skeleton is adapted from Apple ml-cvnets:
https://github.com/apple/ml-cvnets/blob/main/cvnets/models/classification/mobilevit.py
This file is derived from ml-cvnets and remains subject to its license; see THIRD_PARTY_NOTICES.
"""


from typing import Optional, Tuple, Union, Dict
import math
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F
from models.modules.ghostnet import GhostBottleneck
from models.modules.simam import SimAM
from models.modules.dynamic_conv import DynamicInitialConv
from models.modules.fnn_head import FNNHead


class ConvLayer(nn.Module):

    """
    Conv2d + BatchNorm + SiLU, used for all plain convolutions in MobileViT.

    Args:
        in_channels (int): input channels
        out_channels (int): output channels
        kernel_size (int or (int, int)): kernel size; padding is (k - 1) / 2
        stride (int or (int, int)): stride. Default: 1
        groups (int): groups; depthwise when groups == in_channels == out_channels. Default: 1
        bias (bool): convolution bias. Default: False
        use_norm (bool): add BatchNorm. Default: True
        use_act (bool): add SiLU. Default: True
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


class MobileViTBlock(nn.Module):

    """
    MobileViT block with the Transformer replaced by SimAM.

    local_rep (3x3 conv + 1x1 conv to d channels) -> unfold into patches
    -> n_transformer_blocks x [SimAM, LayerNorm] -> fold -> 1x1 conv back to in_channels
    -> concatenate with the input -> 3x3 fusion conv.

    reshape_for_simam turns each patch into a patch_h x patch_w image, so SimAM computes
    its statistics over the pixels *inside each patch* (4 pixels for 2x2 patches); there is
    no interaction between different patches in this step.

    Args:
        in_channels (int): input channels
        transformer_dim (int): inner dimension d
        n_transformer_blocks (int): number of [SimAM, LayerNorm] pairs. Default: 2
        patch_h (int): patch height. Default: 8 (2 in the xx_small config)
        patch_w (int): patch width. Default: 8 (2 in the xx_small config)
        conv_ksize (int): kernel size of the local and fusion convs. Default: 3
        ffn_dim, head_dim, attn_dropout, dropout, ffn_dropout:
            unused; kept so the signature matches the original MobileViT block
    """

    def __init__(
        self,
        in_channels: int,
        transformer_dim: int,
        ffn_dim: int,
        n_transformer_blocks: int = 2,
        head_dim: int = 32,
        attn_dropout: float = 0.0,
        dropout: float = 0.0,
        ffn_dropout: float = 0.0,
        patch_h: int = 8,
        patch_w: int = 8,
        conv_ksize: Optional[int] = 3,
        *args,
        **kwargs
    ) -> None:
        super().__init__()

        conv_3x3_in = ConvLayer(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=conv_ksize,
            stride=1
        )
        conv_1x1_in = ConvLayer(
            in_channels=in_channels,
            out_channels=transformer_dim,
            kernel_size=1,
            stride=1,
            use_norm=False,
            use_act=False
        )

        conv_1x1_out = ConvLayer(
            in_channels=transformer_dim,
            out_channels=in_channels,
            kernel_size=1,
            stride=1
        )
        conv_3x3_out = ConvLayer(
            in_channels=2 * in_channels,
            out_channels=in_channels,
            kernel_size=conv_ksize,
            stride=1
        )

        self.local_rep = nn.Sequential()
        self.local_rep.add_module(name="conv_3x3", module=conv_3x3_in)
        self.local_rep.add_module(name="conv_1x1", module=conv_1x1_in)

        global_rep = []

        for _ in range(n_transformer_blocks):
            global_rep.append(SimAM(channels=transformer_dim))
            global_rep.append(nn.LayerNorm([transformer_dim]))

        self.global_rep = nn.Sequential(*global_rep)

        self.conv_proj = conv_1x1_out
        self.fusion = conv_3x3_out

        self.patch_h = patch_h
        self.patch_w = patch_w
        self.patch_area = self.patch_w * self.patch_h

        self.cnn_in_dim = in_channels
        self.cnn_out_dim = transformer_dim
        self.n_heads = transformer_dim // head_dim if head_dim > 0 else 1
        self.ffn_dim = ffn_dim
        self.dropout = dropout
        self.attn_dropout = attn_dropout
        self.ffn_dropout = ffn_dropout
        self.n_blocks = n_transformer_blocks
        self.conv_ksize = conv_ksize

    def unfolding(self, x: Tensor) -> Tuple[Tensor, Dict]:
        patch_w, patch_h = self.patch_w, self.patch_h
        patch_area = patch_w * patch_h
        batch_size, in_channels, orig_h, orig_w = x.shape

        new_h = int(math.ceil(orig_h / self.patch_h) * self.patch_h)
        new_w = int(math.ceil(orig_w / self.patch_w) * self.patch_w)

        interpolate = False
        if new_w != orig_w or new_h != orig_h:
            # e.g. a 7x7 feature map is resized to 8x8 before unfolding and back after folding
            x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
            interpolate = True

        num_patch_w = new_w // patch_w  # n_w
        num_patch_h = new_h // patch_h  # n_h
        num_patches = num_patch_h * num_patch_w  # N

        # [B, C, H, W] -> [B * C * n_h, p_h, n_w, p_w]
        x = x.reshape(batch_size * in_channels * num_patch_h, patch_h, num_patch_w, patch_w)
        # [B * C * n_h, p_h, n_w, p_w] -> [B * C * n_h, n_w, p_h, p_w]
        x = x.transpose(1, 2)
        # [B * C * n_h, n_w, p_h, p_w] -> [B, C, N, P] where P = p_h * p_w and N = n_h * n_w
        x = x.reshape(batch_size, in_channels, num_patches, patch_area)
        # [B, C, N, P] -> [B, P, N, C]
        x = x.transpose(1, 3)
        # [B, P, N, C] -> [BP, N, C]
        x = x.reshape(batch_size * patch_area, num_patches, -1)

        info_dict = {
            "orig_size": (orig_h, orig_w),
            "batch_size": batch_size,
            "interpolate": interpolate,
            "total_patches": num_patches,
            "num_patches_w": num_patch_w,
            "num_patches_h": num_patch_h,
        }

        return x, info_dict

    def folding(self, x: Tensor, info_dict: Dict) -> Tensor:
        n_dim = x.dim()
        assert n_dim == 3, "Tensor should be of shape BPxNxC. Got: {}".format(
            x.shape
        )
        # [BP, N, C] --> [B, P, N, C]
        x = x.contiguous().view(
            info_dict["batch_size"], self.patch_area, info_dict["total_patches"], -1
        )

        batch_size, pixels, num_patches, channels = x.size()
        num_patch_h = info_dict["num_patches_h"]
        num_patch_w = info_dict["num_patches_w"]

        # [B, P, N, C] -> [B, C, N, P]
        x = x.transpose(1, 3)
        # [B, C, N, P] -> [B*C*n_h, n_w, p_h, p_w]
        x = x.reshape(batch_size * channels * num_patch_h, num_patch_w, self.patch_h, self.patch_w)
        # [B*C*n_h, n_w, p_h, p_w] -> [B*C*n_h, p_h, n_w, p_w]
        x = x.transpose(1, 2)
        # [B*C*n_h, p_h, n_w, p_w] -> [B, C, H, W]
        x = x.reshape(batch_size, channels, num_patch_h * self.patch_h, num_patch_w * self.patch_w)
        if info_dict["interpolate"]:
            x = F.interpolate(
                x,
                size=info_dict["orig_size"],
                mode="bilinear",
                align_corners=False,
            )
        return x

    def reshape_for_simam(self, x: Tensor, info_dict: Dict) -> Tensor:
        """
        [B*P, N, C] -> [B*N, C, patch_h, patch_w]: one small image per patch.
        """
        batch_size = info_dict["batch_size"]
        patch_area = self.patch_area
        total_patches = info_dict["total_patches"]

        # [BP, N, C] -> [B, P, N, C]
        x_reshaped = x.view(batch_size, patch_area, total_patches, -1)
        # [B, P, N, C] -> [B, N, P, C]
        x_reshaped = x_reshaped.transpose(1, 2)
        # [B, N, P, C] -> [B*N, P, C]
        x_reshaped = x_reshaped.reshape(batch_size * total_patches, patch_area, -1)
        # [B*N, P, C] -> [B*N, C, P]
        x_reshaped = x_reshaped.transpose(1, 2)
        x_reshaped = x_reshaped.view(batch_size * total_patches, -1, self.patch_h, self.patch_w)

        return x_reshaped

    def reshape_back(self, x_simam: Tensor, info_dict: Dict) -> Tensor:
        """
        Inverse of reshape_for_simam: [B*N, C, patch_h, patch_w] -> [B*P, N, C].
        """
        batch_size = info_dict["batch_size"]
        patch_area = self.patch_area
        total_patches = info_dict["total_patches"]
        channels = x_simam.size(1)

        # [B*N, C, patch_h, patch_w] -> [B*N, C, P]
        x = x_simam.flatten(2)
        # [B*N, C, P] -> [B*N, P, C]
        x = x.transpose(1, 2)
        # [B*N, P, C] -> [B, N, P, C]
        x = x.view(batch_size, total_patches, patch_area, channels)
        # [B, N, P, C] -> [B, P, N, C]
        x = x.transpose(1, 2)
        # [B, P, N, C] -> [B*P, N, C]
        x = x.reshape(batch_size * patch_area, total_patches, channels)

        return x

    def forward(self, x: Tensor) -> Tensor:
        res = x

        fm = self.local_rep(x)

        patches, info_dict = self.unfolding(fm)

        # [SimAM, LayerNorm] pairs: SimAM needs the 4D per-patch layout, LayerNorm acts on the last dim d
        for layer in self.global_rep:
            if isinstance(layer, SimAM):
                patches_4d = self.reshape_for_simam(patches, info_dict)
                patches_4d = layer(patches_4d)
                patches = self.reshape_back(patches_4d, info_dict)
            else:
                patches = layer(patches)

        fm = self.folding(patches, info_dict)

        fm = self.conv_proj(fm)
        fm = self.fusion(torch.cat((res, fm), dim=1))

        return fm


class MobileViTLite(nn.Module):


    """
    MobileViT-Lite classifier.

    Dynamic-conv stem -> layer1/2 (Ghost bottlenecks) -> layer3-5 (Ghost bottleneck + SimAM MobileViT block)
    -> FNNHead. Unlike the original MobileViT there is no 1x1 expansion conv before the head.

    Args:
        model_cfg (dict): output of models.config.get_config
        num_classes (int): number of classes
    """

    def __init__(self, model_cfg: Dict, num_classes: int = 1000):
        super().__init__()

        image_channels = 3
        out_channels = 16

        self.conv_1 = DynamicInitialConv(
            in_channels=image_channels,
            out_channels=out_channels,
            K=4,
            temperature=34
        )

        self.layer_1, out_channels = self._make_layer(input_channel=out_channels, cfg=model_cfg["layer1"])
        self.layer_2, out_channels = self._make_layer(input_channel=out_channels, cfg=model_cfg["layer2"])
        self.layer_3, out_channels = self._make_layer(input_channel=out_channels, cfg=model_cfg["layer3"])
        self.layer_4, out_channels = self._make_layer(input_channel=out_channels, cfg=model_cfg["layer4"])
        self.layer_5, out_channels = self._make_layer(input_channel=out_channels, cfg=model_cfg["layer5"])

        self.classification_head = FNNHead(
        in_channels=out_channels,
        num_classes=num_classes,
        dropout=model_cfg["cls_dropout"]
        )

        self.apply(self.init_parameters)

    def _make_layer(self, input_channel, cfg: Dict) -> Tuple[nn.Sequential, int]:
        block_type = cfg.get("block_type", "mobilevit")
        if block_type.lower() == "mobilevit":
            return self._make_mit_layer(input_channel=input_channel, cfg=cfg)
        else:
            return self._make_mobilenet_layer(input_channel=input_channel, cfg=cfg)

    @staticmethod
    def _make_mobilenet_layer(input_channel: int, cfg: Dict) -> Tuple[nn.Sequential, int]:
        output_channels = cfg.get("out_channels")
        num_blocks = cfg.get("num_blocks", 2)
        expand_ratio = cfg.get("expand_ratio", 4)
        block = []

        for i in range(num_blocks):
            stride = cfg.get("stride", 1) if i == 0 else 1

            layer = GhostBottleneck(
                in_chs=input_channel,
                mid_chs=int(input_channel * expand_ratio),
                out_chs=output_channels,
                dw_kernel_size=3,
                stride=stride
            )
            block.append(layer)
            input_channel = output_channels

        return nn.Sequential(*block), input_channel

    @staticmethod
    def _make_mit_layer(input_channel: int, cfg: Dict) -> Tuple[nn.Sequential, int]:
        stride = cfg.get("stride", 1)
        block = []

        if stride == 2:
            expand_ratio = cfg.get("mv_expand_ratio", 4)
            output_channels = cfg.get("out_channels")

            layer = GhostBottleneck(
                in_chs=input_channel,
                mid_chs=int(input_channel * expand_ratio),
                out_chs=output_channels,
                dw_kernel_size=3,
                stride=stride
            )

            block.append(layer)
            input_channel = output_channels

        transformer_dim = cfg["transformer_channels"]
        ffn_dim = cfg.get("ffn_dim")
        num_heads = cfg.get("num_heads", 4)
        head_dim = transformer_dim // num_heads

        if transformer_dim % head_dim != 0:
            raise ValueError("Transformer input dimension should be divisible by head dimension. "
                             "Got {} and {}.".format(transformer_dim, head_dim))

        block.append(MobileViTBlock(
            in_channels=input_channel,
            transformer_dim=transformer_dim,
            ffn_dim=ffn_dim,
            n_transformer_blocks=cfg.get("transformer_blocks", 1),
            patch_h=cfg.get("patch_h", 2),
            patch_w=cfg.get("patch_w", 2),
            dropout=cfg.get("dropout", 0.1),
            ffn_dropout=cfg.get("ffn_dropout", 0.0),
            attn_dropout=cfg.get("attn_dropout", 0.1),
            head_dim=head_dim,
            conv_ksize=3
        ))

        return nn.Sequential(*block), input_channel

    @staticmethod
    def init_parameters(m):
        if isinstance(m, nn.Conv2d):
            if m.weight is not None:
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.Linear,)):
            if m.weight is not None:
                nn.init.trunc_normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        else:
            pass

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_1(x)
        x = self.layer_1(x)
        x = self.layer_2(x)

        x = self.layer_3(x)
        x = self.layer_4(x)
        x = self.layer_5(x)

        x = self.classification_head(x)

        return x
