"""
Model definitions.

- ``mobilevit_lite``: MobileViT-Lite (the proposed model)
- ``baselines``: original MobileViT and MobileNetV2
- ``modules``: building blocks (dynamic convolution, Ghost bottleneck, SimAM, FNN head, Transformer)
- ``config``: MobileViT xx_small / x_small / small settings
"""

MODEL_NAMES = ("mobilevit_lite", "mobilevit", "mobilenet_v2")
MODEL_SIZES = ("xx_small", "x_small", "small")


def build_model(name: str, num_classes: int, model_size: str = "xx_small"):
    """
    Build a classifier by name.

    Args:
        name: one of ``MODEL_NAMES``
        num_classes: number of output classes
        model_size: MobileViT size; ignored for ``mobilenet_v2``
    """
    if name == "mobilevit_lite":
        from models.config import get_config
        from models.mobilevit_lite import MobileViTLite
        return MobileViTLite(model_cfg=get_config(model_size), num_classes=num_classes)
    if name == "mobilevit":
        from models.config import get_config
        from models.baselines.mobilevit import MobileViT
        return MobileViT(model_cfg=get_config(model_size), num_classes=num_classes)
    if name == "mobilenet_v2":
        from models.baselines.mobilenet_v2 import MobileNetV2
        return MobileNetV2(num_classes=num_classes)
    raise ValueError(f"Unknown model '{name}', expected one of {MODEL_NAMES}")
