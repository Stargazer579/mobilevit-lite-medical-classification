"""
Runtime helpers shared by the entry scripts.

- ``get_device``: with ``--device auto``, pick cuda -> mps -> cpu;
- ``loader_kwargs``: pin_memory only on CUDA, and keep DataLoader workers alive between epochs.

These only affect where computation runs and how data is moved, not the model or the training logic.
"""

from typing import Optional

import torch


def get_device(pref: Optional[str] = "auto") -> torch.device:
    """
    Return the device to use.

    ``None`` or ``"auto"`` selects cuda, then mps, then cpu; any other value
    (``"cpu"``, ``"mps"``, ``"cuda:1"``, ...) is passed to ``torch.device``.
    """
    if pref and pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)  # older PyTorch builds have no MPS backend
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def loader_kwargs(device: torch.device, num_workers: int) -> dict:
    """Device-dependent DataLoader options."""
    return {
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }
