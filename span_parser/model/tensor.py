"""Device selection and a numpy→device tensor helper."""

from __future__ import annotations

import numpy as np
import torch

# A single device handle replaces the old ``torch_t`` / ``use_cuda`` duality.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    print("Not using CUDA!")


def from_numpy(ndarray: np.ndarray) -> torch.Tensor:
    """Move a numpy array to the active device.

    On CUDA we pin the host tensor first and transfer asynchronously.
    """
    tensor = torch.from_numpy(ndarray)
    if DEVICE.type == "cuda":
        return tensor.pin_memory().to(DEVICE, non_blocking=True)
    return tensor
