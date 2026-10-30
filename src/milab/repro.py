"""Seeding and determinism.

Call `set_seed()` at the top of every experiment so that random choices
(initialisations, shuffles, sampled examples) are the same on every run.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int = 0, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Prefer deterministic GPU kernels. Slightly slower; worth it for reproducibility.
        # (lab.ps1 sets CUBLAS_WORKSPACE_CONFIG, which the CUDA matmul path requires.)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
