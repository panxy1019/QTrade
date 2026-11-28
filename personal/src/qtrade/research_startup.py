"""Pure bootstrap outside research's eager numerical package initialization."""

from __future__ import annotations

import os
import sys

NUMERIC_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def configure_numeric_startup() -> None:
    """Fix the model's numerical context before NumPy/BLAS initialize.

    The audited no-fit child uses two threads. This is numerical reproducibility,
    independent of CPU/RSS/time budgets. Late environment mutation is rejected.
    """
    if any(name in sys.modules for name in ("numpy", "scipy", "sklearn", "qlib")):
        raise ValueError("COMBINATORIAL_NUMERIC_STARTUP_BEFORE_IMPORT")
    for name in NUMERIC_ENV:
        os.environ[name] = "2"
