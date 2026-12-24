"""Compute backend: CuPy on an NVIDIA GPU whenever one is usable, NumPy otherwise.

Numerical kernels take ``xp = array_module(device)`` and use only the NumPy API shared by both libraries, so one code
path runs on either device. Choice precedence: ``device`` argument > ``COMMODITIES_QUANT_DEVICE`` > ``"auto"``.
"""

from __future__ import annotations

import logging
import os
from types import ModuleType
from typing import Any

import numpy as np

from commodities_quant.errors import BackendError

logger = logging.getLogger(__name__)

DEVICE_ENV = "COMMODITIES_QUANT_DEVICE"
DEVICES = ("auto", "cpu", "gpu")


def gpu_available() -> bool:
    """Return True when CuPy imports and sees at least one CUDA device. Never raises."""
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception as exc:  # extra not installed, no driver, no device
        logger.debug("GPU unavailable: %s", type(exc).__name__)
        return False


def array_module(device: str | None = None) -> ModuleType:
    """Return the array namespace to compute with.

    Args:
        device: ``"auto"`` (GPU if usable, else CPU), ``"cpu"`` or ``"gpu"`` (GPU or raise). ``None`` reads
            ``COMMODITIES_QUANT_DEVICE``, defaulting to ``"auto"``.

    Returns:
        The ``cupy`` module on GPU, the ``numpy`` module on CPU.

    Raises:
        BackendError: unknown device name, or ``"gpu"`` requested while no GPU is usable.
    """
    choice = (device or os.environ.get(DEVICE_ENV) or "auto").strip().lower()
    if choice not in DEVICES:
        msg = f"unknown device {choice!r}; expected one of {', '.join(DEVICES)}"
        raise BackendError(msg)
    if choice == "cpu":
        return np
    if gpu_available():
        import cupy

        return cupy
    if choice == "gpu":
        msg = "device 'gpu' requested but no usable CUDA device: install the `gpu` extra and an NVIDIA driver >= 580"
        raise BackendError(msg)
    return np


def resolve_device(device: str | None, *, gpu_pays: bool) -> str:
    """Device of a routine whose default comes from a benchmark, for :func:`array_module`.

    Args:
        device: The caller's choice; always wins.
        gpu_pays: Whether the recorded benchmark favours the GPU for this call.

    Returns:
        ``device`` if given, else ``COMMODITIES_QUANT_DEVICE`` when it names a device (not ``"auto"``), else ``"auto"``
        if ``gpu_pays``, ``"cpu"`` otherwise.
    """
    if device is not None:
        return device
    forced = (os.environ.get(DEVICE_ENV) or "auto").strip().lower()
    if forced != "auto":
        return forced
    return "auto" if gpu_pays else "cpu"


def is_device_array(array: Any) -> bool:
    """Return True for a CuPy (device) array, without importing CuPy.

    Args:
        array: Any object.

    Returns:
        Whether ``array`` lives on the GPU.
    """
    return type(array).__module__.partition(".")[0] == "cupy"


def to_numpy(array: Any) -> np.ndarray:
    """Return ``array`` as a host NumPy array (copies CuPy device arrays; anything else goes through ``np.asarray``)."""
    if type(array).__module__.partition(".")[0] == "cupy":
        return array.get()
    return np.asarray(array)
