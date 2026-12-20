"""Tests for the CPU/GPU compute backend: deterministic fakes offline, plus a real-GPU parity check when one exists."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from commodities_quant import BackendError, array_module, gpu_available, to_numpy
from commodities_quant.backend import DEVICE_ENV

HAS_GPU = gpu_available()


def _fake_cupy(count: int) -> SimpleNamespace:
    return SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=lambda: count)))


@pytest.fixture
def no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DEVICE_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "cupy", None)  # makes `import cupy` raise ImportError


@pytest.fixture
def fake_gpu(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.delenv(DEVICE_ENV, raising=False)
    fake = _fake_cupy(1)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    return fake


def test_no_gpu_auto_falls_back_to_numpy(no_gpu: None) -> None:
    assert not gpu_available()
    assert array_module() is np
    assert array_module("auto") is np


def test_no_gpu_explicit_gpu_raises(no_gpu: None) -> None:
    with pytest.raises(BackendError, match="no usable CUDA device"):
        array_module("gpu")


def test_zero_devices_is_not_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cupy", _fake_cupy(0))
    assert not gpu_available()


def test_gpu_preferred_when_available(fake_gpu: SimpleNamespace) -> None:
    assert array_module() is fake_gpu
    assert array_module("GPU") is fake_gpu


def test_cpu_forced_even_with_gpu(fake_gpu: SimpleNamespace) -> None:
    assert array_module("cpu") is np


def test_env_var_selects_device(fake_gpu: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEVICE_ENV, "cpu")
    assert array_module() is np
    assert array_module("gpu") is fake_gpu  # argument beats environment


def test_unknown_device_raises(no_gpu: None) -> None:
    with pytest.raises(BackendError, match="unknown device"):
        array_module("tpu")


def test_to_numpy_passes_host_data_through() -> None:
    a = np.arange(3.0)
    assert to_numpy(a) is a
    np.testing.assert_array_equal(to_numpy([1.0, 2.0]), [1.0, 2.0])


@pytest.mark.skipif(not HAS_GPU, reason="no usable CUDA device")
def test_real_gpu_matches_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DEVICE_ENV, raising=False)
    xp = array_module("gpu")
    assert xp is not np
    host = np.linspace(-3.0, 3.0, 10_001)
    on_gpu = xp.exp(xp.asarray(host)).cumsum()
    result = to_numpy(on_gpu)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, np.exp(host).cumsum(), rtol=1e-10)  # parallel scan changes summation order


def test_to_numpy_copies_cupy_arrays() -> None:
    class FakeDeviceArray:
        def get(self) -> np.ndarray:
            return np.array([1.0, 2.0])

    FakeDeviceArray.__module__ = "cupy._core.core"
    np.testing.assert_array_equal(to_numpy(FakeDeviceArray()), [1.0, 2.0])
