"""Unit tests for the device-selection policy (device_policy.py).

Run: python3 -m pytest test_resolve_device.py

Failures are raised via pytest.fail instead of bare `assert` statements:
asserts disappear under `python -O`, an explicit failure never does (S101).
"""

import pytest
from device_policy import resolve_device


def _expect_device(
    expected: str,
    *,
    cuda_compiled: bool,
    cuda_devices: int,
    allow_cpu_fallback: bool,
) -> None:
    """Fail the test unless resolve_device picks the expected provider."""
    actual = resolve_device(
        cuda_compiled=cuda_compiled,
        cuda_devices=cuda_devices,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    if actual != expected:
        pytest.fail(f"expected {expected}, got {actual}")


def test_cpu_build_always_cpu() -> None:
    """A CPU-only onnxruntime build always selects the CPU provider."""
    _expect_device(
        "onnxruntime-cpu",
        cuda_compiled=False,
        cuda_devices=0,
        allow_cpu_fallback=False,
    )
    # Device count is irrelevant without the CUDA provider compiled in.
    _expect_device(
        "onnxruntime-cpu",
        cuda_compiled=False,
        cuda_devices=2,
        allow_cpu_fallback=False,
    )


def test_gpu_build_with_device_uses_cuda() -> None:
    """A GPU build with a visible CUDA device selects the CUDA provider."""
    _expect_device(
        "onnxruntime-cuda",
        cuda_compiled=True,
        cuda_devices=1,
        allow_cpu_fallback=False,
    )
    _expect_device(
        "onnxruntime-cuda",
        cuda_compiled=True,
        cuda_devices=4,
        allow_cpu_fallback=True,
    )


def test_gpu_build_without_device_refuses_to_start() -> None:
    """A GPU build with no visible device raises instead of falling back."""
    with pytest.raises(RuntimeError, match="no CUDA device is visible"):
        resolve_device(
            cuda_compiled=True,
            cuda_devices=0,
            allow_cpu_fallback=False,
        )


def test_gpu_build_without_device_with_explicit_fallback() -> None:
    """The explicit CPU-fallback opt-in downgrades a GPU build to CPU."""
    _expect_device(
        "onnxruntime-cpu",
        cuda_compiled=True,
        cuda_devices=0,
        allow_cpu_fallback=True,
    )
