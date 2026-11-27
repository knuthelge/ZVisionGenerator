"""The torch device an HDR copy runs on, by platform."""

from __future__ import annotations

import pytest

import zvisiongenerator.backends as backends_module


@pytest.mark.parametrize(("platform", "device"), [("linux", "cuda"), ("win32", "cuda"), ("darwin", "mps")])
def test_the_device_follows_the_platform(monkeypatch, platform, device):
    monkeypatch.setattr(backends_module.sys, "platform", platform)

    assert backends_module.hdr_device() == device


@pytest.mark.parametrize("platform", ["freebsd14", "cygwin"])
def test_a_platform_with_neither_cuda_nor_mps_is_refused(monkeypatch, platform):
    monkeypatch.setattr(backends_module.sys, "platform", platform)

    with pytest.raises(RuntimeError, match="CUDA or Apple MPS"):
        backends_module.hdr_device()
