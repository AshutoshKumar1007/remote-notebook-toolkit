"""Issue 1 (accelerator mapping) and Issue 5 (fail fast on terminal state)."""

from __future__ import annotations

import pytest

from rnt.auth import launcher
from rnt.auth.launcher import KernelProvisionError, _accel_enum, is_terminal_status


# ── Issue 1 / Stage 2: strict accelerator mapping & invalid rejection ──────
@pytest.mark.parametrize("name,expected", [
    ("gpu", "NVIDIA_TESLA_T4"),
    ("t4", "NVIDIA_TESLA_T4"),
    ("p100", "NVIDIA_TESLA_P100"),
    ("tpu_v3", "TPU_V3_8"),
    ("cpu", "ACCELERATOR_TYPE_NONE"),
    ("none", "ACCELERATOR_TYPE_NONE"),
])
def test_accel_enum_mapping(name, expected):
    assert _accel_enum(name) == expected


def test_accel_enum_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown accelerator"):
        _accel_enum("nonsense")


# ── Issue 5: terminal states abort the RUNNING poll ───────────
@pytest.mark.parametrize("state", [
    "CANCEL_ACKNOWLEDGED", "STOPPED", "ERROR", "TIMEOUT",
    "KERNEL_RUN_OUT_OF_MEMORY", "KERNEL_RUN_CANCELLED", "KERNEL_RUN_KILLED",
])
def test_is_terminal_status_true(state):
    assert is_terminal_status(state)


@pytest.mark.parametrize("state", ["RUNNING", "QUEUED", "KERNEL_RUN_QUEUED", None, ""])
def test_is_terminal_status_false(state):
    assert not is_terminal_status(state)


def test_wait_running_raises_on_terminal_without_polling_full_timeout():
    class Ctrl:
        def get_session(self, kernel_id):
            return {"sessionStatus": "KERNEL_RUN_OUT_OF_MEMORY"}

    msgs: list[str] = []
    # timeout=240 but it must raise immediately on the terminal state.
    with pytest.raises(KernelProvisionError):
        launcher._wait_running(Ctrl(), kernel_id=55, timeout=240, log=msgs.append)


def test_wait_running_returns_session_id_on_running():
    class Ctrl:
        def get_session(self, kernel_id):
            return {"sessionStatus": "RUNNING", "sessionId": 370}
    assert launcher._wait_running(Ctrl(), 55, 240, lambda m: None) == 370
