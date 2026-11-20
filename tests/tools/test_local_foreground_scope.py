"""Foreground local commands get their own systemd scope only inside the supervised gateway."""
from unittest import mock

from tools import process_registry as pr
from tools.environments.local import _scope_foreground_command

ARGS = ["/bin/bash", "-c", "true"]


def test_unwrapped_outside_supervised_gateway():
    with mock.patch.object(pr, "_is_supervised_gateway_process", return_value=False):
        assert _scope_foreground_command(ARGS, {"A": "1"}) == (ARGS, {"A": "1"})


def test_wrapped_in_supervised_gateway():
    with mock.patch.object(pr, "_IS_LINUX", True), \
         mock.patch.object(pr, "_is_supervised_gateway_process", return_value=True), \
         mock.patch.object(pr, "_systemd_run_user_scope_available", return_value=True), \
         mock.patch("shutil.which", return_value="/usr/bin/systemd-run"):
        argv, _ = _scope_foreground_command(ARGS, {})
    assert argv[:3] == ["/usr/bin/systemd-run", "--user", "--scope"]
    assert any(a.startswith("MemoryMax=") for a in argv)
    assert argv[-3:] == ARGS
