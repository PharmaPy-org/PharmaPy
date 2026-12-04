"""Real macOS launcher guards with small, bounded child allocations.

These platform-specific tests qualify the resident-memory monitor used only
on macOS. They do not replace or skip any existing callback assertions. The
imported launcher belongs to the optional Assimulo callback test module.
"""
import subprocess
import sys

import pytest

pytestmark = [
    pytest.mark.assimulo,
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "darwin", reason="macOS resident-memory launcher"),
]
pytest.importorskip("assimulo")

from test_solver_callback_failures import _run_memory_guarded

MEMORY_LIMIT = 32 * 1024**2  # [byte], exceeds bare Python RSS but below allocation
ALLOCATED_MEMORY = 64 * 1024**2  # [byte], bounded counterexample twice the budget
TIMEOUT = 10.0  # [s], startup plus watchdog allowance
CHILD_SLEEP = 10.0  # [s], keeps the bounded allocation live for observation
FAILURE_EXIT = 7  # [-], explicit nonzero child status distinct from success

# Real child processes qualify termination and captured-output contracts.


def test_memory_guard_stops_actual_allocator(tmp_path):
    """Reject a real bounded allocation above the independently declared cap.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the actual child program and PID identity.
    """
    child = tmp_path / 'allocate.py'
    pid_path = tmp_path / 'pid.txt'
    child.write_text(
        'import os, time\nfrom pathlib import Path\n'
        f'Path({str(pid_path)!r}).write_text(str(os.getpid()))\n'
        f'payload = bytearray({ALLOCATED_MEMORY})\n'
        f'time.sleep({CHILD_SLEEP})\n')
    with pytest.raises(MemoryError, match=f'exceeded {MEMORY_LIMIT} bytes'):
        _run_memory_guarded([sys.executable, str(child)], TIMEOUT, MEMORY_LIMIT)
    assert pid_path.exists()
    # The launcher must reap the actual child, not only report an exception.
    result = subprocess.run(['/bin/ps', '-p', pid_path.read_text(), '-o', 'pid='],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert result.stdout.strip() == ''


def test_wall_guard_stops_sleeping_child(tmp_path):
    """Keep an independent wall-clock bound when the process uses little RAM.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for a genuinely sleeping child process.
    """
    child = tmp_path / 'sleep.py'
    child.write_text(f'import time\ntime.sleep({CHILD_SLEEP})\n')
    wall_limit = 0.5  # [s], far below the ten-second child sleep
    command = [sys.executable, str(child)]
    with pytest.raises(subprocess.TimeoutExpired) as failure:
        _run_memory_guarded(command, wall_limit, MEMORY_LIMIT)
    assert failure.value.cmd == command
    assert failure.value.timeout == wall_limit


def test_guard_retains_success_and_failure_outputs(tmp_path):
    """Preserve actual child exit status and both streams under the guard.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for short successful and unsuccessful programs.
    """
    child = tmp_path / 'exit.py'
    child.write_text('import sys\nprint("actual stdout")\n'
                     'print("actual stderr", file=sys.stderr)\n'
                     'sys.exit(int(sys.argv[1]))\n')
    for status in (0, FAILURE_EXIT):
        result = _run_memory_guarded(
            [sys.executable, str(child), str(status)], TIMEOUT, MEMORY_LIMIT)
        assert result.returncode == status
        assert result.stdout == 'actual stdout\n'
        assert result.stderr == 'actual stderr\n'
