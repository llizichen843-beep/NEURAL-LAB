"""Run the Go engine's tests (incl. race detector) from the Python suite.

The Go concurrent index build must stay identical to the serial build and
race-free. CI runners ship Go + gcc, so `go test -race` runs there; locally
without a Go toolchain the test skips instead of failing.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

GO_DIR = Path(__file__).resolve().parent.parent / "polyglot-lab" / "go"


@pytest.mark.skipif(shutil.which("go") is None, reason="Go toolchain not installed")
def test_go_engine_race_clean():
    proc = subprocess.run(
        ["go", "test", "-race", "-count=1", "./..."],
        cwd=GO_DIR,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
