import subprocess
import sys
from pathlib import Path

import pytest

from voiceclonnx.engines.base import ENGINE_REGISTRY

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize("alias", sorted(ENGINE_REGISTRY))
def test_engine_page_matches_adapter(alias):
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_engine_page.py"), alias],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr

