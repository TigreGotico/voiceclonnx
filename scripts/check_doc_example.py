"""Run the first ```python block of a Markdown page and compare its output
with the ```text block that follows it. Exit 1 on a difference."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

page = Path(sys.argv[1])
match = re.search(r"```python\n(.*?)```\s*\n+```text\n(.*?)```", page.read_text(), re.S)
if match is None:
    sys.exit(f"{page}: no python block followed by a text block")
code, expected = match.groups()

with tempfile.TemporaryDirectory() as tmp:
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp, capture_output=True, text=True)
if run.returncode != 0:
    sys.exit(f"{page}: example failed\n{run.stderr}")
if run.stdout.strip() != expected.strip():
    sys.exit(f"{page}: output differs\nexpected:\n{expected}\ngot:\n{run.stdout}")
print(f"{page}: example output matches")
