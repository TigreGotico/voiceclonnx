"""Compare an engine page with the code: the output rate in the page header
and each row of the Config table (key and default). Exit 1 on a difference."""

import inspect
import re
import sys
from pathlib import Path

from voiceclonnx.engines.base import get_engine

alias = sys.argv[1]
page = (Path(__file__).parent.parent / "docs" / "engines" / f"{alias}.md").read_text()
adapter = get_engine(alias).adapter_class
errors = []

header = re.search(r"^\*\*Sample rate:\*\* (\d+) (k?Hz)", page, re.M)
rate = int(header[1]) * (1000 if header[2] == "kHz" else 1)
if rate != adapter._sample_rate:
    errors.append(f"sample rate: page {rate}, code {adapter._sample_rate}")

params = {k: p.default for k, p in inspect.signature(adapter.__init__).parameters.items() if k not in ("self", "cfg")}
rows = dict(re.findall(r"^\| `(\w+)` \| `[^`]*` \| `([^`]*)`", page, re.M))
if set(rows) != set(params):
    errors.append(f"config keys: page {sorted(rows)}, code {sorted(params)}")
for key in rows.keys() & params.keys():
    if rows[key] != repr(params[key]).strip("'"):
        errors.append(f"{key} default: page {rows[key]}, code {params[key]!r}")

if errors:
    sys.exit(f"{alias}.md: " + "; ".join(errors))
print(f"{alias}.md: header and config table match the code")
