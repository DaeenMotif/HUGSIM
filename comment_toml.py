#!/usr/bin/env python3
"""Produce a phase-1 pixi.toml: comment out the 'install from source code' block
and the no-build-isolation line so `pixi install` only pulls prebuilt pypi/conda deps.
Reads <orig> and writes <out>."""
import sys

orig, out = sys.argv[1], sys.argv[2]
with open(orig) as f:
    lines = f.readlines()

MARKER = "# install from source code"
out_lines = []
in_source_block = False
for line in lines:
    stripped = line.strip()
    if stripped.startswith("no-build-isolation"):
        out_lines.append("# " + line if not line.lstrip().startswith("#") else line)
        continue
    if stripped == MARKER:
        in_source_block = True
        out_lines.append(line)
        continue
    if in_source_block and stripped and not stripped.startswith("#"):
        out_lines.append("# " + line)
    else:
        out_lines.append(line)

with open(out, "w") as f:
    f.writelines(out_lines)
print(f"wrote phase-1 toml to {out}")
