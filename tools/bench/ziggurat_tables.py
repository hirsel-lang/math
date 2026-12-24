#!/usr/bin/env python3
"""Transcribe the checked-in Hirsel Ziggurat constants for the matched Rust twin."""

from pathlib import Path
import re
import sys


source = Path(sys.argv[1]).read_text()
print(re.search(r"const ZIG_NORM_R: f64 = [^\n]+", source)[0] + ";")
for name in ["X", "F"]:
    values = re.search(rf"const ZIG_NORM_{name}: Inline\[\s*f64,\s*257,?\s*\] =\s*\[([^\]]+)\]", source)[1]
    if len(values.strip().rstrip(",").split(",")) != 257:
        raise ValueError(f"Ziggurat {name} table length")
    print(f"const ZIG_NORM_{name}: [f64; 257] = [{values}];")
