"""Expand project includes for Metal's runtime source compiler (MSL 4)."""
import argparse
import re
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "runtime"
project_include = re.compile(r'^\s*#include\s+"(metal/[^"]+)"\s*$')
seen = set()


def expand(name):
    if name in seen:
        return ""
    seen.add(name)
    output = [f'#line 1 "{name}"\n']
    for number, line in enumerate((root / name).read_text().splitlines(keepends=True), 1):
        match = project_include.fullmatch(line)
        if match:
            output.extend((expand(match[1]), f'#line {number + 1} "{name}"\n'))
        elif line.strip() == "#pragma once":
            output.append("\n")
        else:
            output.append(line)
    return "".join(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--header", action="store_true")
    parser.add_argument("--source", default="metal/kernels/shared/moe_gguf_mma.metal")
    parser.add_argument("--symbol", default="kKitaniShader")
    parser.add_argument("--define", action="append", default=[])
    args = parser.parse_args()
    source = expand(args.source)
    if args.source == "metal/kernels/shared/moe_gguf_mma.metal" and not args.define:
        source = "#define SPLASH_KITANI_PAIR_ONLY 1\n" + source
    else:
        for d in args.define:
            source = f"#define {d}\n" + source
    if args.header:
        delim = "SplashMSL"
        assert f'){delim}"' not in source
        source = f'constexpr char {args.symbol}[] = R"{delim}(' + source + f'){delim}";\n'
    args.output.write_text(source)
