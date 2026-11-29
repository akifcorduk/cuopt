# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""symsizes.py <base obj dir> <my obj dir> [threshold bytes] [object name pattern ...]

Sizes of the text symbols of the release objects of two builds (Mach-O: the distance to
the next symbol of the object, from `nm -n`), compared by demangled name. Prints every
function whose size differs by more than the threshold, and the functions that exist on
one side only.
"""

import re
import subprocess
import sys
from pathlib import Path


def text_end(obj):
    """Return the end address of the __text section of the object."""
    out = subprocess.run(
        ["otool", "-l", str(obj)], capture_output=True, text=True
    ).stdout
    lines = out.splitlines()
    for k, line in enumerate(lines):
        if line.strip() == "sectname __text":
            addr = size = None
            for more in lines[k : k + 6]:
                parts = more.split()
                if parts and parts[0] == "addr":
                    addr = int(parts[1], 16)
                if parts and parts[0] == "size":
                    size = int(parts[1], 16)
            return addr + size
    return None


def sizes(obj):
    """Return {demangled name: size} of the text symbols of the object."""
    out = subprocess.run(
        ["nm", "-n", "--defined-only", str(obj)],
        capture_output=True,
        text=True,
    ).stdout
    symbols = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) != 3:
            continue
        symbols.append((int(parts[0], 16), parts[1], parts[2]))
    end = text_end(obj)
    names = [s[2] for s in symbols]
    demangled = subprocess.run(
        ["c++filt"], input="\n".join(names), capture_output=True, text=True
    ).stdout.splitlines()
    result = {}
    for k, (addr, kind, _) in enumerate(symbols):
        if kind not in ("t", "T"):
            continue
        following = [a for a, _, _ in symbols[k + 1 :] if a > addr]
        nxt = following[0] if following else end
        if end is not None and (nxt > end):
            nxt = end
        name = demangled[k]
        if name.startswith("ltmp") or name.startswith("GCC_except"):
            continue
        result[name] = result.get(name, 0) + nxt - addr
    return result


def main():
    base_dir, mine_dir = Path(sys.argv[1]), Path(sys.argv[2])
    threshold = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    patterns = sys.argv[4:] or ["src_rules_", "src_state_"]
    total = [0, 0]
    for obj in sorted(base_dir.glob("*.o")):
        if not any(re.search(p, obj.name) for p in patterns):
            continue
        other = mine_dir / obj.name
        if not other.is_file():
            print("%s: not in the second build" % obj.name)
            continue
        a, b = sizes(obj), sizes(other)
        sa, sb = sum(a.values()), sum(b.values())
        total[0] += sa
        total[1] += sb
        changed = []
        for name in sorted(set(a) | set(b)):
            x, y = a.get(name), b.get(name)
            if x is None or y is None or abs(x - y) > threshold:
                changed.append((name, x, y))
        print(
            "%s: text %d -> %d bytes (%+d), %d functions, %d listed"
            % (obj.name, sa, sb, sb - sa, len(set(a) | set(b)), len(changed))
        )
        for name, x, y in changed:
            delta = "" if x is None or y is None else " (%+d)" % (y - x)
            print("    %s: %s -> %s%s" % (name[:150], x, y, delta))
    print(
        "all: text %d -> %d bytes (%+d)"
        % (total[0], total[1], total[1] - total[0])
    )


main()
