#!/usr/bin/env python3
"""mps_variant.py <in.mps> <out.mps> <noub|shift|both>
Small experiment tool for free-format MPS files written by cuOpt or red2mps:
noub drops every UP bound; shift moves every column to a lower bound of zero (x' = x - lb),
which changes the right-hand sides; both does both. The objective constant is not kept."""
import sys
from collections import defaultdict

src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
section = None
rows, cols, rhs, ranges, bounds = [], defaultdict(list), {}, [], []
order = []
objname = None
for line in open(src):
    t = line.split()
    if not t:
        continue
    if line[0] not in " \t":
        section = t[0]
        continue
    if section == "ROWS":
        rows.append((t[0], t[1]))
        if t[0] == "N" and objname is None:
            objname = t[1]
    elif section == "COLUMNS":
        if len(t) >= 2 and t[1] == "'MARKER'":
            continue
        if t[0] not in cols:
            order.append(t[0])
        for i in range(1, len(t) - 1, 2):
            cols[t[0]].append((t[i], float(t[i + 1])))
    elif section == "RHS":
        for i in range(1, len(t) - 1, 2):
            rhs[t[i]] = float(t[i + 1])
    elif section == "RANGES":
        ranges.append(line)
    elif section == "BOUNDS":
        bounds.append(t)
lb = defaultdict(float)
ub = {}
free = set()
for b in bounds:
    kind, name = b[0], b[2]
    if kind == "LO":
        lb[name] = float(b[3])
    elif kind == "UP":
        ub[name] = float(b[3])
    elif kind == "FX":
        lb[name] = ub[name] = float(b[3])
    elif kind == "FR":
        free.add(name)
    elif kind == "MI":
        lb[name] = float("-inf")
if mode in ("shift", "both"):
    for name in order:
        l = lb.get(name, 0.0)
        if l != 0.0 and l != float("-inf") and name not in free:
            for r, a in cols[name]:
                if r != objname:
                    rhs[r] = rhs.get(r, 0.0) - a * l
            if name in ub:
                ub[name] -= l
            lb[name] = 0.0
if mode in ("noub", "both"):
    ub = {}
with open(dst, "w") as out:
    out.write("NAME variant\nROWS\n")
    for k, r in rows:
        out.write(f" {k} {r}\n")
    out.write("COLUMNS\n")
    for name in order:
        for r, a in cols[name]:
            out.write(f" {name} {r} {a!r}\n")
    out.write("RHS\n")
    for r, v in rhs.items():
        if v != 0.0:
            out.write(f" RHS {r} {v!r}\n")
    if ranges:
        out.write("RANGES\n")
        out.writelines(ranges)
    out.write("BOUNDS\n")
    for name in order:
        if name in free:
            out.write(f" FR BND {name}\n")
            continue
        l = lb.get(name, 0.0)
        if l == float("-inf"):
            out.write(f" MI BND {name}\n")
        elif l != 0.0:
            out.write(f" LO BND {name} {l!r}\n")
        if name in ub:
            out.write(f" UP BND {name} {ub[name]!r}\n")
    out.write("ENDATA\n")
