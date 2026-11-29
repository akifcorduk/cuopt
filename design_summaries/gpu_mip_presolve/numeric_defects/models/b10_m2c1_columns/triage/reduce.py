#!/usr/bin/env python3
"""(Copied from the triage of seed 7000069906455, scratchpad/tri_m2c1/triage/reduce.py; unchanged logic.)

reduce.py <tri_driver> <base model file> <out file> <row scales, comma separated> -- <option edits of the driver>

Greedy reduction of a model that keeps the oracle message "the reduced model is infeasible, the
base model is optimal" under the given options: rows, columns and single entries are deleted,
costs and the offset are set to 0, bounds are opened, as long as the message stays. Repeated
until a pass changes nothing. Writes the reduced base model and prints its row scales.
"""
import subprocess, sys, tempfile, os

driver, path, out = sys.argv[1:4]
scales = [s for s in sys.argv[4].split(",")]
edits = sys.argv[sys.argv.index("--") + 1:]
MESSAGE = "the reduced model is infeasible, the base model is optimal"


def load(p):
    w = open(p).read().split()
    nrows, ncols, offset = int(w[0]), int(w[1]), w[2]
    at = 3
    rows = []
    for _ in range(nrows):
        lo, hi, n = w[at], w[at + 1], int(w[at + 2])
        at += 3
        entries = []
        for _ in range(n):
            entries.append((int(w[at]), w[at + 1]))
            at += 2
        rows.append([lo, hi, entries])
    cols = []
    for _ in range(ncols):
        cols.append(list(w[at:at + 4]))
        at += 4
    return {"offset": offset, "rows": rows, "cols": cols}


def text(m):
    lines = ["%d %d %s" % (len(m["rows"]), len(m["cols"]), m["offset"])]
    for lo, hi, entries in m["rows"]:
        lines.append(" ".join([lo, hi, str(len(entries))] + ["%d %s" % e for e in entries]))
    for c in m["cols"]:
        lines.append(" ".join(c))
    return "\n".join(lines) + "\n"


work = tempfile.mkdtemp(prefix="reduce_", dir=os.path.dirname(os.path.abspath(out)))
runs = 0


def fails(m, sc):
    global runs
    runs += 1
    p = os.path.join(work, "candidate.txt")
    open(p, "w").write(text(m))
    cmd = [driver, "run", "--model", p]
    for i, s in enumerate(sc):
        if s != "1":
            cmd += ["--row-scale", str(i), s]
    r = subprocess.run(cmd + edits + ["--quiet"], capture_output=True, text=True)
    return MESSAGE in r.stdout


def copy(m):
    return {"offset": m["offset"], "rows": [[r[0], r[1], list(r[2])] for r in m["rows"]],
            "cols": [list(c) for c in m["cols"]]}


m = load(path)
assert fails(m, scales), "the start model does not fail under these options"
changed = True
while changed:
    changed = False
    # rows
    i = 0
    while i < len(m["rows"]):
        c = copy(m)
        del c["rows"][i]
        sc = scales[:i] + scales[i + 1:]
        if fails(c, sc):
            m, scales, changed = c, sc, True
        else:
            i += 1
    # columns
    j = 0
    while j < len(m["cols"]):
        c = copy(m)
        del c["cols"][j]
        for r in c["rows"]:
            r[2] = [(k - (k > j), v) for k, v in r[2] if k != j]
        if fails(c, scales):
            m, changed = c, True
        else:
            j += 1
    # entries
    for i in range(len(m["rows"])):
        k = 0
        while k < len(m["rows"][i][2]):
            c = copy(m)
            del c["rows"][i][2][k]
            if fails(c, scales):
                m, changed = c, True
            else:
                k += 1
    # costs, offset, bounds, sides, scales
    for j in range(len(m["cols"])):
        for field, value in ((2, "0"), (0, "-inf"), (1, "inf")):
            if m["cols"][j][field] == value:
                continue
            c = copy(m)
            c["cols"][j][field] = value
            if fails(c, scales):
                m, changed = c, True
    if m["offset"] != "0":
        c = copy(m)
        c["offset"] = "0"
        if fails(c, scales):
            m, changed = c, True
    for i in range(len(m["rows"])):
        for field, value in ((0, "-inf"), (1, "inf")):
            if m["rows"][i][field] == value:
                continue
            c = copy(m)
            c["rows"][i][field] = value
            if fails(c, scales):
                m, changed = c, True
        if scales[i] != "1":
            sc = list(scales)
            sc[i] = "1"
            if fails(m, sc):
                scales, changed = sc, True

open(out, "w").write(text(m))
print(text(m), end="")
print("# row scales:", ",".join(scales))
print("# %d runs of the driver; rows %d, columns %d, nonzeros %d"
      % (runs, len(m["rows"]), len(m["cols"]), sum(len(r[2]) for r in m["rows"])))
os.remove(os.path.join(work, "candidate.txt"))
os.rmdir(work)
