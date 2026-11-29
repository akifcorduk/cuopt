#!/usr/bin/env python3
"""perms.py <tri_driver> <base model file> <row scales, comma separated> <rows|cols|both> <sample or 0 = all> -- <option edits>

Row and column orders of a model: every permutation (or a random sample of that many, seed 1)
is written as a model file and run by the driver with the given options; the verdicts are
counted, and the first permutations of every verdict are listed.
"""
import itertools, os, random, subprocess, sys, tempfile, collections

driver, path, scales, what, sample = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4], int(sys.argv[5])
edits = sys.argv[sys.argv.index("--") + 1:]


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
        rows.append((lo, hi, entries))
    cols = []
    for _ in range(ncols):
        cols.append(list(w[at:at + 4]))
        at += 4
    return offset, rows, cols


offset, rows, cols = load(path)
nr, nc = len(rows), len(cols)
work = tempfile.mkdtemp(prefix="perms_")
p = os.path.join(work, "m.txt")


def run(rp, cp):
    # rp[i] = old row at new position i; cp[j] = old column at new position j
    new_of_col = {old: new for new, old in enumerate(cp)}
    lines = ["%d %d %s" % (nr, nc, offset)]
    for old in rp:
        lo, hi, entries = rows[old]
        e = sorted((new_of_col[j], v) for j, v in entries)
        lines.append(" ".join([lo, hi, str(len(e))] + ["%d %s" % x for x in e]))
    for old in cp:
        lines.append(" ".join(cols[old]))
    open(p, "w").write("\n".join(lines) + "\n")
    cmd = [driver, "run", "--model", p]
    for new, old in enumerate(rp):
        if scales[old] != "1":
            cmd += ["--row-scale", str(new), scales[old]]
    out = subprocess.run(cmd + edits + ["--quiet"], capture_output=True, text=True).stdout
    return out.split(" | ")[0].strip()


idr, idc = tuple(range(nr)), tuple(range(nc))
if what == "rows":
    space = ((r, idc) for r in itertools.permutations(idr))
elif what == "cols":
    space = ((idr, c) for c in itertools.permutations(idc))
else:
    space = ((r, c) for r in itertools.permutations(idr) for c in itertools.permutations(idc))
if sample:
    rnd = random.Random(1)
    def draw():
        r = list(idr); c = list(idc)
        if what in ("rows", "both"): rnd.shuffle(r)
        if what in ("cols", "both"): rnd.shuffle(c)
        return tuple(r), tuple(c)
    space = (draw() for _ in range(sample))
count = collections.Counter()
first = {}
n = 0
for rp, cp in space:
    v = run(rp, cp)
    count[v] += 1
    first.setdefault(v, []).append((rp, cp))
    n += 1
print("%s | %s | %s %s | options: %s" % (os.path.basename(path), ",".join(scales), what, "sample of %d" % sample if sample else "all %d" % n, " ".join(edits)))
for v, k in count.most_common():
    print("  %6d  %s" % (k, v))
    for rp, cp in first[v][:2]:
        print("            e.g. rows %s cols %s" % (" ".join(map(str, rp)), " ".join(map(str, cp))))
os.remove(p); os.rmdir(work)
