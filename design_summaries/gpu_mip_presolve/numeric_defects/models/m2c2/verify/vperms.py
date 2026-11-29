#!/usr/bin/env python3
"""vperms.py <vbatch> <vdrv>: row and column orders (own script).
  - the seed's model (what presolve() gets, from "vdrv seed ... --dump"): all 5,040 row orders, and 3,000
    random row-and-column orders, at the seed's options and at the defaults;
  - min3 (models/v_min3.txt): all 12 row and column orders in six option sets;
  - the default-option failures of the verifier: every row and column order at the defaults.
The oracle judges each permuted model as its own base model (integer data, factors 1)."""
import itertools
import random
import subprocess
import sys
import collections

vb, vdrv = sys.argv[1], sys.argv[2]


def load_tokens(tok):
    nr, nc, off = int(tok[0]), int(tok[1]), tok[2]
    at = 3
    rows = []
    for _ in range(nr):
        n = int(tok[at + 2])
        rows.append((tok[at], tok[at + 1], [(int(tok[at + 3 + 2 * k]), tok[at + 4 + 2 * k]) for k in range(n)]))
        at += 3 + 2 * n
    cols = [tok[at + 4 * j: at + 4 * j + 4] for j in range(nc)]
    return rows, cols, off


def load_file(path):
    tok = []
    for line in open(path):
        tok += line.split("#")[0].split()
    return load_tokens(tok)


def permuted(rows, cols, off, rp, cp):
    """rp: new row order (list of old indices); cp: new column order (list of old indices)."""
    pos = {old: new for new, old in enumerate(cp)}
    tok = [str(len(rows)), str(len(cols)), off]
    for i in rp:
        lo, up, ent = rows[i]
        ent = sorted((pos[j], v) for j, v in ent)
        tok += [lo, up, str(len(ent))]
        for j, v in ent:
            tok += [str(j), v]
    for j in cp:
        tok += cols[j]
    return " ".join(tok)


def run(lines):
    out = subprocess.run([vb], input="\n".join(lines) + "\n", capture_output=True, text=True).stdout.splitlines()
    c = collections.Counter()
    for l in out:
        t = l.split()
        key = t[2] if t[2] != "FAIL" else "FAIL: " + l.split(" | ", 1)[1].split(" || ")[0]
        if t[1] == "infeasible":
            key = "status infeasible, " + key
        c[key] += 1
    return dict(c)


# the seed's model
dump = subprocess.run([vdrv, "seed", "7100182910335", "parallel_scale", "--singletons", "--draw", "7100182910335", "--dump"],
                      capture_output=True, text=True).stdout.splitlines()
tok = []
for l in dump:
    if l.startswith("MODEL "):
        tok += l[6:].split("#")[0].split()
rows, cols, off = load_tokens(tok)
seed_spec = "variant=7100182910335,draw=7100182910335"
ident = list(range(len(cols)))
for spec, name in ((seed_spec, "the seed's options"), ("default", "defaults")):
    lines = ["p%d %s %s" % (k, spec, permuted(rows, cols, off, list(rp), ident))
             for k, rp in enumerate(itertools.permutations(range(len(rows))))]
    print("seed model, all %d row orders, %s: %s" % (len(lines), name, run(lines)))
rng = random.Random(11)
both = []
for k in range(3000):
    rp = list(range(len(rows)))
    cp = list(range(len(cols)))
    rng.shuffle(rp)
    rng.shuffle(cp)
    both.append(permuted(rows, cols, off, rp, cp))
for spec, name in ((seed_spec, "the seed's options"), ("default", "defaults")):
    print("seed model, 3000 random row and column orders, %s: %s" % (name, run(["q%d %s %s" % (k, spec, m) for k, m in enumerate(both)])))

# min3 and the default-option failures: every order
sets = [("variant=7100182910335", "variant(7100182910335)"), ("default,off=row_rules+tightening", "row_rules and tightening off"),
        ("default,off=row_rules", "row_rules off"), ("only=parallel_rows", "only parallel_rows"), ("default,rounds=1", "max_rounds 1"),
        ("default,budget0=row_rules+tightening+propagation", "budgets 0"), ("default", "defaults")]
for path, specs in (("models/v_min3.txt", sets),
                    ("models/v_default_min_dyadic.txt", [("default", "defaults")]),
                    ("models/v_default_min_decimal.txt", [("default", "defaults")]),
                    ("models/v_default_min_lost.txt", [("default", "defaults")]),
                    ("models/v_default_obj_A2_13885.txt", [("default", "defaults")])):
    rows, cols, off = load_file(path)
    orders = [permuted(rows, cols, off, list(rp), list(cp)) for rp in itertools.permutations(range(len(rows)))
              for cp in itertools.permutations(range(len(cols)))]
    for spec, name in specs:
        print("%s, all %d row and column orders, %s: %s" % (path, len(orders), name,
                                                           run(["r%d %s %s" % (k, spec, m) for k, m in enumerate(orders)])))
