#!/usr/bin/env python3
"""vjudge_outputs.py <vbatch input (with dump)> <name=output file>...
The own exact judge on every model on which the outputs are not all the same (records' factors
aside); per output the totals of the verdicts, and the largest objective error within 1e-6."""
import collections, sys
import vexact
inp = [l.rstrip("\n") for l in open(sys.argv[1])]
outs = []
for a in sys.argv[2:]:
    name, path = a.split("=", 1)
    outs.append((name, [l.rstrip("\n") for l in open(path)]))
def strip(l):
    parts = [p for p in l.split(" || ") if not p.startswith("F ")]
    head = parts[0].split(" | ")[0].split()
    return " ".join([head[1]] + head[5:]) + " || " + " || ".join(parts[1:])
tot = {n: collections.Counter() for n, _ in outs}
worst = {n: 0.0 for n, _ in outs}
examples = {n: {} for n, _ in outs}
judged = 0
for k, line in enumerate(inp):
    s = [strip(o[k]) for _, o in outs]
    if all(x == s[0] for x in s):
        continue
    base = vexact.parse_tokens(line.split(" ", 2)[2].split())
    b = vexact.solve(base)
    judged += 1
    for (n, o) in outs:
        v = vexact.judge(base, o[k], b)
        if v.startswith("objective_off"):
            d = float(v.split()[1])
            if abs(d) <= 1e-6:
                key = "objective off by <= 1e-6"
                worst[n] = max(worst[n], abs(d))
            else:
                key = "LOST OPTIMUM (reduced worse)" if d > 0 else "reduced optimum better by > 1e-6"
        elif v.startswith("skip"):
            key = "skipped"
        else:
            key = v.split(" (")[0]
        tot[n][key] += 1
        if key not in ("exact", "skipped") and key not in examples[n]:
            examples[n][key] = (line.split(" ", 1)[0], v[:120])
print("models", len(inp), "| judged (outputs not all equal):", judged)
for n, _ in outs:
    print("  %-8s %s | largest objective error within 1e-6: %.3g" % (n, dict(sorted(tot[n].items())), worst[n]))
    for key, e in examples[n].items():
        print("       e.g. %s: %s %s" % (key, e[0], e[1]))
