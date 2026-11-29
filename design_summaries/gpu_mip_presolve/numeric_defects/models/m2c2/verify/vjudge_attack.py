#!/usr/bin/env python3
"""vjudge_attack.py <vbatch> <input file> <name> [sample]

Engine (default) and control (VSHIFT=1) on every model of the input, with the reduced models
dumped; then the own exact judge (vexact.py) on
  - every model whose engine and control results differ (status, sizes or reduced model), and
  - `sample` further models (default 300) as a check of the judge and of the control.
Writes <name>.engine.out, <name>.control.out, <name>.judged.txt; prints the totals.
"""
import collections
import os
import random
import subprocess
import sys

import vexact

vb, inp, name = sys.argv[1:4]
sample = int(sys.argv[4]) if len(sys.argv) > 4 else 300
lines = [l.rstrip("\n") for l in open(inp)]
ids = [l.split(" ", 1)[0] for l in lines]
text = "\n".join(l.replace(" default ", " default,dump ", 1) for l in lines) + "\n"
procs = []
for tag, env in (("engine", {}), ("control", {"VSHIFT": "1"})):
    e = dict(os.environ)
    e.update(env)
    f = open("%s.%s.out" % (name, tag), "w")
    p = subprocess.Popen([vb], stdin=subprocess.PIPE, stdout=f, stderr=subprocess.DEVNULL, env=e, text=True)
    procs.append((p, f))
for p, f in procs:  # two engine processes at a time
    p.stdin.write(text)
    p.stdin.close()
for p, f in procs:
    p.wait()
    f.close()
E = [l.rstrip("\n") for l in open(name + ".engine.out")]
C = [l.rstrip("\n") for l in open(name + ".control.out")]
assert len(E) == len(C) == len(lines)


def strip(l):
    # the result without the factors of the records
    return " || ".join(p for p in l.split(" || ") if not p.startswith("F ")).split(" | ")[0] if False else \
        " || ".join(p for p in l.split(" || ") if not p.startswith("F "))


def head(l):
    t = l.split(" || ")[0].split(" | ")[0].split()
    return " ".join([t[1]] + t[5:])  # status, row additions, aliases, sizes (without the oracle's word)


differ = [k for k in range(len(lines)) if " || ".join(strip(E[k]).split(" || ")[1:]) != " || ".join(strip(C[k]).split(" || ")[1:])
          or head(E[k]) != head(C[k])]
rng = random.Random(5)
rest = [k for k in range(len(lines)) if k not in set(differ)]
picked = rng.sample(rest, min(sample, len(rest)))
with_add = sum(" add 0 " not in l for l in E)
out = open(name + ".judged.txt", "w")
tot = collections.Counter()
tot_c = collections.Counter()
tot_s = collections.Counter()
examples = collections.defaultdict(list)
worst_obj = 0.0
for k in differ:
    base = vexact.parse_tokens(lines[k].split(" ", 2)[2].split())
    b = vexact.solve(base)
    ve, vc = vexact.judge(base, E[k], b), vexact.judge(base, C[k], b)
    ke = ve.split(" (")[0] if not ve.startswith("objective_off") else "objective_off"
    kc = vc.split(" (")[0] if not vc.startswith("objective_off") else "objective_off"
    if ke.startswith("skip"):
        ke = "skipped (more than 4000 assignments)"
    if kc.startswith("skip"):
        kc = "skipped (more than 4000 assignments)"
    if ve.startswith("objective_off"):
        d = abs(float(ve.split()[1]))
        ke = "objective_off <= 1e-6" if d <= 1e-6 else "objective_off > 1e-6 (WRONG)"
        worst_obj = max(worst_obj, d if d <= 1e-6 else 0)
    if vc.startswith("objective_off"):
        d = abs(float(vc.split()[1]))
        kc = "objective_off <= 1e-6" if d <= 1e-6 else "objective_off > 1e-6 (WRONG)"
    tot[ke] += 1
    tot_c[kc] += 1
    out.write("DIFFER %s | engine: %s | control: %s\n   engine  %s\n   control %s\n   model   %s\n" % (
        ids[k], ve, vc, E[k].split(" || ")[0], C[k].split(" || ")[0], lines[k]))
    if len(examples[ke]) < 3:
        examples[ke].append((ids[k], ve, vc))
for k in picked:
    base = vexact.parse_tokens(lines[k].split(" ", 2)[2].split())
    b = vexact.solve(base)
    ve = vexact.judge(base, E[k], b)
    ke = ve.split(" (")[0] if not ve.startswith("objective_off") else "objective_off"
    tot_s[ke] += 1
    if ke != "exact":
        out.write("SAMPLE %s | engine: %s\n   engine  %s\n   model   %s\n" % (ids[k], ve, E[k].split(" || ")[0], lines[k]))
out.close()
print("%s: models %d | with a row addition %d | engine and control results differ %d" % (name, len(lines), with_add, len(differ)))
print("  exact judge on the %d that differ, ENGINE :" % len(differ), dict(tot))
print("  exact judge on the %d that differ, CONTROL:" % len(differ), dict(tot_c))
print("  largest objective error within 1e-6 (engine): %.3g" % worst_obj)
print("  exact judge on a sample of %d that do not differ (engine):" % len(picked), dict(tot_s))
for kind, ex in examples.items():
    if kind != "exact":
        for e in ex[:2]:
            print("   e.g.", kind, "|", e[0], "| engine:", e[1][:110], "| control:", e[2][:60])
