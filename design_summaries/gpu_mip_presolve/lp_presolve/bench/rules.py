#!/usr/bin/env python3
"""rules.py <tag> <list with "name path" lines> <arm>...

One row per model from the short logs of arms.sh under results/<tag>/<arm>/: what the fold and
the lower-bound move did in the first arm, then per arm the PDLP iterations, cuOpt's "Time" and
the method that returned. Models without a log in an arm show "-" there.
"""
import os
import re
import sys


def parse(text):
    r = {"fold": "", "found": 0, "neg": 0, "moved": 0, "iters": None, "time": None, "by": "pdlp",
         "status": None, "cols": None}
    m = re.search(r"GPU fold: (applied|not applied), \d+ rounds, [0-9.]+s, rows (\d+) -> (\d+), columns (\d+) -> (\d+)", text)
    if m and m.group(1) == "applied":
        r0, r1, c0, c1 = (int(x) for x in m.groups()[1:])
        r["fold"] = f"{100 * (1 - (r1 + c1) / (r0 + c0)):.1f}%"
    m = re.search(r"GPU presolve: (\d+) lower bounds away from zero \((\d+) negative\), (\d+) moved", text)
    if m:
        r["found"], r["neg"], r["moved"] = (int(x) for x in m.groups())
    m = re.search(r"Presolved problem: (\d+) constraints, (\d+) variables", text)
    if m:
        r["cols"] = int(m.group(2))
    m = re.findall(r"^Status: ([A-Za-z ]+?) +Objective: (\S+) +Iterations: (\d+) +Time: ([0-9.]+)s", text, re.M)
    if m:
        st, _, it, t = m[-1]
        r["status"], r["iters"], r["time"] = st.strip(), int(it), float(t)
    m = re.search(r"Solved with ([a-zA-Z ]+)", text)
    if m:
        r["by"] = m.group(1).strip().replace("dual simplex", "simplex").lower()
    return r


def main():
    tag, list_path, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
    here = os.path.dirname(os.path.abspath(__file__))
    names = [line.split()[0] for line in open(list_path) if line.strip()]
    head = f"{'model':24s} {'fold':>6s} {'away':>8s} {'neg':>7s} {'cols':>9s}"
    for a in arms:
        head += f" | {a[-12:]:>12s} {'iters':>8s} {'by':7s}"
    print(head)
    for name in names:
        per = []
        for a in arms:
            try:
                per.append(parse(open(os.path.join(here, "results", tag, a, name + ".log")).read()))
            except OSError:
                per.append(None)
        first = next((p for p in per if p), None)
        if first is None:
            continue
        line = f"{name:24s} {first['fold']:>6s} {first['found']:8d} {first['neg']:7d} {first['cols'] or 0:9d}"
        for p in per:
            if p is None or p["time"] is None:
                line += f" | {'-':>12s} {'-':>8s} {'':7s}"
            else:
                by = p["by"] if p["status"] == "Optimal" else p["by"] + "!"
                line += f" | {p['time']:12.3f} {p['iters']:8d} {by:7s}"
        print(line)


if __name__ == "__main__":
    main()
