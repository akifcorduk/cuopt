#!/usr/bin/env python3
"""cmp.py <tag> <list with "name path" lines> <arm>...

One row per model from the short logs of arms.sh / hpr.sh under results/<tag>/<arm>/:
original size, then per arm the nonzeros left, the presolve time and the solve time.
Arms: pslp (cuOpt with PSLP), s<N> or gpu (cuOpt with its GPU presolve), hpr* (GPU-Preprocessor,
then cuOpt without presolve on its reduced LP).
Timers: presolve time is each presolver's own (PSLP: cuOpt's "PSLP presolve time"; GPU presolve:
the presolve_lp call; GPU-Preprocessor: its preprocessing_seconds). Solve time is cuOpt's "Time"
(presolve, solve, postsolve) for pslp and s<N>; for hpr it is preprocessing_seconds plus cuOpt's
"Time" on the reduced LP, without a postsolve.
"""
import math
import os
import re
import sys


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def parse(arm, text):
    r = {"rows": None, "cols": None, "nnz": None, "pre": None, "time": None, "status": None,
         "by": "pdlp", "iters": None, "obj": None, "orig": None}
    m = re.search(r"Solving a problem with (\d+) constraints, (\d+) variables \(\d+ integers\), and (\d+) nonzeros", text)
    if m and not arm.startswith("hpr"):
        r["orig"] = tuple(int(x) for x in m.groups())
    if arm.startswith("hpr"):
        g = dict(re.findall(r"^gpp (\w+) (\S+)$", text, re.M))
        if "original_rows" in g:
            r["orig"] = (int(g["original_rows"]), int(g["original_cols"]), int(g["original_nnz"]))
        if "reduced_rows" in g:
            r["rows"], r["cols"], r["nnz"] = int(g["reduced_rows"]), int(g["reduced_cols"]), int(g["reduced_nnz"])
        if "preprocessing_seconds" in g:
            r["pre"] = float(g["preprocessing_seconds"])
        r["gpp_status"] = g.get("status")
        m = re.search(r"^red2mps rows (\d+) cols (\d+) nnz (\d+)", text, re.M)
        if m and r["nnz"] is None:
            r["rows"], r["cols"], r["nnz"] = (int(x) for x in m.groups())
        m = re.search(r"^ReducedStatus: .*Time: ([0-9.]+)s", text, re.M)
        r["reduced_time"] = float(m.group(1)) if m else None
    else:
        m = re.search(r"Presolved problem: (\d+) constraints, (\d+) variables, (\d+) non-zeros", text)
        if m:
            r["rows"], r["cols"], r["nnz"] = (int(x) for x in m.groups())
        m = re.search(r"GPU presolve call: ([0-9.]+)s", text) or re.search(r"PSLP presolve time: ([0-9.]+)s", text)
        if m:
            r["pre"] = float(m.group(1))
    m = re.findall(r"^Status: ([A-Za-z ]+?) +Objective: (\S+) +Iterations: (\d+) +Time: ([0-9.]+)s", text, re.M)
    if m:
        st, obj, it, t = m[-1]
        r["status"], r["obj"], r["iters"], r["time"] = st.strip(), float(obj), int(it), float(t)
    m = re.search(r"Solved with ([a-zA-Z ]+)", text)
    if m:
        r["by"] = m.group(1).strip().replace("dual simplex", "simplex").lower()
    return r


def gm(values):
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def sgm(values, shift):
    return math.exp(sum(math.log(v + shift) for v in values) / len(values)) - shift if values else float("nan")


def main():
    tag, list_path, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
    here = os.path.dirname(os.path.abspath(__file__))
    limit = float(os.environ.get("TIME_LIMIT", "0"))
    names = [line.split()[0] for line in open(list_path) if line.strip()]
    rows = []
    for name in names:
        per = {}
        for arm in arms:
            text = read(os.path.join(here, "results", tag, arm, name + ".log"))
            per[arm] = parse(arm, text) if text is not None else None
            # GPU-Preprocessor timed on its own, without the benchmark's eager module loading:
            # that timer replaces the one of the combined run when it is there.
            alone = read(os.path.join(here, "results", tag, "gpp", name + ".log"))
            if per[arm] is not None and arm.startswith("hpr") and alone is not None:
                g = dict(re.findall(r"^(\w+) (\S+)$", alone, re.M))
                if "preprocessing_seconds" in g:
                    per[arm]["pre"] = float(g["preprocessing_seconds"])
                    per[arm]["own_timer"] = True
                    if per[arm].get("reduced_time") is not None:
                        per[arm]["time"] = per[arm]["reduced_time"] + per[arm]["pre"]
                if "original_nnz" in g:
                    per[arm]["orig"] = (int(g["original_rows"]), int(g["original_cols"]), int(g["original_nnz"]))
                if "reduced_nnz" in g:
                    per[arm]["rows"], per[arm]["cols"], per[arm]["nnz"] = (
                        int(g["reduced_rows"]), int(g["reduced_cols"]), int(g["reduced_nnz"]))
        rows.append((name, per))

    head = "| Model | Rows | Columns | Nonzeros |"
    sep = "|---|---|---|---|"
    for arm in arms:
        head += f" {arm}: nonzeros left | {arm}: presolve s | {arm}: solve s | {arm}: by |"
        sep += "---|---|---|---|"
    print(head)
    print(sep)
    complete = []
    for name, per in rows:
        orig = next((p["orig"] for p in per.values() if p and p["orig"]), None)
        line = f"| {name} | " + (" | ".join(f"{v:,}" for v in orig) if orig else "- | - | -") + " |"
        ok = orig is not None
        for arm in arms:
            p = per[arm]
            if p is None:
                line += " - | - | - | - |"
                ok = False
                continue
            nnz = f"{p['nnz']:,}" if p["nnz"] is not None else "-"
            pre = f"{p['pre']:.3f}" if p["pre"] is not None else "-"
            solved = p["status"] == "Optimal"
            t = f"{p['time']:.3f}" if p["time"] is not None else "-"
            by = p["by"] if solved else f"{p['by']} ({p['status'] or 'no result'})"
            line += f" {nnz} | {pre} | {t} | {by} |"
            if p["time"] is None or p["nnz"] is None or p["pre"] is None:
                ok = False
        print(line)
        if ok:
            complete.append((name, orig, per))

    print()
    print(f"Models with a result in every arm: {len(complete)} of {len(rows)}")
    base = arms[0]
    for arm in arms:
        times = []
        for _, _, per in complete:
            p = per[arm]
            t = p["time"]
            if p["status"] != "Optimal" and limit > 0:
                t = limit
            times.append(max(t, 1e-3))
        pres = [max(per[arm]["pre"], 0.005) for _, _, per in complete]
        rn = [per[arm]["nnz"] / orig[2] for _, orig, per in complete]
        rm = [per[arm]["rows"] / orig[0] for _, orig, per in complete]
        rc = [per[arm]["cols"] / orig[1] for _, orig, per in complete]
        solved = sum(1 for _, _, per in complete if per[arm]["status"] == "Optimal")
        text = (f"{arm}: solved {solved} | solve time sum {sum(times):.2f} s, geomean {gm(times):.3f} s, "
                f"shifted geomean (10 s) {sgm(times, 10):.3f} s | presolve time sum "
                f"{sum(per[arm]['pre'] for _, _, per in complete):.2f} s, geomean {gm(pres):.4f} s, "
                f"shifted geomean (10 s) {sgm([per[arm]['pre'] for _, _, per in complete], 10):.4f} s | "
                f"left on average: rows {sum(rm) / len(rm):.3f}, columns {sum(rc) / len(rc):.3f}, "
                f"nonzeros {sum(rn) / len(rn):.3f}; nonzeros in total "
                f"{sum(per[arm]['nnz'] for _, _, per in complete):,}")
        if arm.startswith("hpr"):
            own = sum(1 for _, _, per in complete if per[arm].get("own_timer"))
            text += f" | presolve timer from the run on its own for {own} of {len(complete)}"
        if arm != base:
            bt = [max(per[base]["time"] if (per[base]["status"] == "Optimal" or limit <= 0) else limit, 1e-3)
                  for _, _, per in complete]
            faster = sum(1 for a, b in zip(times, bt) if a < 0.95 * b)
            slower = sum(1 for a, b in zip(times, bt) if b < 0.95 * a)
            text += (f" | against {base}: {gm(bt) / gm(times):.2f}x geomean, "
                     f"{sgm(bt, 10) / sgm(times, 10):.2f}x shifted, faster by >5% on {faster}, slower on {slower}")
        print(text)


if __name__ == "__main__":
    main()
