"""Glue between the exact library (exactlib.py) and the engine driver (sp_driver.cpp).

A model is the dict of exactlib: cols [lo, hi, is_int, cost], rows [entries, lo, hi], offset;
all numbers Fractions that are doubles (so that the engine reads exactly the model that is
judged), None for an infinite bound or side.
"""

import subprocess
from fractions import Fraction as F

import exactlib as X


def d(v):
    """A Fraction as the nearest double, as a Fraction again."""
    return F(float(v))


def is_double(v):
    return v is None or F(float(v)) == v


def num(v, sign):
    if v is None:
        return "inf" if sign > 0 else "-inf"
    assert F(float(v)) == v, "not a double: %r" % (v,)
    return float(v).hex()


def write_model(out, idx, m):
    out.append("M %d %d %d" % (idx, len(m["cols"]), len(m["rows"])))
    for lo, hi, is_int, cost in m["cols"]:
        out.append("C %s %s %d %s" % (num(lo, -1), num(hi, 1), 1 if is_int else 0, num(cost, 1)))
    for entries, lo, hi in m["rows"]:
        items = " ".join("%d %s" % (j, num(a, 1)) for j, a in sorted(entries.items()))
        out.append("R %s %s %d %s" % (num(lo, -1), num(hi, 1), len(entries), items))


def val(s):
    v = float.fromhex(s) if "x" in s else float(s)
    if v == float("inf") or v == float("-inf"):
        return None
    return F(v)


def parse(text):
    results = {}
    current = None
    block = []
    for line in text.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "RES":
            current = {
                "set": w[2],
                "status": w[3],
                "fp": int(w[5]),
                "dual": int(w[7]),
                "sp": int(w[9]),
                "pa": int(w[11]),
                "pn": int(w[13]),
                "da": int(w[15]),
                "model": None,
                "origin": [],
                "aliases": [],
                "ps": [],
                "cr": [],
                "sc": None,
            }
            block.append(current)
        elif w[0] == "SC":
            current["sc"] = (w[2] == "1", line)
        elif w[0] == "RM":
            current["model"] = {"cols": [], "rows": [], "offset": val(w[3])}
        elif w[0] == "RC":
            current["origin"].append(int(w[1]))
            current["model"]["cols"].append([val(w[2]), val(w[3]), w[4] == "1", val(w[5])])
        elif w[0] == "RR":
            n = int(w[3])
            entries = {int(w[4 + 2 * k]): val(w[5 + 2 * k]) for k in range(n)}
            current["model"]["rows"].append([entries, val(w[1]), val(w[2])])
        elif w[0] == "AL":
            current["aliases"].append(
                {"col": int(w[1]), "rep": int(w[2]), "row": int(w[3]), "scale": val(w[4]), "offset": val(w[5]), "origin": int(w[6])}
            )
        elif w[0] == "PS":
            current["ps"].append([val(v) for v in w[2:]])
        elif w[0] == "CR":
            current["cr"].append([val(v) for v in w[2:]])
        elif w[0] == "END":
            results[int(w[1])] = block
            block = []
        elif w[0] == "BAD":
            results[int(w[1])] = None
            block = []
    return results


def run(driver, text, only=None):
    args = [driver] + ([only] if only else [])
    p = subprocess.run(args, input=text, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("driver exit %d: %s" % (p.returncode, p.stderr[-2000:]))
    return p.stdout


def engine(driver, models, only=None, points=None):
    """Runs the driver on a dict id -> model; returns id -> list of results per option set."""
    lines = []
    for idx, m in models.items():
        write_model(lines, idx, m)
        for name, x in (points or {}).get(idx, {}).get("Q", []):
            lines.append("Q %s %s" % (name, " ".join(float(v).hex() for v in x)))
        for x in (points or {}).get(idx, {}).get("P", []):
            lines.append("P " + " ".join(float(v).hex() for v in x))
        lines.append("E")
    return parse(run(driver, "\n".join(lines) + "\n", only))


def violation(m, x):
    """Largest violation of a row or a bound of the model at x, exact."""
    worst = F(0)
    for j, (lo, hi, is_int, _) in enumerate(m["cols"]):
        if lo is not None:
            worst = max(worst, lo - x[j])
        if hi is not None:
            worst = max(worst, x[j] - hi)
        if is_int:
            worst = max(worst, abs(x[j] - round(x[j])))
    for entries, lo, hi in m["rows"]:
        act = sum(a * x[j] for j, a in entries.items())
        if lo is not None:
            worst = max(worst, lo - act)
        if hi is not None:
            worst = max(worst, act - hi)
    return worst


def relaxed(m, delta):
    """The model with every side and every bound of a continuous column moved outward by delta."""
    r = X.copy_model(m)
    for c in r["cols"]:
        if not c[2]:
            if c[0] is not None:
                c[0] -= delta
            if c[1] is not None:
                c[1] += delta
    for row in r["rows"]:
        if row[1] is not None:
            row[1] -= delta
        if row[2] is not None:
            row[2] += delta
    return r


def show(m):
    for j, c in enumerate(m["cols"]):
        print("  col %d: [%s, %s] %s cost %s" % (j, fl(c[0]), fl(c[1]), "int" if c[2] else "cont", fl(c[3])))
    for i, r in enumerate(m["rows"]):
        print("  row %d: %s <= %s <= %s" % (i, fl(r[1]), " + ".join("%s x%d" % (fl(a), j) for j, a in sorted(r[0].items())), fl(r[2])))


def fl(v):
    return "inf" if v is None else repr(float(v))
