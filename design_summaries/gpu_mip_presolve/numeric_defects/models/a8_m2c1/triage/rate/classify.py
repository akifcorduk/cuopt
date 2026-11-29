"""classify.py <fuzz output with LIST lines> [family forced off]: every oracle failure of a rate run
through the drivers, one process at a time:
  seed options (as the run had them), the same with the row rules on, the M2 stand-in (exact
  prototype, GPRS_EXACT=128), the M4 stand-in (units prototype, GPRS_NUM=16), and from the trace
  the smallest ratio |new| / |old| of a coefficient that a substitution rewrote and whether bound
  propagation fixed that column afterwards.
"This kind" = a lost optimum (reduced optimum above the base optimum) on a run whose trace has a
substitution that left a coefficient below 1e-6 of what it was, with that column then fixed or
bounded by propagation, and that passes with GPRS_EXACT=128.
"""
import re
import subprocess
import sys

here = sys.argv[0].rsplit("/", 1)[0]
build = here + "/../build"
path = sys.argv[1]
off = sys.argv[2] if len(sys.argv) > 2 else None


def run(binary, seed, extra, env=None, trace=False):
    cmd = [build + "/" + binary, "--seed", seed, "--profile", "binary", "--columns", "--probing", "--opts", "seed:" + seed, "--switches"]
    if off:
        cmd += ["--off", off]
    cmd += extra
    if trace:
        cmd += ["--trace"]
    else:
        cmd += ["--quiet"]
    import os
    e = dict(os.environ)
    if env:
        e.update(env)
    r = subprocess.run(cmd, capture_output=True, text=True, env=e)
    return r.stdout + r.stderr


def oracle(text):
    for line in text.splitlines():
        if line.startswith("oracle:"):
            return line[8:].strip()
    return "?"


lines = [l for l in open(path) if l.startswith("LIST ")]
kind = 0
for l in lines:
    w = l.split()
    seed, variant = w[2], w[3].rstrip(":")
    message = l.split(": ", 1)[1].strip()
    base = oracle(run("tri_driver", seed, []))
    on = oracle(run("tri_driver", seed, ["--on", "row_rules"]))
    dflt = oracle(run("tri_driver", seed, ["--opts", "default"]))
    m2 = oracle(run("tri_exact", seed, [], {"GPRS_EXACT": "128"}))
    m4 = oracle(run("tri_units", seed, [], {"GPRS_NUM": "16"}))
    m1 = oracle(run("tri_units", seed, [], {"GPRS_NUM": "517"}))
    trace = run("tri_trace", seed, [], trace=True)
    ratio, col, fixed_after = None, None, False
    for t in trace.splitlines():
        m = re.search(r"op set_coefficient row (\d+) col (\d+): (\S+) \(\S+\) -> (\S+) ", t)
        if m:
            old, new = float(m.group(3)), float(m.group(4))
            r = abs(new) / abs(old)
            if ratio is None or r < ratio:
                ratio, col, fixed_after = r, m.group(2), False
        m = re.search(r"op (fix_col|set_col_lower|set_col_upper) col (\d+)", t)
        if m and col is not None and m.group(2) == col:
            fixed_after = True
    lost = False
    m = re.search(r"the reduced optimum is (\S+), the base optimum (\S+)", message)
    if m:
        lost = float(m.group(1).rstrip(".,")) > float(m.group(2).rstrip(".,"))
    this = lost and ratio is not None and ratio < 1e-6 and fixed_after and m2 == "ok"
    kind += this
    print("seed %s variant %s | %s | driver: %s | row rules on: %s | defaults: %s | M2 stand-in: %s | M4 stand-in: %s | M1 stand-in: %s | smallest rewritten coefficient ratio %s (col %s, bound or fixing after: %s) | this kind: %s"
          % (seed, variant, message, base, on, dflt, m2, m4, m1, "%.3g" % ratio if ratio is not None else "-", col, fixed_after, "YES" if this else "no"))
print("failures listed %d, of this kind %d" % (len(lines), kind))
