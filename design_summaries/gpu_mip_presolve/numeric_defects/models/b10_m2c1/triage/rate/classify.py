#!/usr/bin/env python3
"""classify.py <release tri_driver> <exact-prototype tri_driver> <forced off: 0|1> <campaign output>...

Every LIST line of the campaign outputs (GPRS_FUZZ_LIST=1) is run again through the driver with
the options of its seed (plus --off row_rules when the campaign ran with GPRS_FUZZ_OFF=row_rules)
and judged "of the kind of seed 7000069906455" when all of these hold:
  - the message is "the reduced model is infeasible, the base model is optimal", status reduced;
  - the stack has a doubleton alias whose scale or offset is no integer;
  - the optimum of the base model, crushed, misses a row of the reduced model by more than 0 and
    by less than 1e-6 (the reduced model is infeasible only to a reader finer than the tolerance);
  - the same seed passes with the row rules switched on;
  - the same seed passes on the exact prototype with GPRS_EXACT=128 (double-double maps).
One line per failure, then the counts.
"""
import os, re, subprocess, sys

driver, proto, forced = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
files = sys.argv[4:]
MESSAGE = "the reduced model is infeasible, the base model is optimal"


def run(binary, seed, extra, env=None, quiet=False):
    cmd = [binary, "run", "--seed", seed, "parallel_scale", "--probing"]
    if forced:
        cmd += ["--off", "row_rules"]
    cmd += ["--draw", seed] + extra + (["--quiet"] if quiet else [])
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(cmd, capture_output=True, text=True, env=e).stdout


total = kind = 0
models = 0
for path in files:
    for line in open(path):
        if line.startswith("models "):
            models += int(line.split()[1])
        m = re.match(r"LIST (\S+) (\d+) (\d+)(?: switches (\S+))?: (.*)", line)
        if not m:
            continue
        total += 1
        seed, variant, message = m.group(2), m.group(3), m.group(5).strip()
        out = run(driver, seed, [])
        status = re.search(r"RESULT: status (\S+),", out)
        status = status.group(1) if status else "?"
        alias = False
        for a in re.finditer(r"alias x\d+ = (\S+) \(\S+\) \* x\d+ \+ (\S+) \(\S+\), row -?\d+, origin doubleton", out):
            scale, offset = float(a.group(1)), float(a.group(2))
            if scale != round(scale) or offset != round(offset):
                alias = True
        miss = re.search(r"in the reduced model: row violation (\S+),", out)
        miss = float(miss.group(1)) if miss else float("nan")
        scales = re.search(r"row scales:(.*)", out)
        factors = sorted(set(f for f in scales.group(1).split() if f != "1")) if scales else []
        with_rows = "oracle ok" in run(driver, seed, ["--on", "row_rules"], quiet=True)
        with_proto = "oracle ok" in run(proto, seed, [], env={"GPRS_EXACT": "128"}, quiet=True)
        same = (message == MESSAGE and status == "reduced" and alias and 0 < miss < 1e-6 and with_rows
                and with_proto)
        kind += same
        print("%s seed %s variant %s: %s | status %s, doubleton alias with a fraction %s, crushed optimum misses "
              "the reduced model by %.3g, row factors %s, passes with row rules on %s, passes at GPRS_EXACT=128 %s -> %s"
              % (os.path.basename(path), seed, variant, message[:70], status, alias, miss, ",".join(factors) or "none",
                 with_rows, with_proto, "THIS KIND" if same else "other"))
print("models %d, failures %d, of this kind %d" % (models, total, kind))
