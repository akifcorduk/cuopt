#!/usr/bin/env python3
"""classify.py <release tri_driver> <exact-prototype tri_driver> <output of tri_driver rate>...

Counts of the rate run (rate/run_rate.sh: every seed with the options of seed 7000268437029).
tri_driver rate prints one RATE-FAIL line per result that oracle::check_result rejects and judges
it "THIS KIND" when: the message is "the reduced model is infeasible, the base model is optimal",
the status is reduced, the stack has a doubleton alias whose scale or offset is no integer, the
crushed optimum of the base model misses the reduced model by more than 0 and less than 1e-6, and
the same options with max_rounds 20 pass.
The lines "the reduced model is outside the oracle class" are no failures of the campaign tool
(it counts them as reduced-outside-class) and are counted apart.
Every other line is run again here: on the engine (the full report is kept), and on the exact
prototype with GPRS_EXACT=128 (double-double maps), where a seed of this kind passes.
"""
import os
import re
import subprocess
import sys

driver, proto = sys.argv[1], sys.argv[2]
files = sys.argv[3:]
S = "7000268437029"
EDITS = ["--variant", S, "--draw", S]


def run(binary, seed, env=None, quiet=False):
    cmd = [binary, "run", "--seed", seed, "parallel_scale", "--probing", "--columns"] + EDITS + (["--quiet"] if quiet else [])
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(cmd, capture_output=True, text=True, env=e).stdout


models = failures = outside = kind = other = 0
for path in files:
    for line in open(path):
        if line.startswith("rate:"):
            models += int(line.split()[4])
            continue
        m = re.match(r"RATE-FAIL seed (\d+): (.*?) \| status (\S+) rounds (\d+) \| .*? \| (THIS KIND|other) \| row scales(.*)", line)
        if not m:
            continue
        seed, message, verdict, scales = m.group(1), m.group(2), m.group(5), m.group(6)
        if message == "the reduced model is outside the oracle class":
            outside += 1
            continue
        failures += 1
        out = run(driver, seed)
        rows = [r.strip() for r in out.splitlines() if "(model row" in r]
        alias = [r.strip() for r in out.splitlines() if "alias x" in r]
        with_proto = run(proto, seed, env={"GPRS_EXACT": "128"}, quiet=True)
        passes = "oracle ok" in with_proto
        this = verdict == "THIS KIND" and passes
        kind += this
        other += not this
        print("seed %s: %s | %s by the driver | GPRS_EXACT=128: %s -> %s" % (
            seed, message, verdict, "passes" if passes else with_proto.strip()[:90], "THIS KIND" if this else "other"))
        print("    row scales%s" % scales)
        for r in rows + alias:
            print("    " + r[:230])
print("models %d | oracle failures %d: of this kind %d, other %d | reduced models outside the oracle class (no failure of the campaign tool) %d"
      % (models, failures, kind, other, outside))
