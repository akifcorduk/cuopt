"""run_counts.py <engine gprs_presolve> <instrumented gprs_presolve> <dump dir> <out dir> [stored summary.json]

Every *.csr of the dump directory through the engine and through the instrumented build
(tools/instrument.py), default options, 2 processes at a time. Checks that status, sizes and the
reduced-model hash of the instrumented build are those of the engine, and those of a stored run
when its summary is given. Writes <out dir>/<instance>.counts.json and <out dir>/total.json:
counters summed over the instances, except *_max* (largest), *_min* (smallest of the instances
that have one) and the per-instance list of every counter that is not zero.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def run(tool, dump, counts=None):
    env = dict(os.environ)
    if counts:
        env["GPRS_NUMCOUNT"] = counts
    out = subprocess.run([tool, dump], capture_output=True, text=True, env=env, timeout=3600)
    return json.loads(out.stdout)


def main():
    engine, instr, dumps, outdir = sys.argv[1:5]
    stored = {}
    if len(sys.argv) > 5:
        for item in json.load(open(sys.argv[5]))["instances"]:
            stored[item["name"]] = item
    os.makedirs(outdir, exist_ok=True)
    names = sorted(f[:-4] for f in os.listdir(dumps) if f.endswith(".csr"))

    def one(name):
        dump = os.path.join(dumps, name + ".csr")
        counts = os.path.join(outdir, name + ".counts.json")
        a = run(engine, dump)
        b = run(instr, dump, counts)
        same = all(a[k] == b[k] for k in ("status", "hash", "reduced", "rounds", "fixed_point"))
        s = stored.get(name)
        same_stored = None if s is None else (s["hash"] == a["hash"] and s["status"] == a["status"])
        return name, a, same, same_stored, json.load(open(counts))

    total, per, differ, differ_stored, compared = {}, {}, [], [], 0
    seconds = [0.0, 0.0]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, a, same, same_stored, c in pool.map(one, names):
            if not same:
                differ.append(name)
            if same_stored is not None:
                compared += 1
                if not same_stored:
                    differ_stored.append(name)
            for k, values in c.items():
                t = total.setdefault(k, [None] * len(values))
                for i, x in enumerate(values):
                    if "_min" in k:
                        if x != 0 and (t[i] is None or x < t[i]):
                            t[i] = x
                    elif "_max" in k or k.endswith("_expo_a"):
                        if t[i] is None or x > t[i]:
                            t[i] = x
                    else:
                        t[i] = (t[i] or 0) + x
                if any(values):
                    per.setdefault(k, {})[name] = values
    summary = {
        "dumps": dumps,
        "instances": len(names),
        "instrumented_differs_from_engine": differ,
        "compared_with_stored_run": compared,
        "engine_differs_from_stored_run": differ_stored,
        "total": total,
        "instances_with_nonzero": {k: len(vs) for k, vs in per.items()},
        "per_instance": per,
    }
    json.dump(summary, open(os.path.join(outdir, "total.json"), "w"), indent=1)
    print("instances %d; instrumented differs from the engine on %d; compared with the stored run %d, differs on %d" % (len(names), len(differ), compared, len(differ_stored)))
    if differ:
        print("  differ:", differ)
    if differ_stored:
        print("  differ from stored:", differ_stored)


main()
