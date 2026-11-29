"""run_dumps.py <gprs_presolve> <dump dir> <out json> [stored summary.json] [NAME=VALUE ...]

Every *.csr of the dump directory through the tool, default options, 2 processes at a time, with
the given environment. Keeps status, reduced sizes, hash, rounds, fixed point and the LEDGER line
of the prototype (stderr), and compares status, hash and sizes with a stored run or with another
output of this script (a file that holds "results")."""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

def main():
    tool, dumps, out = sys.argv[1:4]
    stored_path = None
    env = dict(os.environ)
    env["GPRS_LEDGER_STATS"] = "1"
    for a in sys.argv[4:]:
        if "=" in a and not a.endswith(".json"):
            k, v = a.split("=", 1); env[k] = v
        else:
            stored_path = a
    stored = {}
    if stored_path:
        d = json.load(open(stored_path))
        if "results" in d:
            stored = d["results"]
        else:
            for item in d["instances"]:
                stored[item["name"]] = {"status": item["status"], "hash": item["hash"], "reduced": item["reduced"]}
    names = sorted(f[:-4] for f in os.listdir(dumps) if f.endswith(".csr"))
    def one(name):
        t = time.time()
        p = subprocess.run([tool, os.path.join(dumps, name + ".csr")], capture_output=True, text=True, env=env, timeout=7200)
        try:
            r = json.loads(p.stdout)
        except Exception:
            return name, {"status": "CRASH", "stderr": p.stderr[-2000:], "rc": p.returncode}
        led = {}
        for line in p.stderr.splitlines():
            if line.startswith("LEDGER"):
                w = line.split()
                led = {w[i]: float(w[i + 1]) for i in range(1, len(w) - 1, 2)}
        keep = {k: r.get(k) for k in ("status", "hash", "reduced", "rounds", "fixed_point", "rows", "cols", "nnz")}
        keep["ledger"] = led
        keep["wall"] = time.time() - t
        return name, keep
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, keep in pool.map(one, names):
            results[name] = keep
    differ, total = [], {"rows": 0, "cols": 0, "nnz": 0}
    stotal = {"rows": 0, "cols": 0, "nnz": 0}
    led_total, led_inst = {}, {}
    for name, k in results.items():
        if k["status"] == "CRASH":
            differ.append((name, "CRASH")); continue
        for q in total:
            total[q] += k["reduced"][q]
        s = stored.get(name)
        if s:
            for q in stotal:
                stotal[q] += s["reduced"][q]
            if s["hash"] != k["hash"] or s["status"] != k["status"]:
                differ.append((name, s["status"], s["reduced"], k["status"], k["reduced"]))
        for key, v in k["ledger"].items():
            if key.startswith("max_"):
                led_total[key] = max(led_total.get(key, 0.0), v)
            else:
                led_total[key] = led_total.get(key, 0.0) + v
            if v and key != "on":
                led_inst.setdefault(key, {})[name] = v
    summary = {"tool": tool, "dumps": dumps, "env": {k: env[k] for k in env if k.startswith("GPRS_")},
               "instances": len(names), "compared": sum(1 for n in results if n in stored),
               "differ": differ, "reduced_total": total, "stored_total": stotal,
               "ledger_total": led_total, "ledger_instances": led_inst, "results": results}
    json.dump(summary, open(out, "w"), indent=1)
    print("instances", len(names), "compared", summary["compared"], "differ", len(differ))
    print("reduced total", total, "stored total", stotal)
    print("ledger total", json.dumps(led_total))
    for d in differ:
        print("  DIFF", d)
    for key, m in led_inst.items():
        if key in ("noise_charges", "outward", "max_off", "max_owed", "max_col_gain"):
            print("  %s: %d instances" % (key, len(m)))
        else:
            print("  %s: %s" % (key, json.dumps(m)))

main()
