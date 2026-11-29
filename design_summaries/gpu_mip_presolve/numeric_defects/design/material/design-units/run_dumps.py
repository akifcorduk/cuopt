"""run_dumps.py <tool> <GPRS_NUM> <dump dir> <out json> [jobs]
Every *.csr of the dump directory through the tool with the switches; one JSON with status,
hash, reduced sizes, rounds, fixed_point, seconds per instance."""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
tool, bits, dumps, out = sys.argv[1:5]
jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 1
names = sorted(f[:-4] for f in os.listdir(dumps) if f.endswith(".csr"))
env = dict(os.environ); env["GPRS_NUM"] = bits
def one(name):
    t = time.time()
    p = subprocess.run([tool, os.path.join(dumps, name + ".csr")], capture_output=True, text=True, env=env, timeout=7200)
    try:
        j = json.loads(p.stdout)
    except Exception as e:
        return name, {"error": p.stderr[-400:], "rc": p.returncode}
    keep = {k: j.get(k) for k in ("status", "hash", "reduced", "rounds", "fixed_point", "rows", "cols", "nnz")}
    keep["seconds"] = time.time() - t
    keep["presolve_seconds"] = j.get("seconds")
    keep["rules"] = {k: {"findings": v.get("findings"), "work": v.get("work")} for k, v in (j.get("rules") or {}).items()}
    return name, keep
res = {}
with ThreadPoolExecutor(max_workers=jobs) as pool:
    for name, r in pool.map(one, names):
        res[name] = r
json.dump(res, open(out, "w"), indent=1)
print(len(res), "instances", sum(1 for r in res.values() if "error" in r), "errors")
