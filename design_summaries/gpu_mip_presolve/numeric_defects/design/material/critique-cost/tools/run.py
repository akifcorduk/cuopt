"""run.py <tool> <dump dir> <out json> <jobs> [NAME=VALUE ...] [--jsonflag]
Every *.csr through the tool. Keeps status, hash, reduced sizes, rounds, fixed_point, engine seconds, stderr tail."""
import json, os, subprocess, sys, time, tempfile
from concurrent.futures import ThreadPoolExecutor
tool, dumps, out, jobs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
env = dict(os.environ); jsonflag = False
for a in sys.argv[5:]:
    if a == "--jsonflag": jsonflag = True
    else:
        k, v = a.split("=", 1); env[k] = v
names = sorted(f[:-4] for f in os.listdir(dumps) if f.endswith(".csr"))
def one(name):
    t = time.time()
    cmd = [tool, os.path.join(dumps, name + ".csr")]
    tf = None
    if jsonflag:
        tf = tempfile.NamedTemporaryFile(suffix=".json", delete=False).name
        cmd += ["--json", tf]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=7200)
    try:
        j = json.loads(open(tf).read()) if jsonflag else json.loads(p.stdout)
    except Exception as e:
        return name, {"error": p.stderr[-400:], "rc": p.returncode}
    finally:
        if tf and os.path.exists(tf): os.unlink(tf)
    keep = {k: j.get(k) for k in ("status", "hash", "reduced", "original", "rounds", "fixed_point")}
    keep["seconds"] = j.get("seconds")
    keep["wall"] = time.time() - t
    keep["rules"] = {k: {"findings": v.get("findings"), "seconds": v.get("seconds")} for k, v in (j.get("rules") or {}).items()} if isinstance(j.get("rules"), dict) else None
    keep["stderr"] = p.stderr[-3000:]
    return name, keep
res = {}
with ThreadPoolExecutor(max_workers=jobs) as pool:
    for name, r in pool.map(one, names):
        res[name] = r
json.dump(res, open(out, "w"), indent=1)
err = [n for n, r in res.items() if "error" in r]
tot = {q: sum(r["reduced"][q] for r in res.values() if "error" not in r) for q in ("rows", "cols", "nnz")}
print(len(res), "instances", len(err), "errors", err[:5], "reduced", tot, "seconds %.3f" % sum((r.get("seconds") or 0) for r in res.values()),
      "fixed_point", sum(1 for r in res.values() if r.get("fixed_point")))
