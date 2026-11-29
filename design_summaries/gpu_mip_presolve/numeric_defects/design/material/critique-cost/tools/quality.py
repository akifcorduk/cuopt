"""quality.py <gprs_quality> <dump dir> <out json> [NAME=VALUE...] : equations / ranged of the reduced models, 2 jobs"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
tool, dumps, out = sys.argv[1:4]
env = dict(os.environ)
for a in sys.argv[4:]:
    k, v = a.split("=", 1); env[k] = v
names = sorted(f[:-4] for f in os.listdir(dumps) if f.endswith(".csr"))
def one(n):
    p = subprocess.run([tool, os.path.join(dumps, n + ".csr")], capture_output=True, text=True, env=env)
    try: j = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception: return n, None
    return n, j.get("reduced")
res = {}
with ThreadPoolExecutor(2) as pool:
    for n, r in pool.map(one, names): res[n] = r
json.dump(res, open(out, "w"))
ok = [r for r in res.values() if r]
print(out, len(ok), "equations", sum(r["equations"] for r in ok), "ranged", sum(r["ranged"] for r in ok), "rows", sum(r["rows"] for r in ok), "coef_min", min(r["coef_min"] for r in ok if r["rows"]))
