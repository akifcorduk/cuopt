"""run_syn.py <tool> <dump dir> <out dir> <GPRS_SYN value> [jobs] : gprs_presolve on every *.csr, counters to .err"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
tool, dumps, out, mask = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 2
out.mkdir(parents=True, exist_ok=True)
files = sorted(dumps.glob("*.csr"), key=lambda p: -p.stat().st_size)
def run(path):
    name = path.stem
    j, e = out / (name + ".json"), out / (name + ".err")
    if j.exists() and e.exists():
        return name, 0
    env = dict(os.environ, GPRS_SYN=mask, GPRS_SYN_COUNT="1")
    env.pop("GPRS_EXACT", None)
    r = subprocess.run([tool, str(path), "--json", str(j)], env=env, capture_output=True, text=True)
    e.write_text(r.stderr)
    return name, r.returncode
with ThreadPoolExecutor(jobs) as pool:
    bad = [n for n, rc in pool.map(run, files) if rc != 0]
print("ran", len(files), "failed", bad)
