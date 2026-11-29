"""run_set.py <tool> <dump dir> <out dir> <mask> [jobs]

Runs gprs_presolve on every *.csr of the dump dir with GPRS_EXACT=<mask>, 2 jobs by default,
largest dumps first. Writes <out>/<name>.json (the tool's report) and <out>/<name>.err (the
counter line). Skips an instance whose two files exist.
"""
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
    env = dict(os.environ, GPRS_EXACT=mask)
    r = subprocess.run([tool, str(path), "--json", str(j)], env=env, capture_output=True, text=True)
    e.write_text(r.stderr)
    return name, r.returncode

with ThreadPoolExecutor(jobs) as pool:
    bad = [n for n, rc in pool.map(run, files) if rc != 0]
print("ran", len(files), "failed", bad)
