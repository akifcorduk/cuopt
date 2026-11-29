"""one.py <driver> <pick> [NAME=VALUE ...]: one catalogue model through the driver, every set of it
that is no off_ set, with the LEDGER lines; prints the model."""
import os, subprocess, sys
sys.path.insert(0, os.environ["REPRO_TOOLS"])
import catalogue as C, exact as X
driver, pick = sys.argv[1], sys.argv[2]
env = dict(os.environ); env["GPRS_LEDGER_STATS"] = "1"
for a in sys.argv[3:]:
    k, v = a.split("=", 1); env[k] = v
for e in C.entries():
    if pick not in e["id"]:
        continue
    m = e["model"]
    print("==", e["id"])
    lines = X.write_tagged("m0", m) + e["own"] + ["E"]
    if "SHOW" in env:
        for l in lines: print("   ", l)
    p = subprocess.run([driver, "run"], input="\n".join(lines) + "\n", capture_output=True, text=True, env=env)
    res = [l for l in p.stdout.splitlines() if l.startswith("RES")]
    led = [l for l in p.stderr.splitlines() if l.startswith("LEDGER") or l.startswith("TR")]
    k = 0
    for r in res:
        w = r.split()
        if w[2].startswith("off_") or w[2] == "primal":
            k += 1; continue
        print("  ", " ".join(w[2:22]))
        if k < len(led):
            print("      ", " ".join(x for i, x in enumerate(led[k].split()) if i % 2 == 0 or True)[:400])
        k += 1
    if "TRACE" in env:
        for l in p.stderr.splitlines():
            if l.startswith("TR"): print("   ", l)
