"""rss.py: peak resident set size of each tool on a few large dumps (/usr/bin/time -l), one process at a time"""
import os, re, subprocess
D = "/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench"
cfgs = [("base", "../repro/build897/release/gprs_presolve", {}),
        ("ledger", "../design-ledger/proto/build/release/gprs_presolve", {"GPRS_LEDGER_REDUNDANT": "1"}),
        ("exact1535", "../design-exact/build/gprs_presolve", {"GPRS_EXACT": "1535"}),
        ("units", "../design-units/build/release/gprs_presolve", {"GPRS_NUM": "2047"})]
for inst in ("neos-3402454-bohle", "square47", "neos-3402294-bobin"):
    out = []
    for name, tool, extra in cfgs:
        env = dict(os.environ); env.update(extra)
        p = subprocess.run(["/usr/bin/time", "-l", tool, os.path.join(D, inst + ".csr")], capture_output=True, text=True, env=env)
        m = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
        out.append((name, int(m.group(1)) / 1048576 if m else -1))
    base = out[0][1]
    print(inst, "  ".join("%s %.0f MB (%+.1f%%)" % (n, v, 100 * (v - base) / base) for n, v in out))
