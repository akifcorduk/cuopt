import json, os, subprocess, sys
tool = sys.argv[1]
items = sys.argv[2:]
bits = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
names = ["row_rounding", "prop_rounding", "prop_crossing", "row_mass", "side_off", "transfer_units", "owed", "band_growth", "par_units", "own_term"]
def run(path, b):
    env = dict(os.environ); env["GPRS_NUM"] = str(b)
    j = json.loads(subprocess.run([tool, path], capture_output=True, text=True, env=env).stdout)
    return j["hash"], j["reduced"]["nnz"], j["reduced"]["rows"], j["reduced"]["cols"]
for path in items:
    base = run(path, 0)
    out = []
    for b, n in zip(bits, names):
        r = run(path, b)
        if r[0] != base[0]:
            out.append("%s: nnz %+d rows %+d cols %+d" % (n, r[1] - base[1], r[2] - base[2], r[3] - base[3]))
    print(os.path.basename(path), "|", "; ".join(out) if out else "no single bit")
