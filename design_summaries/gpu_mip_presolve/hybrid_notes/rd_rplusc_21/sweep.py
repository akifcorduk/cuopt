"""CPU engine on each local dump; then the sides of ranged rows that the bounds imply are relaxed
in the reduced model and the engine runs again: what a rule that drops such sides would find at
the end of the engine's run (a lower bound of its effect; the device phase is not in this)."""
import json, pathlib, struct, subprocess, sys
from rd import read, rows_of
INF = float("inf")
def write(m, path):
    with open(path, "wb") as f:
        f.write(b"GPRSCSR1"); f.write(struct.pack("<qqq", m["nrows"], m["ncols"], m["nnz"]))
        for name in ("row_start", "col_index", "value", "row_lower", "row_upper", "col_lower", "col_upper", "cost", "col_type", "objective_offset"):
            f.write(m[name].tobytes())
def implied_sides(m, relax):
    rs, ci, va = m["row_start"], m["col_index"], m["value"]
    cl, cu = m["col_lower"], m["col_upper"]
    ranged = found = 0
    for i in range(m["nrows"]):
        l, u = m["row_lower"][i], m["row_upper"][i]
        if l == -INF or u == INF or l == u: continue
        ranged += 1
        lo = hi = 0.0
        for k in range(rs[i], rs[i + 1]):
            a, j = va[k], ci[k]
            if a > 0: lo += a * cl[j]; hi += a * cu[j]
            else: lo += a * cu[j]; hi += a * cl[j]
        low_red = lo >= l - 1e-9 * max(1.0, abs(l))
        up_red = hi <= u + 1e-9 * max(1.0, abs(u))
        if low_red != up_red:
            found += 1
            if relax:
                if low_red: m["row_lower"][i] = -INF
                else: m["row_upper"][i] = INF
    return ranged, found
tool = "./gprs_presolve"
print("%-28s %10s | %8s %8s | %10s %8s %8s | %10s %6s %6s" % ("instance", "nnz", "ranged", "implied", "reduced", "ranged", "implied", "again", "rows", "cols"))
tot = [0, 0, 0, 0]
for path in sorted(pathlib.Path(sys.argv[1]).glob("*.csr")):
    name = path.stem
    m = read(str(path)); r_in = implied_sides(m, False)
    subprocess.run([tool, str(path), "--json", "sweep/%s.json" % name, "--dump-reduced", "sweep/%s.red.csr" % name], capture_output=True)
    rep = json.load(open("sweep/%s.json" % name))
    if rep["status"] not in ("reduced", "unchanged") or not pathlib.Path("sweep/%s.red.csr" % name).exists():
        print("%-28s %10d | %8d %8d | status %s" % (name, m["nnz"], r_in[0], r_in[1], rep["status"])); continue
    red = read("sweep/%s.red.csr" % name); r_out = implied_sides(red, True)
    again = {"rows": red["nrows"], "cols": red["ncols"], "nnz": red["nnz"]}
    if r_out[1] > 0:
        write(red, "sweep/%s.relaxed.csr" % name)
        subprocess.run([tool, "sweep/%s.relaxed.csr" % name, "--json", "sweep/%s.again.json" % name], capture_output=True)
        again = json.load(open("sweep/%s.again.json" % name))["reduced"]
    print("%-28s %10d | %8d %8d | %10d %8d %8d | %10d %6d %6d" % (name, m["nnz"], r_in[0], r_in[1], red["nnz"], r_out[0], r_out[1],
          again["nnz"] - red["nnz"], again["rows"] - red["nrows"], again["cols"] - red["ncols"]), flush=True)
    tot[0] += r_out[1]; tot[1] += 1 if r_out[1] else 0; tot[2] += again["nnz"] - red["nnz"]; tot[3] += 1 if again["nnz"] != red["nnz"] else 0
print("implied sides in the reduced models: %d on %d instances; nonzeros after a second run: %+d on %d instances" % tuple(tot))
