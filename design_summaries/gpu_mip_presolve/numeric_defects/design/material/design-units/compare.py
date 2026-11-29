"""compare.py <baseline judge json> <prototype judge json> [all]: one line per model."""
import json, sys
a = {e["id"]: e for e in json.load(open(sys.argv[1]))}
b = {e["id"]: e for e in json.load(open(sys.argv[2]))}
show_all = len(sys.argv) > 3
def line(r):
    if r is None: return "-"
    s = "%s; %s" % (r["verdict"], r["status"])
    if "reduced_exact" in r:
        s += ", %s, %s" % (r.get("reduced", ""), r["reduced_exact"].replace("optimal ", "opt "))
        s += ", row %.3g bound %.3g" % (r["worst_row_violation"][0], r["worst_bound_violation"][0])
    return s
def sets(e):
    return {r["set"]: r for r in e["results"]}
count = {}
for k in a:
    if k not in b: print("missing", k); continue
    sa, sb = sets(a[k]), sets(b[k])
    for name in sa:
        va, vb = sa[name]["verdict"], sb.get(name, {}).get("verdict")
        count[(name == "default", va, vb)] = count.get((name == "default", va, vb), 0) + 1
    da, db = sa.get("default"), sb.get("default")
    other = [n for n in sa if n != "default" and sa[n]["verdict"] != sb.get(n, {}).get("verdict")]
    worse = [n for n in sa if n != "default" and sb.get(n, {}).get("verdict") == "WRONG"]
    if show_all or da["verdict"] != db["verdict"] or line(da) != line(db) or other or worse or db["verdict"] != "exact":
        print("%s | exact %s | relaxed %s" % (k, a[k]["exact"].replace("optimal ", "opt "), a[k]["relaxed_1e-6"].replace("optimal ", "opt ")))
        print("    before: " + line(da))
        print("    after : " + line(db))
        for n in sa:
            if n == "default": continue
            if sa[n]["verdict"] != sb.get(n, {}).get("verdict") or sb.get(n, {}).get("verdict") == "WRONG":
                print("      %-20s before: %s" % (n, line(sa[n])))
                print("      %-20s after : %s" % ("", line(sb.get(n))))
print()
for key in sorted(count, key=str):
    print("default" if key[0] else "other sets", key[1], "->", key[2], count[key])
