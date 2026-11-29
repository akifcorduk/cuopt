"""compare_judge.py <baseline judge json> <prototype judge json> [all]
One line per model: the verdicts of the baseline and of the prototype in the default set and in
the model's own option sets, with status, reduced optimum and worst violation of the prototype."""
import json, sys
a = {it["id"]: it for it in json.load(open(sys.argv[1]))}
b = {it["id"]: it for it in json.load(open(sys.argv[2]))}
show_all = len(sys.argv) > 3
def brief(r):
    s = "%s; %s" % (r["verdict"], r["status"])
    if "reduced_exact" in r:
        s += ", %s: %s, row %.3g bound %.3g" % (r["reduced"], r["reduced_exact"], r["worst_row_violation"][0], r["worst_bound_violation"][0])
    return s
count = {}
for i, ita in a.items():
    itb = b.get(i)
    if itb is None:
        print("MISSING", i); continue
    ra = {r["set"]: r for r in ita["results"]}
    rb = {r["set"]: r for r in itb["results"]}
    for s in ra:
        if s.startswith("off_") or s == "primal":
            continue
        va, vb = ra[s]["verdict"], rb[s]["verdict"]
        key = (va, vb)
        count[key] = count.get(key, 0) + 1
        if show_all or va != vb or va == "WRONG" or brief(ra[s]) != brief(rb[s]):
            print("%s [%s] exact %s\n     base : %s\n     proto: %s" % (i, s, ita["exact"], brief(ra[s]), brief(rb[s])))
            for w in (rb[s].get("wrong_because") or rb[s].get("not_exact_because") or [])[:3]:
                print("        - " + w[:300])
print("\nverdict pairs (baseline -> prototype), default and own sets:")
for k, v in sorted(count.items()):
    print("  %s -> %s: %d" % (k[0], k[1], v))
# with one family off
count = {}
worse = []
for i, ita in a.items():
    itb = b.get(i)
    ra = {r["set"]: r for r in ita["results"]}
    rb = {r["set"]: r for r in itb["results"]}
    for s in ra:
        if not (s.startswith("off_") or s == "primal"):
            continue
        key = (ra[s]["verdict"], rb[s]["verdict"])
        count[key] = count.get(key, 0) + 1
        if key[1] == "WRONG":
            worse.append((i, s, key[0], brief(rb[s])))
print("verdict pairs, primal and one family off:")
for k, v in sorted(count.items()):
    print("  %s -> %s: %d" % (k[0], k[1], v))
for w in worse:
    print("  still or newly WRONG:", w)
