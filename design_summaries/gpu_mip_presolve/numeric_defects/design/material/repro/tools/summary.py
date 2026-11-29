"""summary.py <judge json> [class prefix ...]: one block per model, short."""
import json, sys
rep = json.load(open(sys.argv[1]))
want = sys.argv[2:]
short = {"row_rules": "rows", "propagation": "prop", "tightening": "tight", "doubleton": "dbl", "parallel_rows": "par", "dual_fixing": "dualfix", "simple_probing": "probing", "singleton_cols": "singcol"}
for it in rep:
    if want and not any(it["class"].startswith(w) or it["id"].startswith(w) for w in want):
        continue
    print("== %s | exact %s | relaxed %s | tightened %s%s" % (it["id"], it["exact"], it["relaxed_1e-6"], it["tightened_1e-6"], (" | " + it["note"]) if it["note"] else ""))
    for r in it["results"]:
        if r["set"].startswith("off_") or r["set"] == "primal":
            continue
        line = "   %-14s %-5s %s" % (r["set"], r["verdict"], r["status"])
        if "reduced_exact" in r:
            line += ", reduced %s: %s; worst row %.4g bound %.4g int %.3g over %d points" % (r["reduced"], r["reduced_exact"], r["worst_row_violation"][0], r["worst_bound_violation"][0], r["worst_integer_violation"], r["points_tested"])
        f = r["findings"]
        line += " | findings " + " ".join("%s %d" % (n, v) for n, v in zip(["rows", "prop", "tight", "dbl", "par", "dualfix", "probing", "singcol"], f) if v)
        if r.get("structure_silent") is False:
            line += " | structure check NOT silent"
        if r.get("note"):
            line += " | " + r["note"]
        print(line)
        for w in (r["wrong_because"] or r["not_exact_because"]) + r.get("crush_notes", []):
            print("        - " + w)
    v = {r["set"]: r["verdict"] for r in it["results"]}
    print("   primal %s | off: %s" % (v.get("primal"), " ".join("%s=%s" % (short[k[4:]], v[k]) for k in v if k.startswith("off_"))))
