"""atk.py <models module> [name filter] [--sets a,b] [--all] [--v]
Own models through the engine of 897d43eb0 and the three prototypes, judged with the exact judge
of the reproduction step (repro/tools/judge.py, exact.py). Read-only on the other directories."""
import importlib, json, os, subprocess, sys
from fractions import Fraction as F
BASE = "/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_design"
sys.path.insert(0, BASE + "/repro/tools")
import exact as X
import judge as J

CONFIGS = [
    ("engine", BASE + "/repro/bin/rp_driver_release", {}),
    ("exact200", BASE + "/design-exact/bin/rp_driver_proto", {"GPRS_EXACT": "200"}),
    ("exact201", BASE + "/design-exact/bin/rp_driver_proto", {"GPRS_EXACT": "201"}),
    ("units517", BASE + "/design-units/build/rp_driver", {"GPRS_NUM": "517"}),
    ("units549", BASE + "/design-units/build/rp_driver", {"GPRS_NUM": "549"}),
    ("units", BASE + "/design-units/build/rp_driver", {"GPRS_NUM": "2047"}),
    ("ledger", BASE + "/design-ledger/bin/rp_driver_ledger", {"GPRS_LEDGER_REDUNDANT": "1"}),
    ("ledger_acct", BASE + "/design-ledger/bin/rp_driver_ledger", {"GPRS_LEDGER_REDUNDANT": "1", "GPRS_LEDGER_CLOSE": "1", "GPRS_LEDGER_FREEZE": "0"}),
    ("exact1279", BASE + "/design-exact/bin/rp_driver_proto", {"GPRS_EXACT": "1279"}),
]
PROBE = True
EXTRA = {
    "ledger_acct": (BASE + "/design-ledger/bin/rp_driver_ledger", {"GPRS_LEDGER_REDUNDANT": "1", "GPRS_LEDGER_CLOSE": "1", "GPRS_LEDGER_FREEZE": "0"}),
    "ledger_nodrop": (BASE + "/design-ledger/bin/rp_driver_ledger", {"GPRS_LEDGER_REDUNDANT": "1", "GPRS_LEDGER_DROP": "0"}),
    "ledger_widen": (BASE + "/design-ledger/bin/rp_driver_ledger", {"GPRS_LEDGER_REDUNDANT": "1", "GPRS_LEDGER_WIDEN": "1"}),
    "ledger_off": (BASE + "/design-ledger/bin/rp_driver_ledger", {"GPRS_LEDGER": "0"}),
    "exact255": (BASE + "/design-exact/bin/rp_driver_proto", {"GPRS_EXACT": "255"}),
    "exact0": (BASE + "/design-exact/bin/rp_driver_proto", {"GPRS_EXACT": "0"}),
    "units0": (BASE + "/design-units/build/rp_driver", {"GPRS_NUM": "0"}),
}

def fr(v):
    if v is None:
        return None
    if isinstance(v, F):
        return v
    if isinstance(v, str):
        return X.num(v)
    if v in (float("inf"), float("-inf")):
        return None
    return F(float(v))

def build(spec):
    cols = [[fr(c[0]), fr(c[1]), bool(c[2]), fr(c[3]) if len(c) > 3 else F(0)] for c in spec["cols"]]
    rows = [[{j: fr(a) for j, a in r[2].items()}, fr(r[0]), fr(r[1])] for r in spec["rows"]]
    m = {"cols": cols, "rows": rows, "offset": F(0)}
    assert X.same_as_doubles(m), "model holds a number that is no double"
    return m

def run(driver, env, lines, sets):
    e = dict(os.environ)
    for k in list(e):
        if k.startswith("GPRS_"):
            del e[k]
    e.update(env)
    cmd = [driver, "run"] + ([sets] if sets else [])
    return subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True, env=e)

def judge_model(name, spec, configs, sets, verbose):
    m = build(spec)
    own = spec.get("own", [])
    lines0 = X.write_tagged("m0", m) + own
    base = X.solve(m)
    rel = X.solve(X.relaxed(m, J.TOL))
    tight = X.solve(X.tightened(m, J.TOL))
    crush = []
    if base[0] == "optimal":
        crush.append(("exact optimal point", [F(float(v)) for v in base[2]]))
    for p in spec.get("points", []):
        crush.append(("given point", [fr(v) for v in p]))
    print("== %s%s" % (name, (" : " + spec["note"]) if spec.get("note") else ""))
    print("   exact: %s | relaxed 1e-6: %s | tightened 1e-6: %s" % (J.brief(base), J.brief(rel), J.brief(tight)))
    out = {"exact": J.brief(base), "relaxed": J.brief(rel), "tightened": J.brief(tight), "results": {}}
    for cname, driver, env in configs:
        p = run(driver, env, lines0 + ["E"], sets)
        if p.returncode != 0:
            print("   %-10s DRIVER FAILED rc %d: %s" % (cname, p.returncode, p.stderr.strip()[-300:]))
            out["results"][cname] = {"failed": p.stderr[-300:]}
            continue
        first = J.parse(p.stdout).get("m0")
        if not first:
            print("   %-10s model rejected" % cname)
            continue
        lines = list(lines0)
        for res in first:
            res["points"] = []
            if res["model"] is None:
                continue
            res["red_solved"] = X.solve(res["model"])
            res["points"] = J.test_points(res["model"], res["red_solved"])
            for _, z in res["points"]:
                lines.append("Q %s %s" % (res["set"], " ".join(X.hexf(v) for v in z)))
            res["probe"] = None
            if PROBE and len(res["model"]["cols"]) > 0:
                pr = X.solve(X.relaxed(res["model"], J.TOL))
                if pr[0] == "optimal":
                    res["probe"] = pr[2]
                    lines.append("Q %s %s" % (res["set"], " ".join(X.hexf(v) for v in pr[2])))
        for _, pt in crush:
            lines.append("P " + " ".join(X.hexf(v) for v in pt))
        p2 = run(driver, env, lines + ["E"], sets)
        second = J.parse(p2.stdout).get("m0") or []
        for r1, r2 in zip(first, second):
            r2["red_solved"] = r1.get("red_solved")
            r2["points"] = r1["points"]
            r2["crush_points"] = crush
            probe_text = ""
            if r1.get("probe") is not None and len(r2["ps"]) == len(r1["points"]) + 1:
                xp = r2["ps"].pop()
                rv, ri, cv, cj, iv = X.violations(m, xp)
                probe_text = " | probe(reduced relaxed 1e-6): row %.3g bound %.3g" % (float(rv), float(cv))
            o, why_exact, why_wrong = J.judge_result(m, base, rel, tight, r2)
            verdict = "WRONG" if why_wrong else ("tol" if why_exact else "exact")
            o["verdict"] = verdict
            o["why"] = why_wrong or why_exact
            out["results"].setdefault(cname, {})[r2["set"]] = o
            line = "   %-10s %-16s %-5s %-22s" % (cname, r2["set"], verdict, r2["status"])
            if "reduced_exact" in o:
                line += " red %s: %s | row %.3g bound %.3g" % (o["reduced"], o["reduced_exact"], o["worst_row_violation"][0], o["worst_bound_violation"][0])
            if o.get("structure_silent") is False:
                line += " | SC not silent"
            line += probe_text
            o["probe"] = probe_text
            print(line)
            if verbose or verdict != "exact":
                for w in (why_wrong or why_exact) + o.get("crush_notes", []):
                    print("        - " + w)
            if verbose and r1["model"] is not None:
                rm = r1["model"]
                for j, c in enumerate(rm["cols"]):
                    print("        RC x%d [%s, %s] int %d cost %s" % (r1["origin"][j], X.fl(c[0]) if hasattr(X, 'fl') else J.fl(c[0]), J.fl(c[1]), c[2], J.fl(c[3])))
                for rr in rm["rows"]:
                    print("        RR %r <= %s <= %r" % (J.fl(rr[1]), " + ".join("%.17g x%d" % (float(a), r1["origin"][j]) for j, a in rr[0].items()), J.fl(rr[2])))
    return out

def main():
    mod = importlib.import_module(sys.argv[1])
    args = sys.argv[2:]
    sets = "default"
    verbose = False
    configs = list(CONFIGS)
    pick = None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--sets":
            sets = args[i + 1]; i += 1
        elif a == "--all":
            sets = None
        elif a == "--v":
            verbose = True
        elif a == "--cfg":
            names = args[i + 1].split(","); i += 1
            configs = []
            for n in names:
                hit = [c for c in CONFIGS if c[0] == n]
                configs.append(hit[0] if hit else (n,) + EXTRA[n])
        else:
            pick = a
        i += 1
    report = {}
    for name, spec in mod.MODELS.items():
        if pick and pick not in name:
            continue
        report[name] = judge_model(name, spec, configs, sets, verbose)
    json.dump(report, open("out/%s%s.json" % (sys.argv[1], ("_" + pick) if pick else ""), "w"), indent=1, default=str)

if __name__ == "__main__":
    main()
