#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance criteria 4, 6 and 7 of the plan against the measured model (M0).

usage: criteria.py     writes results/gpu_s1_m0/model/criteria.txt

Criteria as amended by AM-21, AM-22 and AM-28. Seconds: node viking-cr-194
(see model.py). Every figure is the model of model.py at its low, central
and high setting; none is a run of the plan's engine.
"""

import json

import model as M
from m0_common import CLASSES, INP, OUT, SETS, cls, os, read_csv

S3 = M.SETTINGS
# the instances that AM-33 names, and those that decide a threshold here
NAMED = (
    "unitcal_7",
    "momentum1",
    "neos-827175",
    "atlanta-ip",
    "irish-electricity",
    "snp-02-004-104",
    "neos-3555904-turama",
    "neos-5093327-huahum",
    "neos-2987310-joes",
    "neos-1122047",
    "ns1830653",
    "piperout-d27",
    "neos-3656078-kumeu",
    "neos-4535459-waipa",
    "neos-4332810-sesia",
    "dlr2",
    "hawaiiv10-130",
)
RULES = (
    (
        "R0",
        "the plan's rule (hand-back up to 16 MiB after 2 low steps)",
        M.PLAN,
    ),
    ("R1", "no hand-back", M.rule_with(cap=0)),
    ("R8", "hand-back by rent or buy", M.RENT),
)


def factors(data, rule):
    """Return the class sums per (set, class, setting) under a rule."""
    out = {}
    for key in SETS:
        for s in S3:
            per, rows = M.aggregate(data[key], s, rule)
            for c, a in per.items():
                out[(key, c, s)] = a
    return out


def host_path_table(out):
    out.append(
        "CRITERION 7, 'the host path at most 1.10 times today's per size class'. MEASURED (no model): the batch prototype"
    )
    out.append(
        "against the project branch's build on node viking-cr-194, alternating passes, sum of the smallest seconds."
    )
    out.append(
        "b7 = batch rounds for row rules and propagation with ascending lists (GPRS_BATCH=7); s7 = the same in the split"
    )
    out.append(
        "build; b3 = batch rounds without the sorted lists (second series, the 240 only). Two of seven families converted."
    )
    out.append(
        "%-9s %-11s %4s %9s | %7s %7s %7s | %s"
        % (
            "set",
            "class",
            "n",
            "today s",
            "b7",
            "s7",
            "b3",
            "verdict against 1.10",
        )
    )
    b3 = {}
    for r in read_csv(
        os.path.join(INP, "prototype-node", "time_bench240x_instances.csv")
    ):
        c = cls(float(r["nnz"]))
        a = b3.setdefault(c, [0.0, 0.0])
        a[0] += float(r["base_total"])
        a[1] += float(r["b3_total"])
    worst = {}
    for key in SETS:
        per = {}
        for r in read_csv(
            os.path.join(INP, "prototype-node", SETS[key]["times"])
        ):
            c = cls(float(r["nnz"]))
            a = per.setdefault(c, [0, 0.0, 0.0, 0.0])
            a[0] += 1
            a[1] += float(r["base_total"])
            a[2] += float(r["b7_total"])
            a[3] += float(r["s7_total"])
        for c in CLASSES:
            if c not in per:
                continue
            a = per[c]
            r3 = (
                "%7.3f" % (b3[c][1] / b3[c][0])
                if key == "bench240"
                else "      -"
            )
            best = min(
                a[2] / a[1],
                a[3] / a[1],
                b3[c][1] / b3[c][0] if key == "bench240" else 9.0,
            )
            worst[c] = max(worst.get(c, 0.0), best)
            out.append(
                "%-9s %-11s %4d %9.3f | %7.3f %7.3f %s | %s"
                % (
                    SETS[key]["label"],
                    c,
                    a[0],
                    a[1],
                    a[2] / a[1],
                    a[3] / a[1],
                    r3,
                    "not supported" if best > 1.10 else "within 1.10",
                )
            )
    out.append(
        "The smallest measured ratio of any batch position, largest over the sets, per class: "
        + ", ".join("%s %.2f" % (c, worst[c]) for c in CLASSES if c in worst)
    )
    out.append(
        "A ceiling that the measured prototype meets in every class of every set would be %.2f (two families converted,"
        % max(worst.values())
    )
    out.append(
        "the other five and the state changes still to come: host probes 1.07 on the 240, 1.10 on the 31, 1.07 on the nine"
    )
    out.append(
        "on ipp2-0047; the four family probes together 1.02 on the 31 and 1.11 on the nine, one rough pass)."
    )
    out.append("")


def criterion7(data, out):
    out.append(
        "CRITERION 7, time against today's engine (proposals of the plan; AM-21, AM-22). MODEL. today over hybrid,"
    )
    out.append(
        "low / central / high. Result in host memory (download and first touch counted) unless 'device arrays'."
    )
    f = {k: factors(data, r) for k, lab, r in RULES}
    f["R6"] = factors(data, M.rule_with(cap=0, delivery="device"))
    f["R8d"] = factors(data, dict(M.RENT, delivery="device"))

    def cell(rule, key, c):
        return "%5.2f %5.2f %5.2f" % tuple(
            f[rule][(key, c, s)]["today"] / f[rule][(key, c, s)]["total"]
            for s in S3
        )

    out.append(
        "%-9s %-11s %4s | %-18s | %-18s | %-18s | %-18s | %s"
        % (
            "set",
            "class",
            "n",
            "R0 plan's rule",
            "R1 no hand-back",
            "R8 rent or buy",
            "R6 device arrays",
            "proposed factor and verdict",
        )
    )
    proposal = {
        "from 1e7": (4.0, 5.0),
        "1e6 to 1e7": (3.0, None),
        "2e5 to 1e6": (1.5, None),
    }
    for key in SETS:
        for c in CLASSES:
            if (key, c, "central") not in f["R0"]:
                continue
            n = f["R0"][(key, c, "central")]["n"]
            verdict = ""
            if c in proposal:
                p_host, p_dev = proposal[c]
                lo = min(
                    f[r][(key, c, "low")]["today"]
                    / f[r][(key, c, "low")]["total"]
                    for r in ("R0", "R1", "R8")
                )
                verdict = (
                    "proposed %.1f: %s (low setting, weakest rule: %.2f)"
                    % (
                        p_host,
                        "supported in every setting"
                        if lo >= p_host
                        else "NOT in the low setting",
                        lo,
                    )
                )
                if p_dev:
                    lod = (
                        f["R6"][(key, c, "low")]["today"]
                        / f["R6"][(key, c, "low")]["total"]
                    )
                    verdict += (
                        "; device arrays proposed %.1f: %s (low %.2f)"
                        % (
                            p_dev,
                            "supported"
                            if lod >= p_dev
                            else "NOT in the low setting",
                            lod,
                        )
                    )
            elif c == "1e5 to 2e5":
                lo0 = (
                    f["R0"][(key, c, "low")]["today"]
                    / f["R0"][(key, c, "low")]["total"]
                )
                lo8 = (
                    f["R8"][(key, c, "low")]["today"]
                    / f["R8"][(key, c, "low")]["total"]
                )
                verdict = (
                    "'not slower in the sum' (AM-21): plan's rule low %.2f, rent or buy low %.2f"
                    % (lo0, lo8)
                )
            else:
                verdict = (
                    "host path (the device is not used): see the table above"
                )
            out.append(
                "%-9s %-11s %4d | %s | %s | %s | %s | %s"
                % (
                    SETS[key]["label"],
                    c,
                    n,
                    cell("R0", key, c),
                    cell("R1", key, c),
                    cell("R8", key, c),
                    cell("R6", key, c),
                    verdict,
                )
            )
    out.append("")
    out.append(
        "What the low setting supports per size class (today over hybrid, the weaker of R0 and R8, result in host memory; the"
    )
    out.append("smaller of the sets that hold the class):")
    for c in CLASSES:
        v = []
        for key in SETS:
            if (key, c, "low") in f["R0"]:
                for r in ("R0", "R8"):
                    a = f[r][(key, c, "low")]
                    v.append((a["today"] / a["total"], SETS[key]["label"], r))
        lo = min(v)
        out.append(
            "  %-11s %.2f (%s, %s); every set and rule: %s"
            % (
                c,
                lo[0],
                lo[1],
                lo[2],
                ", ".join("%s %s %.2f" % (x[1], x[2], x[0]) for x in v),
            )
        )
    out.append("")
    # what carries the factor from 1e6
    out.append(
        "What the modelled seconds from 1e6 nonzeros consist of (central, no hand-back, result in host memory):"
    )
    for key in SETS:
        for c in ("1e6 to 1e7", "from 1e7"):
            if (key, c, "central") not in f["R1"]:
                continue
            a = f["R1"][(key, c, "central")]
            out.append(
                "  %-8s %-11s hybrid %.3f s = copies and first touch %.3f (%.0f%%) + device %.3f (%.0f%%) + host executor %.3f; of the device seconds %.3f rest on old figures or proxies"
                % (
                    SETS[key]["label"],
                    c,
                    a["total"],
                    a["xfer"],
                    100 * a["xfer"] / a["total"],
                    a["dev"],
                    100 * a["dev"] / a["total"],
                    a["host"],
                    a["unmeasured"],
                )
            )
    out.append(
        "So from 1e6 nonzeros the factor is set by the copies (upload, record stack, reduced model, first touch of host"
    )
    out.append(
        "memory: all measured on this node) and by the device state build (stored H200 runs), not by the cost of a step."
    )
    out.append("")
    return f


def criterion6(data, out):
    out.append(
        "CRITERION 6, no instance slower than the host path of the same engine by more than the larger of 5% and 2 ms. MODEL."
    )
    out.append(
        "Host path = the batch prototype on the node (central), its low and high ends as in model.py."
    )
    variants = list(RULES) + [
        (
            "R2",
            "device from 2e5 nonzeros, no hand-back",
            M.rule_with(cap=0, devmin=2e5),
        ),
        (
            "R3",
            "device from 5e4 nonzeros, no hand-back",
            M.rule_with(cap=0, devmin=5e4),
        ),
    ]
    for key in ("bench240", "dev31", "large9"):
        for tag, lab, rule in variants:
            cells = []
            names = {}
            for s in S3:
                per, rows = M.aggregate(data[key], s, rule)
                bad = []
                for c in per:
                    bad += per[c]["slow6"]
                cells.append(len(bad))
                names[s] = sorted(bad, reverse=True)
            out.append(
                "  %-8s %s %-55s broken on %2d / %2d / %2d   low: %s"
                % (
                    SETS[key]["label"],
                    tag,
                    lab,
                    cells[0],
                    cells[1],
                    cells[2],
                    ", ".join("%s x%.2f" % (n, r) for r, n in names["low"][:8])
                    or "none",
                )
            )
            if names["central"]:
                out.append(
                    "  %-8s    %-55s central: %s"
                    % (
                        "",
                        "",
                        ", ".join(
                            "%s x%.2f" % (n, r)
                            for r, n in names["central"][:8]
                        ),
                    )
                )
    out.append("")


def criterion4(data, f, out):
    out.append(
        "CRITERION 4 (AM-28): no threshold above the measured break-even of its family by more than a factor (proposal 2);"
    )
    out.append(
        "the share of the rule work on the device per size class, every instance below 80% listed. MODEL and MEASURED."
    )
    out.append(
        "Thresholds against break-evens (thresholds.txt; break-even W = 8 per live listed line + entries):"
    )
    T = json.load(open(os.path.join(OUT, "thresholds.json")))
    basis = dict(
        row_rules="device step measured",
        propagation="device step measured",
        tightening="scan and fold measured, the edit a proxy",
        dual_fixing="launches and compaction measured, the map and the fixings a proxy",
        parallel_rows="the step without application measured, the application a proxy; low = old figure",
        doubleton="device side an old figure",
        singleton_cols="device side an old figure",
    )
    out.append(
        "  %-24s %11s | %-30s | %-22s | %s"
        % (
            "threshold",
            "provisional",
            "break-even W, low/central/high",
            "provisional over it",
            "verdict against the factor 2 | basis of the device side",
        )
    )
    fam = T["family"]["bench240"]
    for f_ in fam:
        be = fam[f_]["break_even"]
        prov = fam[f_]["provisional"]
        ratios = [prov / max(1.0, be[s]) for s in S3]
        above = [s for s, r in zip(S3, ratios) if r > 2.0]
        out.append(
            "  %-24s %11d | %9.0f %9.0f %9.0f | %6.1f %6.1f %6.1f   | %s | %s"
            % (
                "T_down " + f_,
                prov,
                be["low"],
                be["central"],
                be["high"],
                ratios[0],
                ratios[1],
                ratios[2],
                "above 2 in: " + ", ".join(above)
                if above
                else "within 2 in every setting",
                basis[f_],
            )
        )
    out.append(
        "  (break-evens of the step files of the 240: host seconds of the batch prototype on the node per step.)"
    )
    pp, pr_ = T["paired"]["prop"], T["paired"]["rows"]
    out.append(
        "  Measured on both sides on the dumped steps (host FIND + APPLY only, so a lower host cost): propagation %d"
        % pp["threshold"]
    )
    out.append(
        "  (provisional over it %.1f), row rules %d, within 1%% of the smallest sum from %d to %d (provisional over it %.1f)."
        % (
            2e4 / pp["threshold"],
            pr_["threshold"],
            pr_["within_1_percent"][0],
            pr_["within_1_percent"][1],
            2e4 / pr_["threshold"],
        )
    )
    sz = T["size"]["bench240"]
    out.append(
        "  device_min_nnz, provisional 100,000: the summed seconds of the 240 are smallest at %d (low), %d (central), %d (high);"
        % tuple(sz[s]["no_hand_back"]["best"] for s in S3)
    )
    out.append(
        "    central at 2e4 / 5e4 / 1e5 / 2e5: %.3f / %.3f / %.3f / %.3f s. Provisional over break-even: %.1f, %.1f, %.1f: within 2 in the"
        % (
            sz["central"]["no_hand_back"]["grid"]["20000"],
            sz["central"]["no_hand_back"]["grid"]["50000"],
            sz["central"]["no_hand_back"]["grid"]["100000"],
            sz["central"]["no_hand_back"]["grid"]["200000"],
            1e5 / sz["low"]["no_hand_back"]["best"],
            1e5 / sz["central"]["no_hand_back"]["best"],
            1e5 / sz["high"]["no_hand_back"]["best"],
        )
    )
    out.append(
        "    low setting, above 2 in the central and the high one (the device would pay from a smaller size than the threshold allows)."
    )
    hb = T["hand_back"]["bench240"]["created"]
    g = T["plan_rule_grid"]["bench240"]["central"]
    out.append(
        "  mirror_max_bytes, provisional 16 MiB: the largest state where the best single hand-back pays is %.1f MiB (%s): within 2."
        % (
            hb["largest_state_mib_where_it_pays"],
            ", ".join(hb["instances"]),
        )
    )
    out.append(
        "    The trigger 'two low steps' is what fails: on the instances of the 240 from 1e5 nonzeros the plan's rule at its"
    )
    out.append(
        "    provisional values costs %.3f s against %.3f s without any hand-back (central)."
        % (
            g["20000/200000/16 MiB"]["seconds"],
            g["0/0/16 MiB"]["seconds"],
        )
    )
    out.append(
        "  T_up and the forest thresholds: not measured by M0 (no return is priced against a measured large step; no device forest)."
    )
    out.append("")
    out.append(
        "Share of the rule work on the device per size class (work units of the step file), R0 the plan's rule | R8 rent or buy:"
    )
    for key in SETS:
        for c in CLASSES:
            if (key, c, "central") not in f["R0"]:
                continue
            a0 = f["R0"][(key, c, "central")]
            a8 = f["R8"][(key, c, "central")]
            out.append(
                "  %-8s %-11s n %3d   %5.1f%% | %5.1f%%"
                % (
                    SETS[key]["label"],
                    c,
                    a0["n"],
                    100.0 * a0["work_dev"] / max(1, a0["work"]),
                    100.0 * a8["work_dev"] / max(1, a8["work"]),
                )
            )
    for tag, lab, rule in (RULES[0], RULES[2]):
        for key in SETS:
            low = []
            for x in data[key]:
                if x.nnz < rule["devmin"]:
                    continue
                c = M.costs(x, "central")
                r = M.run_policy(x, c, rule)
                share = r["work_dev"] / max(1, r["work"])
                if share < 0.8:
                    low.append((share, x.name, x.nnz))
            out.append(
                "  %s, %s: instances from 1e5 nonzeros below 80%%: %s"
                % (
                    tag,
                    SETS[key]["label"],
                    ", ".join(
                        "%s %.1f%% (%d nnz)" % (n, 100 * s, z)
                        for s, n, z in sorted(low)
                    )
                    or "none",
                )
            )
    missed = []
    for tag in ("R0", "R8"):
        for key in SETS:
            for c in CLASSES:
                a = f[tag].get((key, c, "central"))
                if not a or not a["on_device"]:
                    continue
                share = 100.0 * a["work_dev"] / max(1, a["work"])
                target = 90.0 if c == "1e5 to 2e5" else 95.0
                if share < target:
                    missed.append(
                        "%s, %s, %s: %.1f%% against %.0f%%"
                        % (tag, SETS[key]["label"], c, share, target)
                    )
    out.append(
        "The targets (95%% from 2e5 nonzeros, 90%% from device_min_nnz to 2e5) in the sum of a class are missed by: %s."
        % ("; ".join(missed) or "no class under either rule")
    )
    out.append("")


def criterion5(f, out):
    out.append(
        "SIDE FINDING ON CRITERION 5 (host seconds outside the driver at most 10% of the hybrid time from 2e5 nonzeros;"
    )
    out.append(
        "AM-30: hand-over seconds are host seconds and the landing is inside the bound). MODEL, central:"
    )
    for key in SETS:
        for c in ("2e5 to 1e6", "1e6 to 1e7", "from 1e7"):
            if (key, c, "central") not in f["R1"]:
                continue
            a = f["R1"][(key, c, "central")]
            d = f["R6"][(key, c, "central")]
            out.append(
                "  %-8s %-11s result in host memory: host executor + copies and first touch = %.0f%% of the hybrid; device arrays: %.0f%%"
                % (
                    SETS[key]["label"],
                    c,
                    100 * (a["host"] + a["xfer"]) / a["total"],
                    100 * (d["host"] + d["xfer"]) / d["total"],
                )
            )
    out.append(
        "With the landing inside the bound the 10% cannot hold: the upload of the input, the record stack and the reduced"
    )
    out.append(
        "model are host time and are most of what is left once the rules run on the device."
    )
    out.append("")


def named_table(data, out):
    out.append(
        "THE INSTANCES THAT AM-33 NAMES AND THOSE THAT DECIDE A THRESHOLD. MODEL, milliseconds, central (low .. high for the"
    )
    out.append(
        "plan's rule). steps: device steps when every step runs on the device."
    )
    out.append(
        "%-8s %-22s %10s %6s | %9s %9s | %10s %22s %10s | %s"
        % (
            "set",
            "instance",
            "nnz",
            "steps",
            "today",
            "host path",
            "no h.-back",
            "plan's rule (low..high)",
            "rent/buy",
            "today over the plan's rule",
        )
    )
    seen = set()
    for k in SETS:
        for x in sorted(data[k], key=lambda x: x.nnz):
            if x.name not in NAMED or x.name in seen:
                continue
            seen.add(x.name)
            cs = {s: M.costs(x, s) for s in S3}
            r = {
                tag: M.run_policy(x, cs["central"], rule)["total"]
                for tag, lab, rule in RULES
            }
            lo = M.run_policy(x, cs["low"], M.PLAN)["total"]
            hi = M.run_policy(x, cs["high"], M.PLAN)["total"]
            out.append(
                "%-8s %-22s %10d %6d | %9.1f %9.1f | %10.1f %9.1f (%5.1f..%5.1f) %10.1f | %.2f"
                % (
                    SETS[k]["label"],
                    x.name,
                    x.nnz,
                    sum(1 for s in cs["central"]["steps"] if s["d"] > 0),
                    x.base * 1e3,
                    cs["central"]["host_path"] * 1e3,
                    r["R1"] * 1e3,
                    r["R0"] * 1e3,
                    lo * 1e3,
                    hi * 1e3,
                    r["R8"] * 1e3,
                    x.base / r["R0"],
                )
            )
    out.append("")


def main():
    data = {k: M.load(k) for k in SETS}
    out = []
    out.append(
        "ACCEPTANCE CRITERIA 4, 6 AND 7 AGAINST THE MEASURED MODEL (tools/m0_model/criteria.py)"
    )
    out.append(
        "Seconds: node viking-cr-194. MEASURED = runs of M0; MODEL = model.py at low / central / high."
    )
    out.append("")
    host_path_table(out)
    f = criterion7(data, out)
    criterion6(data, out)
    named_table(data, out)
    criterion4(data, f, out)
    criterion5(f, out)
    with open(os.path.join(OUT, "criteria.txt"), "w") as fh:
        fh.write("\n".join(out).rstrip("\n") + "\n")
    # the key numbers, for inventory.py and for readers of tables
    key = {"factor": {}, "parts": {}, "named": {}}
    for rule in f:
        for (k, c, s), a in f[rule].items():
            key["factor"].setdefault(rule, {}).setdefault(k, {}).setdefault(
                c, {}
            )[s] = a["today"] / a["total"]
            if s == "central":
                key["parts"].setdefault(rule, {}).setdefault(k, {})[c] = dict(
                    today=a["today"],
                    hybrid=a["total"],
                    host_executor=a["host"],
                    copies_and_first_touch=a["xfer"],
                    device=a["dev"],
                    unmeasured=a["unmeasured"],
                    stored_other_machine=a["stored"],
                    work_on_device=a["work_dev"] / max(1, a["work"]),
                )
    for k in SETS:
        for x in data[k]:
            if x.name in NAMED:
                c = M.costs(x, "central")
                key["named"].setdefault(k, {})[x.name] = dict(
                    nnz=x.nnz,
                    today=x.base,
                    host_path=c["host_path"],
                    **{
                        tag: M.run_policy(x, c, rule)["total"]
                        for tag, lab, rule in RULES
                    },
                    steps=sum(1 for s in c["steps"] if s["work"] > 0),
                )
    with open(os.path.join(OUT, "criteria.json"), "w") as fh:
        json.dump(key, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
