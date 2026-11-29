#!/usr/bin/env python3
"""fuzz_table.py: the runs of fuzz_compare.sh (out/fuzz) as a table: per generator flag set, the
engine and each candidate: models, reduced, failures, structure failures, changed second
presolves, findings of the row rules and the parallel rows, and whether the output differs from
the engine's in any other number."""
import os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
d = os.path.join(here, "out", "fuzz")
cands = ["engine", "A_image", "A2_factor_pair", "B_zero_by_rounding", "C_empty_at_extraction", "C2_empty_singleton_at_extraction"]
for flags in ("plain", "singletons", "singletons_switches"):
    print("== generator flags: %s (15 profiles x 200,000 seeds from 9700000000000)" % flags)
    base = None
    for c in cands:
        text = open(os.path.join(d, "%s.%s.txt" % (flags, c))).read()
        lines = [l for l in text.splitlines() if not l.startswith("SUBCOUNT")]
        sub = [l for l in text.splitlines() if l.startswith("SUBCOUNT")]
        m = re.search(r"models (\d+) mutated (\d+) reduced (\d+) failures (\d+) reduced-outside-class (\d+) base-outside-class (\d+) \| findings (.*)", text)
        f = dict(zip(m.group(7).split()[0::2], map(int, m.group(7).split()[1::2])))
        st = re.search(r"structure carried (\d+) failed (\d+)", text)
        cr = re.search(r"second (\d+) changed (\d+)", text)
        listed = [l for l in lines if l.startswith(("LIST", "FAIL"))]
        if c == "engine":
            base = lines
        same = "identical output" if lines == base else "%d of %d output lines differ" % (sum(1 for a, b in zip(lines, base) if a != b) + abs(len(lines) - len(base)), len(base))
        print("  %-34s models %s reduced %s failures %s reduced-outside-class %s | structure failed %s | second presolves %s changed %s | findings row_rules %d parallel_rows %d doubleton %d | %s" % (
            c, m.group(1), m.group(3), m.group(4), m.group(5), st.group(2), cr.group(1), cr.group(2), f["row_rules"], f["parallel_rows"], f["doubleton"], same))
        for l in listed[:5]:
            print("      " + l[:200])
        for l in sub:
            print("      " + l)
