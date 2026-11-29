#!/usr/bin/env python3
"""options_matrix.py <tri_driver> <base model file> <row> <factor> <seed>

Which setting of the failing run is needed. The settings of variant(seed) plus the drawn
switch are read from the driver's own print; then the model runs
  (a) at the defaults with each one of those settings alone,
  (b) at the options of the failing run with each one of them put back to its default,
  (c) at the options of the failing run with each rule family off or on in turn.
One line per run: the edit, the status, the oracle verdict, the findings.
"""
import subprocess, sys

driver, model, row, factor, seed = sys.argv[1:6]
base = [driver, "run", "--model", model, "--row-scale", row, factor]


def run(edits):
    p = subprocess.run(base + edits + ["--quiet"], capture_output=True, text=True)
    return p.stdout.strip()


families = ["row_rules", "propagation", "tightening", "doubleton", "parallel_rows", "dual_fixing",
            "simple_probing", "singleton_cols", "dual_cols", "parallel_cols"]
seed_options = ["--variant", seed, "--draw", seed]

full = subprocess.run(base + seed_options, capture_output=True, text=True).stdout
enabled = sub = scalars = None
for line in full.splitlines():
    if line.startswith("  enabled:"):
        enabled = dict(t.rstrip("*").split("=") for t in line.split()[1:])
    if line.startswith("  sub_enabled:"):
        sub = dict(t.rstrip("*").split("=") for t in line.split()[1:])
    if line.startswith("  primal_only="):
        scalars = dict(t.rstrip("*").split("=") for t in line.split())

# (name, edit that sets it as the failing run has it, edit that puts the default back)
settings = []
for f, v in enabled.items():
    if v == "0":
        settings.append((f + " off", ["--off", f], ["--on", f]))
for s, v in sub.items():
    if v == "0":
        settings.append(("reduction " + s + " off", ["--sub-off", s], ["--sub-on", s]))
if scalars["primal_only"] == "1":
    settings.append(("primal_only", ["--primal-only", "1"], ["--primal-only", "0"]))
if scalars["merge_integers"] != "1":
    settings.append(("merge_integers " + scalars["merge_integers"],
                     ["--merge-integers", scalars["merge_integers"]], ["--merge-integers", "1"]))
if scalars["dual_integer_pivots"] == "0":
    settings.append(("switch no_dual_integer_pivots", ["--dual-integer-pivots", "0"],
                     ["--dual-integer-pivots", "1"]))

print("defaults:                                  ", run([]))
print("options of the failing run:                ", run(seed_options))
print("variant only (no drawn switch):            ", run(["--variant", seed]))
print("(a) defaults plus one setting of the failing run")
for name, on, _ in settings:
    print("  %-40s %s" % (name, run(on)))
print("(b) options of the failing run, one setting back at its default")
for name, _, back in settings:
    print("  %-40s %s" % ("without " + name, run(seed_options + back)))
print("(c) options of the failing run, one family toggled")
for f in families:
    edit = ["--on", f] if enabled[f] == "0" else ["--off", f]
    print("  %-40s %s" % (" ".join(edit), run(seed_options + edit)))
print("(d) defaults with the row rules off and one more family off")
for f in families:
    if f == "row_rules":
        continue
    print("  %-40s %s" % ("--off row_rules --off " + f, run(["--off", "row_rules", "--off", f])))
