# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hand repairs of single defects in scratch copies of the engine: which pending tests turn green.

hand_repair.py <tree (gpu_presolve dir)> <release build dir> <work dir> <reference output of gprs_tests> [name ...]
Per repair: a copy of include/, src/, tests/, check/ with text replacements (each found exactly
once) or a patch file, the changed sources and their includers compiled (flags of
build_host_local.sh, release), linked with the other objects of the build, all tests run.
Prints the pending tests that now pass ("pending test passes: enable it"), and the tests that
passed before and fail now (a hand repair is crude: it may break tests of the old behaviour).
"""

import os
import re
import shutil
import subprocess
import sys

tree, build, work, reference = sys.argv[1:5]
names = sys.argv[5:]
MATERIAL = (
    "/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/design_summaries/gpu_mip_presolve/"
    "numeric_defects/design/material"
)

REPAIRS = {
    # M3, F10: the band of the implied-bound test is the bound's own rounding.
    "m3_band": {
        "edits": [
            (
                "src/implied.hpp",
                "  return 2. * (bound_rounding(bound) + tol.activity_error_share * tol.feasibility);",
                "  (void)tol;\n  return 2. * bound_rounding(bound);",
            )
        ],
    },
    # M1, F3 without the account: the integer bound of a singleton row is rounded with a slack
    # in the units of the row, min(feas, feas / |a|), and the row stays when 4 rounding units
    # of its term are more than a tenth of the tolerance.
    "m1_singleton": {
        "edits": [
            (
                "src/rules_rows.cpp",
                "  if (st.is_integer(col)) {\n"
                "    if (std::isfinite(lower)) { lower -= bound_rounding_units * rounding_unit * std::fabs(lower); }\n"
                "    if (std::isfinite(upper)) { upper += bound_rounding_units * rounding_unit * std::fabs(upper); }\n"
                "  }\n",
                "  if (st.is_integer(col)) {\n"
                "    double row_slack = std::min(c.tol.feasibility, c.tol.feasibility / std::fabs(a));\n"
                "    for (double* b : {&lower, &upper}) {\n"
                "      if (!std::isfinite(*b)) { continue; }\n"
                "      double own = bound_rounding_units * rounding_unit * std::fabs(*b);\n"
                "      if (std::fabs(a) * own > 0.1 * c.tol.feasibility) { return rule_outcome_t::ok; }\n"
                "      *b = b == &lower ? std::ceil(*b - own - row_slack) : std::floor(*b + own + row_slack);\n"
                "    }\n"
                "  }\n",
            )
        ],
    },
    # M6 (D2): the band of the undo of an integer forcing column holds the residue of the
    # saved side (here a flat 1e-9 in the units of the column).
    "m6_forcing_undo": {
        "edits": [
            (
                "src/postsolve.cpp",
                "      value = from_above ? std::floor(value + rounding) : std::ceil(value - rounding);",
                "      value = from_above ? std::floor(value + rounding + 1e-9) : std::ceil(value - rounding - 1e-9);",
            )
        ],
    },
    # M4 (B6): simple probing takes no row with a gap beyond the error bound of its activity
    # (what the row account does to a row that the parallel rows have closed).
    "m4_probing_gap": {
        "edits": [
            (
                "src/rules_simple_probing.cpp",
                "  if (!forcing(c.tol, at_min, g.low, g.low_error, true) ||\n"
                "      !forcing(c.tol, at_max, -g.high, g.high_error, false)) {",
                "  if (std::fabs(g.low) > g.low_error || std::fabs(g.high) > g.high_error ||\n"
                "      !forcing(c.tol, at_min, g.low, g.low_error, true) ||\n"
                "      !forcing(c.tol, at_max, -g.high, g.high_error, false)) {",
            )
        ],
        # a test of the old behaviour of probing reads a record that is no longer there
        "filter": "numeric_",
    },
    # M2, F6: the transfer of bounds through an alias verified by the undo formula: the patch
    # of the synthesis step (material/synthesis/f6_alias_apply.diff), switched on by GPRS_SYN=3.
    "m2_transfer": {
        "patch": MATERIAL + "/synthesis/f6_alias_apply.diff",
        "target": "src/alias_apply.hpp",
        "env": {"GPRS_SYN": "3"},
    },
}

flags = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-ffp-contract=off"]


def includes(path):
    return set(re.findall(r'#include "([^"]+)"', open(path).read()))


def status(lines):
    out = {}
    for ln in lines:
        w = ln.split()
        if w and w[0] in ("pass", "FAIL", "pending"):
            out[w[1]] = w[0]
    return out


ref = status(open(reference).read().splitlines())
for name in names or REPAIRS:
    rep = REPAIRS[name]
    root = os.path.join(work, name)
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "obj"))
    for d in ("include", "src", "tests", "check"):
        shutil.copytree(os.path.join(tree, d), os.path.join(root, d))
    changed = set()
    for path, old, new in rep.get("edits", []):
        full = os.path.join(root, path)
        text = open(full).read()
        if text.count(old) != 1:
            sys.exit(
                "%s: the text of %s is found %d times"
                % (name, path, text.count(old))
            )
        open(full, "w").write(text.replace(old, new))
        changed.add(os.path.basename(path))
    if "patch" in rep:
        # the diff of the round names its own directories: the file is given
        target = os.path.join(root, rep["target"])
        r = subprocess.run(
            ["patch", target, "-i", rep["patch"]],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            sys.exit(
                "%s: the patch does not apply: %s" % (name, r.stdout[-500:])
            )
        changed.add(os.path.basename(target))
    src = os.path.join(root, "src")
    direct = {
        f: includes(os.path.join(src, f))
        for f in os.listdir(src)
        if f.endswith((".hpp", ".cpp"))
    }

    def reach(f, seen=None):
        seen = seen if seen is not None else set()
        for h in direct.get(f, ()):
            if h in direct and h not in seen:
                seen.add(h)
                reach(h, seen)
        return seen

    todo = []
    for f in sorted(direct):
        if f.endswith(".cpp") and (f in changed or (reach(f) & changed)):
            todo.append(("src", f))
    for f in sorted(os.listdir(os.path.join(root, "tests"))):
        if not f.endswith(".cpp"):
            continue
        inc = includes(os.path.join(root, "tests", f))
        hdrs = set()
        for i in inc:
            if "src/" in i:
                h = i.split("src/")[-1]
                hdrs.add(h)
                hdrs |= reach(h)
        if hdrs & changed:
            todo.append(("tests", f))
    procs = []
    for d, f in todo:
        cmd = (
            ["c++"]
            + flags
            + [
                "-I" + os.path.join(root, "include"),
                "-c",
                os.path.join(root, d, f),
                "-o",
                os.path.join(root, "obj", "%s_%s.o" % (d, f[:-4])),
            ]
        )
        procs.append(subprocess.Popen(cmd))
        if len(procs) >= 2:
            if any(p.wait() != 0 for p in procs):
                sys.exit(name + ": does not compile")
            procs = []
    if any(p.wait() != 0 for p in procs):
        sys.exit(name + ": does not compile")
    mine = set("%s_%s.o" % (d, f[:-4]) for d, f in todo)
    objs = []
    for f in sorted(os.listdir(os.path.join(build, "obj"))):
        if f.startswith(("src_", "tests_")):
            objs.append(
                os.path.join(root, "obj", f)
                if f in mine
                else os.path.join(build, "obj", f)
            )
    exe = os.path.join(root, "gprs_tests")
    if subprocess.run(["c++"] + flags + objs + ["-o", exe]).returncode != 0:
        sys.exit(name + ": does not link")
    env = dict(os.environ)
    env.update(rep.get("env", {}))
    t = subprocess.run(
        [exe] + ([rep["filter"]] if "filter" in rep else []),
        capture_output=True,
        text=True,
        env=env,
    )
    open(os.path.join(root, "tests.txt"), "w").write(t.stdout)
    open(os.path.join(root, "tests.err"), "w").write(t.stderr)
    now = status(t.stdout.splitlines())
    green = sorted(
        k for k, v in now.items() if v == "FAIL" and ref.get(k) == "pending"
    )
    broken = sorted(
        k for k, v in now.items() if v == "FAIL" and ref.get(k) == "pass"
    )
    last = t.stdout.splitlines()[-1] if t.stdout else "no output"
    print(
        "== %s (recompiled %s%s): %s"
        % (
            name,
            " ".join("%s/%s" % x for x in todo),
            "; only the tests named " + rep["filter"]
            if "filter" in rep
            else "",
            last,
        )
    )
    print(
        "   pending tests that pass with the repair (%d): %s"
        % (len(green), " ".join(green))
    )
    print(
        "   tests that passed and fail with the repair (%d): %s"
        % (
            len(broken),
            " ".join(broken[:12]) + (" ..." if len(broken) > 12 else ""),
        )
    )
    reason = [
        ln.strip() for ln in t.stderr.splitlines() if "pending test" in ln
    ]
    kinds = {}
    for ln in reason:
        k = ln.split(" (")[0]
        kinds[k] = kinds.get(k, 0) + 1
    print("   messages: %s" % kinds)
    sys.stdout.flush()
