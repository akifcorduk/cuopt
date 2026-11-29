# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every model file under every value: what a value changes against the defaults.

  python3 models_matrix.py <attack_dump> <work dir> <models dir> [--more "<options>"]...
                           -- <value>...

For each .txt model of the directory: attack_dump at the defaults and with each value set
(--set), each result judged by exact_judge.py. Prints one line per model at the defaults and one
line per model and value whose result differs from the defaults (status, hash of the reduced
model, hash of the stack, the exact class, the verdict of the oracle, the side points), marked
WORSE when the value fails a check that the defaults pass:
  exact    class=engine with the value, class=ok at the defaults
  oracle   the oracle fails with the value and passes at the defaults (a model outside its
           class counts as passed), unless the exact class is ok/within_tolerance: the oracle
           reads a model whose sides cross by a part of the tolerance as infeasible, and a
           result that closes the crossing as wrong
  sides    side points fail with the value and none at the defaults, or by more
  structure  the structure check fails with the value and passes at the defaults
  point    the one point of a reduced model without columns postsolves to a point that
           violates a row or a bound of the model by more than 1e-6, in rational arithmetic,
           with the value and not at the defaults
--more "<options>": the whole matrix once more with these options of attack_dump on every run
(as "--off singleton_cols" or "--variant 9").
"""

import json
import os
import subprocess
import sys

dump, work, models = sys.argv[1], sys.argv[2], sys.argv[3]
rest = sys.argv[4:]
split = rest.index("--")
values = rest[split + 1 :]
more = [""] + [rest[k + 1] for k in range(split) if rest[k] == "--more"]
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(work, exist_ok=True)


def run(model, options, tag):
    trace = os.path.join(
        work, "%s.%s.jsonl" % (os.path.basename(model)[:-4], tag)
    )
    with open(trace, "w") as out:
        code = subprocess.run(
            [dump, "--model", model] + options, stdout=out
        ).returncode
    if code != 0:
        return None
    last = [json.loads(s) for s in open(trace) if s.startswith("{")][-1]
    judged = subprocess.run(
        [sys.executable, "-I", os.path.join(here, "exact_judge.py"), trace],
        capture_output=True,
        text=True,
    ).stdout.strip()
    fields = dict(f.split("=", 1) for f in judged.split() if "=" in f)
    oracle = last["oracle"]
    return {
        "status": last["result"],
        "hash": last["hash"],
        "stack": last["stack"],
        "class": fields.get("class", "?"),
        "kind": fields.get("kind", fields.get("why", "?")),
        "model": fields.get("model", "?"),
        "reduced": fields.get("reduced", "?"),
        "oracle_ok": oracle == "ok" or "outside the oracle class" in oracle,
        "oracle": oracle,
        "structure": last["structure"].strip(),
        "side_failed": last["side_failed"],
        "side_points": last["side_points"],
        "side_worst": last["side_worst"],
        "point": max(
            float(fields.get("point_row", 0)),
            float(fields.get("point_bound", 0)),
        ),
        "point_bad": "POINT_BEYOND_TOLERANCE" in judged,
    }


def text(r):
    return (
        "%s hash %s exact %s/%s model %s reduced %s oracle %s structure %s sides %d/%d worst %g "
        "empty point %g"
        % (
            r["status"],
            r["hash"][:8],
            r["class"],
            r["kind"],
            r["model"],
            r["reduced"],
            "ok" if r["oracle_ok"] else "FAIL(" + r["oracle"][:50] + ")",
            r["structure"].replace(" ", "+"),
            r["side_failed"],
            r["side_points"],
            r["side_worst"],
            r["point"],
        )
    )


worse_total = 0
for extra in more:
    if extra:
        print("==== every run with: %s" % extra)
    for name in sorted(os.listdir(models)):
        if not name.endswith(".txt"):
            continue
        model = os.path.join(models, name)
        tag = "x" + str(more.index(extra))
        base = run(model, extra.split(), tag + ".default")
        if base is None:
            print("%s: not read" % name)
            continue
        print("%s default: %s" % (name, text(base)))
        for value in values:
            r = run(model, extra.split() + ["--set", value], tag + "." + value)
            same = all(
                r[k] == base[k]
                for k in (
                    "status",
                    "hash",
                    "stack",
                    "class",
                    "kind",
                    "oracle_ok",
                    "side_failed",
                    "point_bad",
                )
            )
            if same:
                continue
            worse = []
            if r["class"] == "engine" and base["class"] != "engine":
                worse.append("exact")
            if (
                not r["oracle_ok"]
                and base["oracle_ok"]
                and r["kind"] != "within_tolerance"
            ):
                worse.append("oracle")
            if r["side_failed"] > 0 and (
                base["side_failed"] == 0
                or r["side_worst"] > base["side_worst"]
            ):
                worse.append("sides")
            if r["structure"] not in ("ok", "-") and base["structure"] in (
                "ok",
                "-",
            ):
                worse.append("structure")
            if r["point_bad"] and not base["point_bad"]:
                worse.append("point")
            worse_total += bool(worse)
            print(
                "  %s%s %s: %s"
                % (
                    "WORSE(" + ",".join(worse) + ") " if worse else "",
                    name,
                    value,
                    text(r),
                )
            )
print("results that a value makes worse: %d" % worse_total)
