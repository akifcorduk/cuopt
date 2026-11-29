# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The moved generator against the generator of the validity critique.

cmp_gen.py <new tools/numeric dir> <old campaign.py> <camp_<seed>.json of the round> <seed> <count> [wrong.tsv of the new run]
1. gen(): the old function text (cut out of the old file, no import of its modules) and the
   new one, the same random stream, draw by draw: the specs must be equal.
2. The models of the new models(seed, count, {}) against the specs that the round stored with
   every wrong result (camp_<seed>.json, any binary of the round): equal at the same index.
3. The wrong results of the engine in the round against the new wrong.tsv, index by index.
4. With knobs: a model in which no knob planted is the model without knobs.
"""

import json
import random
import sys

new_dir, old_file, camp, seed, count = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    int(sys.argv[4]),
    int(sys.argv[5]),
)
sys.path.insert(0, new_dir)
import campaign as NEW  # noqa: E402

src = open(old_file).read()
start = src.index("COEF = [")
end = src.index("def classify(why):")
ns = {}
exec("from fractions import Fraction as F\n" + src[start:end], ns)
old_gen = ns["gen"]

r1, r2 = random.Random(seed), random.Random(seed)
diff = 0
N = count + count // 5
for k in range(N):
    a = old_gen(r1)
    b, anchor = NEW.gen(r2)
    if a != b:
        diff += 1
        if diff < 3:
            print("DRAW", k, a, b)
print(
    "1. gen: %d draws of seed %d, %d differ; streams in the same state: %s"
    % (N, seed, diff, r1.random() == r2.random())
)
print(
    "   COEF equal:", ns["COEF"] == NEW.COEF, "DS equal:", ns["DS"] == NEW.DS
)

new_models = list(NEW.models(seed, count, {}))
old = json.load(open(camp))
print(
    "   round: seed",
    old["seed"],
    "count",
    old["count"],
    "tally of the engine",
    old["tally"]["engine"],
    "kinds",
    old["kinds"]["engine"],
)


def canon(spec):
    cols = [tuple(c) for c in spec["cols"]]
    rows = [
        (float(r[0]), float(r[1]), {int(j): a for j, a in r[2].items()})
        for r in spec["rows"]
    ]
    return cols, rows


bad = 0
for k, item in old["wrong"].items():
    if canon(item["spec"]) != canon(new_models[int(k)][0]):
        bad += 1
        if bad < 3:
            print("MODEL", k, item["spec"], new_models[int(k)][0])
print(
    "2. models stored by the round with a wrong result of any of its binaries: %d, of them %d differ from the new model of that index"
    % (len(old["wrong"]), bad)
)

if len(sys.argv) > 6:
    new_wrong = {}
    for line in open(sys.argv[6]).read().splitlines()[1:]:
        w = line.split("\t")
        new_wrong[int(w[0])] = (set(w[2].replace("+", ",").split(",")), w[3])
    old_wrong = {}
    for k, item in old["wrong"].items():
        r = item["results"].get("engine:default")
        if r:
            old_wrong[int(k)] = (set(r["kinds"]), r["status"])
    both = set(old_wrong) & set(new_wrong)
    d = [k for k in both if old_wrong[k] != new_wrong[k]]
    print(
        "3. wrong results of the engine: round %d, new %d, at the same index %d, kinds or status differ %d, only round %s, only new %s"
        % (
            len(old_wrong),
            len(new_wrong),
            len(both),
            len(d),
            sorted(set(old_wrong) - set(new_wrong))[:10],
            sorted(set(new_wrong) - set(old_wrong))[:10],
        )
    )
    for k in d[:5]:
        print("   ", k, old_wrong[k], new_wrong[k])

for knobs in ({"k1": 0.5}, {k: 0.25 for k in NEW.KNOBS}):
    same = planted = other = 0
    for (spec, m, base, pl), (spec0, m0, base0, pl0) in zip(
        NEW.models(seed, 2000, knobs), NEW.models(seed, 2000, {})
    ):
        if pl:
            planted += 1
        elif spec == spec0:
            same += 1
        else:
            other += 1
    print(
        "4. knobs %s: 2000 models, planted in %d, unplanted and equal to the model without knobs %d, unplanted and different %d"
        % (sorted(knobs), planted, same, other)
    )
