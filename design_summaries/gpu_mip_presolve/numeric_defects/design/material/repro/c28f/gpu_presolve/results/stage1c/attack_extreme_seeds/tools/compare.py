# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the campaign verdicts of the wrong engines with the old and the new oracle."""

import sys

rows = {}
bad = []
for line in open(sys.argv[1]):
    w = line.split()
    if len(w) < 3 or w[2] != "ok":
        bad.append(line.strip())
        continue
    d = dict(zip(w[3::2], map(int, w[4::2])))
    rows.setdefault(w[0], {})[w[1]] = d
keys = ("oracle", "structure", "second", "sides", "accepted")
n = 0
diff, none_old, none_new, lost, crashed = [], [], [], [], []
oracle_only_old, oracle_only_new = [], []
for name, r in rows.items():
    if "old" not in r or "new" not in r:
        continue
    n += 1
    o, nw = r["old"], r["new"]
    vo = any(o[k] for k in keys)
    vn = any(nw[k] for k in keys)
    if o != nw:
        diff.append("%s oracle %d -> %d" % (name, o["oracle"], nw["oracle"]))
    if not vo:
        none_old.append(name)
    if not vn:
        none_new.append(name)
    if vo and not vn:
        lost.append(name)
    if o["oracle"] and not any(o[k] for k in keys[1:]):
        oracle_only_old.append("%s %d" % (name, o["oracle"]))
    if nw["oracle"] and not any(nw[k] for k in keys[1:]):
        oracle_only_new.append("%s %d" % (name, nw["oracle"]))
    if o.get("crashed") or nw.get("crashed"):
        crashed.append(name)
print("engines with both runs:", n, "| lines not understood:", bad)
print("oracle failures differ between the two oracles:", diff)
print("no campaign verdict with the old oracle:", none_old)
print("no campaign verdict with the new oracle:", none_new)
print("lost every campaign verdict with the new oracle:", lost)
print("the oracle is the only campaign verdict, old:", oracle_only_old)
print("the oracle is the only campaign verdict, new:", oracle_only_new)
print("a run ended with another exit code than 0 or 1:", crashed)
