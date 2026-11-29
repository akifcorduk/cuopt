# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Table of the triage of the campaign failures (triage.sh output), one block per run.

  python3 -I summary.py <tag.triage.txt> ...

Per run: the failures by class; the engine class by kind and by the family after whose call
the stored model first has another exact outcome; the engine class by the options of the
seed (variant, the last digit of the seed: 0, 1, 2 are the default options).
"""

import collections
import re
import sys


def main():
    for path in sys.argv[1:]:
        classes = collections.Counter()
        kinds = collections.Counter()
        variants = collections.Counter()
        gen = collections.Counter()
        examples = {}
        n = 0
        for line in open(path):
            if "|" not in line:
                continue
            n += 1
            label, rest = [s.strip() for s in line.split("|", 1)]
            f = dict(re.findall(r"(\w+)=(\S+)", rest))
            cls = f.get("class", "?")
            classes[cls] += 1
            seed = label.split()[1]
            if cls == "engine":
                first = re.sub(r"@\d+", "", f.get("first", "-"))
                key = "%s first=%s status=%s" % (
                    f.get("kind"),
                    first,
                    f.get("status"),
                )
                kinds[key] += 1
                examples.setdefault(key, label)
                variants[seed[-1]] += 1
            elif cls == "generator":
                gen[
                    "%s status=%s last=%s"
                    % (f.get("kind"), f.get("status"), f.get("last"))
                ] += 1
        print("== %s: %d failures" % (path.split("/")[-1], n))
        print(
            "   classes: "
            + ", ".join("%s %d" % kv for kv in classes.most_common())
        )
        for key, count in kinds.most_common():
            print(
                "   engine %4d  %s   (e.g. %s)" % (count, key, examples[key])
            )
        if variants:
            print(
                "   engine by variant: "
                + ", ".join(
                    "%s: %d" % (v, variants[v]) for v in sorted(variants)
                )
            )
        for key, count in gen.most_common(6):
            print("   generator %4d  %s" % (count, key))


main()
