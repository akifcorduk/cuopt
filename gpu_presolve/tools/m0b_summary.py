# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The main tables of the timing run of the batch engine, in one short file.

Reads time_<set>_instances.csv of tools/m0b_tables.py and writes
summary_tables.txt: per set and size class the summed smallest seconds of
every side and the ratios, and the instances above a limit by name.

    m0b_summary.py <dir with the tables>
"""

import csv
import os
import sys

SETS = [
    ("bench240", "the 240"),
    ("dev31", "the 31"),
    ("large9", "the nine"),
    ("bench240m", "the 240, second series"),
    ("dev31m", "the 31, second series"),
    ("large9m", "the nine, second series"),
]
CLASSES = [
    "below 5e4",
    "5e4 to 1e5",
    "1e5 to 2e5",
    "2e5 to 1e6",
    "1e6 to 1e7",
    "from 1e7",
]
ENGINE = ["P", "O", "B", "T", "B7", "F232", "F15", "F224"]
HIGHS = ["H1", "HA"]
RATIOS = [
    ("B", "P"),
    ("B", "O"),
    ("O", "P"),
    ("T", "P"),
    ("B7", "P"),
    ("F232", "P"),
    ("F232", "O"),
    ("B7", "F232"),
    ("F15", "O"),
    ("F224", "O"),
    ("P", "H1"),
    ("B", "H1"),
    ("T", "H1"),
    ("P", "HA"),
    ("B", "HA"),
    ("T", "HA"),
]


def value(row, side):
    """Return the seconds of a side of an instance, or None."""
    key = side + ("_core" if side in HIGHS else "_total")
    text = row.get(key, "")
    return float(text) if text else None


def main():
    """Write the file."""
    root = sys.argv[1]
    lines = [
        "Summed smallest seconds per set and size class, node ipp2-0041, alternating passes, one "
        "process at a time (tools/m0b_time.py). P = aa757b81f, O = 6c685e571 with GPRS_PROBE "
        "unset, B = the same build with GPRS_PROBE=239, T = 1913c9b88, B7 = aec7746f6 with "
        "GPRS_BATCH=7, F232, F15, F224 = 6c685e571 with GPRS_PROBE=232, 15, 224; H1 = HiGHS "
        "Stage 1 reference, HA = HiGHS with all its cheap rules (core seconds).",
    ]
    for set_name, label in SETS:
        path = os.path.join(root, "time_%s_instances.csv" % set_name)
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        sides = [s for s in ENGINE + HIGHS if all(value(r, s) is not None for r in rows)]
        passes = {
            s: sorted({r[s + "_passes"] for r in rows}) for s in sides
        }
        lines.append("")
        lines.append(
            "%s (%d instances; passes: %s)"
            % (
                label,
                len(rows),
                ", ".join("%s %s" % (s, "-".join(passes[s])) for s in sides),
            )
        )
        lines.append(
            "  %-11s %4s" % ("class", "n") + "".join("%9s" % s for s in sides)
        )
        groups = [(c, [r for r in rows if r["class"] == c]) for c in CLASSES]
        groups = [g for g in groups if g[1]]
        groups.append(("all", rows))
        large = [r for r in rows if int(r["nnz"]) >= 1e6]
        if large and len(large) != len(rows):
            groups.append(("from 1e6", large))
        sums = {}
        for name, members in groups:
            sums[name] = {s: sum(value(r, s) for r in members) for s in sides}
            lines.append(
                "  %-11s %4d" % (name, len(members))
                + "".join("%9.3f" % sums[name][s] for s in sides)
            )
        pairs = [(a, b) for a, b in RATIOS if a in sides and b in sides]
        lines.append(
            "  %-11s %4s" % ("ratios", "")
            + "".join("%8s" % ("%s/%s" % p) for p in pairs)
        )
        for name, _ in groups:
            lines.append(
                "  %-11s %4s" % (name, "")
                + "".join(
                    "%8.3f" % (sums[name][a] / sums[name][b]) for a, b in pairs
                )
            )
        # Instances above a limit.
        for a, b, floor, limits in (
            ("B", "P", 0.010, (1.10, 1.25, 1.5, 2.0)),
            ("B", "O", 0.010, (1.10, 1.25, 1.5, 2.0)),
            ("T", "P", 0.010, (1.10, 1.25, 1.5, 2.0)),
        ):
            if a not in sides or b not in sides:
                continue
            timed = [r for r in rows if value(r, b) >= floor]
            ratios = sorted(
                ((value(r, a) / value(r, b), r["instance"]) for r in timed), reverse=True
            )
            lines.append(
                "  %s/%s on the %d instances of at least 10 ms in %s: %s; the ten largest: %s"
                % (
                    a,
                    b,
                    len(timed),
                    b,
                    ", ".join(
                        "above %.2f: %d" % (limit, sum(1 for x, _ in ratios if x > limit))
                        for limit in limits
                    ),
                    ", ".join("%s %.2f" % (n, x) for x, n in ratios[:10]),
                )
            )
        for h in HIGHS:
            if h not in sides:
                continue
            for s in ("P", "B", "T"):
                if s not in sides:
                    continue
                big = sorted(
                    (
                        (value(r, s) / value(r, h), r["instance"])
                        for r in rows
                        if int(r["nnz"]) >= 1e6
                    ),
                    reverse=True,
                )
                slow = [(x, n) for x, n in big if x >= 1.0]
                text = "  %s against %s" % (s, h)
                if big:
                    text += ", from 1e6 nonzeros (%d): largest %.3f (%s), not faster on %d%s" % (
                        len(big),
                        big[0][0],
                        big[0][1],
                        len(slow),
                        " (%s)" % ", ".join("%s %.2f" % (n, x) for x, n in slow) if slow else "",
                    )
                small = [r for r in rows if int(r["nnz"]) < 1e6]
                if small and h == "H1":
                    over = sorted(
                        (
                            (
                                value(r, s) / (1.2 * value(r, h) + 0.02),
                                value(r, s),
                                value(r, h),
                                r["instance"],
                            )
                            for r in small
                        ),
                        reverse=True,
                    )
                    above = [x for x in over if x[0] > 1.0]
                    text += "; below 1e6 (%d): above 1.2 t(H1) + 0.02 s on %d%s" % (
                        len(small),
                        len(above),
                        " (%s)"
                        % ", ".join(
                            "%s %.4f s against %.4f s, %.2f of the allowance" % (n, e, hh, x)
                            for x, e, hh, n in above
                        )
                        if above
                        else "",
                    )
                elif small:
                    slow = sorted(
                        (
                            (value(r, s) / value(r, h), r["instance"])
                            for r in small
                            if value(r, s) >= value(r, h)
                        ),
                        reverse=True,
                    )
                    text += "; below 1e6 (%d): not faster on %d%s" % (
                        len(small),
                        len(slow),
                        " (%s)" % ", ".join("%s %.2f" % (n, x) for x, n in slow) if slow else "",
                    )
                lines.append(text)
        if set_name.startswith("large9"):
            lines.append("  per instance:")
            lines.append(
                "  %-22s %10s" % ("instance", "nnz") + "".join("%9s" % s for s in sides)
            )
            for r in rows:
                lines.append(
                    "  %-22s %10s" % (r["instance"], r["nnz"])
                    + "".join("%9.3f" % value(r, s) for s in sides)
                )
            for h in ("HS", "HSL"):
                have = [r for r in rows if r.get(h + "_core")]
                for r in have:
                    lines.append(
                        "  %s %s: core %.1f s, read %.1f s, reached its limit: %s; P %.3f, B %.3f, "
                        "T %.3f"
                        % (
                            h,
                            r["instance"],
                            float(r[h + "_core"]),
                            float(r[h + "_read"]),
                            "yes" if r[h + "_limit"] == "1" else "no",
                            value(r, "P") or 0.0,
                            value(r, "B") or 0.0,
                            value(r, "T") or 0.0,
                        )
                    )
    with open(os.path.join(root, "summary_tables.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
