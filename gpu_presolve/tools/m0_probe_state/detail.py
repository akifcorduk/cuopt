# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": per-instance figures of one run directory.

Usage: detail.py <out dir of run_modes.py> <what> [--base base] [--mode m]
                 [--names a,b] [--top N]

what:
  folds    slots that folds read per input nonzero, base (with the term
           updates of the base) against the mode, largest first and the named
           instances
  store    largest column store over the input nonzeros, largest first
  work     instances whose work differs between base and mode
  seconds  seconds of the named instances in base and mode, all passes
"""

import argparse
import json
import sys
from pathlib import Path


def load(root, mode):
    """Return {name: [report per pass]} of a mode."""
    reports = {}
    for pass_dir in sorted((Path(root) / mode).glob("pass*")):
        for path in sorted(pass_dir.glob("*.json")):
            with open(path) as f:
                reports.setdefault(path.stem, []).append(json.load(f))
    return reports


def main():
    """Print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("what", choices=["folds", "store", "work", "seconds"])
    parser.add_argument("--base", default="base")
    parser.add_argument("--mode", default="act_lazy")
    parser.add_argument("--names", default="")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    base = load(args.root, args.base)
    mode = load(args.root, args.mode)
    names = [n for n in args.names.split(",") if n]
    common = sorted(n for n in base if n in mode)
    if args.what == "folds":
        rows = []
        for n in common:
            b, m = base[n][0], mode[n][0]
            nnz = b["original"]["nnz"]
            rows.append(
                (
                    m["probe"]["fold_slots"] / nnz,
                    n,
                    nnz,
                    b["probe"]["fold_slots"],
                    b["probe"]["term_updates"],
                    m["probe"]["folds"],
                    m["probe"]["fold_slots"],
                    min(r["seconds"] for r in base[n]),
                    min(r["seconds"] for r in mode[n]),
                )
            )
        total_nnz = sum(r[2] for r in rows)
        print(
            "%d instances, input nonzeros %d; base: fold slots %d, term updates %d; "
            "%s: folds %d, fold slots %d (%.3f of the input nonzeros)"
            % (
                len(rows),
                total_nnz,
                sum(r[3] for r in rows),
                sum(r[4] for r in rows),
                args.mode,
                sum(r[5] for r in rows),
                sum(r[6] for r in rows),
                sum(r[6] for r in rows) / total_nnz,
            )
        )
        print(
            "%-28s %10s %12s %12s %10s %12s %7s %9s %9s"
            % (
                "instance",
                "nnz",
                "base slots",
                "base updates",
                "folds",
                "fold slots",
                "/nnz",
                "base s",
                "mode s",
            )
        )
        rows.sort(reverse=True)
        shown = rows[: args.top] + [
            r for r in rows[args.top :] if r[1] in names
        ]
        for r in shown:
            print(
                "%-28s %10d %12d %12d %10d %12d %7.2f %9.4f %9.4f"
                % (r[1], r[2], r[3], r[4], r[5], r[6], r[0], r[7], r[8])
            )
    elif args.what == "store":
        rows = []
        for n in sorted(base):
            b = base[n][0]
            nnz = b["original"]["nnz"]
            rows.append(
                (
                    b["probe"]["peak_csc_slots"] / max(1, nnz),
                    n,
                    nnz,
                    b["probe"]["peak_csc_slots"],
                    b["probe"]["moved_columns"],
                )
            )
        rows.sort(reverse=True)
        above = [r for r in rows if r[0] > 1.0]
        print(
            "%d instances; column store grew on %d; above 1.1 on %d, above 1.25 on %d, "
            "above 1.5 on %d"
            % (
                len(rows),
                len(above),
                sum(r[0] > 1.1 for r in rows),
                sum(r[0] > 1.25 for r in rows),
                sum(r[0] > 1.5 for r in rows),
            )
        )
        shown = rows[: args.top] + [
            r for r in rows[args.top :] if r[1] in names
        ]
        for r in shown:
            print(
                "%-28s nnz %10d peak slots %11d ratio %.3f moved columns %d"
                % (r[1], r[2], r[3], r[0], r[4])
            )
    elif args.what == "work":
        for n in common:
            b, m = base[n][0], mode[n][0]
            diff = [
                "%s %d -> %d"
                % (f, b["rules"][f]["work"], m["rules"][f]["work"])
                for f in b["rules"]
                if b["rules"][f]["work"] != m["rules"][f]["work"]
            ]
            if diff:
                print(
                    "%-28s hash %s: %s"
                    % (
                        n,
                        "equal" if b["hash"] == m["hash"] else "differs",
                        "; ".join(diff),
                    )
                )
    else:
        for n in names or common[: args.top]:
            print(
                "%-28s base %s  %s %s"
                % (
                    n,
                    " ".join("%.4f" % r["seconds"] for r in base[n]),
                    args.mode,
                    " ".join("%.4f" % r["seconds"] for r in mode[n]),
                )
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
