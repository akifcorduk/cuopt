# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The files of gprs_fuzz with the pinned band against those of the merged engine.

Usage: fuzz_pin_compare.py <out dir of fuzz_hold.sh> <flag set> [...]

Per flag set, the part files of the side pin (the tree with
--pin implied_band_rounding) against those of the side merged (the merged
engine of 15ae1c320 as it is, on the same seeds), byte for byte.
gprs_fuzz itself writes two marks of a pinned value into its output, which
the run of the merged engine cannot have: the words
" switches implied_band_rounding" in a line that reports a failure, and
one line "switches models ..." in the totals of a part. They are taken out
of the pin's file before the comparison, and counted. The files of the
two sides as they are written are compared as well.
The exit code is 1 when a part differs after that, or is missing.
"""

import glob
import hashlib
import os
import sys

MARK = b" switches implied_band_rounding"
TOTALS = b"switches models "


def main():
    """Print the comparison and return the exit code."""
    out = sys.argv[1]
    bad = 0
    for name in sys.argv[2:]:
        merged = sorted(
            glob.glob(os.path.join(out, "merged_" + name, "part.*.txt"))
        )
        print(
            "== %s: %d part files of the merged engine" % (name, len(merged))
        )
        if not merged:
            bad += 1
        set_marks = set_lines = set_listed = set_equal = 0
        for path in merged:
            other = os.path.join(out, "pin_" + name, os.path.basename(path))
            if not os.path.exists(other):
                print("  %s: no file of the pin" % os.path.basename(path))
                bad += 1
                continue
            a = open(path, "rb").read()
            raw = open(other, "rb").read()
            marks = lines = 0
            kept = []
            for line in raw.splitlines(keepends=True):
                if line.startswith(TOTALS):
                    lines += 1
                    continue
                marks += line.count(MARK)
                kept.append(line.replace(MARK, b""))
            b = b"".join(kept)
            equal = a == b
            bad += not equal
            print(
                "  %s: merged %d bytes, %d lines, sha256 %s; pin as written "
                "%d bytes (%s); pin without its marks (%d marks in failure "
                "lines, %d totals line) %d bytes, sha256 %s: %s"
                % (
                    os.path.basename(path),
                    len(a),
                    a.count(b"\n"),
                    hashlib.sha256(a).hexdigest()[:16],
                    len(raw),
                    "equal" if raw == a else "differs",
                    marks,
                    lines,
                    len(b),
                    hashlib.sha256(b).hexdigest()[:16],
                    "EQUAL byte for byte" if equal else "DIFFERS",
                )
            )
            listed = sum(1 for x in a.splitlines() if x.startswith(b"LIST "))
            models = [x for x in a.splitlines() if x.startswith(b"models ")]
            print(
                "      %d failure lines (LIST); %s"
                % (listed, models[0].decode()[:70] if models else "no totals")
            )
            set_marks += marks
            set_lines += lines
            set_listed += listed
            set_equal += equal
        print(
            "  %s: %d of %d parts equal byte for byte; %d failure lines "
            "(LIST) of the merged engine; marks taken out of the pin's files: "
            "%d in failure lines, %d totals lines"
            % (name, set_equal, len(merged), set_listed, set_marks, set_lines)
        )
    print("parts that differ or are missing: %d" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
