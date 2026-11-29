# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Put back the comments of the written test files that were added by hand.

Usage: restore_comments.py <tests dir>

tools/numeric/unit_tests.py --write writes tests/test_numeric_catalogue.cpp
from its table and knows nothing of the comment lines that the review of
milestone S0 and milestone M3 added to four tests by hand. Run this after
--write and after the clang-format hook (pre-commit run clang-format
--files ...). It stops when a place is not found exactly as often as
expected, and changes nothing where the comment is already there.
"""

import sys
from pathlib import Path

# file, text that the script writes, the same with the comment, occurrences
PLACES = [
    (
        "test_numeric_catalogue.cpp",
        "// Fails today: a postsolved point is off: row 0.005, bound 0, "
        "integer 0.\n"
        'GPRS_PENDING_TEST(numeric_B1_alias_both_orders_second, "M2", "B1")',
        "// Fails today: a postsolved point is off: row 0.005, bound 0, "
        "integer 0.\n"
        "// The status is not asked for: with the alias part of M2 the kept "
        "row is 5e-3 beyond its side\n"
        "// and the row rules say infeasible, which is M5's to change (the "
        "design, B1).\n"
        'GPRS_PENDING_TEST(numeric_B1_alias_both_orders_second, "M2", "B1")',
        1,
    ),
    (
        "test_numeric_catalogue.cpp",
        "  numeric::judged_t j                   = "
        "numeric::judge(model_B9_tiny_gap_seed_830892(), options);\n"
        '  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", '
        "GPRS_NUMERIC_AT);\n"
        "  numeric::expect_points(j, GPRS_NUMERIC_AT);\n}\n",
        "  numeric::judged_t j                   = "
        "numeric::judge(model_B9_tiny_gap_seed_830892(), options);\n"
        '  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", '
        "GPRS_NUMERIC_AT);\n"
        "  // The design asks for the points, not for the status (M5).\n"
        "  numeric::expect_points(j, GPRS_NUMERIC_AT);\n}\n",
        2,
    ),
    (
        "test_numeric_catalogue.cpp",
        "// points row 1.5e-07, bound 0.\nGPRS_TEST(numeric_B4_band_chain)",
        "// points row 1.5e-07, bound 0.\n"
        "// The optimum is not asked for: y >= 1.5e-7 is within the "
        "tolerance of y = 0, and the reading\n"
        "// with y = 0 has the optimum -2, which is what the engine gives. "
        "With the band of the\n"
        "// implied-bound test at the rounding of the bound "
        "(options_t::implied_band, milestone M3) y\n"
        "// is no free singleton column; the result is -2 with the row "
        "1.5e-7 off and no bound off:\n"
        "// within the tolerance, as band_chain5 is.\n"
        "GPRS_TEST(numeric_B4_band_chain)",
        1,
    ),
]


def main():
    """Restore the comments and return the exit code."""
    tests = Path(sys.argv[1])
    for name, written, wanted, count in PLACES:
        path = tests / name
        text = path.read_text()
        if text.count(wanted) == count:
            continue
        if text.count(written) != count:
            print(
                "%s: the place of a hand comment occurs %d times, not %d:\n%s"
                % (name, text.count(written), count, written)
            )
            return 1
        path.write_text(text.replace(written, wanted))
        print("%s: %d comment(s) restored" % (name, count))
    return 0


if __name__ == "__main__":
    sys.exit(main())
