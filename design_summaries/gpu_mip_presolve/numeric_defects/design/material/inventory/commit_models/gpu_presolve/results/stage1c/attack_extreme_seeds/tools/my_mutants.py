# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrong engines of the attack on the oracle's allowances (part 4 b, c).

  python3 -I my_mutants.py <engine src dir> <out dir>

Each is <out dir>/<name>/src, the engine sources with exact text replacements, as
check/make_mutants.py writes them. They are not added to make_mutants.py: they measure what
the oracle accepts and are no part of the check of the engine.
"""

import shutil
import sys
from pathlib import Path

EXPLICIT_BOUND = "    bound        = is_upper ? bound + slack : bound - slack;"
OFFSET = "  model.objective_offset = dd_value(st.objective_offset);"
FIX_OFFSET = (
    "  add_objective_offset(cost[col], value);\n}\n\nvoid state_t::remove_col"
)

MUTANTS = {
    # A bound of a continuous column moved outward by twice what the rule moves it by.
    "ax_bound_x2": [
        (
            "rules_propagation.cpp",
            EXPLICIT_BOUND,
            "    bound        = is_upper ? bound + 2. * slack : bound - 2. * slack;",
            1,
        )
    ],
    # ... by eight times that: beyond the four updates per term of slack_in_objective.
    "ax_bound_x8": [
        (
            "rules_propagation.cpp",
            EXPLICIT_BOUND,
            "    bound        = is_upper ? bound + 8. * slack : bound - 8. * slack;",
            1,
        )
    ],
    # ... by 64 times that.
    "ax_bound_x64": [
        (
            "rules_propagation.cpp",
            EXPLICIT_BOUND,
            "    bound        = is_upper ? bound + 64. * slack : bound - 64. * slack;",
            1,
        )
    ],
    # A bound moved outward by twice the cap of the rule, whatever the row holds:
    # 2 * activity_error_share * feasibility = 2e-7 in the units of the column.
    "ax_bound_cap2": [
        (
            "rules_propagation.cpp",
            EXPLICIT_BOUND,
            "    slack += 2. * c.tol.activity_error_share * c.tol.feasibility;\n"
            + EXPLICIT_BOUND,
            1,
        )
    ],
    # A bound moved inward by the cap of the rule: a restriction of the size that the
    # allowance takes for a relaxation (one-sidedness).
    "ax_bound_in": [
        (
            "rules_propagation.cpp",
            EXPLICIT_BOUND,
            "    slack = -c.tol.activity_error_share * c.tol.feasibility;\n"
            + EXPLICIT_BOUND,
            1,
        )
    ],
    # A bound moved inward by what the rule moves it outward by: the mirror image of the
    # engine, a restriction of the size of the relaxation that the allowance is made for.
    "ax_bound_mirror": [
        (
            "rules_propagation.cpp",
            EXPLICIT_BOUND,
            "    bound        = is_upper ? bound - slack : bound + slack;",
            1,
        )
    ],
    # The offset of the reduced model one double above the sum it stands for.
    "ax_offset_ulp": [
        (
            "state_storage.cpp",
            OFFSET,
            "  model.objective_offset = std::nextafter(dd_value(st.objective_offset), inf);",
            2,
        )
    ],
    # ... one double below it.
    "ax_offset_ulp_down": [
        (
            "state_storage.cpp",
            OFFSET,
            "  model.objective_offset = std::nextafter(dd_value(st.objective_offset), -inf);",
            2,
        )
    ],
    # A cost of 1e-8 lost: every column with a cost that is fixed adds 1e-8 to the offset.
    "ax_cost_1e8_up": [
        (
            "state_ops.cpp",
            FIX_OFFSET,
            "  add_objective_offset(cost[col], value);\n"
            "  if (cost[col] != 0.) { add_objective_offset(1e-8, 1.); }\n"
            "}\n\nvoid state_t::remove_col",
            1,
        )
    ],
    # ... takes 1e-8 from it: the direction that the allowance for the optimum is open in.
    "ax_cost_1e8_down": [
        (
            "state_ops.cpp",
            FIX_OFFSET,
            "  add_objective_offset(cost[col], value);\n"
            "  if (cost[col] != 0.) { add_objective_offset(-1e-8, 1.); }\n"
            "}\n\nvoid state_t::remove_col",
            1,
        )
    ],
}


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    for name, edits in MUTANTS.items():
        if len(sys.argv) > 3 and name not in sys.argv[3:]:
            continue
        target = out / name / "src"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src, target)
        for file, old, new, count in edits:
            text = (target / file).read_text()
            if text.count(old) != count:
                raise SystemExit(
                    "%s: the text occurs %d times in %s, want %d"
                    % (name, text.count(old), file, count)
                )
            (target / file).write_text(text.replace(old, new))
        print("%s: %s" % (name, target))


main()
