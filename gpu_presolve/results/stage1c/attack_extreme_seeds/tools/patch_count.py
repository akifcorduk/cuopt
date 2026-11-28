# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A copy of the engine that counts what the skew limit of the parallel rows stops (part 2 c).

  python3 -I patch_count.py <gpu_presolve root> <out dir>

Writes <out dir>/rules_parallel_rows.cpp, gprs_fuzz.cpp and gprs_presolve.cpp: the sources of
the root with counters (gprs::attack_counts) and one line "attack_counts ..." at the end of the
two tools. Nothing else differs from the engine. The counters, in the order of the line:
  merge_identical     pairs without singleton columns with identical cores that reach merge()
  merge_near          such pairs with cores that are no exact multiples and pass the drift limit
  merge_drift         such pairs that the drift limit stops
  m_le4 m_le64 m_le4000 m_above   merge_near by the skew of the pair in rounding units
  merge_made          merges made
  merge_made_near     of them, with cores that are no exact multiples (drift > 0)
  merge_skew_stop     pairs that the skew limit alone stops (the kept row would not stay)
  sub_near            subtractions tested with cores that are no exact multiples
  s_le4 s_le64 s_le4000 s_above   sub_near by the skew in rounding units
  sub_skew_stop       subtractions that the skew limit stops
  sub_made            subtractions made
  sub_made_near       of them, with cores that are no exact multiples

On the project branch the subtraction of an equation does not read the skew (de07247da, which
gave it the limit, is not taken): the tool then counts sub_near and its four classes before
the drift test, and sub_skew_stop stays 0. A tree that has the limit of the subtraction is
patched as before, so the counts of part2/count/counts.txt (engine of 6cfddea0e) can be redone.
"""

import sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

NAMES = (
    "merge_identical merge_near merge_drift m_le4 m_le64 m_le4000 m_above merge_made "
    "merge_made_near merge_skew_stop sub_near s_le4 s_le64 s_le4000 s_above sub_skew_stop "
    "sub_made sub_made_near"
).split()
INDEX = {name: k for k, name in enumerate(NAMES)}


def count(name):
    return "++attack_counts[%d];" % INDEX[name]


def edit(text, old, new, n=1):
    if text.count(old) != n:
        raise SystemExit(
            "patch_count: %d matches of %r" % (text.count(old), old)
        )
    return text.replace(old, new)


t = (root / "src" / "rules_parallel_rows.cpp").read_text()
t = edit(
    t,
    "namespace gprs {\n\nnamespace {\n\nconstexpr rule_outcome_t ok ",
    "namespace gprs {\n\nlong long attack_counts[%d] = {};\n\nnamespace {\n\n"
    "inline void attack_bucket(double skew, int first)\n{\n"
    "  double units = skew / rounding_unit;\n"
    "  ++attack_counts[first + (units <= 4. ? 0 : units <= 64. ? 1 : units <= 4000. ? 2 : 3)];\n"
    "}\n\nconstexpr rule_outcome_t ok " % len(NAMES),
)
t = edit(
    t,
    "          if (!(drift <= opt.parallel_drift_share * tol.feasibility)) {\n"
    "            result.limited = true;\n"
    "            return false;\n"
    "          }\n"
    "        }\n"
    "        carried_t after;\n",
    "          if (!(drift <= opt.parallel_drift_share * tol.feasibility)) {\n"
    "            %s\n"
    "            result.limited = true;\n"
    "            return false;\n"
    "          }\n"
    "          %s\n"
    "          attack_bucket(skew, %d);\n"
    "        } else {\n"
    "          %s\n"
    "        }\n"
    "        carried_t after;\n"
    % (
        count("merge_drift"),
        count("merge_near"),
        INDEX["m_le4"],
        count("merge_identical"),
    ),
)
t = edit(
    t,
    "  if (changes && (skewed || (!unequal_sides && std::fabs(scale - 1.) > tol.zero))) {\n",
    "  if (changes && (skewed || (!unequal_sides && std::fabs(scale - 1.) > tol.zero))) {\n"
    "    if (!(!unequal_sides && std::fabs(scale - 1.) > tol.zero)) { %s }\n"
    % count("merge_skew_stop"),
)
t = edit(
    t,
    "  ps.push_parallel_row(removed.row, kept.row, ratio);\n",
    "  ps.push_parallel_row(removed.row, kept.row, ratio);\n"
    "  %s\n  if (drift > 0.) { %s }\n"
    % (count("merge_made"), count("merge_made_near")),
)
LIMIT = "    if (skew > skew_limit) { return left; }\n"
DRIFT = "    if (!(drift <= drift_limit)) { return subtraction_t::left_to_the_bounds; }\n"
if LIMIT in t:
    t = edit(
        t,
        LIMIT,
        "    %s\n    attack_bucket(skew, %d);\n"
        "    if (skew > skew_limit) {\n      %s\n      return left;\n    }\n"
        % (count("sub_near"), INDEX["s_le4"], count("sub_skew_stop")),
    )
else:
    t = edit(
        t,
        DRIFT,
        "    %s\n    attack_bucket(skew, %d);\n"
        % (count("sub_near"), INDEX["s_le4"])
        + DRIFT,
    )
t = edit(
    t,
    "  ps.push_row_addition(target.row, equation.row, factor);\n",
    "  ps.push_row_addition(target.row, equation.row, factor);\n"
    "  %s\n  if (!cores.identical) { %s }\n"
    % (count("sub_made"), count("sub_made_near")),
)
(out / "rules_parallel_rows.cpp").write_text(t)

PRINT = (
    '  std::printf("attack_counts");\n'
    "  for (int k = 0; k < %d; ++k) {\n"
    '    std::printf(" %%lld", gprs::attack_counts[k]);\n'
    "  }\n"
    '  std::printf("\\n");\n' % len(NAMES)
)
DECL = "namespace gprs {\nextern long long attack_counts[%d];\n}\n\n" % len(
    NAMES
)

t = (root / "tools" / "gprs_fuzz.cpp").read_text()
t = edit(t, "using namespace gprs;\n", DECL + "using namespace gprs;\n")
t = edit(
    t,
    "  return failures != 0 || s_fail != 0 ||",
    PRINT + "  return failures != 0 || s_fail != 0 ||",
)
(out / "gprs_fuzz.cpp").write_text(t)

t = (root / "tools" / "gprs_presolve.cpp").read_text()
t = t.replace("namespace {\n", DECL + "namespace {\n", 1)
# The call of the tool of the project branch (it reports the options and --left), or the one
# of the tool before.
REPORT = "  write_report(stdout, path, model, options, result, left ? &again : nullptr);\n"
if REPORT not in t:
    REPORT = "  write_report(stdout, path, model, result);\n"
t = edit(t, REPORT, REPORT + PRINT)
(out / "gprs_presolve.cpp").write_text(t)
print(" ".join(NAMES))
