# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A copy of the engine that counts the candidates of the repair that the triage names (part 4 e).

  python3 -I patch_cand.py <gpu_presolve root> <out dir>

The repair: in candidate_of_finite_rest (src/implied.hpp) the error bound of the rest of a row
counts the column's own term, which the candidate takes out; summing the rest again when the
own term is the largest of the activity gives an error bound without it. This copy changes no
result. It writes <out dir>/src (all engine sources, implied.hpp with counters) and
<out dir>/gprs_presolve.cpp and gprs_fuzz.cpp, which print one line "attack_cand ..." :
  candidates          candidates with a finite rest whose own term is in the activity
  entries             live slots of their rows (what one pass over each row would cost)
  own_largest         of the candidates: the own term is the largest that the activity held
  own_largest_entries slots of the rows of those
  moves               of own_largest: the error bound over |a| is above the rounding of the
                      bound (four rounding units of it), so a fresh sum would change the bound
  moves_entries       slots of the rows of those
  moves_continuous    of moves: the column is continuous (only those are moved outward)
  moves_continuous_entries
  guarded             of own_largest: the guard drops the candidate (error bound above
                      activity_error_share * feasibility * |a|)
  path                of own_largest: the error bound over |a| is above the rounding of the
                      bound and above tol.zero * tol.feasibility, the size below which the
                      engine takes an error bound to decide nothing (refresh_activity): the
                      candidates for which a fresh sum of the rest would be worth its pass
  path_entries        slots of the rows of those
  path_continuous     of path: the column is continuous
  path_continuous_entries
"""

import shutil
import sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
NAMES = (
    "candidates entries own_largest own_largest_entries moves moves_entries moves_continuous "
    "moves_continuous_entries guarded path path_entries path_continuous path_continuous_entries"
).split()


def edit(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(
            "patch_cand: %d matches of %r" % (text.count(old), old)
        )
    return text.replace(old, new)


if (out / "src").exists():
    shutil.rmtree(out / "src")
shutil.copytree(root / "src", out / "src")
p = out / "src" / "implied.hpp"
t = p.read_text()
t = edit(
    t,
    "namespace gprs {\n\n// A candidate is rounded twice",
    "namespace gprs {\n\ninline long long attack_cand[%d] = {};\n\n// A candidate is rounded twice"
    % len(NAMES),
)
t = edit(
    t,
    "    dd_sub_product(k.rest, k.a, own);\n    ++updates;\n  }\n"
    "  k.error = activity_error(updates, act.max_term[row]);\n"
    "  if (k.error > tol.activity_error_share * tol.feasibility * std::fabs(k.a)) {\n",
    "    dd_sub_product(k.rest, k.a, own);\n    ++updates;\n"
    "    long long used = st.csr.used[row];\n"
    "    ++attack_cand[0];\n    attack_cand[1] += used;\n"
    "    double own_term = std::fabs(k.a * own);\n"
    "    double error    = activity_error(updates, act.max_term[row]);\n"
    "    if (own_term > 0. && own_term >= act.max_term[row]) {\n"
    "      ++attack_cand[2];\n      attack_cand[3] += used;\n"
    "      double bound = dd_residual(k.side, k.rest) / k.a;\n"
    "      if (error / std::fabs(k.a) > bound_rounding(bound)) {\n"
    "        ++attack_cand[4];\n        attack_cand[5] += used;\n"
    "        if (!st.is_integer(col)) {\n"
    "          ++attack_cand[6];\n          attack_cand[7] += used;\n        }\n"
    "      }\n"
    "      if (error > tol.activity_error_share * tol.feasibility * std::fabs(k.a)) {\n"
    "        ++attack_cand[8];\n      }\n"
    "      if (error / std::fabs(k.a) > bound_rounding(bound) &&\n"
    "          error / std::fabs(k.a) > tol.zero * tol.feasibility) {\n"
    "        ++attack_cand[9];\n        attack_cand[10] += used;\n"
    "        if (!st.is_integer(col)) {\n"
    "          ++attack_cand[11];\n          attack_cand[12] += used;\n        }\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  k.error = activity_error(updates, act.max_term[row]);\n"
    "  if (k.error > tol.activity_error_share * tol.feasibility * std::fabs(k.a)) {\n",
)
p.write_text(t)

PRINT = (
    '  std::printf("attack_cand");\n'
    "  for (int k = 0; k < %d; ++k) {\n"
    '    std::printf(" %%lld", gprs::attack_cand[k]);\n'
    "  }\n"
    '  std::printf("\\n");\n' % len(NAMES)
)
INCLUDE = '#include "implied.hpp"\n'

t = (root / "tools" / "gprs_presolve.cpp").read_text()
t = t.replace("namespace {\n", INCLUDE + "\nnamespace {\n", 1)
t = edit(
    t,
    "  write_report(stdout, path, model, result);\n",
    "  write_report(stdout, path, model, result);\n" + PRINT,
)
(out / "gprs_presolve.cpp").write_text(t)

t = (root / "tools" / "gprs_fuzz.cpp").read_text()
t = edit(t, "using namespace gprs;\n", INCLUDE + "\nusing namespace gprs;\n")
t = edit(
    t,
    "  return failures != 0 || s_fail != 0 ||",
    PRINT + "  return failures != 0 || s_fail != 0 ||",
)
(out / "gprs_fuzz.cpp").write_text(t)
print(" ".join(NAMES))
