# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys

sys.path.insert(
    0, "/home/scratch.acoerduek_sw/gpu_presolve_deps/results/hybrid/step8"
)
import step8_table as t

best, passes = t.load(sys.argv[1])
print(
    "the build of step 8 before the fix (q, m2_hy8) against the fixed build (p, m2_hy11); seconds as in the totals above"
)
print("%-22s %9s %9s %9s" % ("set", "q", "p", "q vs p"))
for label, set_name, names in t.groups(best):
    q = sum(best[(set_name, n, "q")]["total"] for n in names)
    p = sum(best[(set_name, n, "p")]["total"] for n in names)
    print("%-22s %9.3f %9.3f %8.3fx" % (label, q, p, q / p))
