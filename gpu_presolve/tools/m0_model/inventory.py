#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inventory of code per milestone M1 to M12 of the Stage 1 GPU plan (M0 item 8).

usage: inventory.py     writes results/gpu_s1_m0/model/inventory.{txt,json}

Read from the tree this script sits in (the engine files of the branch are
those of aa757b81f2c1a05e6bd080a2a7206d25fc6448b3; the branch changes none).

Method. Every engine source is cut into its top-level blocks (functions,
structs). A table in this file assigns each block the milestones that change
its meaning, with the reason taken from the plan and its amendments. 'Lines
that change meaning' of a milestone is the sum of the lines of its blocks:
an upper bound on the edit, a lower bound on what has to be read and tested
again. Tests are assigned by file, wrong engines by the block that holds the
text they replace. The table is a reading of the plan by one reader; the
script prints every assignment so that it can be checked.
"""

import importlib.util
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(G, "results", "gpu_s1_m0", "model")
MS = ["M1", "M2", "M3", "M4", "M5", "M6", "M11"]

# file -> list of (regex on the head of a block, milestones, reason)
MAP = {
    "include/gprs/numerics.hpp": [
        (r"tolerances_t|dd_t$", "", "types"),
        (
            r".",
            "M1",
            "host-and-device macro on the value functions (probed by the task bits)",
        ),
    ],
    "src/implied.hpp": [
        (
            r"rest_finite|candidate_of_finite_rest|bool candidate\(|row_rest\(",
            "M1 M3",
            "split from the state (AM-20); reads activities as values",
        ),
        (r"candidate_t|row_rest_t", "", "types"),
        (r".", "M1", "host-and-device macro"),
    ],
    "src/integral.hpp": [
        (
            r"integral_for",
            "M1 M3",
            "split from the state (AM-20); row sum 16 (AM-13)",
        ),
        (r"integral_form_t|drift_units_t", "", "types"),
        (r".", "M1", "host-and-device macro"),
    ],
    "src/saved_row.hpp": [
        (r"scan_row", "M3", "row sum 13 (AM-13)"),
        (
            r"save_row",
            "M5",
            "saved-entry pool, prefix of the saved-entry limit (AM-10)",
        ),
        (r".", "", "value function"),
    ],
    "src/rules_rows.cpp": [
        (
            r"empty_row|singleton_row|forcing_row",
            "M1 M3 M4",
            "evaluation split; row sums 5 to 7; candidates under the combine rule with the crossing rule (AM-1, AM-2)",
        ),
        (r"visit_row", "M1 M4", "evaluation split; a step replaces the visit"),
        (
            r"row_rules_t::run",
            "M3 M4",
            "list as a set served in ascending index, budget between steps; loop of steps",
        ),
        (r"remove_empty_rows", "M5", "part of the output step"),
        (r"context_t|work_t|row_rules_t::row_rules_t", "M4", "step state"),
    ],
    "src/rules_propagation.cpp": [
        (
            r"propagate_entry|propagate_side",
            "M1 M4",
            "evaluation split per entry (AM-20); Jacobi round, combine rule",
        ),
        (
            r"bound_propagation_t::run",
            "M3 M4",
            "list order, budget between steps; loop of steps",
        ),
        (
            r"make_explicit",
            "M4",
            "the switch to explicit bounds as a map over columns",
        ),
        (r"improvement_step", "M1", "value function"),
        (
            r"context_t|work_t|bound_propagation_t::bound_propagation_t",
            "M4",
            "step state",
        ),
    ],
    "src/rules_bounds.cpp": [
        (
            r"tighten_lower|tighten_upper|fix_column",
            "M1 M4",
            "the combine rule against existing bounds (AM-3)",
        ),
        (
            r"activity_fresh|refresh_activity",
            "M1 M3",
            "the refresh becomes a step of its own (AM-20); activities as values",
        ),
    ],
    "src/rules_tightening.cpp": [
        (
            r"integral_denominator|integral_factor",
            "M1 M3",
            "scale as least common multiple; row sum 9",
        ),
        (
            r"scan_row\(|round_side|holds_tolerance",
            "M1 M3",
            "row sum 8; value functions",
        ),
        (
            r"integer_row|strengthen_row",
            "M1 M3 M4",
            "three stages (AM-20); row sum 10; strengthening in the next step (AM-11)",
        ),
        (
            r"row_tightening_t::run",
            "M3 M4",
            "list order, budget between steps; loop of steps",
        ),
        (
            r"context_t|row_scan_t|rounded_side_t|work_t|row_tightening_t::row_tightening_t",
            "M4",
            "step state",
        ),
    ],
    "src/rules_dual_fixing.cpp": [
        (
            r"dual_fixing_t::run",
            "M1 M3 M4",
            "evaluation split; list order; a map over columns as one step",
        ),
        (r".", "M4", "step state"),
    ],
    "src/rules_parallel_rows.cpp": [
        (
            r"sort_keys",
            "M5",
            "stable radix sort on unique keys, bucket bounds",
        ),
        (
            r"core_entry|scatter\(|comparison_t compare|comparison_t$|scattered_row_t$|near_row_t$",
            "M1 M3 M5",
            "pair as the unit (AM-20); row sums 14 and 15; comparison with a bucket leader",
        ),
        (
            r"rule_outcome_t merge|subtraction_t subtract|subtraction_t$",
            "M1 M5",
            "merge step and subtraction step (AM-5): kept row of the repair, one pivot per target, reservation",
        ),
        (
            r"row_record_t|parallel_rows_t::work_t|parallel_rows_t::run|parallel_rows_t::parallel_rows_t",
            "M3 M5",
            "list order and budget; leader rounds, merge step, subtraction step",
        ),
        (r".", "M1", "value functions of the key and of the tests"),
    ],
    "src/rules_doubleton.cpp": [
        (
            r"read_edge|transfer_bounds",
            "M1 M5",
            "the map as the unit (AM-20); transfer by the combine rule, a cut map is not applied (AM-4)",
        ),
        (
            r"substitute|set_root_slots|tree_of",
            "M1 M5",
            "substitution of all trees in one step by the ordered fold; rows rewritten; column merge",
        ),
        (
            r"doubleton_t::run|work_t|doubleton_t::doubleton_t",
            "M3 M5",
            "list order and budget; the alias pipeline",
        ),
    ],
    "src/alias_forest.cpp": [
        (
            r"usable|edge_map_t|read_edge",
            "M1 M5",
            "value functions of an edge",
        ),
        (
            r".",
            "M5",
            "forest as the minimum spanning forest under a unique key, levels, composition by level",
        ),
    ],
    "src/rules_singleton_cols.cpp": [
        (
            r"row_scan_t scan|range_end|lower_end_implied|implied_free|largest_continuous|start_value|integral_singletons|free_side_readable",
            "M1 M3",
            "evaluation of the row unit; row sum 11; activities as values",
        ),
        (
            r"bool substitute|bool pivot|bool zero_cost|bool forcing_column",
            "M1 M3 M5",
            "row unit and column unit (AM-20); row sum 12; two steps per pass, cost folds, prefix rule (AM-10), reservation",
        ),
        (
            r"order_pivots|void visit|row_of_singleton|list_columns",
            "M1 M5",
            "the visit becomes two steps",
        ),
        (
            r"singleton_cols_t::run|work_t|context_t|single_t|row_scan_t$|bounds_became_explicit|singleton_cols_t::singleton_cols_t",
            "M3 M5",
            "list order and budget; loop of steps; family data that outlives a call (AM-36)",
        ),
    ],
    "src/rules_simple_probing.cpp": [
        (
            r".",
            "M5",
            "a stub at this commit; the rule (built at edd147a7e) goes through the alias pipeline",
        ),
    ],
    "src/rules_dual_cols.cpp": [(r".", "M11", "a stub at this commit")],
    "src/rules_parallel_cols.cpp": [(r".", "M11", "a stub at this commit")],
    "src/state_build.cpp": [
        (r"well_formed", "", "input check"),
        (
            r"state_t::state_t|activity_t::resize",
            "M2 M3",
            "arrays moved in from the device build; counts of infinite terms capped at 2 (AM-16); masks (AM-16)",
        ),
        (
            r".",
            "M2 M3",
            "the fold: one source for host and device kernels; rank of the single infinite entry (AM-19)",
        ),
    ],
    "src/state_ops.cpp": [
        (
            r"count_update|remove_term|add_term|remove_entry_terms|add_entry_terms|side_stale|refresh_stale_activity",
            "M3",
            "activities as values: nothing is updated, sides are marked",
        ),
        (
            r"note_row_tombstone|note_col_tombstone|dead_fraction",
            "M3",
            "rebuild decided on counters",
        ),
        (
            r"delete_entry|move_entry|move_column_to_end|locate_entry|find_entry|row_of",
            "M3 M5",
            "marks; rows rewritten in the step, new entries merged into their columns",
        ),
        (
            r"add_objective_offset|set_cost",
            "M5",
            "the offset from per-column contributions",
        ),
        (
            r"record_implied|implied_lower_valid|implied_upper_valid|shifted_side",
            "",
            "unchanged",
        ),
        (
            r".",
            "M3",
            "a state operation marks the row sides instead of updating the activity",
        ),
    ],
    "src/state_storage.cpp": [
        (r"describe|same_bits", "", "helpers of the check"),
        (
            r"move_fixed_terms|absorb_row|fixed_terms_absorbable|absorb_fixed_terms",
            "M3 M5",
            "row sums 1 and 2; absorption is part of the rebuild step",
        ),
        (
            r"state_t::rebuild",
            "M3 M5",
            "row sum 3; rebuild on counters; rows in column order, column store by the sort",
        ),
        (
            r"extract_model|reduced_model",
            "M3 M5",
            "row sum 4; output without a sort",
        ),
        (
            r"check_|activity_empty|proven_activity_error|consistency_error",
            "M3 M5",
            "the consistency check follows the state (no dead entry in a live row, activities as values)",
        ),
        (r".", "M5", "line stores: rows rewritten in place, column merge"),
    ],
    "src/hash.cpp": [
        (r"model_hash", "", "unchanged"),
        (r"postsolve_hash", "M5", "records ordered by step, kind and unit"),
        (
            r".",
            "M3",
            "sum hash, step hashes over live slots (AM-18), hash_kind",
        ),
    ],
    "src/presolve.cpp": [
        (r"start_step", "M4", "the start step as a step"),
        (
            r"struct engine_t",
            "M3 M4 M5 M6",
            "budgets between steps; the cascade as loops of steps; structural families; the step interface with two executors and the hybrid rule",
        ),
        (
            r"result_t presolve",
            "M2 M6",
            "size switch of the device build; device context and self-test (AM-17)",
        ),
        (r".", "", "names and helpers"),
    ],
    "src/postsolve.cpp": [
        (
            r"push_|postsolve_t::init",
            "M5",
            "records ordered by step, kind and unit (AM-12)",
        ),
        (
            r"stack_consistent|from_rows_consistent|pushed_consistent",
            "M5",
            "the consistency check of the stack runs after every step",
        ),
        (
            r".",
            "",
            "undo, crush and point check stay on the host (0.24% of the presolve seconds in the median on the 240, measured)",
        ),
    ],
    "src/io.cpp": [(r".", "", "unchanged")],
    "src/assert.cpp": [(r".", "", "unchanged")],
}

# interfaces, counted by file
HEADERS = {
    "include/gprs/state.hpp": (
        "M2 M3 M5",
        "state_t: activities, masks, counters, line stores",
    ),
    "include/gprs/rules.hpp": (
        "M1 M4 M5 M6",
        "interfaces of the families: evaluation and application, steps, executors",
    ),
    "include/gprs/presolve.hpp": (
        "M3 M4 M5 M6",
        "options (one switch per change), statistics, status record",
    ),
    "include/gprs/postsolve.hpp": ("M5", "record kinds and their order"),
    "include/gprs/io.hpp": ("", "unchanged"),
    "include/gprs/assert.hpp": ("", "unchanged"),
}

# test files by prefix -> milestones whose changes they exercise
TESTS = [
    ("test_numerics", "M1"),
    ("test_bounds_tighten", "M1 M3 M4"),
    ("test_rows_rules", "M1 M4"),
    ("test_propagation_bounds", "M1 M4"),
    ("test_tightening_rows", "M1 M3 M4"),
    ("test_dual_fixing", "M1 M4"),
    ("test_parallel_rows", "M1 M5"),
    ("test_doubleton_rule", "M1 M5"),
    ("test_alias_forest", "M5"),
    ("test_columns_", "M1 M5"),
    ("test_state_build", "M2 M3"),
    ("test_state_fold", "M2 M3"),
    ("test_state_reduced", "M5"),
    ("test_state_storage", "M3 M5"),
    ("test_state_", "M3"),
    ("test_hash_values", "M3"),
    ("test_postsolve_check_point", ""),
    ("test_postsolve_", "M5"),
    ("test_engine_budget", "M3"),
    ("test_engine_timing", "M3"),
    ("test_engine_", "M4 M5"),
    ("test_e2e_", "M4 M5"),
    ("test_oracle_", ""),
    ("test_io", ""),
]

# unit tests of the 502 that failed under the scratch forms of M0 (measured by the M0 tasks)
FAIL_UNDER = [
    ("M3", "activities as values, lazy fold", 26, "task probe-state, Mac"),
    ("M3", "lists served in ascending index", 1, "task probe-state, Mac"),
    (
        "M3",
        "row sums as lane folds; sorted storage",
        0,
        "task probe-state, Mac",
    ),
    (
        "M4",
        "batch rounds of row rules and propagation with ascending lists (GPRS_BATCH 7, 31, 39)",
        7,
        "task prototype, Mac",
    ),
    ("M4", "row tightening as a step", 1, "task probe-families, Mac"),
    (
        "M4",
        "the cascade families as batch steps (the port, mode 232)",
        8,
        "task probe-families, Mac",
    ),
    ("M5", "parallel rows by leaders", 12, "task probe-families, Mac"),
    (
        "M5",
        "parallel rows by leaders with the repair's kept row",
        27,
        "task probe-families, Mac",
    ),
    ("M5", "alias batch", 2, "task probe-families, Mac"),
    (
        "M5",
        "singleton-column family in two steps",
        3,
        "task probe-families, Mac",
    ),
    ("M5", "the four family probes together", 18, "task probe-families, Mac"),
]

# scratch code of the M0 tasks (git diff --numstat aa757b81f <commit>, added lines), a size of the work
SCRATCH = [
    (
        "M1",
        "bits",
        "4f51bfbec",
        "GPRS_HD on 21 value functions (numerics.hpp +25 -16, implied.hpp +4 -4, integral.hpp +6 -3); the self-test header 257 and its 5 tests 129; the device bit test 1,038 with 1,185 lines of cases, folds and host twins; compile checks 741",
        257 + 129 + 1038 + 1185 + 741 + 35,
    ),
    (
        "M3",
        "probe-state",
        "5a1d65328",
        "four switches as probes: state_ops.cpp +72, state_storage.cpp +119, state.hpp +89, state_build.cpp +39, tightening +31, rows +15, parallel rows +17, singleton columns +12, others +75; probe.hpp and probe.cpp 242",
        72 + 119 + 89 + 39 + 31 + 15 + 17 + 12 + 75 + 242,
    ),
    (
        "M4",
        "prototype",
        "7b0660504",
        "batch rounds for two of the four cascade families: rules_rows_batch.cpp 446, rules_propagation_batch.cpp 387, batch_proto 183, hooks in presolve.cpp and the rule files 409; its tests 487",
        446 + 387 + 183 + 409 + 487,
    ),
    (
        "M5",
        "probe-families",
        "6c685e571",
        "leaders +410, alias batch +323, singleton steps +262, tightening step +60, the ports of the cascade rounds +563, driver +165, probe files 152",
        410 + 323 + 262 + 60 + 563 + 165 + 152,
    ),
    (
        "M6",
        "prototype",
        "7b0660504",
        "step files: step_dump.cpp 688, step_dump.hpp 333, the replay tool gprs_step 279; the trace 698",
        688 + 333 + 279 + 698,
    ),
    (
        "M6",
        "device-kernels",
        "d8ff363de",
        "kernels of the foundation among m0_kernels.cu 3,097 and m0_ops.hpp 613 (fold, subset fold, compaction, status record, partition, rebuild, column merge, sort), host twins m0_host.cpp 1,015",
        3097 + 613 + 1015,
    ),
    (
        "M7",
        "device-steps",
        "b6907c1ac",
        "a propagation step in three forms, the row-rule step with AM-1 and AM-2 and the fold: steps_core.hpp 1,774, steps_device.cu 1,046, driver, image and host executor 850; the bench 1,361",
        1774 + 1046 + 850 + 1361,
    ),
    (
        "M8",
        "device-kernels",
        "d8ff363de",
        "keys, two sorts, bucket bounds, one leader round (inside m0_kernels.cu; no application)",
        0,
    ),
]

# tests that exist for the device code at aa757b81f and what M0 added
DEVICE = [
    ("device/src/state_build.cu", 961),
    ("device/test/state_build_test.cpp", 508),
    ("device/bench/state_build_bench.cpp", 816),
    ("microbench/fixed_costs.cu", 1593),
    ("microbench/sweeps.cu", 2680),
]

RESTS = [
    (
        "M1",
        [
            "bits: with contraction off the device returns the host's bits on 0 of 3,580,079,890 inputs that differ (21 header functions, two nodes, H200); with nvcc's default it fails on 11,646,216. So the shared value functions need no device copy.",
            "bits: no 8-bit atomic, 16-bit only compare-and-swap; library sums of doubles are not the host's: masks and counts as AM-16 says, no library reduction.",
            "prototype-node: the split build is 0.996 of the project branch on the 240 with the switch off (node viking-cr-194): a split into own source files costs nothing; the gate 'within 2% per size class' is reachable.",
            "probe-families: 12, 2, 3 and 1 unit tests assert today's visit order of the four structural forms; 7 under the batch rounds.",
        ],
    ),
    (
        "M2",
        [
            "stored device state build (15 instances, H200): host over device without the download 4 to 45 times (22 to 45 from 1.6e7 nonzeros); upload at 9.8 GB/s; device 0.40 ms + 0.157 ns per nonzero + 0.089 ns per line.",
            "device-kernels: the fold of all rows in the host's lane order is bit-equal on 38,731,171 rows and costs 13.7 us + 0.0127 ns per nonzero; one block per row is too slow for rows above 8,192 entries (9.5 ms for one row of sesia), chunks change no hash on the 240.",
            "device-steps: whole-state copy down 5.7 to 17 GB/s into pageable memory by size class, 12 to 55 GB/s pinned; creating host memory 0.39 to 0.45 s per GB (first touch), 0.26 to 0.32 s per GB (pinned).",
            "model: with every step on the device the summed seconds of the 240 are smallest when the device is used from {size_central} nonzeros (central), {size_low} (low), {size_high} (high).",
        ],
    ),
    (
        "M3",
        [
            "probe-state (ipp2-0047): lazy fold with a mark per side 1.015 of the base on the 240, 1.040 on the 31, 1.028 on the nine, 0 hashes changed; a mark per row costs 1.270.",
            "probe-state: ascending lists change 2 of 240 hashes, 1 of 31, 1 of 9 (neos-1122047, supportcase12, dlr2); by a mask scan 1.032, by a sort 1.098; unitcal_7 2.93 times.",
            "probe-state: 16 loops with 22 running sums; as lane folds 0 hashes change, 1.015; sorted storage (an emulation) 0 hashes, 1.005; all four together 1.069 (240), 1.102 (31), 1.072 (nine).",
            "probe-state: the largest column store is 2.051 times the input nonzeros (neos-950242); the reserve of plan_memory has to cover it.",
            "prototype-node (viking-cr-194): ascending lists by a sort of each taken list cost 1.140 on the 240, three families without rule work pay 0.70 s of it.",
            "probe-families: budgets between steps turn neos-2075418-temuka from unchanged to reduced and remove 16 stopped tightening calls (work +4.8%).",
        ],
    ),
    (
        "M4",
        [
            "prototype-node (viking-cr-194): the batch prototype is 1.230 of today's engine on the 240 (1.35, 1.31, 1.55, 1.30, 1.24, 1.04 per class), 1.278 on the 31, 1.319 on the nine; batch rounds alone 1.127. The ceiling 1.10 is missed.",
            "prototype-node: reductions: 6 of 240 hashes, 2 of 31, 1 of 9 differ, no instance larger; today's order is much tighter on neos-1122047 (9,194 column bounds, 35,704 coefficients).",
            "prototype: AM-1 and AM-2 change no hash on the 240, the 31, the nine; the crossing models behave as AM-1 says; 0 oracle failures in 480,000 models per position.",
            "prototype-node: neos-1122047 uses 2.24 of its HiGHS allowance in batch form (0.82 today): the M4 gate names it rightly.",
            "model: the break-even of a propagation step is W = {be_prop} (step files, central) to {be_prop_paired} (dumped steps, both sides measured), of a row-rule step {be_rows} to {be_rows_paired}.",
        ],
    ),
    (
        "M5",
        [
            "probe-families: leaders, the alias batch, the singleton family in two steps and the tightening step keep the geometric mean of rows, columns and nonzeros at 1.000000 on the 240, the 17, the 31 and the nine; hashes differ on 0, 8, 2 and 1 of 240.",
            "probe-families: AM-5 needs a reservation on subtraction targets and the kept row among the rows whose fixed terms hold the tolerance.",
            "probe-families: no instance set exercises AM-4, AM-10, the forcing-column reservation or a second leader round: their gates need unit tests and campaign profiles.",
            "probe-families: the four probes together cost about 1.02 on the 31 and 1.11 on the nine (one rough pass).",
            "prototype-node: undo and crush are at most 1.7% of the presolve seconds (dlr2); the record stack of the nine is 2.28 GB.",
            "probe-state: storage order as an emulation 1.005; the real row rewrite and column merge are not costed on the host.",
        ],
    ),
    (
        "M6",
        [
            "device-steps: a launch with a wait 6.3 us, with a read-back 10.8 us; a CUDA graph saves 4.8 of 21.8 us and 0.4 with new node parameters; a resident kernel answers in 1.3 us.",
            "device-kernels: status record by reductions over all lines 52 us + 0.052 ns per line (2.4 to 2.9 ms on sesia and dlr2): the record has to come from the lists of the step.",
            "device-kernels: mask compaction 19 us + 0.002 ns per line; rebuild of both stores 173 us + 0.0925 ns per nonzero; column merge 106 us + 0.12 ns per moved entry, the whole store by the sort 63 us + 0.085 ns per nonzero.",
            "device-steps: hand-over lines (see M2). model: from 1e6 nonzeros copies and first touch are {copies_lo}% to {copies_hi}% of the modelled hybrid with the result in host memory: delivery and the landing decide the factor there.",
            "model: the hand-back as the plan triggers it (two low steps, up to 16 MiB) costs {plan_rule_s} s on the instances of the 240 from 1e5 nonzeros against {no_handback_s} s without a hand-back; unitcal_7 is the instance that needs one ({unitcal_dev} ms with every step on the device, {unitcal_host} ms on the host path).",
        ],
    ),
    (
        "M7",
        [
            "device-steps: device step equals the host batch step on 0 of 182,772 arrays and values that differ (225 dumped steps, all passes).",
            "device-steps: fixed cost of a row-rule step 34 to 51 us, of a propagation step 57 to 110 us (sweep), plus a fold of 12 to 49 us; device 0.05 to 0.13 ns per unit in propagation.",
            "device-steps: the sweep over all columns is the fastest form on 98 of 109 propagation steps, the row-driven form on 7 (narrow lists on large models: neos-4535459-waipa has 802 such steps), the column-driven form on 4: H6 becomes a choice by cost lines.",
            "device-steps: one thread scanning a row of 65,600 entries costs 8.0 ms in a row-rule step (host 2.3 ms): H5's length cap or a group scan is needed.",
            "device-kernels: tightening scan 22.1 us + 0.0140 ns per nonzero, scale and divisor equal the host on all rows.",
        ],
    ),
    (
        "M8",
        [
            "device-kernels: one parallel-rows step without application 177 us + 0.0188 ns per nonzero (196 us to 34 ms), equal to the host step; 11 to 908 times below the engine family's seconds.",
            "device-kernels: the radix sort gave the same output in three runs and the order of the state build's column store.",
            "probe-families: 0 of 361,094 buckets on the 240 and 0 of 638,966 on the nine needed a second leader round.",
            "not measured: the merge step and the subtraction step on the device.",
        ],
    ),
    (
        "M9",
        [
            "nothing of the alias pipeline was run on a device in M0: the forest, the composition, the expansion and the ordered folds keep the old figures (2.0 ms per call with findings).",
            "device-kernels: the column merge and the sort (see M6).",
            "prototype-node: today's doubleton family costs 0.6 to 1.2 microseconds per alias on the node (the whole family).",
        ],
    ),
    (
        "M10",
        [
            "nothing of the singleton-column family was run on a device in M0: old figure 0.7 ms per list with findings + 0.25 ns per work unit.",
            "prototype-node: dlr2 saves 55.4 million entries; its record stack is 1.53 GB; the first call holds 97.1% of the family's work on the nine.",
            "probe-families: the prefix of the saved-entry limit never bound on any set.",
        ],
    ),
    (
        "M11",
        [
            "no measurement of M0: the nine rules are not built. The ladder figures (AM-23) are HiGHS's.",
            "probe-families and probe-state: the instance sets do not exercise the rare rules; each rule needs its own unit models and campaign profile.",
        ],
    ),
    (
        "M12",
        [
            "model: device_min_nnz 1e5 is at the unfavourable end of the break-even ({size_central} central, {size_low} low); the provisional T_down is above twice the break-even (central) for: {above2}.",
            "prototype-node: from 1e6 nonzeros today's engine is at most 0.27 of the HiGHS Stage 1 reference and 0.36 of stock HiGHS on the same machine; model: the hybrid at most {gate_low} (low setting).",
            "bits: cuOpt's CUDA flags need --fmad=false on every source that includes the engine's headers; with it the bit test passes under cuOpt's option list.",
            "not measured: a second GPU type, the adapter's conversions, a busy GPU, the managed path.",
        ],
    ),
]


def model_numbers():
    """Figures of the time model for section F, from the files the model wrote."""

    def load(name):
        with open(os.path.join(OUT, name)) as f:
            return json.load(f)

    t = load("thresholds.json")
    c = load("criteria.json")
    g = load("gates.json")
    size = t["size"]["bench240"]
    fam = t["family"]["bench240"]
    shares = []
    for k in c["parts"]["R1"]:
        for cl in ("1e6 to 1e7", "from 1e7"):
            p = c["parts"]["R1"][k].get(cl)
            if p:
                shares.append(
                    100.0 * p["copies_and_first_touch"] / p["hybrid"]
                )
    grid = t["plan_rule_grid"]["bench240"]["central"]
    u = c["named"]["bench240"]["unitcal_7"]
    worst = 0.0
    for k in g:
        for ref in ("h1", "hs"):
            d = g[k][ref]
            # a line with the instances of the line before it is not repeated
            e = d.get("1e+06") or d[sorted(d, key=float)[-1]]
            worst = max(worst, e["low"]["largest_ratio"])
    above = [
        f
        for f in fam
        if fam[f]["provisional"] / max(1.0, fam[f]["break_even"]["central"])
        > 2.0
    ]
    return dict(
        size_central="%d" % size["central"]["no_hand_back"]["best"],
        size_low="%d" % size["low"]["no_hand_back"]["best"],
        size_high="%d" % size["high"]["no_hand_back"]["best"],
        be_prop="%d" % fam["propagation"]["break_even"]["central"],
        be_rows="%d" % fam["row_rules"]["break_even"]["central"],
        be_prop_paired="%d" % t["paired"]["prop"]["threshold"],
        be_rows_paired="%d" % t["paired"]["rows"]["threshold"],
        copies_lo="%.0f" % min(shares),
        copies_hi="%.0f" % max(shares),
        plan_rule_s="%.3f" % grid["20000/200000/16 MiB"]["seconds"],
        no_handback_s="%.3f" % grid["0/0/16 MiB"]["seconds"],
        unitcal_dev="%.0f" % (u["R1"] * 1e3),
        unitcal_host="%.0f" % (u["host_path"] * 1e3),
        above2=", ".join(sorted(above)),
        gate_low="%.2f" % worst,
    )


def blocks(path):
    """Top-level blocks of a file: head text, first line, last line (1-based)."""
    return blocks_of(open(path).read())


def blocks_of(text):
    """Top-level blocks of a text: head text, first line, last line (1-based)."""
    lines = text.split("\n")
    out = []
    start = None
    head = None
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if start is None:
            if (
                ln
                and not ln[0].isspace()
                and not ln.startswith(
                    ("#", "//", "}", "/*", "*", "namespace", "using")
                )
            ):
                j = i
                text = ln
                while "{" not in text and ";" not in text and j + 1 < n:
                    j += 1
                    text += " " + lines[j].strip()
                if "{" in text and ";" not in text.split("{")[0]:
                    start = i
                    head = re.sub(r"\s+", " ", text.split("{")[0].strip())
                    last = lines[j].rstrip()
                    if last.endswith("}") and lines[j].count("{") == lines[
                        j
                    ].count("}"):
                        out.append((head, start + 1, j + 1))
                        start = None
                    i = j
        elif ln.startswith("}"):
            out.append((head, start + 1, i + 1))
            start = None
        i += 1
    return out, n


def assign(path, head):
    for pat, ms, why in MAP[path]:
        if re.search(pat, head):
            return ms.split(), why
    return [], "not in the table"


def main():
    out = []
    data = {"files": {}, "milestones": {}}
    out.append(
        "INVENTORY OF CODE PER MILESTONE M1 TO M12 (tools/m0_model/inventory.py), tree at aa757b81f"
    )
    out.append(
        "Lines are text lines. 'Changes meaning' = lines of the top-level blocks (functions, structs) that a milestone has to"
    )
    out.append(
        "rewrite or re-read, by the table in the script (a reading of the plan and its amendments; each assignment is listed"
    )
    out.append("in section G).")
    out.append("")

    # A. the tree
    src = sorted(
        ["src/" + f for f in os.listdir(os.path.join(G, "src"))]
        + [
            "include/gprs/" + f
            for f in os.listdir(os.path.join(G, "include", "gprs"))
        ]
    )
    total = 0
    per_file = {}
    per_ms = {m: 0 for m in MS}
    union = 0
    listing = []
    for f in src:
        n = len(open(os.path.join(G, f)).read().split("\n")) - 1
        total += n
        if f in HEADERS:
            per_file[f] = dict(
                lines=n,
                header=True,
                ms=HEADERS[f][0].split(),
                why=HEADERS[f][1],
            )
            continue
        bl, _ = blocks(os.path.join(G, f))
        cnt = {m: 0 for m in MS}
        un = 0
        inblocks = 0
        for head, a, b in bl:
            ms, why = assign(f, head)
            ln = b - a + 1
            inblocks += ln
            for m in ms:
                cnt[m] += ln
            if ms:
                un += ln
            listing.append((f, a, b, ln, " ".join(ms) or "-", head, why))
        per_file[f] = dict(
            lines=n,
            header=False,
            blocks=len(bl),
            in_blocks=inblocks,
            changed=un,
            per=cnt,
        )
        for m in MS:
            per_ms[m] += cnt[m]
        union += un
    out.append(
        "A. THE ENGINE (src and include/gprs): %d files, %d lines."
        % (len(src), total)
    )
    out.append(
        "   %-32s %6s %7s %8s | %5s %5s %5s %5s %5s %5s %5s"
        % ("file", "lines", "blocks", "changed", *MS)
    )
    for f in src:
        p = per_file[f]
        if p["header"]:
            out.append(
                "   %-32s %6d %7s %8s | interface, touched by %s (%s)"
                % (
                    f,
                    p["lines"],
                    "-",
                    "-",
                    " ".join(p["ms"]) or "none",
                    p["why"],
                )
            )
        else:
            out.append(
                "   %-32s %6d %7d %8d | %5d %5d %5d %5d %5d %5d %5d"
                % (
                    f,
                    p["lines"],
                    p["blocks"],
                    p["changed"],
                    *[p["per"][m] for m in MS],
                )
            )
    hdr_lines = {m: 0 for m in MS}
    hdr_any = 0
    for f, (ms, why) in HEADERS.items():
        n = per_file[f]["lines"]
        if ms:
            hdr_any += n
        for m in ms.split():
            hdr_lines[m] += n
    out.append(
        "   %-32s %6d %7s %8d | %5d %5d %5d %5d %5d %5d %5d   (sources; a block can belong to several milestones)"
        % (
            "sum of the sources",
            total - sum(per_file[f]["lines"] for f in HEADERS),
            "",
            union,
            *[per_ms[m] for m in MS],
        )
    )
    out.append(
        "   %-32s %6d %7s %8d | %5d %5d %5d %5d %5d %5d %5d   (whole interface files)"
        % (
            "interface files touched",
            sum(per_file[f]["lines"] for f in HEADERS),
            "",
            hdr_any,
            *[hdr_lines[m] for m in MS],
        )
    )
    out.append(
        "   Of %d engine lines, %d are in source blocks that at least one of M1 to M5 changes and %d in interface files they touch:"
        % (total, union, hdr_any)
    )
    out.append(
        "   %d lines (%.0f%%). The plan's figure was about 6,200 of 8,829 at an earlier commit."
        % (union + hdr_any, 100.0 * (union + hdr_any) / total)
    )
    out.append("")
    data["engine_lines"] = total
    data["changed_source_lines"] = union
    data["interface_lines_touched"] = hdr_any
    data["per_milestone_source_lines"] = per_ms
    data["per_milestone_interface_lines"] = hdr_lines
    data["files"] = per_file

    # B. tests
    tdir = os.path.join(G, "tests")
    tfiles = sorted(
        f
        for f in os.listdir(tdir)
        if f.startswith("test_") and f.endswith(".cpp")
    )
    tper = {m: [0, 0, 0] for m in MS}
    tall = [0, 0]
    tnone = [0, 0, 0]
    trow = []
    for f in tfiles:
        text = open(os.path.join(tdir, f)).read()
        nt = len(re.findall(r"^GPRS_TEST\(", text, re.M))
        nl = text.count("\n")
        ms = None
        for pre, m in TESTS:
            if f.startswith(pre):
                ms = m.split()
                break
        if ms is None:
            ms = []
        tall[0] += nt
        tall[1] += nl
        for m in ms:
            tper[m][0] += 1
            tper[m][1] += nt
            tper[m][2] += nl
        if not ms:
            tnone[0] += 1
            tnone[1] += nt
            tnone[2] += nl
        trow.append((f, nt, nl, " ".join(ms) or "-"))
    support = sum(
        open(os.path.join(tdir, f)).read().count("\n")
        for f in os.listdir(tdir)
        if not (f.startswith("test_") and f.endswith(".cpp"))
    )
    out.append(
        "B. TESTS (tests/): %d test files with %d tests in %d lines, and %d lines of harness, oracle and support."
        % (len(tfiles), tall[0], tall[1], support)
    )
    out.append(
        "   Test files by the milestone whose change they exercise (a file can serve several):"
    )
    out.append(
        "   %-9s %6s %6s %7s" % ("milestone", "files", "tests", "lines")
    )
    for m in MS:
        if tper[m][0]:
            out.append("   %-9s %6d %6d %7d" % (m, *tper[m]))
    out.append(
        "   %-9s %6d %6d %7d   (oracle, io, point check: no engine order in them)"
        % ("none", *tnone)
    )
    out.append(
        "   Unit tests of the 502 that failed under the scratch forms of M0 (they assert today's order, stored activities or"
    )
    out.append("   statistics; measured by the M0 tasks, not rerun here):")
    for m, what, n, src_ in FAIL_UNDER:
        out.append("   %-4s %-88s %3d   (%s)" % (m, what, n, src_))
    out.append("")
    data["tests"] = dict(
        files=len(tfiles),
        tests=tall[0],
        lines=tall[1],
        per_milestone={m: tper[m] for m in MS},
    )

    # C. wrong engines
    spec = importlib.util.spec_from_file_location(
        "mm", os.path.join(G, "check", "make_mutants.py")
    )
    mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)
    mper = {m: set() for m in MS}
    mfile = {}
    untouched = set()
    nomatch = []
    for name, edits in mm.MUTANTS.items():
        hit = set()
        texts = {}
        for fname, old, new in [edits] if isinstance(edits, tuple) else edits:
            f = "src/" + fname
            mfile[fname] = mfile.get(fname, 0) + 1
            # a wrong engine with several replacements applies them in turn
            text = texts.get(f) or open(os.path.join(G, f)).read()
            pos = text.find(old)
            if pos < 0 or f not in MAP:
                nomatch.append((name, fname))
                continue
            line = text.count("\n", 0, pos) + 1
            bl, _ = blocks_of(text)
            for head, a, b in bl:
                if a <= line <= b:
                    ms, why = assign(f, head)
                    hit |= set(ms)
                    break
            texts[f] = text.replace(old, new)
        for m in hit:
            mper[m].add(name)
        if not hit:
            untouched.add(name)
    out.append(
        "C. WRONG ENGINES (check/make_mutants.py): %d, each one or a few exact text replacements in src/."
        % len(mm.MUTANTS)
    )
    out.append(
        "   Replacements per file: "
        + ", ".join(
            "%s %d" % kv for kv in sorted(mfile.items(), key=lambda t: -t[1])
        )
    )
    out.append(
        "   Wrong engines whose replaced text lies in a block that the milestone changes (they have to be anchored again):"
    )
    for m in MS:
        if mper[m]:
            out.append("   %-4s %3d" % (m, len(mper[m])))
    anym = set()
    for m in ("M1", "M2", "M3", "M4", "M5"):
        anym |= mper[m]
    out.append(
        "   In a block of at least one of M1 to M5: %d of %d; in no changed block: %d%s."
        % (
            len(anym),
            len(mm.MUTANTS),
            len(untouched),
            (" (" + ", ".join(sorted(untouched)[:12]) + ")")
            if untouched
            else "",
        )
    )
    if nomatch:
        out.append("   Text not found or file outside the table: %s" % nomatch)
    out.append(
        "   The check tool itself (check/: 6,498 lines with the structure and crush checks) reads the state and the record"
    )
    out.append(
        "   stack: structure_check.hpp (2,134 lines) and crush_check.hpp (542) follow M3 and M5."
    )
    out.append("")
    data["wrong_engines"] = dict(
        total=len(mm.MUTANTS),
        per_milestone={m: len(mper[m]) for m in MS},
        in_m1_to_m5=len(anym),
    )

    # D. device code and scratch code
    out.append(
        "D. DEVICE CODE AT aa757b81f AND THE SCRATCH CODE OF M0 (lines; M6 to M10 write new code, no engine line changes meaning"
    )
    out.append("   beyond the step interface counted under M6 in section A).")
    for f, n in DEVICE:
        real = open(os.path.join(G, f)).read().count("\n")
        out.append("   exists   %-36s %5d" % (f, real))
    out.append(
        "   Scratch code of the M0 tasks that stands for a milestone (added lines against aa757b81f; not on the project branch):"
    )
    for m, task, commit, what, n in SCRATCH:
        out.append(
            "   %-4s %-15s %-10s %6s  %s"
            % (m, task, commit, ("%d" % n) if n else "-", what)
        )
    out.append(
        "   M9 (alias pipeline on the device), M10 (singleton columns and the saved-row pool), M11 (the nine rules) and M12"
    )
    out.append(
        "   (adapter, thresholds) have no scratch code: the size of that work is not measured by M0."
    )
    root = os.path.dirname(G)
    adapter = [
        "cpp/src/presolve/gprs_presolve.cpp",
        "cpp/src/presolve/gprs_presolve.hpp",
        "cpp/src/presolve/CMakeLists.txt",
        "cpp/tests/mip/gprs_presolve_test.cu",
    ]
    have = [
        (f, open(os.path.join(root, f)).read().count("\n"))
        for f in adapter
        if os.path.isfile(os.path.join(root, f))
    ]
    out.append(
        "   The cuOpt adapter that M12 changes (device arrays in and out, the options of the hybrid rule, --fmad=false for"
    )
    out.append(
        "   the device sources): "
        + ", ".join("%s %d" % t for t in have)
        + "; %d lines." % sum(n for f, n in have)
    )
    out.append("")
    data["adapter_lines"] = sum(n for f, n in have)

    # E. per milestone summary
    out.append(
        "E. PER MILESTONE: files, lines that change meaning, tests, wrong engines"
    )
    out.append(
        "   %-4s %6s %14s %16s %11s %14s  %s"
        % (
            "",
            "files",
            "source lines",
            "interface lines",
            "test files",
            "wrong engines",
            "new code",
        )
    )
    newcode = {
        "M1": "shared headers of value functions; the audit; the self-test (AM-17)",
        "M2": "memory resource, device context; singleton counts and fold kernels in the device build",
        "M3": "six switches, each with its old position kept",
        "M4": "the step forms of four families (the scratch prototype of two is 1,912 lines)",
        "M5": "leaders, alias pipeline, two-step singleton family, record order, storage, output",
        "M6": "device executor: step interface, storage, output, hash, record arrays, hybrid rule",
        "M11": "nine rules, each written once",
    }
    for m in MS:
        nfiles = sum(
            1
            for f in src
            if not per_file[f]["header"] and per_file[f]["per"][m] > 0
        )
        nh = sum(1 for f, (ms, why) in HEADERS.items() if m in ms.split())
        out.append(
            "   %-4s %6d %14d %16d %11d %14d  %s"
            % (
                m,
                nfiles + nh,
                per_ms[m],
                hdr_lines[m],
                tper[m][0],
                len(mper[m]),
                newcode[m],
            )
        )
        data["milestones"][m] = dict(
            files=nfiles + nh,
            source_lines=per_ms[m],
            interface_lines=hdr_lines[m],
            test_files=tper[m][0],
            tests=tper[m][1],
            wrong_engines=len(mper[m]),
        )
    out.append(
        "   M7 to M10 and M12: new device code and the adapter; no block of the engine is assigned to them."
    )
    out.append("")

    # F. what each milestone rests on
    out.append("F. THE MEASURED NUMBERS OF M0 THAT EACH MILESTONE RESTS ON")
    out.append(
        "   ('model:' marks a figure of the time model of this task, model_tables.txt; every other figure is a measurement"
    )
    out.append("   of the M0 task named in front of it.)")
    v = model_numbers()
    for m, items in RESTS:
        out.append("   %s" % m)
        for it in items:
            out.append("      - " + it.format(**v))
    out.append("")

    # G. the assignments
    out.append(
        "G. EVERY BLOCK AND ITS ASSIGNMENT (file, lines, length, milestones, head, reason)"
    )
    for f, a, b, ln, ms, head, why in listing:
        out.append(
            "   %-28s %4d-%4d %4d  %-12s %-70s %s"
            % (f, a, b, ln, ms, head[:70], why)
        )
    with open(os.path.join(OUT, "inventory.txt"), "w") as fh:
        fh.write("\n".join(out).rstrip("\n") + "\n")
    with open(os.path.join(OUT, "inventory.json"), "w") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(
        "\n".join(
            out[
                : out.index(
                    "G. EVERY BLOCK AND ITS ASSIGNMENT (file, lines, length, milestones, head, reason)"
                )
            ]
        )
    )


if __name__ == "__main__":
    main()
