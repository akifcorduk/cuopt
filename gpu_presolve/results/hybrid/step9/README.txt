Hybrid step 9: the row rules drop the side of a ranged row that the bounds imply
==============================================================================

State     Built and run on smc-522ga-0025 on 2026-12-07 (branch hybrid/step9, code commit
          d417682f84ef3e7031c35b167be47ea038bfcd87, build m2_hy13). Merged into
          hybrid/main on 2026-12-08 on the owner's word; the rule is on by default there
          (section 7).
          With the switch off the new build gives the results of the base on all 284 dumps,
          CPU tool and full hybrid. With the rule rd-rplusc-21 is back at 352,274 nonzeros,
          and the hybrid keeps more nonzeros than the HiGHS Stage 1 reference on none of the
          240 benchmark instances (before: on one).
          The rule does more than the case it was built for: it changes the result of the
          hybrid on 20 of the 240, 6 of the 35 and 2 of the nine (section 3).

Files     node_chain.sh, node_runs.sh   the build on the node and the steps (restartable)
          step9_equal.py    the new build without the rule against the base; the rule on
                            against off; filters; determinism
          step9_sizes.py    per instance the reduced sizes of every side and the reference
          step9_table.py    the seconds of the timed passes (sides a0, a, p, r0, r)
          ranged_rows.py    equations, ranged and one-sided rows of the input dumps
          build_m2_hy13.txt the build report of the node without the compile lines
          equal_smc0025.txt, sizes_smc0025.csv, sizes_smc0025.txt, check_*_smc0025.txt,
          tables_smc0025.txt, solver_*_smc0025.txt   the results
          lectsched_5_obj_rows.txt   the rows of the one instance that ends larger

1. The rule (options_t::implied_sides, on by default; --no-implied-sides in the tools)
   A row with two finite sides that are not equal, and that is not forcing, for which the
   redundancy test of the row rules holds on one side and not on the other: that side
   becomes infinite. The row stays.
   - Why it is valid: the redundancy test says that no point inside the bounds of the
     columns passes the side by more than the feasibility tolerance. It is the test by which
     a row with both sides implied is deleted.
   - What it gives: the side put a lock on every column of the row. Without it dual fixing
     and the dual column rules reach those columns, and row tightening, which strengthens
     the coefficients of a row with one finite side only, reaches the row.
   - An equation is left alone: with an implied side it is forcing, or it is inside the
     tolerance band in which the forcing test declines, and it stays an equation for the
     rules that need one.
   - Where: the decision is in bulk::row_gaps (src/bulk_tests.hpp: upper_implied,
     lower_implied), the one source of the engine and of the device kernels. The engine's
     row rule applies it after the forcing test (src/rules_rows.cpp, set_row_lower /
     set_row_upper, which take the locks off and put the row and its columns on the lists).
     The device phase applies it in the forcing kernel (device/src/rounds.cu; a thread
     writes the sides of its own row; counted as an edit; dual fixing counts the locks
     after it). The start filter of the row rules lists such rows (src/filter_tests.hpp, on
     the host and on the device; the option travels with the filter job).
   - No postsolve record: sides leave none in Stage 1.

2. Why rd-rplusc-21 needed it (design_summaries/.../hybrid_notes/rd_rplusc_21 in the notes)
   Since step 8 the device merges parallel rows at the end of a round. On this model it
   merged four pairs (one >= row whose side the bounds imply, one <= row) into ranged rows
   before the row rule saw the >= rows again; a row is deleted only when both sides are
   implied, so the implied side stayed, kept its lock on a column with cost 0, and dual
   fixing lost that column: 54174 rows / 539 columns / 352284 nonzeros against 54169 / 538 /
   352274 without the device merge, and 352277 for the reference.

3. Results on smc-522ga-0025 (Xeon 6960P, 36 CPUs, H200 NVL; another session ran solver jobs
   on the node, load 22 to 34, so the checks and the comparison ran beside them)
   Build: host tests 876, 0 failed (873 before, 3 new); device CTest 12 of 12 (warm_up_test
   skipped, as before).
   Equality pass, one run per side with the hash, 284 dumps, 8 sides (equal_smc0025.txt):
   - cpu_off = cpu_base and off = base on 9 + 35 + 240: status, sizes, hash, exit code.
   - on_again = on on all 284 (determinism).
   - cpu_on_filters = cpu_on on 283 of 284. The one other, neos-2075418-temuka, is not from
     this step: the base gives "reduced" (119,658 tightening findings, sizes unchanged) with
     --start-filters and "unchanged" without. Not looked into.
   The rule, full hybrid, on against off:
     set    hash differs   fewer nnz   more nnz   nonzeros off -> on
     nine   2              2           0          521,448,517 -> 521,445,629  (-2,888)
     dev    6              2           0           92,389,555 ->  92,261,231  (-128,324)
     bench  20             3           1          100,367,494 -> 100,239,163  (-128,331)
   - supportcase12 (dev and bench): 27466 rows / 138632 columns / 338051 nonzeros ->
     14450 / 80983 / 209737 (-38%). In the CPU engine dual fixing takes 70,148 columns
     instead of 12,499.
   - t11nonreg (nine): 22605 / 3269027 / 32435856 -> 21174 / 3267595 / 32432993; 1,432 dual
     fixings where there were none.
   - hawaiiv10-130 (nine): 25 columns and 25 nonzeros fewer.
   - rd-rplusc-21: 54174 / 539 / 352284 -> 54169 / 538 / 352274. icir97_tension: -12 nnz.
   - lectsched-5-obj: 9705 / 8901 / 46173 -> 9707 / 8901 / 46178 (+2 rows, +5 nonzeros).
     44 groups of rows differ (lectsched_5_obj_rows.txt): in 29 a side is dropped and the
     coefficients are strengthened (10 <= x0 + 24 x1 <= 126 becomes 10 <= x0 + 2 x1), in
     10 a side is dropped, in 5 a ranged row with large coefficients is replaced by one or
     two one-sided rows with small ones. Rows that are strengthened one by one are no
     multiples of each other any more: 7 merges fewer.
   - The other 15 of the 20: the same sizes, other sides or coefficients.
   The CPU tool, on against off: 2 of the nine, 2 of the 35, 7 of the 240 differ; fewer
   nonzeros on supportcase12, icir97_tension, t11nonreg, hawaiiv10-130; more on none.
   Where the ranged rows come from (ranged_rows.py): the inputs of supportcase12, t11nonreg,
   hawaiiv10-130, lectsched-5-obj, icir97_tension, rd-rplusc-21, csched007, dws008-01,
   roll3000 and unitcal_7 have no ranged row; t11nonreg and icir97_tension have equations
   only. The rows become ranged in the presolve: merged parallel rows, and equations whose
   singleton column was folded into the sides.
   Against the HiGHS Stage 1 reference on the 240 (sizes_smc0025.txt; reference 103,230,060
   nonzeros left, 31.76% removed):
     side      left          removed   fewer / same / more than the reference
     cpu_off   100,393,441   33.63%    78 / 162 / 0
     cpu_on    100,265,115   33.72%    78 / 162 / 0
     off       100,367,494   33.65%    78 / 161 / 1   (rd-rplusc-21 +7)
     on        100,239,163   33.73%    79 / 161 / 0
   The nine: 6 / 3 / 0 on every side.

4. Checks (gprs_check_device, device phase on, no solver; check_*_smc0025.txt)
   nine: 8 of 9 with a usable point, hawaiiv10-130 has none (as in step 8); dev: 31 of 31;
   the 240: 184 with a usable point; no failed check. On the instances that the rule makes
   smaller the known points pass after the crush with the default options (reduced point
   feasible, postsolved point feasible, objective not worse): t11nonreg 1 point with 1,432
   dual findings, supportcase12 9 points, icir97_tension 21, rd-rplusc-21 35.
   Solver checks on the instances whose result the rule changes (solver_*_smc0025.txt; LP
   120 s; MIP 300 s on the dev set, 120 s on the others; 4 threads):
   - dev, 6 instances: no failed check. LP optimal on the input and on the reduced model
     for all six; the MIP of the reduced model is solved on istanbul-no-cutoff, wachplan,
     ns1830653, unitcal_7 and rd-rplusc-21 and meets its limit on supportcase12 (as in the
     solver check of step 8).
   - of the 240, the 14 others: no failed check. LP optimal on both for 13 (physiciansched3-3
     meets the LP limit); MIP solved on roll3000, limit on the others. lectsched-5-obj and
     the two cryptanalysis instances have no known point: for them the checks are the LP
     and the structure ones.
   Not checked with a solver: t11nonreg and hawaiiv10-130 (too large; t11nonreg has the known
   point above, hawaiiv10-130 has none).

5. Seconds (three passes, one process at a time, --no-hash, the fastest pass per instance;
   tables_smc0025.txt)
   a0 / a: the CPU tool without and with the rule; p: the full hybrid of the base (m2_hy11);
   r0 / r: the full hybrid of the new build without and with the rule. The node was shared
   (load 20 to 31 on 36 CPUs), so the seconds are not those of the product: on 2u2g-spr-0420
   the nine take 7.4 s with p and 61.3 s with the CPU tool. Only the ratios count here.
     set                 n     a0       a        p        r0       r       r/r0    r0/p    a/a0
     nine                9     90.020   89.514   13.301   12.844   12.797  0.996   0.966   0.994
     dev                 35    15.046   14.768    4.842    4.839    4.825  0.997   0.999   0.982
     bench               240   18.681   17.347   11.963   12.063   12.050  0.999   1.008   0.929
     bench below 1e5     114    0.440    0.410    2.347    2.350    2.348  0.999   1.001   0.933
     bench 1e5 to 1e6    96     5.168    4.678    4.588    4.620    4.639  1.004   1.007   0.905
     bench from 1e6      30    13.073   12.259    5.028    5.093    5.063  0.994   1.013   0.938
   The rule costs nothing that this run can show: r against r0 is within 0.6% on every set
   and class, which is inside the spread of the node (r0 against p, the same code path, is
   between -3.4% and +1.4%). The CPU tool is 7% faster on the 240 with the rule.

6. What I said before the run and what the run shows
   - "The pattern is rare" (two rows of unitcal_7 on the 17 dumps of the Mac): wrong as a
     measure of the rule. That count looked at inputs and at the reduced models of the
     engine. The rule fires during the presolve, on rows that became ranged there, and one
     dropped side can release many columns (supportcase12).
   - "It cannot lose a reduction": true for the rule itself, not for what follows. A row
     with one side is strengthened, and a strengthened row may no longer be a multiple of
     its partner (lectsched-5-obj: 5 nonzeros more).

7. Open
   - Merged into hybrid/main on 2026-12-08 (the owner's decision). Still open with it:
     the rule changes formulations (dropped sides, strengthened coefficients) on 20 of the
     240; nonzeros say nothing about whether the solver likes them. That is a question for
     the cluster benchmark (register entry AS-605; the switch is --no-implied-sides).
   - neos-2075418-temuka: the result with --start-filters differs from the one without, in
     the base as well.
   - The deck still shows the state of step 8 (rd-rplusc-21 7 nonzeros above the reference).
