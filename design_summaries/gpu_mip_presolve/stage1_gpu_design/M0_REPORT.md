# M0 of the GPU plan for Stage 1: measurements, verdict, decisions (2026-11-29)

M0 measured and changed nothing in the engine. Eleven tasks: eight measurement tasks (bit test,
batch prototype on the Mac and on the node, device steps, device kernels, probes of the state
and of the families), the time model, two audits and the report below. Their full results are
in `m0/*.json`; the branches `m0/*` are on the fork (tips in section 12 of the report;
`m0/prototype-reruns` `b4850f8c5` holds 44 result files of a second Mac run that a task left
uncommitted). Plan: `PLAN.md` (amendments AM-1 to AM-39; the amendments after M0 are AM-40 on).

## Verdict

Go on with named changes. The frame (batch steps; a host and a device executor that give the
same bits) is supported by every comparison that was made: 0 of 3,580,079,890 generated inputs
differ between host and device with contraction off, 0 of 182,772 compared arrays and values
on 225 real device steps. The plan's time criteria for the host path are refuted.

## What I checked myself (from the stored result files, Mac)

- Host path of the batch prototype over the engine of the day (node viking-cr-194, alternating
  passes, sums of the smallest seconds): 21.203 s / 17.237 s = 1.230 on the 240; per size
  class 1.350, 1.314, 1.552, 1.301, 1.243, 1.043; 1.278 on the 31; 1.319 on the nine. Equal
  to the report.
- Largest engine seconds over HiGHS seconds from 1e6 nonzeros (same machine, same passes):
  against the HiGHS Stage 1 reference 0.27 today and 0.39 in batch form (the 240, 30
  instances), 0.21 and 0.30 (the 31), 0.25 and 0.39 (the nine); against stock HiGHS 0.15 and
  0.24, 0.12 and 0.17, 0.36 and 0.66 (sesia; 6 of 9 timed). Below 1e5 nonzeros: 114
  instances, 0.384 s to 0.513 s (1.334), largest 0.71 of the Stage 1 reference.
  neos-1122047: 3.23 times the Stage 1 reference in batch form. Equal to the report.
- Reductions from 1e6 nonzeros against HiGHS with all its cheap rules (stored runs on the 240):
  the engine M0 measured (`aa757b81f`, tag `s1c_m1sw`) leaves more on 12 of 30, as the report
  says. **Today's engine (tag `s1c_m2c`, with simple probing and the repaired parallel rows)
  leaves more on 9 of 30**; highschool1-aigio is no longer among them; the sum of the reduced
  nonzeros of the 30 is 70,503,835 against 70,247,697 for HiGHS.
- Not checked by me: the device figures, the model, the probes. Two audits recomputed them;
  their corrections (the fold missing in the device side of the break-evens; kernel cost lines
  2.6 to 3.2 times too low in the sum) are in the report.

## What has changed since the measured engine

- Every figure of M0 is of commit `aa757b81f`. The project branch has since merged simple
  probing, the parallel-row repair, the skew limit and the repaired structure check.
- The parallel-row repair added a third explicit fused multiply-add
  (`rules_parallel_rows.cpp:451`); the plan and the bit test count two (`numerics.hpp:60`,
  `implied.hpp:176`). The bit test and the self-test of M1 take the third.
- The node of most figures (viking-cr-194) is gone since 04:53 CET; the 176 GB of step files
  in its container are lost with it (the device-step results are stored; the files can be
  dumped again by the step tool). The new nodes are other machines: no M0 second is compared
  with a second measured from now on.
- The node scratch is 93% full (186 of 200 GB; this project holds 25 GB of it); the large
  scratch is not mounted in the containers. Large dumps cannot go to the scratch.

## Decided under amendment A14 (each with its reversal)

1. The work goes on in this frame. No part is redesigned.
2. Criterion 7's "host path at most 1.10 times today's per size class" is withdrawn as a gate
   (measured 1.23, 1.28, 1.32 with two of seven families). In its place: the host path is
   reported per size class at every milestone; the hard bound is the owner's rule (A13): from
   1e6 nonzeros the host path alone, as in a build without CUDA, is faster than HiGHS in the
   sum of the class. A target per size class below `device_min_nnz` is set after the complete
   batch engine has been timed and M3 has the new list form. Reversal: put a number back.
   The owner's decision D10 stays on the list.
3. The complete scratch batch engine is timed now (it never was): against the engine it was
   built on, in alternating passes on one machine, with HiGHS in the same passes; with it the
   probe of the cap of explicit propagation steps (16 today; 32, 64, 256) on neos-1122047 and
   dlr2. No new engine code.
4. Activities are recomputed (the owner's D4), with one mark per side (one mark per row costs
   1.270 on the 240). Rows above 8,192 entries are folded in chunks of 8,192 as a
   result-changing switch (`long_row_order`) with its hash gate in M3 (0 of 240 hashes change
   in the host probe). Reversal: the switch.
5. The list form of M3 must cost what the list holds: no list work for a family without work,
   no sort of each taken list, no mask scan over all lines per take. The gate of `list_order`
   is a strength report, not "240 of 240 equal hashes".
6. Hand-back (M7): no two-way hand-back; a one-way hand-down for states up to 16 MiB after
   eight or more low steps; the values come from the engine, not from the model. Thresholds
   per family, provisional: propagation 12,000 work units; row rules 8,000 listed rows; the
   others stay at their plan values until they are measured. A propagation step has two
   forms (sweep, row-driven); the column-driven form is dropped.
7. Criterion 5 is restated as a bound on device seconds and on the seconds of the host
   executor, with upload, landing and first touch reported beside it. M6 measures delivery and
   landing first. Whether the adapter takes device arrays or host memory is the owner's.
8. `device_min_nnz` stays at 100,000 (provisional). The acceptance factors of criterion 7
   stay proposals and are set after M7.
9. The reductions half of the gate for large instances is tested per instance from 1e6
   nonzeros against HiGHS with all its cheap rules, at M11 (my reading of "beat", not
   confirmed by the owner). Stock HiGHS is reported.
10. Both contraction options (`--fmad=false`, `-ffp-contract=off`) go on every source that
    includes an engine header, the adapter included. No stored or hashed double may be a NaN;
    no shared value function calls fmax or fmin on two zeros whose signs can differ.
11. Order. The stateless milestones of the numerical repair (S0, M1, M3, M2 of
    `numeric_defects/design/REPAIR_DESIGN.md`) come first on the host, as decided in Entry 70.
    M1 of the GPU plan starts from the head after them. M2 of the GPU plan (device state
    build; device code and the state's storage) starts when the timing run of point 3 has left
    slot a. M3 with the changes of points 4 and 5; the host parts of M11 after M1; M4 and M5
    after the timing run and the cap rule. Reversal: any other order; nothing is built yet.
12. The other plan changes of the report (its list of 25, in `m0/report.json`, field
    `plan_changes`) are taken as amendments AM-40 on, written into `PLAN.md` before M1 of the
    GPU plan starts.

## Open for the owner

- D10: a number for the host path, or none (point 2).
- What "beat HiGHS" means for reductions from 1e6 nonzeros (point 9).
- Device arrays or host memory for the result inside cuOpt (point 7).
- neos-1122047 under the batch order (weaker on 9,194 column bounds and 35,704 coefficients,
  2.75 times slower; small by the 1e6 line): a named exception for time, or a rule change
  (the cap probe of point 3 gives the facts).
- The scratch: 93% full, the large scratch not mounted in the containers.

---

# The report of the M0 workflow (its text, unchanged)

M0 REPORT: MEASUREMENTS FOR THE COMPLETE GPU ACCELERATION OF STAGE 1
Date 2026-11-29. Sources: the eight M0 tasks, the time model, the audit of the measurements, the audit of the conclusions. Plan: /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/design_summaries/gpu_mip_presolve/stage1_gpu_design/PLAN.md with amendments AM-1 to AM-39.

0. VERDICT AND HOW TO READ THE FIGURES

0.1 Verdict. Go on with named changes. Nothing has to be stopped and redesigned. The frame (batch steps, a host and a device executor with the same bits) is supported by every bit comparison that was made. The plan's own time criteria for the host path (1.10), the hand-back values, criterion 5 and one sentence of AM-22 are refuted. M1 and M2 can start. M3 starts with the changes of section 9. M4 and M5 wait for one timing run and two decisions.

0.2 Machines. Every figure in seconds names one of them.
V = node viking-cr-194 (container 60e1dd75aaed): 28 CPUs of a shared Xeon Platinum 8480CL, one H200 with 143 GB, nvcc 12.9.86, g++ 14.4.0. Other users load it; each series below names its load.
N47 = node ipp2-0047: 48 CPUs EPYC 7413, one H200, load 3 to 8. Lost at 19:39 UTC on 2026-11-28.
N43 = node ipp2-0043: 48 CPUs, CPU model not logged, load 3.5 to 5.4.
Mac = Apple M3 Pro, 11 CPUs, load 22 to 60 from other work. Mac seconds are not used here. The Mac gives hashes and counts.
No ratio divides seconds of one machine by seconds of another. The model of section 5 is the one marked exception.

0.3 Sets. The 240 (benchmark instances; 93, 21, 29, 67, 28 and 2 instances in the classes below 5e4, 5e4 to 1e5, 1e5 to 2e5, 2e5 to 1e6, 1e6 to 1e7, from 1e7 nonzeros; 'the 30' are those from 1e6). The 31 and the nine (testbed below and above 1e7 nonzeros). The 17 (local Mac dumps). Four status instances.

0.4 Kinds. 'Measured' = run by a task or an audit. 'Recomputed' = from stored result files. 'Model' = tools/m0_model of branch m0/model. Work unit W = 8 per live listed line + its entries.

0.5 The engine that was measured is commit aa757b81f. The project branch has moved since: 53 commits, 11 engine files, 1,504 lines added and 268 removed in src and include (simple probing, the parallel-row repair and the seed triage were merged between 2026-11-28 17:49 and 2026-11-29 02:24; I read the log and the diff statistics only). 'Today's engine' below is aa757b81f. The inventory, the stored hashes and the base seconds are of that commit.

0.6 What I checked myself, on the Mac, from stored files (nothing was run on the node, no engine was built):
- Device steps: 57,768 compared arrays and values, 1,094 device form runs, 0 differ (225 result files). Break-evens with and without the fold. Counts of steps where the host is faster.
- Device kernels: the fitted lines against the summed measured seconds (records.csv, 50 instances).
- Model: rerun with the kernel lines scaled to their summed seconds; the hand-back variants, the stress runs and the hold-out of the conclusion audit; the parallel-rows break-even with a calibrated line.
- Host path: the timing tables; sums per size band and every HiGHS ratio recomputed from the per-instance tables.
- Family probes: which modes ran on which machine; mode 239 on the 240; the rare-rule counters and their names in the source.
- State probes: the summary table. Bits: both node summaries and the link-order file. The cap of 16 explicit steps (rules_propagation.cpp:48 at aa757b81f). Branch tips on the fork; the state of the prototype worktree.

1. DO THE SHARED VALUE FUNCTIONS GIVE THE SAME BITS? YES, WITH TWO NAMED EXCEPTIONS

1.1 Bit test (measured; generated inputs, 32 cases, 21 header functions, special values plus 10,485,760 random inputs per case; N47 and V, one H200 each). With contraction off (nvcc --fmad=false, host -ffp-contract=off): 0 of 358,007,989 inputs differ in each of five builds on each node, 0 of 3,580,079,890 in all. The audit rebuilt the test with two other seeds on V: 0 differ.
1.2 With nvcc's default contraction the test fails as required: 11,646,216 of 358,007,989 inputs (implied_tolerance, candidate_slack, integral_term, integral_side and three copies of state arithmetic). cuOpt's CUDA flags hold no --fmad=false today, so a device source of the engine would fail there in the same way; with --fmad=false and -ffp-contract=off added it passes (0 inputs; applied in the standalone project, not built inside cuOpt).
1.3 Not the host's bits by nature. (a) The bits of a NaN (about 1.01 million inputs per run; they also differ between debug and optimised device code and between x86-64 and aarch64). (b) std::fmax and std::fmin of two zeros of opposite sign: 5,211,049 of 10,531,689 inputs differ between the device and x86-64 glibc. No shared value function passes such a pair today.
1.4 Lane fold. Device against the engine's activities: 0 of 3,040 generated rows differ (0 to 100,000 entries, 0 to 100,000 infinite terms), as one thread per row and as a thread group (N47, V). The audit added 1,880 rows up to 200,000 entries with 65,535 to 65,538 infinite terms: 0 differ (V). On real instances: 0 of 38,731,171 rows differ per pass and variant (50 instances: the 31, the nine, ten of the 240; V). A wrong merge order is caught on 1,851 of 3,040 rows.
1.5 Real device steps against the host batch step (V, H200): 0 of 57,768 compared arrays and values on 225 dumped steps (ten named instances 67 files, five instances from 5e4 to 1e5 nonzeros 22, the 30 117, three of the nine 12, a special model 7), 0 of 182,772 over all passes. The audit's own comparison program on 20 real and 5 special step files, with exactly 1, 2, 65,535, 65,536 and 65,537 infinite terms: 0 differ. The device code uses no floating-point atomic.
1.6 What these comparisons do not cover. No dumped step has a kept row, a cut crossing, an infeasible outcome or a host refresh. Tombstones are not written on the device. One GPU type (H200). One compiler set. Nothing ran inside cuOpt's build. No engine step exists on a device.
1.7 The host prototype departs from the plan, not the device: activities after a step are updated sums, not folds, on 39,216 of 8,244,772 sides in 26 steps (AM-15 is needed and not yet followed).
1.8 Compile and library checks (measured, N47 and V). No atomic for 8-bit integers; for 16 bits only atomicCAS on unsigned short; 64-bit atomicMin exists. thrust and cub sums of doubles are repeatable but never the host loop's bits (0 of 5 sizes).
1.9 Link order. A second object that includes the engine's header without -ffp-contract=off changes the engine's bits by link order (integral_term 3e4dde55db858a2c against ...2d; g++ 14.4 on V, Apple clang on the Mac). So every source that includes an engine header needs both options.
1.10 Self-test (AM-17): 48 inputs, 23 stored words. Host 95 ns per call (N47, load 7.7) and 133 ns (V, load 47); device 181 and 228 microseconds per call. The list in AM-17 is wrong as written: contraction shows in the alias offset, integral_term and implied_tolerance, not in dd_add_product, the candidate or the fold.

2. THE COST OF A STEP ON THE DEVICE AND ON THE HOST, AND THE BREAK-EVENS

All of section 2: V, one H200, measured unless said. Device steps: load 25 to 98 in the first pass, 11 to 45 in passes 2 to 5; five passes on the named and mid instances (89 steps), two on the 30, one on the nine; 30 repetitions (host 10 on the 30 and 3 on the nine, device 10 on the nine). Kernels: load 10 to 100 (median 25), five passes, smallest. The host side of every comparison in 2.1 to 2.5 is the batch prototype's step (FIND + APPLY, one thread), not today's loop.

2.1 Fixed cost of a step (steps with at most 2,000 listed entries; median per class 5e4 to 1e5, 1e5 to 2e5, 2e5 to 1e6, 1e6 to 1e7; one to four steps per class):
row rules 51.4, 43.1, 34.8, 34.4 microseconds;
propagation as a sweep over all columns 73.9, 57.3, 109.5, 109.4; row-driven 82.5, 70.5, 129.5, 56.1; column-driven 117.9, 97.0, 212.2, 53.0;
the fold after a step 11.6 to 12.5 without a marked row, 16.6 to 49.0 in the median with marked rows (213 from 1e7).
Parts: a read-back 10.7 to 11.4, the reset 5.7, a selection 12 to 42. Mocks: an empty kernel with a wait 6.3; with a read-back 10.8; eight kernels and one read-back 21.8; the same as a CUDA graph 17.0, with new node parameters 21.4; a command to a resident kernel 1.3.
The plan's model assumed 100 to 250 microseconds per cascade step.
2.2 Cost per unit (median per class). Propagation: device 0.050 to 0.131 ns per work unit, host 8.3 to 12.3 ns. Row rules: device 0.029 to 0.465 ns per unit or 1.15 to 3.36 ns per listed row; host 0.17 to 1.68 ns per unit or 7.7 to 16.1 ns per listed row. The work unit fits propagation; for the row rules the host cost follows the listed rows, and the per-unit figures scatter by a factor of seven. Today's loop on the same machine costs the host 6.55 ns per unit in propagation and 3.58 in the row rules; the batch prototype 10.38 and 6.44 (the 240).
2.3 Break-evens. The task left the fold out of the device side while the host step includes its activity update. The audit corrected this; I recomputed it from the 218 step files. With the fold:
propagation (sweep) 10,464, 8,839, 13,469, 9,944, 10,352 work units in the classes 5e4 to 1e5 up to from 1e7 (without the fold the task had 9,049, 6,849, 9,559, 8,947, 7,603). The host is faster on 13 of 109 steps, none above W = 12,340. The threshold with the smallest summed seconds is 13,003; the sum is flat within 1% from 0 to 13,003.
row rules 45,422, 162,869, 176,701, 107,882, 349,356, 72,914 work units (below 5e4 up to from 1e7). The host is faster on 52 of 109 steps, the largest with 21,732 listed rows. Smallest summed seconds at 100,225, within 1% from 11,652 to 137,052. In listed rows the break-even is 3,200 to 9,000 without the fold.
2.4 Whole steps. First step of three of the nine: propagation host 1.852, 1.962, 0.535 s against device 5.6, 11.3, 4.9 ms (sesia, hawaiiv10-130, dlr2: 329, 173, 108 times); row rules 12.6 to 65 times. Summed over the dumped steps with the fold (recomputed): propagation host 8.328 s against device 0.061 s; row rules 1.045 s against 0.044 s. Late small steps cost the device 35 to 95 microseconds where the host needs 0.1 to 13.
2.5 Form of a propagation step. The sweep is the fastest form on 98 of 109 steps, the row-driven form on 7 (narrow lists on models from 1e6 nonzeros), the column-driven form on 4. The plan's comparison (H6) is wrong on 24 steps at its best factor. The smaller of the fitted cost lines is right on 101 and within 0.6% of the best sum. The row-driven form reduces serially per column and is up to 25 times slower than the sweep on wide steps.
2.6 One long row. A sequential scan of a row of 65,600 entries costs the device 8.0 ms in a row-rule step that takes the host 2.3 ms (special model).
2.7 Hand-over of the whole state. Pageable memory that exists: 1.0 to 8.8 ms down and 1.1 to 12.9 ms up below 1e7 nonzeros (5.7 to 13.8 GB/s down); the 5.8 to 7.2 GB states of three of the nine 0.35 to 0.45 s down and 0.62 to 0.77 s up; pinned 0.11 to 0.14 s. Creating the host memory in the call adds 0.39 to 0.45 s per GB pageable (first touch) and 0.26 to 0.32 s per GB pinned.
2.8 Kernels over whole models (50 instances: the 31, the nine, ten of the 240). The task's fitted lines (for example fold 13.7 microseconds + 0.0127 ns per nonzero) understate the summed measured seconds by 2.6 to 3.2 times for fold, scan, keys and the parallel-rows step (audit; I recomputed 2.57, 2.66, 3.16, 2.75). I therefore give medians per size class (below 2e5, 2e5 to 1e6, 1e6 to 1e7, the nine):
fold of all rows 17.0, 25.2, 120.5, 1,131 microseconds (0.139, 0.043, 0.057, 0.024 ns per nonzero); the engine's fold on the host 4.3 to 7.6 ns per nonzero in the same runs;
tightening scan 24.7, 47.6, 163.1, 2,013 microseconds;
one parallel-rows step without application 196, 229, 372, 2,118 microseconds;
rebuild of both stores 192, 217, 490, 3,846 microseconds (its line holds: 173 microseconds + 0.0925 ns per nonzero);
status record by reductions over all lines 52 microseconds + 0.052 ns per line (line holds): 2.4 to 2.9 ms on sesia and dlr2.
Mask compaction 19 to 62 microseconds at any size. A flag test over all lines is cheaper below about 1e7 nonzeros and 2 to 4 times dearer on the nine. A per-column merge costs about 100 microseconds up to 1,000 new entries, then about 0.09 ns per moved entry; the sort of the whole store wins only when the touched columns hold about the whole store, or below about 4e5 nonzeros.
2.9 Rows above 8,192 entries. One block of 256 threads per row costs 1.3 to 2.5 ns per entry: 9.48 ms for the row of 3,732,481 entries of neos-4332810-sesia (93% of that instance's fold). In chunks of 8,192 entries it takes 54 microseconds. The chunk order changes the stored words of 81 of 2,589 long rows of the 240 at the state build, hi + lo of none, and none of the 240 hashes (Mac host probe).
2.10 Not measured on a device: any candidate or apply kernel of tightening, dual fixing, parallel rows, the alias pipeline, the singleton columns; a device forest; the hash; the output; a second GPU type.

3. WHAT BATCH STEPS AND THE STATE WITHOUT HISTORY DO TO THE HOST TIME

3.1 Batch prototype (GPRS_BATCH=7: row rules and propagation as batch rounds, every list ascending; two of seven families) over the project branch's build. V, measured, five alternating passes (the nine two), sum of the smallest seconds; load 16.5 to 42.6 (the 240), 23.4 to 30.8 (the 31), 10.3 to 43.1 (the nine).
the 240: 21.203 s against 17.237 s = 1.230 (per pass 1.217 to 1.250). Per class 1.350, 1.314, 1.552, 1.301, 1.243, 1.043.
the 31: 5.365 s against 4.198 s = 1.278 (per pass 1.275 to 1.295). Classes 1.377, 1.469, 1.236, 1.278.
the nine: 108.26 s against 82.06 s = 1.319 (1.314, 1.320).
The plan had 1.12 from the Mac. The ceiling of 1.10 is missed in five of six classes on the 240, in all four on the 31 and on the nine. 103 of the 127 instances of at least 10 ms on the 240 are above 1.10.
3.2 Where the cost sits (second series, the 240, V, load 30). Ascending lists alone 1.140; batch rounds alone 1.127; both 1.238. Per family: row rules 1.82, propagation 1.85 (the nine 2.20 and 2.11). Three families that do no rule work pay 0.70 s of the 3.97 s more on the 240 and 5.3 s of 26.2 s on the nine, only for sorted lists.
3.3 By instance (V). neos-1122047 0.096 to 0.265 s (2.75; the audit's rerun 2.90). neos-4332810-sesia 17.4 to 32.1 s (1.84). map10 1.81. unitcal_7 1.63 (audit 1.74). dlr2 15.6 to 24.4 s (1.56). For instances below 0.1 s the base seconds move by about 10% between series.
3.4 Below 1e5 nonzeros, where the plan uses the host path: 114 instances of the 240 go from 0.385 s to 0.513 s (1.334). From 1e6 nonzeros: 12.263 to 14.571 s (1.188).
3.5 AM-1 and AM-2 on top (GPRS_BATCH=31): 1.236, 1.279, 1.326. The difference is inside the spread.
3.6 Two builds of the same batch form differ. The prototype build gives 1.319 on the nine; the port in the family-probe build (the same rounds and lists plus the tightening step) gives 1.218 in one rough pass on V (sesia 1.59 against 1.84). About 0.1 comes from the implementation alone.
3.7 State without history. N47, measured, three alternating passes on the 240 and the 31, one on the nine. Ratios are to the probe build's own base, which is 1.9% slower than the project build (audit).
activities as values with a lazy fold, mark per side: 1.015 (the 240), 1.040 (the 31), 1.028 (the nine);
the same with one mark per row: 1.270 on the 240 (s100 10.4 times, ns1952667 15.3 times);
ascending lists by a mask scan: 1.032, 1.040, 1.034 (unitcal_7 2.93 times); by a sort of the list 1.098 on the 240 (N43);
row sums as lane folds: 1.015 on the 240; sorted storage, as an emulation at call boundaries: 1.005;
all four: 1.069 (the 240), 1.102 (the 31), 1.072 (the nine). Against the project build 1.090 and 1.120 on the 240 and the 31 (audit).
3.8 Structural families as batch steps (leaders, alias batch, singleton steps, tightening step): one rough pass with several instances at a time. Four together 1.02 on the 31 (N47), 1.11 on the nine (N47 and V). The audit timed them on 18 instances of the 240 plus usafa on V in five passes: 1.038. These are not timings for a decision.
3.9 The complete batch engine (all seven families, lists, state changes) was never timed and never run on the 31 and the nine. Mode 239 of the family-probe build ran on the Mac for counts only.
3.10 Overheads of today's engine (V, measured): state build 7.25 s, storage 1.00, output 0.91, hash 1.01 of 17.24 s on the 240; 33.9, 3.7, 3.8, 4.2 of 82.1 s on the nine. Crush plus postsolve of one point: 0.028 s next to 17.9 s of presolve on the 240, 0.41 s next to 84.6 s on the nine, at most 1.7% of an instance (dlr2). The adapter was not measured.

4. WHAT BATCH STEPS AND THE STATE WITHOUT HISTORY DO TO REDUCTIONS

4.1 Off positions. Every scratch switch off gives the stored result of aa757b81f: 240 of 240 on the Mac for each branch, and 240, 31, 4 and 9 on the node where it was run. The audit rebuilt seven trees and confirmed 40 of 40 dumps each.
4.2 Batch rounds of row rules and propagation (counts; Mac and node agree). 6 of 240 hashes differ, no instance larger; momentum1 65 rows fewer, neos-1122047 2 fewer. 2 of 31 and 1 of 9 (dlr2) differ, no size. Rounds 2,263 to 2,420 (row rules), work +2.8% on the 240. On random models 32 of 120,000 end larger and 47 smaller.
4.3 Strength of the models that differ. The batch model is the tighter one on 6 of 7 instances (dlr2: 8,634 upper bounds). On neos-1122047 today's order is much tighter: 4,822 lower bounds, 4,372 upper bounds, 35,704 coefficients; tightening findings fall from 71,994 to 7,238. In primal-only mode dlr2 keeps 712 more columns in batch form.
4.4 AM-1 and AM-2. No hash, size or count changes on the 240, the 17, the 31, the four and the nine, because no crossing occurs there (both counters are 0). The four hand-made models of AM-1 behave as the amendment says. AM-2 has no effect in the two prototyped families; its cases are in the bound transfer, which is not prototyped.
4.5 State without history (hashes). Activities as values: 0 change on the 240, the 17, the 31, the nine. Row sums as lanes: 0. Sorted storage: 0. Ascending lists: neos-1122047 and supportcase12 (the 240), supportcase12 (the 31), dlr2 (the nine). Cause: a propagation visit reads bounds that earlier visits of the same call wrote, and an explicit bound moves at most 16 times.
4.6 Structural families (the 240 and the 17 on the Mac, the 31 and the nine on the node; default and primal-only mode). No instance changes its size under any of the four changes; geometric means 1.000000. Hashes that differ on the 240: leaders 0; alias batch 8 (rounding, at most 4.4e-16); singleton columns in two steps 2 (supportcase12: 8 column bounds up to 2.8e-4, mixed; supportcase7: rounding); tightening step 0 with today's budget test and 1 with the budget between steps (neos-2075418-temuka goes from unchanged to reduced, tightening work +16.5%). On the nine: hawaiiv10-130 under leaders (other rows kept), dlr2 and sesia under the alias batch (rounding).
4.7 The complete scratch batch form (mode 239), the 240, Mac, recomputed: 16 hashes differ, none larger, 2 smaller, 1 status change (temuka).
4.8 Fused cascade. 3,243 waves against 6,966 steps on the 240 (0.47) but 960 against 1,093 on the nine (0.88); 12% to 15% more cascade work; lectsched-5-obj 61 rows larger; weaker coefficients on four instances. The rejection in section 12 of the plan stands.
4.9 Rules that no instance set exercises: a cut alias map (AM-4), the saved-entry prefix and the forcing-column claim (AM-10), a second leader round, a chained subtraction. Their counters are 0 on all five sets. '0 of 240' proves nothing for them.
4.10 Two defects of the leader form were found and repaired in the probe: the subtraction step needs a reservation on targets, and the kept row must be chosen among the rows whose fixed terms hold the tolerance.
4.11 Column store. It reaches 2.051 times the input nonzeros on the 240 (neos-950242; 11 instances above 1.61) and 1.555 on the nine (sesia).
4.12 Checks. Exact oracle: 0 failures in 480,000 models per batch position, 3.6 million per state switch, 7.2 million per family probe mode (Mac). Unit tests that fail under a new form because they assert today's order: 7 (batch rounds), 26 (lazy fold), 1 (lists), 12 (leaders), 2, 3, 1.

5. THE TIME MODEL WITH MEASURED INPUTS (ALL OF THIS SECTION IS A MODEL)

5.1 What it is. One line of the step file per step; device seconds from the fitted lines of sections 2.1 to 2.8; host seconds of the batch prototype; copies and first touch from 2.7. All on V, except that 2% to 4% of every modelled total from 1e5 nonzeros are a device state build from stored runs of another H200 machine whose host name is not in the files. So a modelled factor is not a ratio of seconds of one machine. No engine step of the plan has run on a device.
5.2 Correction. The model used the kernel lines of 2.8 uncalibrated. I reran it with those four lines scaled to their summed seconds. Today over hybrid, the plan's rule, result in host memory, low / central (stored central in brackets):
the 240: below 5e4 0.73 / 0.74; 5e4 to 1e5 0.75 / 0.76; 1e5 to 2e5 0.97 / 1.23 (1.27); 2e5 to 1e6 2.64 / 3.79 (3.99); 1e6 to 1e7 7.23 / 10.74 (11.08); from 1e7 15.4 / 21.3.
the 31: 0.71 / 0.73; 0.65 / 0.80; 2.60 / 3.92; 7.95 / 11.95.
the nine: 9.26 / 12.50 (12.69). With device arrays instead of host memory the stored model gives 14.9 / 24.0 on the nine and 11.3 / 22.5 for 1e6 to 1e7.
The first two classes are the measured host path, not a model.
5.3 What the modelled seconds are, from 1e6 nonzeros (stored model, central): copies and first touch of host memory 67% (the 240, 1e6 to 1e7) to 79% (the nine); device 21% to 33%. The cost of a step does not set the factor there. Delivery does.
5.4 How far to trust it. The check '0.99 and 1.00 against the 218 measured steps' is in-sample. On held-out halves the summed measured seconds are 0.55 to 1.25 of the predicted ones (my rerun) and 0.83 to 1.50 (measurement audit). 0.44 of 2.94 modelled seconds on the 240 and 0.69 of 6.47 on the nine rest on old figures or proxies; in the class 2e5 to 1e6 it is 27%. Stress on the low setting (my rerun): unmeasured parts at 3 times their old figure give 2.02, 6.27, 8.28 for 2e5 to 1e6, 1e6 to 1e7 and the nine; at 10 times 1.08, 4.18, 5.74; copies and first touch doubled 2.10, 4.97, 5.81.
5.5 Named instances (model, central, milliseconds: today | host path | every step on the device). unitcal_7 26 | 42 | 259. momentum1 20 | 29 | 16. neos-1122047 96 | 265 | 24. snp-02-004-104 156 | 258 | 65. sesia 17,414 | 32,114 | 690. dlr2 15,620 | 24,413 | 1,362. waipa 15,131 | 15,323 | 2,099. None of the six instances that AM-25 names is slower than its host path on the device. unitcal_7 is the one instance that needs a way down.
5.6 A figure of the model's report that its files do not support: '7.4 s as sweeps, 0.08 s row-driven' for the 802 propagation steps of waipa. The model's own lines give about 3.2 s and 0.16 to 0.27 s. waipa was not dumped; no step of it ran on a device.

6. THE THRESHOLDS THAT FOLLOW

device_min_nnz (plan 100,000). The summed modelled seconds of the 240 are smallest at 36,440 (central), 131,218 (low), 18,200 (high); flat from 2e4 to 1e5 (2.66 to 2.78 s); 3.25 s at 2e5. Host side measured, device side a model of two of seven families. Keep 100,000.
T_down propagation (plan 20,000). Break-even 8,839 to 13,469 with the fold, measured on both sides. 20,000 is 1.5 to 2.3 times above. Proposal 12,000.
T_down row rules (plan 20,000). Break-even 45,000 to 349,000 work units, or a few thousand listed rows. 20,000 is below it. Proposal: a threshold on listed rows near 8,000, or 100,000 units; settled only within a factor of four.
T_down tightening and dual fixing (plan 20,000). Model 18,700 to 21,000 central, 36,000 to 48,000 low; the apply is a proxy. Keep.
T_down parallel rows (plan 200,000). 16,464 with the fitted line, 166,188 with the line scaled to its summed seconds (the 240, my rerun), 344,338 low. No value follows. The model's statement that 200,000 is twelve times too high does not hold.
T_down doubleton and singleton columns, T_up, forest thresholds: not measured.
Hand-back (plan: two low steps, return at 200,000, cap 16 MiB). On the 126 instances of the 240 from 1e5 nonzeros (model, central): 2.430 s with the plan's values (105 switches on 36 instances) against 2.264 s with no hand-back. With T_down 5,000, T_up 13,000 and 8 low steps: 2.059 s and criterion 6 broken on none. One-way down after 128 low steps: 2.057 s, one instance switches. The best single hand-back pays on 1 of 126 instances (unitcal_7, 12.6 MiB). So the values fail, not the cap.
Form of a propagation step: sweep or row-driven by the smaller cost line; no column-driven form.
Rows above 8,192 entries: chunks of 8,192.
Length cap of a sequential scan in a row: needed; no value yet.
Column store reserve: 2.05 times the input nonzeros, or a compaction rule.
Column re-sort: on moved entries near the size of the store; below about 4e5 nonzeros always the whole sort.
Work list: compaction or flag test by line count (about 1e7 nonzeros).

7. WHAT THE OWNER'S GATES NEED

7.1 Large instances (from 1e6 nonzeros) beat HiGHS: time. Measured on V, HiGHS in the same passes (the nine: HiGHS once, after the engine passes). Largest engine seconds over HiGHS seconds:
against the HiGHS Stage 1 reference: today 0.27 (the 240, 30 instances), 0.21 (the 31, 10), 0.25 (the nine); batch prototype on the host 0.39, 0.30, 0.39;
against stock HiGHS: today 0.15, 0.12, 0.36 (sesia); batch prototype 0.24, 0.17, 0.66. Stock HiGHS was not timed on dlr2, hawaiiv10-130 and waipa, and reached its limit on 34 of 240, 7 of 31 and 4 of 6, where the ratio is an upper bound.
No large instance is as slow as HiGHS in any position. The device is not needed for this half of the gate. It needs: the host path of the complete batch engine must not take sesia to stock HiGHS (0.66 with two families); stock HiGHS timed once on the three missing instances; a statement that the gate is for a warm call (the device context costs 0.68 s once per process in stored runs and is in no figure).
7.2 Large instances: reductions (counts of stored runs, recomputed by the model task and the audit). Against the HiGHS Stage 1 reference the engine leaves more rows, columns or nonzeros on 0 of 30, 0 of 10, 0 of 9. Against HiGHS with all its cheap rules, where Stage 1 ends by the decision of 2026-11-28: 12 of 30, 7 of 10, 4 of 9 (highschool1-aigio 3.04 times the nonzeros, sesia 2.30, supportcase12 1.76, the others at most 1.06). Against stock HiGHS: 22, 9, 8. This half needs M11 and a per-instance gate there. M11's gate today is a geometric mean of 0.99.
7.3 Small instances (reported, no hard gate). Below 1e5 nonzeros the host path of the batch prototype is 1.31 to 1.35 times today's; none of the 114 instances is slower than HiGHS in that form (largest 0.71 of the Stage 1 reference). neos-1122047 (163,640 nonzeros) is 1.18 times the Stage 1 reference today and 3.23 times in batch form (0.81 and 2.24 of the allowance 1.2 t + 0.02 s; 0.25 and 0.70 of stock HiGHS). In the model the class 1e5 to 2e5 is slower than today in the low setting (0.97 on the 240, 0.65 on the 31), and unitcal_7 is slower than today under every rule (26 ms to 43 to 50 ms).
7.4 Stage 1 ends with all designed cheap column rules. M0 measured nothing on the nine unbuilt rules. Their step forms have no reduction figure and no time figure.
7.5 The adapter at the end. Not measured. What M0 adds: from 1e6 nonzeros the modelled hybrid is mostly upload, download and first touch, so the form of delivery (device arrays, pooled or pinned memory) carries the factor. It should be measured first in M6, even if the conversions are optimised last.

8. THE PLAN AGAINST THE MEASUREMENTS

Confirmed: AM-3 (extended to NaN bits), AM-11 (deferred strengthening changes 0 hashes), AM-13 (16 loops; both switches change 0 hashes), AM-16, AM-17 (with a corrected self-test list), AM-19, AM-26, AM-36 (undo and crush on the host for a measured reason), the rejection of the fused wave, D4 (activities recomputed: 0 hashes, 1.015 to 1.040 on the host).
Confirmed on models only, never exercised by an instance: AM-1, AM-4, AM-6, AM-10.
Confirmed in reductions with additions needed: AM-5.
Refuted: AM-27 in size (1.04 to 1.55 measured, not 1.05 to 1.23; neos-1122047 at 2.24 of its allowance, not 1.13); criterion 7 'host path at most 1.10'; the hand-back values of H3; criterion 5 with the landing inside (30%, 67%, 79% host seconds in the model); the sentence of AM-22 that the result above 1e6 hangs on the device cost per unit; AM-29's 1.61; H6 as written; AM-24's 90% target under the plan's values (89.7% and 87.5%).
Replaced by figures: AM-21 and AM-22 (section 5.2). The proposed factors 1.5, 3, 4 and 5 are below the low setting.
Open: AM-2 (bound transfer), AM-14 (the work function is not defined; W does not track the row rules), AM-20 (five functions that take the state are not split), AM-30 (campaign rate, adapter seconds), AM-35 (cap value).
Not touched by M0: AM-7, 8, 9, 12, 18, 23, 31, 34, 37, 38.
Of AM-33: (a) done outside the engine; (b) partly (no candidate or apply kernel of five families); (c) done; (d) done on another machine than (c); (e), (f), (h) done; (g) done for today's order. The step-hash harness, the screened union mode and the memory resource interface of the old M0 text were done by no task.

9. WHICH MILESTONES GO AHEAD, AND IN WHICH ORDER

9.1 Now: M1 and M2, as planned, from the present head of the project branch (0.5). M1 adds: both contraction options on every source that includes an engine header; the corrected self-test; no NaN in a stored or hashed double; no fmax or fmin on zeros of unknown sign; the split of the five state functions; the re-anchoring of the wrong engines.
9.2 Before M4: one timing run of the complete scratch batch engine (mode 239 of the family-probe build against the project build, five alternating passes on the 240, the 31 and the nine, HiGHS in the same passes; about an hour of lock time, no new code). Then the owner's answer on the ceiling (D10). Then the rule for the cap of 16 explicit steps under the batch order (neos-1122047).
9.3 M3, with these changes: activity mark per side; activities after a step are folds on both executors; long rows in chunks, with its hash gate; a list form whose cost follows the list (no list work for a family without work, no sort of each taken list, no mask scan over all lines per take). The gate of list_order cannot be '240 of 240 equal hashes'. The gate of the budget switch expects the status change of neos-2075418-temuka.
9.4 Host parts of M11 right after M1, with a per-instance gate from 1e6 nonzeros.
9.5 M4 and M5 after 9.2. M5 adds the two rules of 4.10 to AM-5 and makes unit models and a campaign profile for each rule of 4.9 a condition of its gate.
9.6 M6: delivery and landing measured first; the device state build timed on the measurement node in one series with the engine; the status record from the lists of a step. M7: sweep and row-driven forms with a group reduction, the length cap, no two-way hand-back until an instance beside unitcal_7 needs it. M8 to M10 as planned; their T_down values come from their own measurements. M12: the flags and the bit test inside cuOpt's build.

10. WHAT IS STILL A MODEL OR NOT MEASURED

Every factor of the hybrid against today. The device side of device_min_nnz. The break-evens of five of seven families. Every hand-back variant. The host time of the complete batch engine. Step counts of five families (they are today's loops). T_up, the forest thresholds, the length cap. A device figure for the alias pipeline, the singleton columns, the hash, the output and every apply but those of row rules and propagation. Device steps below 5e4 nonzeros and on six of the nine. A second GPU type. Anything inside cuOpt. The adapter. HiGHS with all cheap rules in seconds. Solution quality under the batch order. The 17 in every timing.

11. WHAT FAILED, AND AUDIT FINDINGS THAT ARE OPEN

11.1 Open and serious (each checked in the stored files, section 0.6): the host-path ceiling; the complete batch engine untimed; two builds of one batch form 0.10 apart on the nine; the hand-back values; criterion 5; the reductions half of the large-instance gate; neos-1122047 under the batch order; the host cost of ascending lists; contraction options and link order; the empty gates of the rare rules; kernel cost lines that understate the sums (corrected here in 2.8, 5.2 and 6).
11.2 Open and minor: seconds of another machine inside the model and in five side comparisons of the tasks; the fixed cost per class rests on one to four steps; three per-instance ratios of small instances not reproduced within 3%; the bit-test result files do not name their host; the special step model has no row with exactly 65,535 to 65,537 infinite terms (the audit's model closed the gap, 0 differ).
11.3 Process facts that touch the data. The first node was lost; the series are on three machines. The lock helper is not fair (waits of 12 to 34 minutes; one hold of 467 s). Four tasks had a second instance in the same worktree for about 25 minutes. The prototype branch is at 7b0660504, not at the reported a384aa272, and its worktree holds 44 uncommitted result files. 176 GB of step files lie in the container's /tmp on V and can be lost; the scratch is 92% full. No task wrote HISTORY.md or ASSUMPTIONS.md.

12. FILES

Branches on the fork: m0/bits 4f51bfbec, m0/prototype 7b0660504, m0/prototype-node aec7746f6, m0/device-steps b6907c1ac, m0/device-kernels d8ff363de, m0/probe-state 5a1d65328, m0/probe-families 6c685e571, m0/model c8d477a90.
Results: /Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_1b0da8f9-132-N/gpu_presolve/results/gpu_s1_m0/ with N = 1 probe-state, 2 probe-families, 3 bits, 4 prototype, 5 prototype-node, 6 device-steps, 7 device-kernels, 8 model.
My checks: /private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/gpu_s1_m0/report (be_json.py, calib_check.py, par_be.py, and reruns of the audit's handback.py, handback2.py, stress.py, holdout.py on a copy of the model).
Audits: /private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/gpu_s1_m0/audit-measurements and /private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/gpu_s1_m0/audit-conclusions.
