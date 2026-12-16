# GPU LP presolve: history log

This log belongs to the LP presolve that replaces PSLP in cuOpt's LP solve path. The work
started on 2026-12-14 in a fork of the presolve-core session, on its own slot and branch, so
it has its own log. The log of the presolve core and of the MIP presolve is `../HISTORY.md`.

## Entry 1 — 2026-12-14 — A GPU LP presolve in the LP solve path, measured against PSLP on 19 LPfeas models

### User message (verbatim)

> based on the work we did on mip presolve. i want to create a complete LP presolve as quickly
> as possible that performs better than pslp on mittleman LPfeas problems on cuopt in terms of
> solve times.
> https://github.com/dance858/PSLP
> try to work on a separate slot than the other agent not to interfere GPUs. so basically
> replace pslp with a gpu presolve (you don't have to do 1:1 copy, get inspired by recent
> papers and highs). make sure it is high performance and overheads are mostly eliminated. i
> am afk, so just do it. i will come back in 3 hours to check on it and i can answer your
> questions then.

### Where the work is

- Branch `gpu-lp-presolve` on the fork, four commits on top of the presolve core
  `38a13bd134f35d6336a64129ba9690e4e526fa90`:
  `ec69df4c063d27a8566453f72976809e79c52c4e` (LP path, dual fixing, slack columns),
  `03c6cd839820a9999d730ddb0f59b281403d7a93` (fold, parallel rows, forcing rows, free
  singleton columns), `e4de528b8a3c9c30d21c208791ecacff12c0b0a8` (implied free penalty
  columns, second parallel-rows pass, bounded forcing duals),
  `be7324741697ee5b473b71613c08957dbbb27ac8` (empty reduced problem, forcing chains without
  duals, fixes of the end-to-end check).
- Worktree `cuopt-wt/lp-presolve`, slot b, node viking-prod-217 (one NVIDIA H200, 28 CPU
  threads). Release build tree `/tmp/lpp/build` on the node's local disk; the benchmark
  scripts and logs are in `/tmp/lpp` and are lost with the reservation.
- The presolve-core session (slot a, branch `gpu-presolve-core`) was not touched.

### What was built

1. LP solve path (`cpp/src/pdlp/solve.cu`): presolver kind `CUOPT_PRESOLVE_GPU` (3),
   `--presolve 3` in `cuopt_cli`. The default presolver is still PSLP. The problem goes in on
   the device and the reduced problem comes out on the device (`presolve_lp`), the solution is
   undone by `undo_lp`. The second LP path in `solve.cu` (from the MPS model) is not wired.
2. Stages of `presolve_lp`, in this order:
   - LP folding (`lp_fold.cuh`): colour refinement on the device. A round hashes every entry
     with the class of its column, sums the hashes per row as a difference of prefix sums, and
     numbers the rows by (old class, sum); the same for columns. The result is checked: sides,
     bounds and costs exactly against the first member of each class, the matrix part with a
     second, independent 64-bit hash. Taken when rows plus columns shrink by 1%.
   - Parallel rows (`lp_rows.cuh`): rows grouped by a hash of their columns and of their
     entries divided by the first entry, compared entry by entry with the group's first row;
     the kept row takes the tightest sides. Run before the rules and again on what the rules
     leave.
   - The presolve core's rules, with these additions made here: columns fixed by the
     objective (dual fixing), slack columns (no cost, or in an equation, or with a cost in an
     inequality when the bound in the way is infinite or implied by the row), forcing rows.
3. Postsolve on the host: primal values, row duals and reduced costs. Fold: a column takes the
   value of its class, duals and reduced costs are shared evenly. Parallel rows: the dual of a
   kept row goes to the row the active side came from, divided by the ratio. Forcing rows:
   the smallest dual of the right sign that leaves no column of the row with a reduced cost
   pointing away from its bound, up to a limit (see the findings).
4. Tests: 22 unit tests on small models with hand-computed primal and dual values (each on
   the device and on the host, compared byte by byte); the sweep test got an end-to-end check
   of the LP path (`PRESOLVE_CORE_LP_PATH=1`): presolve, solve of the reduced LP, undo, and
   the undone solution measured on the original problem.

### How it was measured

- Instance set: the 19 of Mittelmann's 49 LPfeas models that are on the dev scratch (12 from
  `datasets/linear_programming`, 7 MIPLIB ones solved as `--relaxation`). The other 30 need a
  download. Machine: slot b, viking-prod-217, one NVIDIA H200, release build.
- Mode: the one of `benchmarks/linear_programming/utils/benchmark_lp_mittelmann.sh`, i.e.
  `CUDA_MODULE_LOADING=EAGER` and the default method (PDLP, barrier and dual simplex race),
  tolerance 1e-4; `cuopt_cli --relaxation --presolve 2|3 --method 0 --time-limit 60`. A second
  view with PDLP alone (`--method 1`).
- Time: the solver's own "Time" line, which contains the presolve and the postsolve. One
  process per model, PSLP arm first, then the GPU arm, nothing else on the node.

### Results (build `e4de528b8`; the last commit changes no reduction)

Solve time in seconds, default method, two runs (r7 / r9):

| Model | PSLP | GPU presolve | Solved by (PSLP / GPU) |
|---|---|---|---|
| a2864 | 1.071 / 1.069 | 0.063 / 0.089 | dual simplex / dual simplex |
| datt256_lp | 0.317 / 0.334 | 0.254 / 0.254 | PDLP / PDLP |
| ex10 | 0.300 / 0.252 | 0.214 / 0.216 | PDLP / PDLP |
| graph40-40 | 0.122 / 0.120 | 0.075 / 0.046 | dual simplex / dual simplex |
| neos3 | 0.341 / 0.344 | 0.236 / 0.235 | PDLP / PDLP |
| ns1687037 | 2.314 / 2.267 | 1.786 / 1.732 | barrier / barrier |
| nug08-3rd | 0.073 / 0.074 | 0.076 / 0.059 | PDLP / PDLP |
| qap15 | 0.138 / 0.141 | 0.124 / 0.120 | PDLP / PDLP |
| savsched1 | 0.390 / 0.358 | 0.181 / 0.209 | PDLP / PDLP |
| scpm1 | 1.779 / 1.743 | 1.255 / 1.246 | PDLP / PDLP |
| square41 | 2.400 / 2.409 | 1.676 / 1.682 | barrier / barrier |
| woodlands09 | 0.335 / 0.331 | 0.197 / 0.139 | PDLP / PDLP |
| irish-electricity | 1.646 / 1.637 | 3.631 / 3.574 | barrier / barrier |
| neos-5052403-cygnet | 0.818 / 0.832 | 0.548 / 0.551 | PDLP / PDLP |
| physiciansched3-3 | 1.042 / 1.046 | 1.040 / 1.054 | PDLP / PDLP |
| rail02 | 2.598 / 2.549 | 3.439 / 3.491 | PDLP / PDLP |
| s100 | 2.187 / 2.211 | 2.327 / 2.315 | PDLP / PDLP |
| s250r10 | 1.058 / 1.047 | 1.343 / 1.373 | PDLP / PDLP |
| supportcase10 | 0.876 / 0.865 | 0.696 / 0.663 | PDLP / PDLP |
| Sum | 19.80 / 19.63 | 19.16 / 19.05 | |
| Geometric mean | 0.663 / 0.654 | 0.488 / 0.471 | |

- The GPU presolve is faster on 13 models, within 5% on 2 (nug08-3rd, physiciansched3-3) and
  slower on 4 (irish-electricity, rail02, s250r10, s100). Geometric mean 1.36x and 1.39x
  faster; the sum is 3% lower.
- A third run with the last commit `be7324741` (r10): geometric mean 0.650 s against 0.489 s
  (1.33x), sum 19.94 s against 19.36 s, faster on 13 of 19. physiciansched3-3 took 1.327 s
  in this run (1.04 s and 1.05 s in the other two; PSLP 1.07 s): the PDLP run on it varies.
- PDLP alone (one run, r8): faster on 14 of 19, geometric mean 0.635 s against 0.515 s
  (1.23x). On irish-electricity PDLP does not converge on the GPU presolve's problem within
  60 s (PSLP's problem: 2.03 s), so the sum is 24.99 s against 79.30 s.
- Presolve time alone (r7): PSLP 4.86 s in total, GPU 1.27 s; the GPU presolve is slower only
  on s250r10 (0.19 s against 0.24 s). Largest: a2864 1.06 s against 0.06 s, square41 0.86 s
  against 0.15 s, scpm1 0.58 s against 0.03 s.
- Reduced sizes (rows x columns x nonzeros, PSLP then GPU): a2864 123x27x809 and 122x27x806;
  neos3, qap15, square41, woodlands09 and cygnet identical; ns1687037 37748x31749 and
  36000x30875; supportcase10 109587x8962 and 105209x8955; physiciansched3-3 75288x20023 and
  83106x23742; irish-electricity 55317x30366 and 56820x28023; ex10 15487x3822 and 15781x3977;
  graph40-40 976x299 and 1056x315.

How the result changed while the rules were added (same 19 models, default method, GPU arm
against the same PSLP arm): with dual fixing and slack columns only, PSLP's problems were
about four times smaller on the symmetric models; with the fold the GPU presolve was faster
on 9 of 19; with forcing rows and the first parallel-rows pass on 11 (geometric mean 1.33x);
with implied free penalty columns and the second pass on 13 (1.36x to 1.39x).

### Checks

- Unit tests: 22 pass (device and host executor byte-equal).
- Presolve core sweep on the 240 MIPLIB relaxations with forcing rows (before the last
  commit's column case): host equals device on 240, LP objective equal on 224 (7 where the
  solver's own points differ, 8 not solved in 5 s, 1 skipped), restored primal point fine on
  235 and restored duals as good as the reduced problem's on 235 (5 skipped). 27.2% of the
  nonzeros removed (24.4% without forcing rows, 21.9% at the start of the day).
- End-to-end check of the LP path on the 19 LPfeas models (build `e4de528b8`): the undone
  primal solution has the reduced solution's objective and row miss on all 19; a bound is
  missed by at most 1.8e-5, never by more than the row miss. The restored duals miss
  `d = c - A'y` and the duality gap by the same amount as the reduced solution's on 18 models.
  On irish-electricity they do not: the duals reach 2.7e18 and the identity miss is 453
  against 7e-7. With the last commit (the solution is undone again without forcing duals when
  a chain passes the limit) the identity miss is 2e-6 against 1.6e-6, the duals reach 8e9 and
  the gap is 4.8e11 against 255: bounded, still not a usable dual solution.
- Dual simplex on irish-electricity gives 2.54625456e+06 with PSLP and with the GPU presolve,
  so both reduced problems are right. PDLP at 1e-4 reported 2.4544e6 (3.6% off) as optimal on
  an earlier GPU reduction and 2.5430e6 on PSLP's.
- End-to-end check on the 240 MIPLIB relaxations (3 s per LP): 232 ran, 8 threw
  ("c cannot be null"): on those the presolve removes every row and column and the reduced
  problem was built from empty arrays. Fixed in the last commit; `cuopt_cli` then reports
  "Presolve completely solved the problem" with PSLP's objective on 7 of them and solves the
  eighth (enlight_hard, reduced to 100 x 200) to PSLP's objective. Of the 232: 213 pass, 4
  were not solved in the time limit, 15 failed the check. 14 of the 15 miss a bound by no
  more than the reduced solution misses a row (a column that the postsolve computes from its
  row); the check now allows that. The fifteenth, CMS750_4 (identity miss 2 against 1e-4),
  was the check itself: it picked the solver's dual sign by the smaller miss, which is a coin
  toss when the reduced duals are near zero. With the sign taken only when it clearly fits
  better CMS750_4 passes. The fold applied on 119 of the 232 models, parallel rows on 44;
  53.2% of the nonzeros removed; `presolve_lp` took 6.1 s for the 232 models (set-up 1.75,
  fold 1.27, parallel rows 0.09, rules 2.90).
- The same two end-to-end checks again with the last commit `be7324741`: on the 240 MIPLIB
  relaxations 228 pass, 4 are not solved in 3 s, 8 are solved completely by the presolve
  (nothing left to solve and undo; the objectives are PSLP's, see above), none fails and none
  throws; 53.4% of the nonzeros removed, `presolve_lp` 6.38 s for the 240 models. On the 19
  LPfeas models 18 pass; irish-electricity fails on the duals only (gap 4.6e11 against 422,
  identity miss 3.1e-6 against 2.2e-6, 203 forcing rows without a dual).

### Findings

- PSLP's large reductions on LPfeas are its LP folding (on by default in cuOpt), not its
  classic rules: a2864 goes from 20 million nonzeros to 809. The fold on the device takes 2
  to 40 ms and 3 to 19 rounds on these models and reaches PSLP's sizes.
- The official script measures with eager module loading and the concurrent method. With
  lazy loading every first kernel launch adds to the presolve (15 ms of "load" that is 0.1 ms
  when warm).
- The costs of the GPU presolve that remain are the problem set-ups between the stages (5 to
  40 ms: one `problem_t` per stage that changes the problem) and the per-row and per-column
  loops of the core on long rows (s100, s250r10, square41: 0.09 to 0.18 s in the rules).
- A wrong guess, measured: switching off slack columns with a cost in equations made
  irish-electricity worse (barrier 3.7 s to 12 s), not better.
- Forcing rows that fix each other's columns form chains in the dual postsolve; each link
  multiplies the dual by a ratio of two matrix entries (up to 2e4 on irish-electricity). A
  limit on the step relative to the solver's dual scale does not repair this: with the limit
  at 100 the duals still reach 2e14, at 1 the unit test's legitimate step is refused. Leaving
  out all forcing duals once a chain passes the limit keeps the numbers bounded, at the price
  of reduced costs that point away from the bound on the fixed columns. The duals of this
  model are large also without forcing rows (up to 2.8e10 in one run).
- A presolve that solves the problem completely has to hand on an empty problem; the setters
  of `optimization_problem_t` reject empty arrays.
- PSLP's problem is easier for the solvers on irish-electricity (barrier 55 iterations
  against 106, PDLP converges) with a similar size. PSLP tightens bounds by propagation
  (`finite_bound_tightening`); the GPU presolve does not tighten bounds. Not tested whether
  this is the reason.

### Decisions (mine)

- A new presolver kind next to PSLP instead of replacing the default, so both arms run from
  one binary. Switching the default is the owner's call.
- Fold and parallel rows are stages around the core (device only), not core rules: quick to
  build and they do not touch the core's host/device equality. They cost one extra
  `problem_t` set-up each when they change the problem.
- Forcing rows stay on although their duals fail on irish-electricity: they are what brings
  physiciansched3-3 from 2.16 s to 1.04 s. The switch is `options_t::forcing_rows`.
- The fold is checked with two independent 64-bit hashes instead of an exact comparison of
  every row (one more pass instead of a sort of all nonzeros).

### Lessons

- Measure in the mode the benchmark uses before optimising: the concurrent method changes
  which solver wins and how fast PDLP iterates next to a running barrier.
- A PDLP objective is not a reference. Two reductions were suspected wrong because of a 3.6%
  objective difference that dual simplex showed to be PDLP's.
- Check the duals end to end on the target models early. The core's sweep passed on 235 of
  240 relaxations and the one LPfeas model with forcing chains was among those PDLP did not
  solve in the sweep's time limit.
- Run the end-to-end check on a wide set before the timing runs: the empty reduced problem
  (8 of 240 models) threw in the solve path and none of the 19 LPfeas models showed it.

### Open

- The duals of forcing-row chains (irish-electricity). Until fixed, the restored duals of a
  model with such chains are not usable.
- PDLP on irish-electricity with the GPU presolve; rail02 (75400 against 61200 PDLP
  iterations on the same size); PDLP iterations that are 25% slower on s250r10 for the same
  count and size.
- Bound tightening by propagation, the rule PSLP has and this presolve lacks.
- 30 of the 49 LPfeas models are not on disk; nothing is known about them.
- The second LP path in `solve.cu` is not wired; the default presolver is still PSLP.
- Long rows and columns in the core (the presolve-core session's step 5).

### State

`gpu-lp-presolve` = `be7324741697ee5b473b71613c08957dbbb27ac8` on the fork; it builds and
its 22 unit tests pass. Nothing of mine runs on slot b after the last timing run. Tokens:
this session, by me, no subagent.

## Entry 2 — 2026-12-14 to 2026-12-15 — All 49 public LPfeas models: five rule changes, speedup in presolve and total time, checks

### User messages (verbatim)

> Yes, download

(The answer to my question "Download the other 30 LPfeas models to the node's local disk?".)

> lpfeas has 65 problems and 20 addendum problems. are you testing on all ?

> i am going afk. keep working on all until we have a geomean speedup compared to pslp(in
> both presolve and total run time) and all checks are okay (dual postsolve and other
> postsolve checks).

### What the benchmark is and what was tested

Mittelmann's LPfeas page (plato.asu.edu/ftp/lpfeas.html, dated 18 Nov 2026) has 65 problems
in its main table and 20 in an addendum.

- 49 of the 65 are public. They are the 49 names of `LPFeasibleMittelmannSet` in
  `benchmarks/linear_programming/utils/get_datasets.py`. **All 49 are tested here.**
- 16 of the 65 are undisclosed (the page: "Last 16 instances are undisclosed"): energy1,
  gamora, groot, heimdall, hulk, loki, mars, nebula, test03, test13, test43, test53, test63,
  test83, test93, thor. The repo's script lists them with an empty URL. Not tested.
- The 20 addendum problems come from Oliver Hinder's page (67 million to 6.7 billion
  nonzeros; cuOpt is run there on 1 to 8 B200 GPUs). The files are in a SharePoint folder
  that refused an automated read (HTTP 403); the generator repository
  (github.com/ohinder/large-scale-LP-test-problems) asks for a machine with 512 GB of RAM
  and covers four of the 20 names. Not tested.

### What happened, in order

1. Slot b's reservation had ended (launcher: "No route to host" to the cluster's head node,
   job gone in two polls). I reserved slot b again as allowed (`cuopt nodes up b --gpu h200`):
   job 7534403, the same machine viking-prod-217, another of its GPUs (H200), 28 CPUs. The
   build tree and the scripts in `/tmp/lpp` were lost; the build took 8 minutes. The
   scripts are now in the worktree (`scratch_bench/`, synced to the Mac), and each run's
   short logs go to `scratch_bench/results/<tag>/`.
2. Download of the 30 missing models: 1.28 GB packed, 26 GB as MPS, in `/tmp/lpp/data` on
   the node's local disk (lost with the reservation). Sources: plato.asu.edu (26 files),
   old.sztaki.hu (2), miplib2010.zib.de (1), miplib.zib.de (1). 14 of them are in netlib's
   packed format; the repo's script fetches `emps.c` from old.sztaki.hu and compiles it for
   each file. I read that file first (693 lines, David Gay's expander, reads its input and
   writes to standard output, no other calls), fixed its checksum
   (`b6cc6cd3f461f0f95073fbe7a31ac37dd11ec5e0d78690e8fb8409f5b0e0b475`) and compiled it once
   (`scratch_bench/get_lpfeas.sh`).
3. Baseline of commit `be7324741` on all 49 (run `f49a`): faster than PSLP by more than 5%
   on 31, slower on 13, within 5% on 5; geometric mean 1.893 s -> 1.662 s (1.14x); but
   Dual2_5000 hit the 1000 s limit with the GPU presolve (PSLP: 32.7 s), so the sum was
   251 s against 1201 s and the shifted geometric mean (10 s) 0.86x.
4. Five changes (commit `2447f1f6efb21d14f7628f07cb604e5324cd4e90`), each from one model:
   see "Findings".
5. Final run of that commit on all 49 (run `g49a`), the checks, and a second timing run.

### Results (commit `2447f1f6e`, run `g49a`)

Mode of `benchmark_lp_mittelmann.sh`: default (concurrent) method, eager CUDA module loading,
tolerance 1e-4, time limit 1000 s (the script's is 3600 s; no run came near either). One
NVIDIA H200 of a shared machine (load average 8 to 12 from other users), 28 CPU threads.
Per model one PSLP run (`--presolve 2`), then one GPU presolve run (`--presolve 3`).
"Solve" is the solver's own "Time", with presolve and postsolve; "presolve" is PSLP's
"PSLP presolve time" and the GPU presolve's call time.

| Set: the 49 public LPfeas models | PSLP | GPU presolve | Ratio |
|---|---|---|---|
| Solve time, geometric mean | 1.909 s | 1.463 s | 1.30x |
| Solve time, shifted geometric mean (10 s, Mittelmann's) | 3.872 s | 3.356 s | 1.15x |
| Solve time, shifted geometric mean (1 s) | 2.596 s | 2.201 s | 1.18x |
| Solve time, sum | 251.94 s | 213.31 s | 1.18x |
| Presolve time, geometric mean | 0.377 s | 0.088 s | 4.30x |
| Presolve time, sum | 73.10 s | 11.49 s | 6.4x |

GPU presolve faster by more than 5% on 35 models, slower by more than 5% on 8, within 5% on
6. Presolve time lower on 47 of 49 (not on s250r10: 0.19 s -> 0.23 s, and s82: 1.06 s ->
1.08 s).

A second run of the same commit (`g49b`, with the machine's load average at 30 to 40 from
other users): solve time geometric mean 2.054 s -> 1.486 s (1.38x), shifted (10 s) 4.093 ->
3.408 (1.20x), sum 265.57 s -> 216.68 s; faster by more than 5% on 37, slower on 9, within
5% on 3; presolve time geometric mean 0.386 s -> 0.089 s (4.32x), lower on 48 of 49. The
tables of both runs and of the baseline are in `bench/results/`, the scripts in `bench/`.

The two arms' objectives agree to 1e-3 (relative) on 46 of the 49 models in both runs. The
three others: irish-electricity (2.54630e+06 by barrier in the PSLP arm, 2.45367e+06 by
PDLP in the GPU arm; the optimum is 2.54625e+06, and PDLP gives 2.4544e+06 without any
presolve too), ns1688926 (barrier, wrong in both arms, see Findings) and shs1023
(12124.16 against 12110.69, PDLP in both arms, 1.1e-3 apart). For shs1023 no reference was
obtained: dual simplex did not finish in 900 s with the GPU presolve, and was at 12121.36
with infeasibilities left after 468 s with PSLP when I stopped it.

Per model, solve time in seconds (PSLP -> GPU presolve), in the order of the run:

a2864 1.063 -> 0.062; datt256_lp 0.314 -> 0.258; ex10 0.262 -> 0.207; graph40-40 0.118 ->
0.082; neos3 0.329 -> 0.231; ns1687037 2.344 -> 1.755; nug08-3rd 0.067 -> 0.076; qap15
0.138 -> 0.116; savsched1 0.353 -> 0.182; scpm1 1.735 -> 1.254; square41 2.345 -> 1.665;
woodlands09 0.356 -> 0.142; irish-electricity 1.670 -> 0.489; neos-5052403-cygnet 0.823 ->
0.544; physiciansched3-3 1.032 -> 1.049; rail02 2.612 -> 3.378; s100 2.195 -> 2.292;
s250r10 1.055 -> 1.353; supportcase10 0.862 -> 0.651; fome13 0.361 -> 0.257; cont1 1.709 ->
2.044; cont11 1.124 -> 1.031; ns1688926 1.276 -> 6.723; Linf_520c 1.194 -> 1.650; bdry2
12.921 -> 11.131; rmine15 1.110 -> 1.064; stp3d 0.748 -> 0.554; neos 4.103 -> 5.081;
pds-100 0.921 -> 0.751; neos-5251015 0.444 -> 0.287; shs1023 11.850 -> 6.979; stat96v2
2.555 -> 2.562; rail4284 5.723 -> 4.971; stormG2_1000 1.773 -> 0.953; neos-3025225 2.731 ->
2.201; L1_sixm250obs 2.039 -> 1.685; Primal2_1000 1.768 -> 0.937; degme 3.366 -> 3.080; s82
17.741 -> 25.749; tpl-tub-ws1617 1.859 -> 1.159; fhnw-binschedule1 23.716 -> 24.624;
L1_sixm1000obs 14.570 -> 14.678; dlr1 5.447 -> 3.382; set-cover-model 11.917 -> 9.687;
thk_63 11.274 -> 9.316; thk_48 20.908 -> 14.937; L2CTA3D 6.749 -> 1.783; dlr2 26.825 ->
21.278; Dual2_5000 33.545 -> 16.985.

The eight slower ones: nug08-3rd (9 ms on a 70 ms solve), rail02, s250r10, cont1,
ns1688926, Linf_520c, neos, s82. On rail02, Linf_520c, neos and s82 PDLP needs 24% to 45%
more iterations on the GPU presolve's problem, at the same size as PSLP's (Linf_520c: the
very same dimensions). Not understood. ns1688926 is a solver matter, see below.

### Checks (commit `2447f1f6e`)

- Unit tests: 23 pass (one new: the free column that takes its rows along), device and host
  giving the same bytes.
- End-to-end check of the LP path (`presolve_lp`, solve of the reduced LP, `undo_lp`;
  primal rows and bounds, objective, dual identity and dual gap measured on the original
  problem against the reduced solution's own misses), sweep test with
  `PRESOLVE_CORE_LP_PATH=1`:
  - the 49 LPfeas models (150 s per solve): **49 pass**, the test passes. Nonzeros
    442.5 million -> 279.2 million (36.9% removed); `presolve_lp` 11.2 s in total.
  - the 240 MIPLIB relaxations (3 s per solve): 229 pass, 3 are not solved in 3 s
    (neos-2075418-temuka, ns1760995, rail02), 8 are solved completely by the presolve; no
    failure. Nonzeros 151.3 million -> 70.7 million (53.3% removed); `presolve_lp` 6.04 s.
- The core alone, same runs: primal postsolve 49 of 49 and 233 of 240 (7 skipped), duals 49
  of 49 and 233 of 240 (7 skipped).
- Objective with and without the core, by the cuOpt LP solver: equal on 40 of the 49 and on
  222 of the 240. Not settled on 9 of the 49: 7 where the solver's points miss rows by more
  than 1e-3 or dual simplex did not finish both solves in 150 s (savsched1, square41,
  fome13, neos-5251015, stat96v2, stormG2_1000, tpl-tub-ws1617) and 2 not solved in 150 s
  (dlr1, dlr2). square41 is equal in a separate run at tolerance 1e-7 (8.83961 against
  8.83963). For the other eight the evidence is the timing run: the two presolvers'
  objectives agree to 1e-3 or better on each.
- Dual simplex references: ns1688926 262.135832 without presolve, 262.135831 with the GPU
  presolve; irish-electricity 2.54625456e+06 with the GPU presolve (at the state with the
  full forcing cascade), the value PSLP's run gives.

### Findings

- **A slack's bound must not become a row side when it is large.** Dual2_5000 has 30
  million zero-cost singleton columns with bounds [0, 1e11] in equations. The slack rule
  turned each into a ranged row b - 1e11 <= ... <= b. PDLP measures its residuals against
  the norm of the sides, so the primal test became empty and the step balance wrong: 704,800
  iterations without convergence against 5,400. PSLP leaves such a column alone (it removes
  a singleton column only when a bound is infinite or implied). Now a slack stays when its
  bound times its entry is more than 1e4 times the side it would enter
  (`slack_side_limit`). Result: the same reduced problem as PSLP, 17.0 s against 33.5 s,
  because the presolve takes 1.5 s instead of 18.3 s.
- **Nearly fixed columns.** Primal2_1000 has 619,380 slacks with bounds [0, 1e-8]. PSLP
  fixes a column whose bounds are within 1e-6; then the rows are doubleton equations and
  619,380 more columns leave. The core fixed only at 1e-9 relative. Now also at 1e-6
  absolute for continuous columns (`near_fix_tolerance`): 2.99 s -> 0.94 s (PSLP 1.77 s).
- **A cut cascade is worse than none and worse than a complete one.** On irish-electricity
  forcing rows set off a cascade of 236 rounds; the core stopped at its 100-round cap.
  PDLP did not converge on the half-reduced problem, converged in 0.66 s on the completely
  reduced one (with an objective within 2e-4 of the optimum) and in 0.49 s without forcing
  rows.
- **The duals of that cascade cannot be restored.** A trace of the dual postsolve shows the
  reduced costs of the fixed columns growing by a constant factor of 11.09 per link (every
  7 to 8 rounds), to 1e28 and more. It is not a defect of one rule: it stays with forcing
  rows that have only unit entries, with forcing rows of the first round only, and with the
  cut that forbids a forcing row on a column an earlier one fixed (tried, removed). Each
  link's dual is forced by the one before. Decision: forcing rows are given up when the
  rounds they set off are still running after 30 rounds (`forcing_cascade_rounds`); the
  LP path builds the stage's problem again and runs the rules without them. Costs one
  problem set-up on such a model. On the 49 models this happens on irish-electricity and
  shs1023.
- **Forcing rows, measured by switching them off** on the 15 models where they fire (one run
  each): better with them on physiciansched3-3 (1.30 s against 2.01 s), a2864, datt256_lp,
  pds-100, thk_48 and thk_63 (4% each); better without on irish-electricity, stp3d,
  tpl-tub-ws1617 and, in that run, shs1023 (6.9 s against 12.4 s; PDLP's iteration count
  moves by a factor of two between near-identical problems there).
- **Rebuilds must pay.** s82: ten rebuilds for 1007 substitutions, 0.2 s each because the
  rebuild walks each row with one thread and s82 has very long rows; 2.7 s of presolve.
  Now the substitutions and merges stop after a rebuild that took less than 0.1% of the
  nonzeros out (`min_rebuild_gain`): 1.08 s. The long rows themselves are the presolve-core
  session's open step.
- **A free column without a cost takes its rows along** (new rule, `ray_columns`).
  ns1688926 has a zero-cost column that every one of 8192 rows bounds from one side only;
  the rows are redundant. PSLP has this in its dual fixing. With it and with all duplicate
  columns merged the reduced problem has PSLP's size exactly (24576 x 16489 x 901120).
- **The solver's stopping test is relative to the reduced problem.** A stronger reduction
  can remove the large part of the right-hand sides, and then the same tolerance asks for
  more. irish-electricity: without forcing rows PDLP stops after 14,200 iterations at an
  objective 3.6% below the optimum and reports "Optimal"; PSLP's run ends with barrier at
  the right value. Both count as solved. Measuring the test against the original problem's
  norms would make it independent of the presolve; that is a change to the solve path for
  both presolvers and was not made.
- **Barrier returns a wrong objective on ns1688926 with either presolve.** Dual simplex:
  262.135832 without presolve and 262.135831 with the GPU presolve. Barrier in the
  concurrent runs: 119.99, 127.34 and -57.78 with PSLP, -57.90 with the GPU presolve, each
  reported "Optimal" with residuals near 1e-7. In run `g49a` dual simplex won the race in
  the GPU arm (6.7 s, right value) and barrier in the PSLP arm (1.3 s, wrong value), so
  that row of the table compares a wrong answer with a right one. The dev container runs
  barrier on cuDSS 0.7.1 through the dev-only patch, so this needs a run on a production
  build before it is called an upstream defect.
- **PDLP's 1e-4 objective is not a reference** (again): square41 8.8503 without presolve
  against 8.8396 with (dual simplex: 8.83961 both); stat96v2 3.761 against 3.778.

### Decisions (mine)

- "All" in the user's third message is taken as the 49 public models, with the 240 MIPLIB
  relaxations as a second set for the checks. The 16 undisclosed and the 20 addendum
  problems are named as not tested.
- Forcing rows stay on, with the cascade rule, rather than off: they are worth 35% on
  physiciansched3-3 and the checks pass with the rule.
- The check's own comparison of the two objectives (with and without the core) is settled
  with dual simplex when the solver's default accuracy leaves them apart; a pair dual
  simplex does not solve in the time limit is reported as "solver", not as passed.
- A sweep that calls the core alone runs it again without forcing rows after a cascade, as
  the LP path does.
- Not started: bound tightening by propagation. It is the rule PSLP has and this presolve
  lacks, and the likely reason for the extra PDLP iterations on four models; its dual
  postsolve has the hazard seen on irish-electricity.

### Lessons

- Test on every model of the set before claiming anything about the set. The 19 models on
  disk showed none of: the 1e11 slack bounds, the nearly fixed slacks, the free column,
  the rebuild cost on long rows.
- A number that moves from a column bound into a row side changes what a first-order
  solver measures. Look at the magnitudes a rule moves, not only at the counts it removes.
- A round cap must not cut a cascade silently: either let it finish or do not start it.
- When a dual blows up, trace the restore before changing rules. Three rule changes were
  tried and removed before the trace showed a constant factor per link.
- Keep scripts and short logs in the synced worktree, not on the node's local disk.
- An objective that differs between two presolvers is first a question to dual simplex.

### Open

- Four models with more PDLP iterations at equal size (rail02, Linf_520c, neos, s82); cont1
  with more barrier iterations; s250r10 with a slower presolve (long rows) and slower
  iterations.
- Bound tightening by propagation.
- The 16 undisclosed and the 20 addendum problems.
- The second LP path in `solve.cu` is not wired; the default presolver is still PSLP; the
  postsolve runs on the host.
- Barrier on ns1688926 (see Findings): to be checked on a production build.

### State

`gpu-lp-presolve` = `2447f1f6efb21d14f7628f07cb604e5324cd4e90` on the fork; it builds and
its 23 unit tests pass. The worktree has an uncommitted, temporary print of the reduced
problem's magnitudes in `cpp/src/pdlp/solve.cu` (not built into any measured binary). The
30 downloaded models and the build tree are on the node's local disk. Tokens: this session,
by me; two page reads by a subagent.

## Entry 3 — 2026-12-15 — Bounds from rows (propagation) with a dual postsolve; the dataset folder; slot b lost twice

### User messages (verbatim)

- Answer to the question "Add bound tightening by propagation next, for the models that are
  still slower?": "yes add it. but make sure postsolves(including dual postsolve) works file
  overall. you can find addendum problems and other LPFeas problems here:
  /home/cuOptProject/datasets."

### What happened to the node

- Slot b's reservation (viking-prod-217) had ended at its time limit on 2026-12-14 21:40.
  Reserved again under the user's standing permission: job 7570194, viking-prod-214, one
  H200, 28 CPU threads. Everything on the old node's local disk is gone: the build tree and
  the 30 downloaded LPfeas models. Build tree made again (`/tmp/lpp/build`, 9 minutes).
- `/home/cuOptProject/datasets` does not exist inside the dev container on that node (the
  container mounts only the normal scratch). I cannot reach the node outside the container.
  Open question to the user.
- Around 10:40 CET the node stopped answering (`cuopt exec`: "unable to flush session";
  `cuopt doctor`: "gpu node FAIL"), while the reservation is still listed. Nothing changed
  on my side; I do not touch the connection set-up.

### What PSLP does (read from its source on GitHub, branch main, by a subagent)

- `propagate_primal` in `src/explorers/Primal_propagation.c`: a row is used when it has at
  most one infinite term on the side used; an infinite bound is always replaced; a finite
  bound only when it moves by more than 1e-2 (FEAS_TOL * 1e4) and by more than 1% of its
  size; a huge bound is not taken; each bound is loosened by the row's rounding error,
  (len + 6) * eps * (|side| + sum).
- The tightened bounds are written into the bounds of the reduced problem (`relax_bounds` is
  off by default), so the solver sees them.
- Dual postsolve (`retrieve_bound_change` in `src/core/Postsolver.c`): when the reduced cost
  z_j has the sign of the tightened bound, y_i += z_j / a_ij for the row i that gave the
  bound, z_k -= (a_ik / a_ij) z_j for the row's other columns, z_j = 0.

### The rule as built (uncommitted at the time of writing)

- New file `cpp/src/presolve/core/bounds.cuh`: `detect_bounds` and `commit_bounds`.
  Detection is one pass over the columns on the frozen state: each column walks its rows,
  reads the activities the row rule left, keeps the tightest lower and upper bound and the
  row each comes from. Same thresholds as PSLP (`propagation_min_step` 1e-2 absolute and
  relative, `propagation_max_bound` 1e7, rounding error of the row added), plus
  `propagation_min_pivot` 1e-3: the column's entry must be at least that share of the
  row's largest entry, because the dual postsolve divides by it. A column with one entry is
  skipped (the slack rule reads its bounds), as is a row that waits for a rebuild.
- The sweep runs only when the other rules have come to rest, at most
  `propagation_sweeps` (3) times, so each sweep is at most one more link in a chain of
  bounds that rest on bounds.
- Records: per sweep one layer; per bound the column, the side, the entry and the row; per
  row that gave a bound, once, its entries in the columns alive then. `restore` undoes a
  layer's bounds first: if the reduced cost points at the tightened bound, it moves onto
  the row's dual and the row's other columns take their part.
- Cascade rule: when the rules have not come to rest `propagation_cascade_rounds` (30)
  rounds after a sweep, the core stops with `stats.propagation_cascade`; `presolve_lp` runs
  the rules again without the sweeps (the same way it already does for forcing rows).
- `detect_rows` now also keeps, per row, the largest entry and the size of the activity's
  terms (for the pivot test and the rounding error).
- New unit test `row_gives_its_columns_a_bound`; 24 unit tests pass, device = host bytes.

### First results (19 LPfeas models on the scratch, before the cascade rule)

- End-to-end check with duals (100 s per solve): 18 of 19 pass. Bounds taken: a2864 24,
  ex10 3977, graph40-40 39, neos3 454, nug08-3rd 5096, qap15 5970, square41 5593,
  woodlands09 67155, irish-electricity 8254, cygnet 7, physiciansched3-3 580, rail02 909,
  s100 25976, s250r10 1732; none on datt256_lp, ns1687037, savsched1, scpm1,
  supportcase10.
- irish-electricity fails: one sweep (8254 bounds) sets off 94 further rounds of fixed
  columns (1273 against 216, 286 by the objective against 74), singleton and redundant
  rows, cut by the 100-round cap; restored duals miss the identity c - A'y - d by 1e3. The
  same chain structure that broke forcing rows. This is what the cascade rule is for; its
  check run was in progress when the node stopped answering.

### Decisions (mine)

- The sweep runs at rest, not in every round: the other rules then see the tightened bounds
  only a few times, the activities are all current, and nothing waits for a rebuild.
- A cascade after a sweep is answered by a second run without the sweeps, not by a cap on
  the rounds: a cap would leave a half-walked chain, which is what failed on
  irish-electricity.
- No commit yet: 24 unit tests and 18 of 19 end-to-end checks are not the bar the user set
  ("make sure postsolves (including dual postsolve) work overall"). The bar is the 49 public
  LPfeas models and the 240 MIPLIB relaxations, as for the commit before.

### Open

- The check of the cascade rule on the 19 models (run `c19q`) and everything after it: the
  240 relaxations, the 30 other public models, timing against PSLP, the number of sweeps.
- Access to `/home/cuOptProject/datasets` from the dev container, or another way to the 16
  undisclosed and the 20 addendum problems. The 30 public models that were downloaded on
  2026-12-14 are gone with the old node.
- The connection to slot b's node.
- A temporary block in `cpp/src/pdlp/solve.cu` reads `CUOPT_GPU_PRESOLVE_SWEEPS`,
  `CUOPT_GPU_PRESOLVE_MAX_BOUND` and `CUOPT_GPU_PRESOLVE_MIN_STEP` for experiments; it must
  come out before a commit.

### State

`gpu-lp-presolve` is still `2447f1f6efb21d14f7628f07cb604e5324cd4e90` on the fork. The rule
is in the worktree `cuopt-wt/lp-presolve`, uncommitted: new `bounds.cuh`; changes in
`presolve_core.hpp`, `presolve_core.cu`, `state.cuh`, `store.cuh`, `rules.cuh`,
`lp_presolve.cu`, `solve.cu`, `presolve_core_test.cu`. New in `bench/`: `check.sh` prints
the verdict columns by name; `models240.txt` and `lpfeas19_paths.txt` (path lists). Tokens:
this session, by me; one page-reading subagent (PSLP source).

## Entry 3, continued — 2026-12-15 — New node, cascade rule checked, sweeps timed, GPU-Preprocessor (HPR-LP's GPU presolve) built

### User messages (verbatim)

- Answer to "Reserve a new node for slot b, dropping job 7570194 on viking-prod-214?":
  "Yes, reserve"
- "don't do miplib relaxations. can you also compare it against HPR-LPs GPU presolve?"
- Answer to "May I clone https://github.com/PolyU-IOR/GPU-Preprocessor ... to the node's
  local disk /tmp/lpp/hpr and build it there, to run it on the same models?": "Yes, fetch and
  build (Recommended)"
- Answer to "May I download them [the 30 public LPfeas models] again to /tmp/lpp/data on the
  node (30 files, 1.28 GB packed, 26 GB as MPS, ...)?": "Yes, download (Recommended)"

### Node and data

- `cuopt nodes down b -y`, then `cuopt nodes up b --gpu h200`: job 7573151, viking-prod-297,
  one H200 (143 GB), 28 CPU threads, shared machine (load average 10 to 27 during the runs).
- The first two builds failed in configure: GitHub refused anonymous git requests from the
  node ("could not read Username"), also for `git ls-remote` of a public repository. The
  dependency sources (simde v0.8.2, PaPILO 815a2cc7, PSLP v0.3.1, highway 1.4.0, dejavu
  v2.1, KaMinPar v3.7.3, kassert 988b7d5, gtest) were copied from an existing build tree on
  the scratch (`.wt/presolve-tl-fix/cpp/build_rel/_deps`, same versions) to `/tmp/lpp/deps`
  and given to CMake with `CPM_<name>_SOURCE` / `FETCHCONTENT_SOURCE_DIR_<NAME>`. An hour
  later GitHub answered again.
- `/home/cuOptProject/datasets` is mounted in the container on this node. Of its folders I
  opened two, the ones the user named: `lpfeas` (empty) and `lpfeas-addendum` (14 problems as
  `.mps.gz`, `.mps.bz2` and a `.toml` each, 260 GB): production-inventory (66.8 M
  nonzeros), heat-source-easy and heat-source-hard (125 M), qap-wil-100 (198 M),
  supply-chain (403 M), mcf_5000_100_400 (408 M), tsp-gaia-10m (476 M),
  mediterranean-shipping (629 M), world-shipping (689 M), synthetic-design-match (690 M),
  qap-tho-150 (1.006 B), mcf_5000_100_1000 (1.008 B), design-match (2.76 B), tsp-gaia-100m
  (6.34 B). The last two do not fit 32-bit nonzero counts. The 16 undisclosed LPfeas models
  are not in the folder. The folder's README states an access rule for confidential
  customer data; I did not open any other folder.
- The 30 public LPfeas models were downloaded again with `bench/get_lpfeas.sh` (30 of 30, 26
  GB, `/tmp/lpp/data`, node-local).

### Checks of the rule (commit pending)

- 24 unit tests pass (device = host bytes).
- 19 LPfeas models on the scratch, end to end with duals, 100 s per solve (`c19q`): path_ok
  19 of 19, dual_ok 19, postsolve_ok 19, lp_equal 17 yes and 2 "solver" (savsched1,
  square41, as before). irish-electricity: the cascade rule fires and the run without
  sweeps is used (0 bounds, 6 rounds). Most rounds after a sweep: ex10 7, physiciansched3-3
  2, the others 0 or 1.
- 240 MIPLIB relaxations, 3 s per solve (`c240p`), run before the user said not to use them:
  path_ok 228 yes, 0 no, 4 unsolved, 8 solved by the presolve; dual_ok 232, postsolve_ok
  232, no failure; 1.87 M bounds on 130 models; reduced nonzeros 70.55 M (70.7 M without the
  rule); most rounds after a sweep 14 (n5-3).
- 30 other LPfeas models (`c30p`, 150 s per solve): running at the time of writing.

### Timing of the sweeps (19 LPfeas models on the scratch, default method, one run per arm and tag)

| Run | PSLP | 0 sweeps | 1 sweep | 3 sweeps |
|---|---|---|---|---|
| t19a geomean | 0.659 s | 0.423 s | 0.436 s | 0.455 s |
| t19b geomean | | 0.445 s | | 0.486 s |
| t19c geomean | | 0.432 s | | 0.448 s |

- Three sweeps are 4 to 8% slower than none on this set. Same in all three runs:
  physiciansched3-3 1.06 -> 1.27 s (PDLP 32,800 -> 40,000 iterations), nug08-3rd 0.077 ->
  0.064 s (840 -> 610 iterations, PSLP's count), s100 +0.08 s and s250r10 +0.05 s of
  presolve time, ns1687037 1.75 -> 2.0 s.
- ns1687037 is not a presolve effect: no bound is taken, the reduced problem is the same,
  PDLP alone (45,200 iterations, 2.11 s) and barrier alone (53 iterations, 1.75 s) are the
  same in both arms. Only the concurrent race differs (52 iterations and 1.75 s against 51
  and 2.0 s, four of four runs each). Not explained.
- rail02: 75,400 PDLP iterations with 0, 1 and 3 sweeps (PSLP 61,200). The bounds are not
  the reason for PSLP's lower count there; the guess in Entry 2 is wrong for this model.

### GPU-Preprocessor (what "HPR-LP's GPU presolve" is)

- Paper: Chen, Lu, Sun, Yuan, Zhang, Zhang, Zhao, "GPU-Accelerated Preprocessing for
  Large-Scale Linear Programming", arXiv 2610.19840 (14 Oct 2026). Code:
  github.com/PolyU-IOR/GPU-Preprocessor (MIT, C++/CUDA), also inside HPR-LP-C as its default
  presolver. Rules by its Table 1: column domination, zero-cost product variables,
  piecewise-linear reformulation, fixed and empty rows and columns, singleton rows and
  columns, bound strengthening, redundant rows, dual fixing, doubleton equations, parallel
  rows and columns; folding first. README: postsolve restores x, row duals and reduced
  costs.
- Its own numbers (49 Mittelmann models, one H100, HPR-LP-C at 1e-6, shifted geomean 10 s):
  preprocessing 0.184 s against PSLP 1.112 s; nonzeros left on average 0.572 against PSLP
  0.798; total 5.80 s against 9.08 s with PSLP.
- Built on the node from commit `664d35619e2fb84c3896aaa72a6b43353fb89fd3` (2026-11-29),
  3.8 MB, no binaries, no downloads in its build files. Its one special rule for 3-D
  Poisson models needs `cufft.h`, which the dev environment lacks (it has the runtime
  library only): built with a hand-written header declaring the seven cuFFT calls it uses
  (`bench/hpr_shim/cufft.h`) and `-DCUDA_cufft_LIBRARY` pointing at the runtime library.
  Nothing was installed into the dev environment.
- How it is compared (`bench/hpr.sh`): its tool `gpu_preprocessor_mps` gives the reduced size
  and its own timer `preprocessing_seconds` (without reading the file);
  `gpu_preprocessor_export_reduced` writes the reduced LP; `bench/red2mps.cpp` turns that
  into an MPS file; `cuopt_cli --presolve 0` solves it in the same mode as the other arms.
  Solve time of that arm = preprocessing_seconds + cuOpt's time on the reduced LP, without a
  postsolve. First tries (GPU shared with a check run, so no timing): a2864 121 x 27 x 804
  (the same as this presolve), objective -282.960474; nug08-3rd 4938 x 5112 x 34752,
  objective 214.0005; rail02 56116 x 194210 x 602152, objective -206.649.

## Entry 3, end of session — 2026-12-15 — The rule does not pay; GPU-Preprocessor reduces more; state at the user's disconnect

### User message (verbatim)

- "i am about to disconnect, so the node might be lost. we can continue in few hours. try to
  wrap up this session, report the current state and when i am back we can continue."

### Checks with the rule on (3 sweeps), final

- 30 other LPfeas models (`c30p`, 150 s per solve): dual_ok 30 of 30, postsolve_ok 30 of 30,
  path_ok 29 yes and 1 unsolved (Linf_520c), no failure. With the 19 before: dual and
  primal postsolve 49 of 49; path 48 pass, 1 not solved in the check's limit.
- Linf_520c, the unsolved one: with two sweeps (572 bounds) PDLP does not converge (300 s
  limit; 1.66 s with no sweep, 1.54 s with one sweep and 567 bounds) and barrier does not
  reach its tolerance in 150 s (18.9 s with no sweep). The five bounds of the second sweep
  were printed with their rows and checked by hand: all valid (e.g. column 15086 in the
  equation row 12628: its lower bound 62 -> 69 is the sum of the other columns' bounds).
  Barrier's iterates go to the same optimum, 0.19887. So it is not a wrong reduction; valid
  implied bounds can make both solvers much slower.
- Gap in the check found on the way: path_ok compares the restored point with the reduced
  one, not with the original problem's optimum, and an unsolved model gives no verdict. The
  sweep test now also prints `obj_apart`, the path's objective against the solve without
  presolve (edit not built yet).

### Timing, all 49 public LPfeas models (run `h49a`, viking-prod-297, one H200, load about 10, default method, eager module loading, limit 300 s, one run per arm; solve time is cuOpt's "Time" with presolve and postsolve)

| Arm | Solved | Geomean | Shifted geomean (10 s) | Sum | Presolve geomean | Presolve sum | Nonzeros left (mean share) |
|---|---|---|---|---|---|---|---|
| PSLP | 49 | 1.908 s | 3.856 s | 250.3 s | 0.370 s | 70.9 s | 0.632 |
| GPU presolve, no sweep (= `2447f1f6e`) | 49 | 1.474 s | 3.389 s | 215.5 s | 0.087 s | 11.5 s | 0.644 |
| GPU presolve, 1 sweep | 49 | 1.523 s | 3.379 s | 213.2 s | 0.100 s | 12.7 s | 0.643 |
| GPU presolve, 3 sweeps | 48 | 1.679 s | 4.266 s | 510.4 s | 0.107 s | 13.4 s | 0.643 |

- No sweep against PSLP: 1.29x geomean, 1.14x shifted, faster by more than 5% on 36,
  slower on 8 (third run of this comparison; the two of Entry 2 gave 1.30x and 1.38x).
- One sweep moves single models both ways: better shs1023 (7.0 -> 5.3 s, barrier wins),
  L1_sixm1000obs (14.7 -> 13.2), Primal2_1000 (-8%); worse fome13 (0.25 -> 0.42, PDLP 4,700
  -> 9,500 iterations), neos (5.1 -> 6.6), physiciansched3-3 (+17%), cont1 (+14%), degme
  (+11%, presolve time). Three sweeps add dlr1 (3.2 -> 2.7) and lose Linf_520c entirely.
- The nonzeros barely move (279.2 M -> 279.1 M): the tightened bounds trigger almost no
  further reductions on this set.

### GPU-Preprocessor against this presolve (same run, 43 of the 49 models done when written; the six largest were still running)

Arm "GPU-Preprocessor": its tool reduces the model, cuOpt solves the exported reduced LP
without presolve; its solve time = its `preprocessing_seconds` + cuOpt's time on the reduced
LP, no postsolve. Its presolve timer in this run includes library start-up under the
benchmark's eager module loading (rail02: 0.39 s here, 0.09 s when run on its own); a run on
its own (`gpp_time.sh`) was queued and may be lost with the node.

| 43 models | Geomean | Shifted geomean (10 s) | Sum | Presolve geomean | Nonzeros left (mean share) | Nonzeros left in total |
|---|---|---|---|---|---|---|
| PSLP | 1.488 s | 2.827 s | 151.2 s | 0.266 s | 0.630 | 109.4 M |
| GPU presolve, no sweep | 1.214 s | 2.735 s | 150.9 s | 0.068 s | 0.635 | 109.8 M |
| GPU-Preprocessor + cuOpt | 1.347 s | 2.415 s | 131.6 s | 0.276 s (see above) | 0.557 | 92.3 M |

- GPU-Preprocessor removes clearly more on seven models, and cuOpt is then much faster:
  L1_sixm1000obs 10.6 M -> 1.86 M nonzeros, 14.7 s -> 1.2 s; L1_sixm250obs 3.17 M -> 0.26 M,
  1.7 -> 0.55 s; scpm1 6.25 M -> 0.84 M, 2.0 -> 0.36 s; cont1 and cont11 360 K -> 45 K,
  1.6 -> 0.6 s and 1.0 -> 0.9 s; square41 1.73 M -> 0.55 M (1.68 -> 1.60 s); Linf_520c
  438 K -> 386 K (2.4 -> 1.9 s). These match its rules that this presolve does not have:
  column domination (set covering), the piecewise-linear reformulation (the L1 models),
  zero-cost product variables.
- With the same reduced size it is also faster on fhnw-binschedule1 (25.6 -> 15.8 s),
  ns1687037 (1.7 -> 0.7 s), neos (5.1 -> 3.3 s), s100 (2.4 -> 1.5 s): not understood; the
  reduced LP comes in through an MPS file there, so order and the lack of a postsolve differ.
- It is slower on the small models (its presolve call is 0.2 to 0.3 s in this run), on
  physiciansched3-3 (580 K nonzeros left against 465 K, 1.85 against 1.05 s), shs1023 (12.9
  against 7.0 s), stormG2_1000, pds-100.
- Objectives agree with the other arms on the three models looked at by hand (a2864,
  nug08-3rd, rail02); the others were not compared yet.

### Decisions (mine)

- The rule stays in the code but should be off by default, with one sweep when switched on:
  it is correct (postsolve checks pass), it does not make the 49 models faster, and with two
  sweeps it loses one model. Not yet applied: the pushed WIP commit still has 3 sweeps on.
- The WIP state went to its own branch, not onto `gpu-lp-presolve`, because it holds two
  experiment blocks and an untested last edit.
- No MIPLIB relaxations any more (user). The run `c240p` above was made before that.

### Lessons

- A valid implied bound is not free for a first-order or an interior-point solver. Test a
  rule that adds redundant information on solve time before trusting the reduction count.
- A check that gives "unsolved" has not passed. The path check needs the original
  optimum, not only the reduced problem's point.
- Measure another tool with its own settings: the benchmark's eager module loading sits
  inside GPU-Preprocessor's timer and not inside cuOpt's.
- The guess of Entry 2 (PSLP's lower PDLP iteration counts come from its bound tightening)
  was wrong on rail02 and not confirmed anywhere except nug08-3rd.

### Open, in the order I would take it

1. Finish the GPU-Preprocessor comparison: the six largest models, its timer on its own
   run, objective comparison on all 49, the table with every model.
2. Make the rule's default off and one sweep, remove the two experiment blocks, build, run
   the 49-model check (with `obj_apart`) for the default and with the rule on, then put it
   onto `gpu-lp-presolve`.
3. The addendum problems (`bench/addendum12.txt`; seven were unpacked to `/tmp/lpp/addendum`
   on the node): PSLP, this presolve and GPU-Preprocessor, smallest first. Not started.
4. The rules that GPU-Preprocessor has and this presolve lacks, by what they bought above:
   the piecewise-linear reformulation (L1 models), column domination (set covering), the
   cont1 / cont11 case.
5. The 16 undisclosed LPfeas models are not in `/home/cuOptProject/datasets/lpfeas` (empty).

### State

- `gpu-lp-presolve` on the fork: `2447f1f6efb21d14f7628f07cb604e5324cd4e90` (unchanged,
  the measured state without the new rule).
- `gpu-lp-presolve-bounds-wip` on the fork: `454d2bf07410d872f1eb2b3aeb512a9b68da6726`, the
  rule with 3 sweeps on, the cascade rule, the unit test, the test's path-only mode and
  objective comparison, plus two blocks marked TEMP-EXPERIMENT. The worktree
  `cuopt-wt/lp-presolve` is on this branch.
- Node (lost when the user's connection goes): build tree `/tmp/lpp/build`, dependency
  sources `/tmp/lpp/deps`, the 30 models `/tmp/lpp/data`, GPU-Preprocessor
  `/tmp/lpp/hpr/GPU-Preprocessor` (commit `664d3561`), unpacked addendum problems
  `/tmp/lpp/addendum`. A new node needs: the download of the 30 models again (ask), the
  clone and build of GPU-Preprocessor with `bench/hpr_shim/cufft.h` (ask), the build.
- Scripts and tables: `bench/` (`arms.sh`, `hpr.sh`, `gpp_time.sh`, `cmp.py`, `red2mps.cpp`,
  `check.sh`), `bench/results/h49a/cmp_*.md`, `bench/results/t19[abc].txt`.
- Tokens: this session, by me; two page-reading subagents (PSLP source; HPR-LP paper and
  repositories) and two web searches.

## Entry 3, after the wrap-up — 2026-12-15 — "Yes, off by default"; node lost; the complete GPU-Preprocessor table

### User message (verbatim)

- Answer to "Keep the bound-tightening rule in the code but off by default?": "Yes, off by
  default"

### What happened

- The node went with the user's connection (launcher: "No route to host"). A new
  reservation (`cuopt nodes up b --gpu h200`) found no free H200 in its first try; a second
  try was running when this was written.
- Before the node went, the synced short logs had become complete for the GPU-Preprocessor
  arm (49 of 49) and its run on its own settings had reached 44 of 49 (missing: thk_63,
  thk_48, L2CTA3D, dlr2, Dual2_5000).
- The default change was made without a build: `bound_propagation = false`,
  `propagation_sweeps = 1`; the row rule computes its two extra numbers only when sweeps are
  on; the two experiment blocks are gone; the log line appears only when bounds were taken;
  `PRESOLVE_CORE_SWEEPS=<n>` in the sweep test turns the rule on. Pushed as
  `gpu-lp-presolve-bounds-wip` `08f4863a65c7db2a61e291e78d76f04c3734c9c2`, marked NOT
  BUILT. A blanket text replacement of mine first removed two lines it should not have
  (one inside the unit test, one inside the sweep test's rerun loop); seen in the diff,
  file restored from the commit, edits redone with their context.

### The three presolvers on all 49 public LPfeas models (table per model: `GPP_COMPARISON.md` next to this file)

| Presolve | Solve geomean | Shifted geomean (10 s) | Sum | Presolve geomean | Presolve sum | Nonzeros left (mean share) | In total |
|---|---|---|---|---|---|---|---|
| PSLP | 1.908 s | 3.856 s | 250.3 s | 0.370 s | 70.9 s | 0.632 | 270.5 M |
| This presolve (`2447f1f6e`) | 1.474 s | 3.389 s | 215.5 s | 0.087 s | 11.5 s | 0.644 | 279.2 M |
| GPU-Preprocessor + cuOpt | 1.228 s | 2.950 s | 192.4 s | 0.095 s | 6.8 s | 0.564 | 263.3 M |

- Same run, machine and mode as the table above. GPU-Preprocessor's presolve time is its own
  timer from the run with its own settings for 44 models, and the timer of the combined run
  (with library start-up under eager loading) for the five largest. Its solve time has no
  postsolve and its reduced LP reaches cuOpt through an MPS file.
- Against this presolve it is faster by more than 5% on 24 models and slower on 20; its
  presolve call is the quicker one on 20 of 49, and its presolve time in sum is lower
  (6.8 s against 11.5 s: it is quicker on the large models).
- irish-electricity: it reports the model as reduced to nothing (4 rows, 0 columns) in
  0.2 s. Its restored solution was not produced or checked here, so that row is unverified.
  Without it (48 models): geomean 1.275 s against 1.508 s, sum 192.2 s against 215.0 s.
- Objectives of the three arms agree to 1e-3 on 44 of 49. The others: irish-electricity
  (see above; PSLP/barrier 2,546,301 against this presolve/PDLP 2,453,666, as in Entry 2),
  ns1688926 (barrier's wrong objectives again: 127.4 with PSLP, 299.0 with
  GPU-Preprocessor; dual simplex with this presolve 262.136), fome13, neos and shs1023
  (1.1e-3 to 1.6e-3, PDLP's accuracy).

### State

- `gpu-lp-presolve`: `2447f1f6efb21d14f7628f07cb604e5324cd4e90`, unchanged.
- `gpu-lp-presolve-bounds-wip`: `08f4863a65c7db2a61e291e78d76f04c3734c9c2` (rule off by
  default; not built) on top of `454d2bf07` (built and checked with 3 sweeps on).
- To merge: build, 24 unit tests, the 49-model check for the default and with
  `PRESOLVE_CORE_SWEEPS=1`. The 30 models and GPU-Preprocessor have to be fetched again on a
  new node (ask first).

## Entry 3, last part — 2026-12-15 — A second node: the default change built and checked on 19 models; addendum run lost with the node

- Second reservation try got job 7587339 on smc-522ga-0030 (one H200 NVL, 143 GB, 36 CPU
  threads, load about 3). The sync of this worktree still pointed at the old node; running
  `cuopt nodes up b` once more, which repeats its `set-gpu` step for an allocated slot,
  re-pointed it.
- Built `08f4863a6` there (dependency sources from the scratch as before): 24 unit tests
  pass; rail02 through `cuopt_cli --presolve 3` gives the reduced problem of `2447f1f6e`
  (56,075 x 194,005 x 603,559; 75,400 PDLP iterations) and no line about bounds.
- End-to-end check with duals on the 19 LPfeas models of the scratch, 100 s per solve:
  - default (rule off), `d19`: path_ok 19 of 19, dual_ok 19, postsolve_ok 19, lp_equal 17
    yes and 2 "solver"; objective of the path against the solve without presolve within
    1e-3 on 18, square41 apart by 1.2e-3 (PDLP's accuracy there, as in Entry 2).
  - one sweep (`PRESOLVE_CORE_SWEEPS=1`), `d19s1`: the same verdicts; 89,292 bounds on 13
    models.
- Not done on this build: the other 30 LPfeas models (they need the download again).
  Because of that the change is not merged into `gpu-lp-presolve`.
- Addendum run `add1` (PSLP and this presolve, 1000 s limit, `.mps.gz` read directly,
  smallest first) was started at 14:22 UTC and lost with the node about ten minutes later
  (launcher: "Timeout, server ... not responding"), before the first problem's first arm had
  finished. Nothing of it reached the Mac.
- Decision (mine): no third reservation. The launcher lives in a tmux session on the Mac
  and both nodes were lost through the Mac's link to the frontend within the hour; a long
  run needs the user's connection to be stable.

### State

- `gpu-lp-presolve`: `2447f1f6efb21d14f7628f07cb604e5324cd4e90`.
- `gpu-lp-presolve-bounds-wip`: `08f4863a65c7db2a61e291e78d76f04c3734c9c2`. Its message
  says "NOT BUILT"; since then it was built and checked as above.
- Next, in order: the 30 models again and the 49-model check of this build, then the merge;
  the addendum problems (three arms once GPU-Preprocessor is fetched again); the rules
  GPU-Preprocessor has and this presolve lacks.

### After "Yes, fetch both" (user, 2026-12-15, answer to "Fetch the 30 LPfeas models and GPU-Preprocessor again on the next node?")

- Third reservation of the afternoon: the launcher got a node and was loading the container
  image when its link to the frontend timed out again ("Timeout, server ... not
  responding", rc=255). No node. Three losses of the same kind in two hours: stopped
  reserving, asked the user to look at the connection.
- Ready for the next node (in `bench/`): `setup_node.sh` (build from the scratch's
  dependency sources, the 30 models, GPU-Preprocessor at `664d3561` with the cuFFT header,
  `red2mps`), `three.sh` (PSLP, this presolve, GPU-Preprocessor per model),
  `unpack_addendum.sh`, `addendum12_mps.txt`; `hpr.sh` now runs GPU-Preprocessor without
  the benchmark's eager module loading.
- The two fetches are approved for the next node; nothing was fetched yet.

## Entry 4 — 2026-12-15, evening — The rule merged (off by default); addendum runs started

### User message (verbatim)

- Answer to "Reserve a node again now?": "Reserve now"

### What happened

- Node: job 7596111 on ipp2-0039, one H200 (143 GB), 48 CPU threads, 251 GB host memory
  (the nodes before had 2 TB), load about 1 to 10. `bench/setup_node.sh` brought it up in
  one go: build (rc 0), the 30 models (30 of 30), GPU-Preprocessor at `664d356` and
  `red2mps` (rc 0).
- `bench/chain.sh` then ran, in this order: unit tests, the 49-model check of the default
  build, the one-sweep check on the 30 models, the addendum problems with three presolvers
  (`three.sh add2 1000 addendum12_mps.txt`); the addendum files unpack to `/tmp/lpp/addendum`
  meanwhile.

### Checks of the off-by-default build (`08f4863a6`, the tree that was merged)

- 24 unit tests pass.
- 49 public LPfeas models, end to end with duals, 150 s per solve (`d49`): path_ok 49 of 49,
  dual_ok 49 of 49, postsolve_ok 49 of 49; lp_equal 40 yes, 7 "solver", 2 unsolved without
  presolve (dlr1, dlr2). Reduced nonzeros 279,220,526, `presolve_lp` 11.05 s for the 49.
- New field, objective of the path against the solve without presolve: within 1e-3 on 43;
  no pair on 2 (dlr1, dlr2); apart on 4: square41 1.2e-3, fome13 1.2e-3, stat96v2 4.4e-3,
  neos-5251015 0.106. All four are among the seven "solver" models of Entry 2 (the
  unpresolved solve stops at a point that misses rows); on neos-5251015 the three presolvers'
  arms agree with each other in run `h49a`.

### Merge

- `gpu-lp-presolve` = `b285974ffb3ae7a688ae31d718170c10d9791137`, one commit on top of
  `2447f1f6e` with exactly the tree of `08f4863a6` (made with `git commit-tree`, so the
  worktree was not touched while the node was running; the worktree is on this branch
  again). Pushed. `gpu-lp-presolve-bounds-wip` stays as the record of the steps.

### Entry 4, continued

- User, while the runs went on: "while you run the addendum problems, can you give me the
  results of original set?" Answered with the summary and the 49-row table of run `h49a`
  for the three presolvers. All 49 now have GPU-Preprocessor's own-settings timer (its run
  had finished before the old node went): GPU-Preprocessor + cuOpt geomean 1.23 s (irish-
  electricity counted at its 0.21 s, unverified), shifted 2.95 s, sum 192 s, presolve
  geomean 0.090 s and sum 6.1 s; fastest of the three on 25 models, this presolve on 18,
  PSLP on 6.
- One-sweep check on the 30 models (`d30s1`, 150 s per solve): path_ok 30 of 30, dual_ok 30,
  postsolve_ok 30; 4,267,511 bounds on 22 models. Objective against the solve without
  presolve: within 1e-3 on 25, no pair on 2, apart on stat96v2 (4.4e-3), neos-5251015
  (0.106) and ns1688926 (1.22: with the sweep, barrier wins the race there and returns its
  wrong objective, as in the timing runs). With the 19 before: the rule switched on passes
  the path, primal and dual checks on all 49.
- Addendum run `add2` started 17:24 UTC (`three.sh`, 1000 s limit, unpacked MPS files; all
  12 unpacked, 25 to 81 GB each for the larger ones). First result: production-inventory
  with PSLP: 1,609,948 x 4,584,699 x 66.7 M left, PSLP presolve 5.67 s, PDLP 684,200
  iterations, 516.8 s.

## Entry 5 — 2026-12-15, night — "can you try to beat hrp lp preprocessor ?": where its lead comes from, and the first three answers

### User messages (verbatim)

- "summarize all results, including presolve time, total solve time, nnz reductions. not per
  instance but overall means and geomeans." (answered with two tables: the 49 public LPfeas
  models and the four addendum problems done then)
- "can you try to beat hrp lp preprocessor ?"

### Addendum run `add2` (ipp2-0039, one H200, 1000 s limit), stopped by me after five problems

| Problem | Nonzeros | PSLP: presolve / solve | This presolve (`b285974ff`): presolve / solve | GPU-Preprocessor: presolve / solve with cuOpt |
|---|---|---|---|---|
| production-inventory | 66.8 M | 5.67 s / 516.8 s | 0.87 s / 322.9 s | 0.18 s / 160.8 s (18.2 M nonzeros left of 66.6 M) |
| heat-source-easy | 125 M | 21.45 s / 445.4 s | 1.73 s / 425.7 s | 0.49 s / 0.51 s (700 x 300 left) |
| heat-source-hard | 125 M | 21.82 s / limit | 1.78 s / limit | 0.05 s / 0.18 s (100 x 500 left) |
| qap-wil-100 | 198 M | 19.98 s / 22.67 s | 1.82 s / 4.64 s | 0.25 s / 3.74 s (same reduced problem in all three) |
| supply-chain | 403 M | 119.27 s / limit | 5.73 s / limit | 1.02 s / limit (same reduced problem in all three) |

- Of this presolve's time on the large ones most is problem set-up before any rule
  (qap-wil-100 1.63 of 1.82 s, supply-chain 4.93 of 5.73 s).
- The chain was stopped (its two loop scripts, by process id) because the seven remaining
  problems needed about nine more hours of the GPU, and this presolve's arm changes with the
  work below. To be rerun at the end.

### Where GPU-Preprocessor's lead on the 49 models comes from (run `h49a`)

Geomean ratio this presolve / GPU-Preprocessor + cuOpt = 1.20. Share of the log-gap per
model: L1_sixm1000obs 29%, scpm1 25%, cont1 15%, L1_sixm250obs 15%, ns1687037 13%,
ns1688926 10% (barrier's wrong objective, not real), irish-electricity 10% (unverified),
s100 7%, neos 6%, fhnw-binschedule1 5%, cont11 5%, Linf_520c 4%; it loses on the small
models, physiciansched3-3, shs1023, fome13, savsched1.

What it does on those, found from its verbose output, from runs with folding only and
presolve only, and from the models' files (the paper names only the piecewise-linear rule):

- cont1, cont11: **folding alone** gives the 8x (160,792 x 40,398 -> 20,500 x 5,151), but
  only with its tolerance (1e-8; with 1e-10 it folds nothing). The model is symmetric under
  the eight symmetries of the square, and its file prints the same number with different
  digits (0.0070710678 and -0.007071068; right-hand sides likewise), which breaks an exact
  fold everywhere.
- scpm1: **column domination**, 500,000 -> 62,631 columns.
- L1_sixm250obs / 1000obs: its piecewise-linear rule, logged as "shifted_antipodal
  pairs=214016 merge_edges=869740 components=10026". The model is all pairs of columns that
  are each other's negatives (x+ and x-, both with a cost), 869,740 equations with four
  entries that say two pairs have the same difference, and longer equations over pairs.
- ns1687037 (same nonzeros, 24,000 rows against 36,000): per residual a free column f and a
  column t with the two rows t - f >= 0 and t + f >= 0; it replaces (f, t) by two
  nonnegative columns p, q (f = p - q, t = p + q), which turns the two rows into bounds.
  PDLP then needs 6,900 iterations instead of 45,200.
- Linf_520c: the same rule in its "epigraph" case (pairs=34501, 18,611 rows removed).
- square41 and, in the addendum, production-inventory: "ROW_SPARSIFY" (13.57 M -> 1.66 M
  nonzeros on square41). Not in the paper.
- heat-source: a rule for 3-D Poisson structure. Not in the paper.
- The paper's fold condition is equal sums of entries per class, not equal multisets as in
  this presolve; I tried sums first and it changed nothing on cont1, the tolerance did.

### Built so far (uncommitted, on `gpu-lp-presolve` in the worktree)

1. **Fold with a tolerance** (`lp_fold.cuh`, option `fold_tolerance` 1e-8): sides, bounds
   and costs are grouped with the tolerance (sort, cut where neighbours are apart), and the
   coefficients are compared through one value per group of nearly equal distinct values
   (one sort of the nonzero values, then a lookup); the hash rounds are as before. cont1 and
   cont11 now fold as GPU-Preprocessor does; cont1 0.63 s (1.64 before), cont11 0.33 s
   (1.02). A first version that compared weighted sums with a tolerance in every round was
   correct but 40 s on fhnw-binschedule1's 530 rounds, with the GPU shared; dropped.
2. **Dominated columns by row prices** (`detect_dominated_columns` in `columns.cuh`, options
   `dominated_columns`, `domination_margin`): a covering column (no row stops it from going
   up, no upper bound in its way) bounds each of its rows' duals by cost / entry; the
   smallest is the row's price; a column whose cost is more than its rows can pay is fixed
   at its lower bound, where a column is never judged by its own price. One pass over the
   nonzeros; the existing fixed-column record restores it. scpm1: 437,369 columns, reduced
   problem 5,000 x 62,631 x 840,354 as GPU-Preprocessor's, 0.23 s (2.0 before). A first
   version that compared pairs of columns found 51 columns there: wrong test.
3. **Pairs of columns set equal by an equation** (`pairs.cuh`, option `pair_merges`): finds
   each column's negative, then equations a (p_i - q_i) - a (p_j - q_j) = 0 with equal lower
   bounds, and substitutes both columns of one pair (x = y, through the doubleton
   machinery; the rebuild and the record got a second column per equation). Dual postsolve:
   the merged columns' reduced costs are shared with the pair that left, whose two reduced
   costs add up to their costs; the equation gets the dual that fits. Written, with a unit
   test worked out by hand; not built yet at the time of writing.

Checks at the time of writing: 25 unit tests pass with 1 and 2; the 49-model check `e49`
(1 and 2) was at 23 of 49 without a failure; cont1, cont11 and scpm1 pass with duals.

### Still to do for this goal

- Build and check 3; the change of variables for t >= |f| (ns1687037, Linf_520c); row
  sparsification; the Poisson rule; the set-up time on large models.
- Then all 49 on one node for the three presolvers, and the addendum again.

### Entry 5, continued — the pair rule and the shift work; checks so far

- Check `e49` (fold tolerance and dominated columns, 150 s per solve, ipp2-0039): path_ok 49
  of 49, dual_ok 49, postsolve_ok 49, lp_equal 40 yes and 7 "solver"; objective against the
  solve without presolve within 1e-3 on 42, apart on the four "solver" models of Entry 4 and
  on ns1688926 (1.22: barrier won that race and returned its wrong objective). Reduced
  nonzeros 273.2 M (279.2 M before), `presolve_lp` 11.47 s for the 49 (11.05 s before).
- Pair merges, built: 26 unit tests pass. L1_sixm250obs: 54 rounds, 20 rebuilds, 145,241
  pair merges, reduced 33,921 x 19,892 x 262,860 — GPU-Preprocessor's size exactly;
  presolve call 0.24 s. L1_sixm1000obs: 230,349 x 129,925 x 1,858,196, also its size;
  presolve call 0.54 s (GPU-Preprocessor 0.14 s). Both pass the end-to-end check with duals
  (identity 1e-9, objective within 1e-9 of the solve without presolve).
- With the same reduced size PDLP still needed 11,600 iterations on mine against 5,900 on
  GPU-Preprocessor's (L1_sixm250obs; 44,800 against 9,400 on 1000obs). Written both to MPS
  (`--presolve-file`, `red2mps`) and compared: same costs, mine with 159 nonzero lower
  bounds and no right-hand side, theirs with 463 and 14,651 right-hand sides and an
  objective constant of 3,791 of 4,629: it has moved variables. Variants of my file
  (`bench/mps_variant.py`): dropping all upper bounds changes nothing (11,600); moving
  every column to a lower bound of zero gives 4,900 iterations. Dropping the upper bounds of
  theirs changes nothing either (5,900).
- So a fourth change: **lower bounds to zero** as the last step of `presolve_lp` (options
  `shift_lower_bounds`, `shift_max_bound` 1e6): x = x' + l, right-hand sides and objective
  offset take the constant part, `undo_lp` adds l back; duals are untouched. With it:
  L1_sixm250obs 0.46 s (4,900 iterations; 1.69 s at `b285974ff`, GPU-Preprocessor's arm
  0.44 s on another node), L1_sixm1000obs 1.42 s (9,300 iterations; 14.65 s before; 1.10 s).
  Both pass the check with duals again.
- Running when written: check `f49` (all four changes) and then run `j49`, the three
  presolvers on the 49 models on this node.
- Lesson: when two presolvers reach the same size and one solves faster, write both reduced
  problems to files and compare them; the answer here was not in the reductions at all.

### Entry 5, continued — check of the combined build and commit

- Check `f49` (tolerant fold, dominated columns, pair merges, lower bounds to zero; 150 s per
  solve; ipp2-0039): path_ok 49 of 49, dual_ok 49, postsolve_ok 49, lp_equal 40 yes and 7
  "solver"; objective against the solve without presolve within 1e-3 on 42, no pair on 2,
  apart on the same five as in `e49` (square41, fome13, stat96v2, neos-5251015, ns1688926).
- Committed and pushed: `gpu-lp-presolve` =
  `95fc40ba58664e72baef00e4ba43518d5beade98` ("LP presolve: tolerant fold, dominated
  columns, pair merges, lower bounds to zero"), on top of `b285974ff`. The tree is the one
  that was built and checked, plus the formatter's whitespace.
- A watcher of mine ended early when one `cuopt nodes status` call failed; watchers now wait
  for the result file only.
- Running: `three.sh j49 300 lpfeas49.txt` (PSLP, this presolve, GPU-Preprocessor with its
  own settings, per model, same node).

### Entry 5, continued — same-node run `j49`, what is left of the gap, and a fifth rule

No new user message; still on "can you try to beat hrp lp preprocessor ?".

- Run `j49` (ipp2-0039, one H200, 48 threads, state `95fc40ba5`, default concurrent method,
  tolerance 1e-4, limit 300 s, one run per arm, the 49 public LPfeas models; solve time is
  cuOpt's own "Time", for GPU-Preprocessor its `preprocessing_seconds` plus cuOpt's time on
  its reduced problem, without a postsolve):

  | | PSLP | this presolve | GPU-Preprocessor + cuOpt |
  |---|---|---|---|
  | solve time, geometric mean | 1.878 s | 1.243 s | 1.184 s |
  | solve time, shifted geometric mean (10 s) | 3.849 s | 3.236 s | 2.885 s |
  | solve time, sum | 251.4 s | 219.6 s | 188.4 s |
  | presolve time, geometric mean | 0.376 s | 0.097 s | 0.088 s |
  | presolve time, sum | 75.6 s | 13.45 s | 5.88 s |
  | nonzeros left, mean share | — | 0.568 | 0.564 |
  | fastest on | 6 | 18 | 25 |

  The gap to GPU-Preprocessor is 1.050 on the geometric mean (1.20 in run `h49a`).
- Where the rest sits (share of the log gap): ns1688926 71%, ns1687037 52%, fhnw-binschedule1
  40%, irish-electricity 35%, s100 26%, neos 24%; wins on shs1023, graph40-40, cont11 and
  others take the sum back to 100%.
- fhnw-binschedule1 (mine 40.1 s, theirs 15.5 s, PSLP 22.7 s): both reduced problems have the
  same size (359,736 x 496,512, 3,815,733 nonzeros). Solved from files without presolve:
  PDLP alone needs 19.2 s for 215,000 iterations on mine; in concurrent mode PDLP runs at
  11,000 iterations per second until about 14.5 s, then the barrier's factorisations take
  the GPU and PDLP drops to about 2,100 per second. Theirs needs 176,000 iterations and
  finishes at 15.1 s, just before that point; mine needs 215,000 and pays 25 s for the last
  56,000. Barrier alone needs 33.7 s on either. So this one is the iteration count meeting a
  cliff of the concurrent mode, not a reduction that is missing. Not pursued.
- ns1688926 (mine 12.7 s, theirs 2.3 s, PSLP 1.25 s; all three solved by the barrier, with
  the objectives 65.4, 303.0 and 124.1): min sum c_i t_i with t_i >= |f_i|, f_i given by a
  dense equation. PSLP and mine left 24,576 rows; GPU-Preprocessor leaves 8,192.
- ns1687037: GPU-Preprocessor's reduced problem has the same nonzeros as mine but 24,000 rows
  instead of 36,000: the 12,000 rows "t - f >= 0, t + f >= 0" are gone and f, t are replaced
  by two columns that are not below zero. PDLP then solves it in 0.5 s (barrier 1.7 s on
  mine).
- **Fifth rule, built: a two-entry inequality row becomes a column**
  (`row_slack_substitution`, `row_slack_fill` 1, `row_slack_max_column` 8). Row
  c x + a y in [lo, hi] whose column x is free or has only bounds that the row and the bounds
  of y imply: the row's value s = c x + a y takes the place of x as a column with the bounds
  [lo, hi], x = (s - a y) / c, the row leaves. Every entry of x elsewhere becomes an entry on
  s and one on y, so the step is taken only when it adds at most one nonzero net of the two
  that leave. An equation is the special case lo = hi (the existing doubleton rule), so the
  finding, the conflict scheme and the rebuild are shared (`doubleton.cuh`, `rebuild.cuh`;
  claim `CLAIM_SLACK`, record kind `SUB_ROW_SLACK`). Applied twice it turns t >= |f| into
  p = t + f >= 0, q = t - f >= 0. Postsolve: x from s and y; the row's dual is the reduced
  cost of s, the reduced cost of x is zero, y keeps its reduced cost.
- First numbers (ipp2-0039, single runs): ns1687037 reduces to 24,000 x 30,875 with
  1,377,495 nonzeros, the size GPU-Preprocessor reaches, and solves in 0.54 s by PDLP (1.79 s
  in `j49`; theirs 0.51 s). ns1688926 reduces to 8,192 x 8,296 with 860,160 nonzeros and
  solves in 2.95 s (12.69 s; theirs 2.34 s). Linf_520c: the rule finds nothing there (one
  long column over all rows).
- 27 unit tests pass, with a new one for the rule and its duals on host and device.
- Lesson: a watcher that greps the output of `cuopt exec` for a marker also sees the echoed
  command line; the marker must not appear in the command text.

### Entry 5, continued — the rule checked; presolve overheads cut; a solver finding

No new user message.

- The first check of the new rule (`k49`, stopped twice) found two things of mine:
  1. `crush_primal` (original point into the reduced problem, used by the check's round trip)
     did not know the new record kind: three models reported postsolve_ok=NO. Fixed; the
     unit test now crushes as well.
  2. ns1688926: after the rule, the existing "slack column with a cost" rule took one of the
     two new columns out of each equation and moved its cost onto the row's other columns:
     costs of 1e8 and an objective constant of 4.5e10 for an optimum of 262 (GPU-Preprocessor
     does the same there). The solvers then returned 330. New guard
     `slack_cost_side_limit` (1e4): such a column stays when the side of its row over its
     entry is larger than that.
- ns1688926 remains a model no solver gets right at the default accuracy on this machine:
  dual simplex on the original 262.135832 (8.5 s); PDLP alone on the original "Optimal" at
  -58.99; barrier 65 / 124 / 303 / 321 on the four formulations seen so far. The check's
  exact comparison (dual simplex on both problems) reported 262.14 against 298.03 for the
  reduced problem. To settle such a case without a solver the sweep now carries the exact
  optimum of the original into the reduced problem (`PSC_CARRY`, verdict lp_equal=carried):
  it is feasible there (violation 8.3e-07, as in the original) with objective 262.135832.
  So the reduced problem has not lost the optimum and the dual simplex stops short on it.
  Side finding for the solver team: dual simplex returns Optimal at 298.03 on a problem
  that has a feasible point at 262.14.
- Where the presolve time went (`j49`, per model, mine against GPU-Preprocessor): 0.1 to 2 s
  more on about 17 large models. Causes found and removed:
  1. One GPU thread per row walking the whole row: a row of several hundred thousand
     entries takes 0.1 to 0.2 s per pass (degme, s82, rail4284, fhnw, s100). Rows longer
     than 2,048 entries are now cut into pieces (`pieces_t`, `reduce_ranges`,
     `for_each_piece`, `piece_offsets` in `executor.cuh`); the row detection, the rebuild,
     the output and the column-view build use them. Short rows are walked as before, in the
     same order; a long row's sums are joined piece by piece, on host and device alike. New
     unit test with 6,000-entry rows.
  2. `problem_t` copies the name of every variable and row (strings on the host): 63 million
     on Dual2_5000, more time than the presolve. The presolve now builds it from a name-less
     device copy of the user's problem when there are more than 100,000 names.
  3. The lower-bound shift copied two full column vectors to the host on every model; the
     sum is now taken on the device and the shift is copied only when a bound moved.
- Presolve call after these (ipp2-0039, single runs): Dual2_5000 2.01 -> 0.59 s, s82 1.15 ->
  0.32 s, degme 0.44 -> 0.11 s, rail4284 0.47 -> 0.22 s, L2CTA3D 0.46 -> 0.24 s. 28 unit
  tests pass.
- Also seen, not mine to change here: PDLP's start-up estimates the largest singular value
  by a power iteration of up to 5,000 steps with a device-scalar read in each
  (`compute_initial_step_size`). It takes 1 to 3 s on the largest models (L2CTA3D: 1.0 of
  1.8 s) and its length depends on the reduced problem in ways no presolve controls: on
  s250r10 0.05 s on the original, 0.14 s on PSLP's reduced problem, 0.33 s on mine, at the
  same size. fhnw-binschedule1 is lost to a second such effect (the barrier takes the GPU
  from PDLP after about 14.5 s).
- Running: check `m49` (all of the above), then the three-presolver timing.
- Lesson: `pgrep -f PATTERN` inside `cuopt exec` matches the exec's own shell when the same
  text appears anywhere in the command, a build target name included; split the literal.

### Entry 5, continued — check `m49`, the fhnw finding, a partial timing, and the node's end

- Check `m49` (all 49 models, tree = WIP commit `997ac9075` with the carried-optimum test,
  ipp2-0039, 2,132 s): path_ok 49 of 49, dual_ok 49 of 49, postsolve_ok 49 of 49. lp_equal:
  39 yes, 0 no, 7 "solver", 1 "carried" (ns1688926), 2 unsolved. Objective against no
  presolve: 42 within 1e-3, 2 without a pair; apart: square41 0.0012, fome13 0.0021,
  stat96v2 0.0042, neos-5251015 0.106, ns1688926 0.232.
- Dominated columns: the row-price loop also walks long rows in pieces now. Check `long3`
  (scpm1, rail4284, degme): 3 of 3 on path, dual, postsolve, lp_equal. degme's presolve
  call 0.105 -> 0.028 s.
- fhnw-binschedule1 (40 s for me against 15.5 s after GPU-Preprocessor in `j49`): with a
  temporary environment switch per rule, default 215,000 PDLP iterations / 40.6 s; without
  the lower-bound shift 178,000 / 23.3 s; with an exact fold 215,000 / 39.6 s. The shift
  moved one single column there. New rule: the shift is applied only when at least 1% of
  the columns would move (`shift_min_share`); the log names the number moved. The
  temporary switch block is removed again.
- Timing `n49` of my arm (final tree; ipp2-0039; 300 s limit; one run per model) was cut at
  36 of 49 models when the node's reservation ended by its time limit (01:08 CET,
  2026-12-16). On those 36 models, with the PSLP and GPU-Preprocessor columns of `j49`
  (same node, three hours earlier, one run each):

  | Arm (36 models) | Geomean s | Shifted geomean (10 s) | Sum s | Presolve sum s |
  |---|---|---|---|---|
  | PSLP (`j49`) | 1.039 | 1.743 | 70.5 | 10.26 |
  | mine at `95fc40ba5` (`j49`) | 0.700 | 1.603 | 68.3 | 2.86 |
  | mine, final tree (`n49`) | 0.629 | 1.346 | 55.1 | 2.10 |
  | GPU-Preprocessor + cuOpt (`j49`) | 0.674 | 1.362 | 57.2 | 2.81 |

  The 13 models not run are the largest (Dual2_5000, dlr2, thk_48, thk_63, s82,
  fhnw-binschedule1, set-cover-model, dlr1, L1_sixm1000obs, L2CTA3D, degme, Primal2_1000,
  tpl-tub-ws1617); in `j49` GPU-Preprocessor led there by 5.64 against 6.11 s geomean.
  Largest remaining losses among the 36: irish-electricity (GPU-Preprocessor's 0.21 s is
  the unverified "solved in presolve" with objective NaN), s100 2.14 against 1.20 s, neos
  4.70 against 3.04 s, L1_sixm250obs 0.57 against 0.37 s.
- Correction to the line above: the run had reached 43 models on the scratch (seven short
  logs arrived only when the sync reconnected); missing were set-cover-model, thk_63,
  thk_48, L2CTA3D, dlr2, Dual2_5000.
- Both slots lost their node (slot a by a network drop, slot b by the time limit). Slot b
  reserved again by me under the standing permission; the build tree, the 30 downloaded
  models and GPU-Preprocessor were on the old node's local disk.

## Entry 6 — 2026-12-16 — "can you check if it is still conituing ? if not please continue"

### User messages (verbatim)

- "can you check if it is still conituing ? if not please continue"
- To "May I fetch them again to /tmp/lpp on the new node (30 model files, 1.28 GB packed /
  26 GB as MPS, ...; and a git clone of ... GPU-Preprocessor at commit 664d356 ...)?":
  "Yes, fetch both (Recommended)"
- To "If H200 stays unavailable, which GPU type may slot b take?": "H200, then H100
  (Recommended)"

### Node

- First `cuopt nodes up b --gpu h200` found no free H200 (launcher gives up after 60 s); a
  retry loop (every four minutes) got job 7656314 on its second try: **viking-prod-297**, one
  H200 of a shared eight-GPU machine, 28 CPU threads for the slot, other users' load 8 to 50.
  Timings of this entry are from this node and do not compare with ipp2-0039 (48 threads).
- `bench/setup_node.sh`: build 634 s, the 30 models (26 GB) and GPU-Preprocessor in the same
  time. Large scratch still not mounted in the container; `/tmp/lpp` on the node's disk.

### Two things the cut run `n49` showed

1. **The 1% share rule for the lower-bound move was wrong.** It switched the move off on
   L1_sixm250obs (159 of 19,892 columns: 4,900 -> 11,600 iterations) and L1_sixm1000obs (868
   of 129,925: 9,300 -> 44,800, 1.48 -> 3.16 s).
2. **The new rule "an inequality row becomes a column" took columns from doubleton
   equations.** Primal2_1000: reduced problem 681,327 x 665,763 instead of 680,586 x
   651,206, 2.07 s instead of 0.95 s. An equation x - y = b and a row over x and z are
   findings on the same column; when the row won the hashed priority, the equation got a
   third entry and its substitution was lost (13,839 times). Fix: an equation wins every
   conflict with such a row (top bit of the priority). Primal2_1000 is back at 680,586 x
   651,206 with 5,700 iterations, 0.88 s. New unit test (16 blocks in which the three rows
   conflict; all 16 equations must be taken).

### Run `q49` (viking-prod-297, my arm only, 300 s limit, one run per variant)

Lower-bound move on the 14 models that have a finite lower bound other than zero (count,
of which negative), solve time in s and iterations:

| Model | Away (negative) | Always | Never | Only positive |
|---|---|---|---|---|
| irish-electricity | 2 (0) | 0.510 | 0.519 | = always |
| physiciansched3-3 | 4 (0) | 0.952 / 28,800 | 1.070 / 32,800 | = always |
| fome13 | 3 (0) | 0.226 / 4,200 | 0.261 / 5,200 | = always |
| ns1688926 | 105 (105) | 2.618 barrier | 2.909 barrier | 3.413 simplex (same model as "never": the race) |
| Linf_520c | 1,714 (0) | 1.213 / 37,200 | 1.672 / 53,000 | = always |
| bdry2 | 499 (0) | 11.815 barrier | 12.562 barrier | = always |
| neos | 1,423 (0) | 7.552 / 184,600 | 6.054 / 146,200 | = always |
| neos-5251015 | 3,773 (3,773) | 0.260 / 2,700 | 0.242 / 2,300 | 0.240 / 2,300 |
| shs1023 | 747 (109) | 14.627 barrier, 388 it | 8.228, 214 it | 4.214, 109 it |
| stormG2_1000 | 4 (0) | 0.995 | 0.974 | = always |
| L1_sixm250obs | 159 (0) | 0.430 / 4,900 | 0.600 / 11,600 | = always |
| fhnw-binschedule1 | 1 (1) | 40.652 / 215,000 | 21.477 / 178,000 | 24.289 / 178,000 |
| L1_sixm1000obs | 868 (0) | 1.418 / 9,300 | 3.232 / 44,800 | = always |
| L2CTA3D | 8,002,135 (0) | 1.787 / 500 | 1.757 / 330 | = always |

- Moving positive lower bounds helps on 7 of the 10 models that have only such (sum of log
  ratios never/always +1.56). Moving negative ones hurts on the three of four where it
  matters (shs1023, fhnw-binschedule1, neos-5251015; about -1.7 in log ratios).
- **Rule now: only a positive finite lower bound is moved** (no share rule). The reason
  that goes with it: a first-order solver starts at the point of the box nearest to zero;
  for a positive lower bound that is the bound, so the move keeps the start and only takes
  the constant out; for a negative lower bound zero is inside the box and the move would
  put the start on the bound. fhnw's one column is of that kind. New unit test on the LP
  path (positive bound moves, negative stays, `undo_lp` adds it back).
- Same-model repeats in this table give the noise of this node: fhnw 21.5 and 24.3 s at
  the same 178,000 iterations; ns1688926 returns from barrier or simplex by the race.

Fold off on the 29 models where it is applied (fold on / off, s): a clear gain where it
removes much (a2864 0.06 / 0.34, cont1 0.40 / 2.11, cont11 0.32 / 1.00, square41 1.64 /
4.81, fome13 0.23 / 0.50, graph40-40 0.03 / 0.10, fhnw 40.7 / 54.7, thk_63 9.1 / 11.3,
rail02 3.5 / 4.5); about equal on small folds (s100 2.21 / 2.02, s250r10 1.24 / 1.28,
Linf_520c, cygnet); worse on neos (7.55 / 4.42, 184,600 / 100,600 iterations) and shs1023
(14.6 / 5.8, with the move of negative bounds still on). No gate on the fold: neos swings
between 100,000 and 185,000 iterations with any small change (114,800 with 11 more columns
the night before), so one sample decides nothing.

### Final tree

- `shift_min_share` and the temporary switches removed; 30 unit tests pass (release tree on
  viking-prod-297).
- Reduced sizes of the final tree against `95fc40ba5` (`j49`), all 49: none larger beyond
  +0.2% nonzeros; smaller on cont11 (-23% nonzeros), neos-5251015 (-13%), dlr1 (-7%), dlr2
  (-6%), ns1688926 (-3%); 260.5 M nonzeros in total against 261.5 M.

### Run `r49`: the three presolvers on one node (viking-prod-297, one H200, 28 threads, 300 s limit, one run per arm and model, 49 public LPfeas models)

| Arm | Solved | Geomean s | Shifted geomean (10 s) | Sum s | Presolve geomean s | Presolve sum s | Nonzeros left (mean share) | Fastest on |
|---|---|---|---|---|---|---|---|---|
| cuOpt with PSLP | 49 | 1.919 | 3.891 | 252.7 | 0.377 | 73.6 | 0.632 | 5 |
| cuOpt with this presolve (final tree) | 49 | 1.134 | 2.857 | 184.2 | 0.070 | 6.67 | 0.564 | 26 |
| GPU-Preprocessor, then cuOpt without presolve | 49 | 1.248 | 2.967 | 192.5 | 0.089 | 6.02 | 0.564 | 18 |

- Timers: PSLP and mine are cuOpt's "Time" (presolve, solve, postsolve); GPU-Preprocessor's
  arm is its own preprocessing_seconds plus cuOpt's "Time" on its reduced LP, without a
  postsolve.
- Mine against GPU-Preprocessor: 1.10x on the geomean, 1.04x shifted, 4% less in sum;
  faster by more than 5% on 23 models, slower on 17, within 5% on 9. Against PSLP: 1.69x
  geomean, 1.36x shifted; faster by more than 5% on 39, slower on 8.
- GPU-Preprocessor's irish-electricity (0.21 s, "solved in presolve", objective NaN) is not
  a verified solve. Without that model (48): mine 1.153 / 2.911 / 183.7 s, its 1.295 /
  3.031 / 192.3 s.
- Largest remaining losses to its arm: neos 7.55 against 3.07 s (184,600 against 66,400
  iterations at nearly the same size; mine has been at 100,600 to 184,600 over five
  variants, PSLP 96,400), irish-electricity (see above), s100 2.20 against 1.31 s (34,200
  against 21,200 iterations; PSLP 32,400), fhnw-binschedule1 25.2 against 15.7 s,
  ns1688926 3.32 against 2.36 s (race between the methods), stp3d 0.53 against 0.41 s.
- fhnw-binschedule1: all three arms have the same reduced problem (359,736 x 496,512 x
  3,815,733) and PDLP needs 176,000 to 178,000 iterations in each at 11,200 to 11,800 per
  second. In my arm and PSLP's the pace drops fivefold from about 14.5 s into the run
  (iteration 150,000 at 14.2 s, 178,000 at 24.9 s): the concurrent barrier takes the GPU.
  In GPU-Preprocessor's arm PDLP ends at 15.1 s just before that. A solver scheduling
  effect, not a presolve one.
- stp3d: 0.14 s more between the end of the presolve and PDLP's first iteration than in
  the arm without presolve (0.265 against 0.086 s), same pace after: PDLP's start-up
  (step-size power iteration) on the reduced problem, as on s250r10 before.
- One outlier in its arm: Primal2_1000 2.89 s (1.17 s in `j49` on the other node).
  Single runs on a shared machine: a second repetition `t49` follows.

### Run `t49`: the same three-way run a second time (same node, same binaries, after the check)

| Arm | Geomean s (`r49` / `t49`) | Shifted geomean (10 s) | Sum s | Presolve sum s | Fastest on |
|---|---|---|---|---|---|
| cuOpt with PSLP | 1.919 / 1.929 | 3.891 / 3.912 | 252.7 / 254.0 | 73.6 / 75.4 | 5 / 5 |
| cuOpt with this presolve | 1.134 / 1.134 | 2.857 / 2.858 | 184.2 / 183.2 | 6.67 / 6.81 | 26 / 23 |
| GPU-Preprocessor, then cuOpt | 1.248 / 1.241 | 2.967 / 2.978 | 192.5 / 193.1 | 6.02 / 6.03 | 18 / 21 |

- Mine against GPU-Preprocessor: 1.10x and 1.09x on the geomean, 1.04x shifted in both
  runs, 4% and 5% less in sum; faster by more than 5% on 23 / 23 models, slower on 17 / 16.
  With each model's better run per arm: 1.108 against 1.204 s. Without irish-electricity
  (its unverified result): 1.153 / 1.152 against 1.295 / 1.283 s.
- What moved between the two runs: ns1688926 (mine 3.32 / 2.10 s, its 2.36 / 6.09 s: the
  race between the methods), shs1023 (mine 4.19 / 6.00 s), Primal2_1000 in its arm (2.89 /
  1.20 s, the first was an outlier), fhnw-binschedule1 (mine 25.2 / 22.4 s). The other 45
  models repeat within a few percent.
- Per-model tables: `bench/r49_table.md`, `bench/t49_table.md`.

### Check `s49` (final tree, viking-prod-297, 150 s per solve, 2,229 s)

- path_ok 49 of 49, dual_ok 49 of 49, postsolve_ok 49 of 49. lp_equal: 38 yes, 0 no, 8
  "solver" (savsched1, square41, fome13, neos-5251015, shs1023, stat96v2, stormG2_1000,
  tpl-tub-ws1617), 1 "carried" (ns1688926), 2 unsolved (dlr1, dlr2). Objective of the path
  against no presolve: 42 within 1e-3, 2 without a pair, apart on the same five as before
  (square41 0.0012, fome13 0.0021, stat96v2 0.0042, neos-5251015 0.106, ns1688926 0.227).

### Commit

- `gpu-lp-presolve` = `d4edcc1da0422da00679264ce930df3c79a2f5cf` ("LP presolve: inequality
  rows as columns, long rows in pieces, name-less set-up"), pushed to the fork, on top of
  `95fc40ba5`. One commit in place of the work-in-progress commit `997ac9075`, which stays
  on `gpu-lp-presolve-abs-wip`. The tree is the one built, timed (`r49`) and checked
  (`s49`), plus the formatter's whitespace in three files. The cuDSS dev patch is not in it.

### What GPU-Preprocessor's lead on the addendum problems rests on (read in its source)

- Row sparsification (`rule_row_sparsification.cu`): before everything else, a row is
  replaced by itself minus an integer multiple of a parent row when that leaves fewer
  entries; duals come back as y = S^T y'. A general rule (production-inventory 66.6 M ->
  18.2 M nonzeros, square41).
- "Poisson" (`rule_poisson.cu`): accepts exactly one layout, a cubic grid with zero
  boundary, the seven stencil entries and one source column per interior node, and removes
  the temperatures with FFTs. It is written for the heat-source models of the addendum
  (700 x 300 and 100 x 500 left of 125 M nonzeros).

### Lessons

- Lesson: after adding a rule that shares its findings with an older one, compare the
  reduced sizes of every model with the run before; a larger one is a lost reduction.
- Lesson: a rule justified by one model's iteration count (the 1% share) cost more on two
  others. Measure a solver-path rule on every model it touches, in all its variants, before
  it goes in.

## Entry 7 — 2026-12-16 — "can you also give me presolve times and nnz reduction comparisons?"

User message, verbatim: "can you also give me presolve times and nnz reduction comparisons?"

No new run. The figures come from the stored tables of runs `r49` and `t49` (49 public LPfeas
models, viking-prod-297, one H200, 28 threads), computed with `bench/prestats.py
bench/r49_table.md bench/t49_table.md`.

Timers. PSLP: cuOpt's "PSLP presolve time" (host, printed to 0.01 s). GPU presolve: the
`presolve_lp` call on a problem that is on the device (set-up, rules, reduced problem, copy of
the postsolve log to the host). GPU-Preprocessor: its `preprocessing_seconds`, read in
`lp/src/folding/folding.cu`: `run_gpu_presolve_with_folding` on a problem that is on the device,
up to a device synchronize; the copy to the device and the export are outside.

Presolve time (r49 / t49):

| | PSLP | GPU presolve | GPU-Preprocessor |
|---|---|---|---|
| sum | 73.6 / 75.4 s | 6.67 / 6.81 s | 6.01 / 6.03 s |
| mean | 1.50 / 1.54 s | 0.136 / 0.139 s | 0.123 / 0.123 s |
| geomean | 0.377 / 0.388 s | 0.070 / 0.070 s | 0.089 / 0.090 s |
| median | 0.25 / 0.24 s | 0.059 / 0.059 s | 0.069 / 0.070 s |
| largest | 18.3 s (Dual2_5000) | 1.13 s (dlr2) | 0.53 s |
| share of the summed solve time | 29% | 3.6% | 3.1% |

By size (r49; presolve sum, geomean): below 2 M nonzeros (26 models) PSLP 3.5 s, 0.113; GPU
presolve 1.21 s, 0.036; GPU-Preprocessor 2.10 s, 0.071. 2 M to 20 M (16): 15.9 s, 0.83; 2.71 s,
0.117; 2.28 s, 0.101. From 20 M (7): 54.2 s, 5.57; 2.75 s, 0.248; 1.64 s, 0.155.
GPU presolve against GPU-Preprocessor: faster by more than 5% on 29 / 28 models, slower on
18 / 20. Largest losses: dlr2 +0.68 s, L1_sixm1000obs +0.32, Dual2_5000 +0.20, dlr1 +0.16,
thk_48, L2CTA3D +0.14. Largest gains: Primal2_1000 -0.33 s, ns1688926 -0.19.

Nonzeros (identical in both runs; original total 442,504,149):

| | PSLP | GPU presolve | GPU-Preprocessor |
|---|---|---|---|
| removed, mean per model | 36.8% | 43.6% | 43.6% |
| removed, without irish-electricity (48) | 36.7% | 43.8% | 42.5% |
| removed, of the total | 38.9% | 41.1% | 40.5% |
| left, in total | 270.5 M | 260.5 M | 263.3 M |
| left, median share | 0.750 | 0.651 | 0.546 |
| left, geomean share (48, without irish-electricity) | 0.406 | 0.330 | 0.331 |

Per model, GPU presolve against GPU-Preprocessor: fewer nonzeros (by more than 1%) on 15, equal
within 1% on 27, more on 7. Fewer: stp3d, physiciansched3-3, neos-5251015 (each 11 to 12% of
the original), s82, shs1023, stormG2_1000 (8 to 9%). More: irish-electricity (its 0 nonzeros
is not a verified solve), Linf_520c and square41 (9% of the original each; square41 is its
row sparsification), ns1688926 (2.4%), pds-100 (1.1%). Against PSLP: fewer on 8
(scpm1, cont11, cont1 by 79 to 87% of the original, the two L1 models by 62 and 68%,
neos-5251015 11%), equal within 1% on 27, more on 14 (thk_63 18% of the original, thk_48 13%,
stp3d 12%, irish-electricity 3.5%, the other ten below 2%). On the seven models from 20 M
nonzeros PSLP leaves the fewest (mean share 0.610 against 0.654 and 0.665), from thk_48 and
thk_63.

- Lesson: the presolve-time gap to GPU-Preprocessor is in the seven largest models (2.75 s
  against 1.64 s), not in the small ones; that is where set-up, rebuilds and the postsolve-log
  copy count.
