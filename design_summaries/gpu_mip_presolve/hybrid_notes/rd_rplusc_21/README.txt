rd-rplusc-21: why the hybrid keeps 10 nonzeros more since parallel rows run on the device
==========================================================================================
2026-12-07. Builds: m2_hy11 (hybrid/main c5e93e864, fixed step 8). Node: smc-522ga-0025
(H200 NVL), two runs of the tool; the rest on the Mac with the CPU tool of the same commit.

Sizes (rows, columns, nonzeros)
  CPU engine alone, and the hybrid with --no-device-parallel-rows   54169  538  352274
  hybrid with the sub-step                                          54174  539  352284
  HiGHS Stage 1 reference (nonzeros)                                            352277

What differs
  The two reduced models are equal but for one column and five rows (alignment of the two
  dumps, rd.py): column y (original column 314, continuous, cost 0, bounds [0, 30]) with
     -5  <= -0.2 x + y <= 25        x: original column 23, bounds [1.4852, 25]
     -10 <= -0.4 x + y <= 25
     -15 <= -0.6 x + y <= 25
     -20 <= -0.8 x + y <= 25
            -1.0 x + y <= 25
  These are the only ranged rows of the model. The lower side of each of the four is exactly
  the minimum activity of the row (-0.2 * 25 + 0 = -5 and so on): the bounds imply it.
  In the input these are ten rows of a piecewise-linear part with five binaries b:
     y - 25 b315 >= -25,  -0.2 x + y + 25 b315 <= 25,  -0.2 x + y - 25 b316 >= -25,
     -0.4 x + y + 25 b316 <= 25,  ...,  -x + y + 25 b319 <= 25.

Counters of the device phase (stored runs of 2u2g-spr-0420, stored_reports_spr0420.json)
                         sub-step off   sub-step on
  dual fixing                   7             6
  row findings                367           358      (9 = 4 + 5)
  parallel rows                 0         71304
  The engine after the phase finds the same in both runs but for the parallel rows
  (71301 against 1); its dual fixing finds nothing in either.

Mechanism
  1. Row tightening strengthens the coefficients of the binaries, dual fixing fixes them at 0
     (cascade of a round). The rows are then pairs with equal entries: -0.2 x + y >= -5 and
     -0.2 x + y <= 25, and so on.
  2. Sub-step off: in the next round the row rule deletes the four ">=" rows, which the
     bounds imply. y then has rows of one direction only and cost 0: dual fixing fixes it at
     0. The five "<=" rows become singleton rows and go. (4 + 5 row findings, 1 dual fixing.)
  3. Sub-step on: it runs at the end of the cascade of the same round, before the row rule
     sees the ">=" rows again, and merges each pair into one ranged row. The row rule deletes
     a row only when both sides are implied (bulk::row_gaps computes upper_redundant and
     lower_redundant and uses only their conjunction). The implied lower side stays finite, y
     keeps its locks in both directions, dual fixing cannot fix it. The engine has the same
     rule and leaves it too.
  The CPU engine alone does not meet this: its row rule sees the rows of a fixed column
  before its parallel rows do.

Check of the mechanism (Mac, CPU tool; cpu_engine_*.json)
  input model                                   -> 54169 538 352274 (7 dual findings)
  reduced model of the hybrid, sub-step off     -> unchanged
  reduced model of the hybrid, sub-step on      -> unchanged (54174 539 352284)
  the same with the four implied lower sides set to -infinity
                                                -> 54169 538 352274 (1 dual finding, 5 rows)

How common (sweep.py; the 17 dumps on the Mac, CPU engine alone, so without the device phase)
  Ranged rows in the reduced models: ravan 180, uccase9 402, unitcal_7 2165, wachplan 26,
  none in the other 13. With exactly one side implied by the bounds: 2 rows, both in
  unitcal_7; relaxing them and running the engine again changes nothing. No input has a
  ranged row. So the pattern comes from merges and is rare; on the 240 the hybrid with the
  sub-step has it on this one model (the only one with more nonzeros than before).

Proposed fix (not built; the owner's call)
  A row rule for both engines, in the shared test: of two finite sides of a row, one that the
  bounds imply (within the tolerance of the redundancy test) is set to infinity. It costs no
  pass: the test is already computed for every row that the rule visits. It cannot lose a
  reduction: an implied side gives propagation nothing and stays implied when bounds tighten.
  Not chosen: running the row rule once more before the sub-step in every round. It costs a
  walk over the entries per round on every model and covers this order only.

Files
  rd.py                         reader of the dumps
  sweep.py                      the count on the local dumps
  stored_reports_spr0420.json   reports of the timed pass (sides e2, p0, p)
  cpu_engine_*.json             the four runs of the check
  On the node: $DEPS/results/hybrid/rd21/ (the two reduced dumps and their reports).
