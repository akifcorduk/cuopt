# The measuring tools of the numerical repair

The repair of the numerical defects of the Stage 1 engine is designed in
`design_summaries/gpu_mip_presolve/numeric_defects/` (CATALOGUE.md, design/REPAIR_DESIGN.md).
This directory holds what every milestone of it is measured with: an exact judge of presolve
results, the catalogue of models, and a generator of models of the class.
Everything runs on one machine with Python 3 (standard library only) and the tool
`gprs_numeric` (tools/gprs_numeric.cpp), which `build_host_local.sh` and CMake build.

| File | What |
|---|---|
| `exact.py` | Exact rational arithmetic for small MIPs: an LP by the simplex method with Bland's rule, branch and bound over it, readings of a model within a tolerance, violations of a point, the model file formats. |
| `judge.py` | The judge: a model through the engine in several option sets, each result judged in rationals. Commands `catalogue`, `model`, `compare`. |
| `catalogue.py` | The models: `models/catalogue/` (the 83 of the catalogue) and `models/critics/` (46 that the critics of the design built). |
| `campaign.py` | Random models of the planted class through the engine and the judge, with the knobs k1 to k8 of the design; totals as a table. Commands `run`, `total`, `show`. |
| `unit_tests.py` | Writes the unit tests of the models (`tests/test_numeric_catalogue.cpp`, `_critics.cpp`, `_seeds.cpp`) from the model files and its table of tests, and checks the table against the engine. |
| `judge_selftest.py` | The judge on planted results whose verdict is known by hand (no engine): `python3 tools/numeric/judge_selftest.py`, exit 1 when a verdict differs. Run it after a change of `judge.py` or `exact.py`. |
| `../gprs_numeric.cpp` | The driver: runs the engine on models that the judge sends, postsolves and crushes points, prints the model and the options of a campaign seed. |

Below, `B` is a build directory of `build_host_local.sh` (`$GPRS_BUILD_DIR/release` or
`/assert`).

## What the judge says

For a model it computes, in rationals on the doubles that the engine gets: the status and the
optimum (`exact`), the same with every side and bound moved outward by 1e-6 (`relaxed`) and
with inequalities and continuous bounds moved inward (`tightened`). For each result of the
engine: the exact optimum of the reduced model (its offset is the pair of the result), test
points of the reduced model postsolved by the engine with their largest row and bound
violation in the model, and points of the model crushed.

- `exact`: the status fits, the reduced optimum is the exact one within 1e-9, the postsolved
  optimal point of the reduced model has that objective in the model within 1e-9, no test
  point is off by more than 1e-6.
- `tol`: not exact, no point off by more than 1e-6, and the engine's postsolved optimal point
  is optimal in a reading of the model within 1e-6 that keeps that point.
- `WRONG`: neither. "infeasible" is right only when the model relaxed by 1e-6 has no point
  (rules.hpp (a)).

Two things the verdicts do not say, both found by the review of milestone S0:

- The objective of the postsolved optimal point is part of `exact` since that review. The
  judge of the design round did not read it: a reduced model with the right optimum and a
  postsolved point that is not optimal was `exact` (the wrong engine `obj_fix_bound` of
  `check/make_mutants.py`, which takes the offset of a fixed column at its lower bound, turned
  18 results of the catalogue from WRONG to exact, A1 in every option set). The addition
  changes no verdict of the stored tables: the catalogue at the tip and at 897d43eb0, the
  models of the critics and the 120,000 planted models give the same files byte for byte.
- `tol` judges the point, not the value: a reduced optimum that is off by any amount next to
  a postsolved point that is right is `tol`, not `WRONG` (an offset without its low part, for
  one). It shows as `exact` -> `tol` in `judge.py compare`, in the notes of crushed points, in
  the unit tests (`expect_reduced_optimum`) and in the oracle of the campaign. A rule that
  called it wrong would also call wrong five results of seed 11 of the planted models whose
  undo rounds a column through an alias of scale 1e8 to 1e10 (an equation with the
  coefficients 1e6 or 1e4 and 1e-4).

The option sets of a model: `default`, `primal` (primal-only mode), `off_<family>` for each of
the eight families that are built, and the model's own sets (O lines of its file).

## One model

```
python3 tools/numeric/judge.py model B/gprs_numeric tools/numeric/models/catalogue/A1_two_stage_b.txt
python3 tools/numeric/judge.py model B/gprs_numeric my_model.txt --sets default,primal
python3 tools/numeric/judge.py model B/gprs_numeric my_model.txt --own "O seed variant 403349198"
python3 tools/numeric/judge.py model B/gprs_numeric my_model.txt --flags "--offset-low dropped"
```

A model file (format `tagged`, the default):

```
# id: B2 1e4 x >= 20000.004
# class: B2
M <name> <columns> <rows> [<offset>]
C <lower> <upper> <integer 0|1> <cost>        one per column
R <lower> <upper> <n> (<column> <value>) * n  one per row
O <set name> variant <seed>                   the options of gprs_fuzz for a seed
O <set name> switches <seed>                  the same with the choices of --switches, drawn
                                              from the first 17 values of the table
O <set name> switches@<n> <seed>              the same, drawn from the first n values
O <set name> only <family>[,<family>]         those families alone
O <set name> off <family>[,<family>]          every family but those
O <set name> flags <flag> ...                 the defaults with flags of option_flags.hpp
P <values of the columns>                     a point of the model to crush
```

Numbers are decimal or hex floats or `inf`; each is the double that `strtod` reads.
`--format rows` and `--format cols` read the two older file formats of the attacks
(`exact.load_rows_first`, `exact.load_cols_first`). `--flags` adds flags of
`tools/option_flags.hpp` (and `--primal-only`) to every set: a switch of the repair in its
other position.

The model of a campaign seed, and the same with its options as C++ for a unit test:

```
B/gprs_numeric gen x open_ends 403349198            # M/C/R lines; add --singletons, --columns, --probing
B/gprs_numeric code open_ends 403349198 --switches  # the case `c` and `options`
```

## The catalogue

```
python3 tools/numeric/judge.py catalogue B/gprs_numeric out/catalogue            # 83 models, 873 results
python3 tools/numeric/judge.py catalogue B/gprs_numeric out/critics --critics    # 46 models, 462 results
python3 tools/numeric/judge.py compare results/numeric/s0/catalogue/tip.tsv out/catalogue.tsv
python3 tools/numeric/catalogue.py seeds B/gprs_numeric                          # the stored seed models are the generator's
```

`catalogue` writes `<prefix>.txt` (the table with the reasons), `<prefix>.tsv` (one line per
result: what `compare` reads) and `<prefix>.json` (everything, with the points). It takes
about two seconds. `compare` prints every result that differs in status, verdict, reduced
model, violations, structure check or notes, and exits with 1 when there is one.

The tables of a milestone are stored under `results/numeric/<milestone>/`; a milestone
compares its table with that of the milestone before and explains every line that differs.

The models of campaign seeds are stored as files, so that a change of the generator of
`tests/oracle.cpp` does not change the catalogue.

## A campaign of planted models

```
python3 tools/numeric/campaign.py run B/gprs_numeric 11 10000 out/planted              # seed 11, 10,000 models, defaults
python3 tools/numeric/campaign.py run B/gprs_numeric 11 10000 out/all --sets all       # and with each family off in turn
python3 tools/numeric/campaign.py run B/gprs_numeric 41 20000 out/knobs --knobs k1,k3=0.2
python3 tools/numeric/campaign.py run B/gprs_numeric 11 10000 out/x --flags "--offset-low dropped"
python3 tools/numeric/campaign.py run B/gprs_numeric 11 10000 out/y --flags "--implied-band rounding"
python3 tools/numeric/campaign.py total out/planted                                    # the seeds of a directory, summed
python3 tools/numeric/campaign.py compare out/y out/planted                            # verdicts of two runs, model by model
python3 tools/numeric/campaign.py show 11 6069                                         # one model as a model file
```

`run` draws small models of the class of the defects (tolerance-size offsets next to
coefficients of unequal size, integer columns, doubleton equations, singleton rows) and judges
every result. It writes `seed_<seed>.json` (the totals), `seed_<seed>.wrong.tsv` (one line per
wrong result: index, set, kinds, status, worst violations, what was planted) and
`seed_<seed>.verdicts.txt` (one letter per model and set), so that a later engine can be
compared model by model: no model that was right may turn wrong. 10,000 models take about
eight seconds in one process.

Without a knob the generator is that of the validity critique of the design, draw by draw:
seed 11 gives its 10,000 models, and the 100,000 models of the seeds 11, 12 (10,000 each) and
21 to 24 (20,000 each) are the baseline of every milestone (`results/numeric/s0/planted`).
A knob plants one more structure into a model with a probability (0.5 when only its name is
given), from a random stream of its own, so the other models stay what they are:

| Knob | What it plants |
|---|---|
| k1 | A singleton or a propagation row with \|a\| from 1e-7 to 1e7 and a side at an integer value plus d, where d or \|a\| d is 0.1 to 3 feasibility tolerances. |
| k2 | A singleton or a redundant row with \|a\| up to 1e6 on a column that an alias then takes to an integer or a continuous root (scale 1e-3 to 1e7, offset up to 1e8), or that heads a chain of free singleton columns. |
| k3 | Coefficients that cancel through doubleton equations and a third row up to k rounding units, k from 0 to 4096, in one and in two stages, in one and in two batches, binary and decimal. |
| k4 | Several takers on one row: crossing sides and an integer alias; a parallel pair and a probing gap; a rounded side and a drifting scale. |
| k5 | Sides, offsets and fixed terms from 1e8 to 1e12. |
| k6 | A row that is parallel to an earlier row within 1e-9 and no multiple of it (one coefficient times 1 + k 2^-38, the skew of `gprs_fuzz --skew`). |
| k7 | Gaps spread over several rows, a bound from a row with a small coefficient, a contradiction inside an alias tree. |
| k8 | Bounds of 1e19 to 1e22 with costs: two terms that cancel in the objective, and a bound from a row that holds the huge term. |

k8 plants the class C1 (a bound from a row with a huge term). It does not plant a model whose
verdict depends on the low part of the offset (class C2): 3,000 models with k8 alone give the
same verdicts with `--flags "--offset-low dropped"`. The low part is watched by the unit tests
(`tests/test_numeric_offset.cpp`, the C2 seeds) and by `gprs_fuzz` on the huge profiles.
The label of a k3 model gives its units in 2^-52 of the coefficient (two rounding units), as
it was drawn: with a factor that is no power of two the coefficients cancel to within a third
of a unit of that (units_1 with the factor 3 leaves 4/3).

`compare` reads the verdict files of the seeds that two directories both hold and prints how
many results go from one letter to another and every result that is right (`e`, `t`) in the
first and wrong (`W`) in the second: the gate "no model that was right turns wrong" of a
milestone, against the stored baseline or against the same binary with a switch in its other
position.

The driver prints the counters of the repair per result in two lines, and the totals hold
both in one form (below): `NS`, the counters of `numeric_stats_t` (milestone M1), and `GC`,
the guards by name (what a guard of a milestone refused; `band_refused` of milestone M3 is a
free singleton column that the band of rounding leaves and the tolerance share took). A gate
of a milestone asks that its guards fire at least 100 times and that the knobs it names fire
them.

The default of `implied_band` is held at `tolerance_share`, the engine before the switch,
until milestone M2 is merged and the gates G3 and G4 of the band are rerun
(`include/gprs/presolve.hpp`, `options_t::implied_band`; results/numeric/m1m3_hold). The
position of the repair, `rounding`, is `--flags "--implied-band rounding"` here,
`--implied-band rounding` for the tools of `tools/option_flags.hpp`, `--pin
implied_band_rounding` for `gprs_fuzz` (a value of `pinned_only_values`,
`tools/switch_values.hpp`; `--switches` never draws the band) and `--set implied_band=0` for
`gprs_ident`. `band_refused` counts in that position only: at the defaults it is 0. The value
`implied_band_tolerance_share`, which stored commands of the milestones M3 and M1+M3 pin
(results/numeric/m3, m3_review, m1m3), is no value any more: what it set is the default.

The totals name, per knob, the models it was planted in and their verdicts. The kinds of a
wrong result are in the head of `campaign.py`; `point_off` (a postsolved point off by more
than 1e-6) and `verdict_hard` ("infeasible" for a model that has a point with every row
within 1e-6 and every bound exact) are the two that the design counts.

The counters of the repair (`numeric_stats_t`, include/gprs/rules.hpp) say how often a switch
of the repair, in its new position, did something that the engine before does not do: the
guards of a milestone. The driver prints them per result (`NS` lines), `judge.py` keeps them
in the `.json` of a table, and the totals of `campaign.py` end with their sums and the results
in which each is not zero, in all and per knob. `gprs_presolve` reports them as `"numeric"`,
`gprs_fuzz` in its line `numeric`. Since milestone M1: `row_unit_bounds` and `rows_kept`
(singleton_rounding), `crossings_row`, `crossings_propagation` and `crossings_explicit`
(column_crossing), `rest_sums` (rest_error). Knob k1 fires the first five, k8 the last.
Since the merge of M1 and M3 the totals of `campaign.py` hold the guards of the `GC` line in
the same form: `"guards"` is, per counter of either line, the pair (results in which it is
not zero, sum), `"guards_by_set"` the sums per option set, and a knob counts the results of
its models in which a counter is not zero. `band_refused` is a counter of the column rules
(`column_count::band_refused`), which `gprs_presolve` reports under `"column_counts"` and
`gprs_fuzz` in its line `guards`; knob k2 fires it. `campaign.py total` still reads the totals
that the campaign of M3 wrote (the sum under `"guards"`, the results under
`"guard_results"`); their count of a guard per knob is its sum, not the results with one, and
is printed as `<guard> fired <n>` where the totals of today print `<guard> in <n>`.
An infeasible reduced model whose reading relaxed by 1e-6 the exact solver does not decide is
in the tally as `probe_<outcome>` (`handed_probe_not_solved` in the totals that the campaign
of M3 wrote); `total` prints one line `handed_probe_not_solved` for both. Until the check of
the default hold (results/numeric/m1m3_hold_review) it printed the name of M3 alone, so the
stored tables of results/numeric/m1m3 and m1m3_hold lack that line (the base has one such
result on seed 321).

## Models as unit tests

Every model of the catalogue and the named models of the critics are unit tests, one per
model and option set, with the names of the design (`numeric_A1_two_stage_b`,
`numeric_B2_int_singleton_1e4`, ...). A test states the exact outcome of its model and checks
it and the result of the engine with an exact solver of its own
(`tests/test_numeric_support.hpp`: the judge of this directory in C++, without the witness
reading), so the value in the test is computed twice, by `exact.py` and by the test.

```
python3 tools/numeric/unit_tests.py B/gprs_numeric                    # the table against the engine
python3 tools/numeric/unit_tests.py B/gprs_numeric --write            # writes the three test files
python3 tools/numeric/unit_tests.py B/gprs_numeric --table out.tsv    # one line per test: what the engine does today
B/gprs_tests numeric_                                                 # the tests; a pending one with what fails
```

A test whose defect is not repaired yet is pending (`GPRS_PENDING_TEST(name, milestone, id)`,
tests/harness.hpp): it is compiled and run in every test run and is expected to fail. The run
prints `pending <name> (<milestone>): fails as expected` and does not count it. In a run that
names tests the reports of its checks are printed under its line: the value that is wrong
today. The last lines count the pending tests per milestone and in all. A pending test fails
the run when it cannot stand for its defect:

- it passes (`pending test passes: enable it`);
- it fails at a requirement and not at a check (`pending test fails at a requirement, not at
  its defect`): `GPRS_REQUIRE` and the stated outcome of the model (`expect_exact`) are what a
  test presupposes, the other `expect_*` checks are what it tests;
- its milestone is none of `M1` to `M7` or `M1b` (`pending test names no milestone of the
  repair`).

A test states the exact optimum only where the repair of its defect gives it. Where a reading
within the tolerance has another optimum and the repaired engine returns that one, the test
asks for the points and not for the optimum (B4 band_chain: exact -1, with the band of the
implied-bound test at the rounding of the bound -2 with the row 1.5e-7 off, which is within the
tolerance).

The table is in `unit_tests.py`: `EXPLICIT` and `CRITICS` (the tests that the design names,
with their checks), and `PENDING` (test name to milestone and catalogue id). The script judges
every test with `judge.py` and stops when the table and the engine disagree. A milestone that
repairs a defect takes its tests out of `PENDING` and writes the files again; a test that then
still fails, or a pending one that passes, stops the script with its name. The files as they
are committed have passed the clang-format hook of the repository, so a file that the script
has just written differs from the committed one in its line breaks until it is committed.

A seed's options in a written test are every field of `options_t` that differs from the
default (`gprs_numeric code` and `options`): an option that a later milestone adds has to be
added to `options_code` of `tools/gprs_numeric.cpp`. The option sets `variant` and `switches`
of a model file are drawn by `tools/gprs_fuzz.cpp` and `tools/switch_values.hpp` when the judge
runs, so they follow those files; the written tests do not. `switches` draws from the first 17
values of the table, which the seeds of the stored campaigns drew from: the table is append-only
and a seed keeps what it drew of the values that existed when it ran. For a seed of a campaign
of the longer table write `switches@<n>` in the model file and `--table <n>` for
`gprs_numeric code`.

Hand-written, in `tests/test_numeric_more.cpp`: the two models of `huge_knob` (C2), the undo of
an integer forcing column at a residue side (D2), the scan of 200 offsets of S4, and the model
that the review of S0 found (`models/tests/B2_singleton_row_bound_3e19.txt`: the integer bound
of a singleton row at 3e19 is moved outward by three doubles, and the optimum -10 comes back
as -36874 with `singleton_rounding` at `column`; repaired by M1), and its mirror from the
review of M1 (`models/tests/B2_singleton_row_lower_bound_3e19.txt`: the same with a lower
bound, which the tests of the kept row did not read).
`models/tests/B10_minimal_row_factor_1e9.txt` is the minimal model of campaign seed
7000069906455 with its row factor at 1e9 (two tests of the table, pending for M2).
Hand-written as well, in `tests/test_numeric_band.cpp`: the two models that the review of
milestone M3 found, where the band of rounding of the implied-bound test is still beyond the
tolerance (`models/tests/B4_band_chain_2p26.txt`: eight rounding units of a bound of 2^26
times a growth of 512, a column 3.05e-5 beyond its bound; and
`models/tests/UB1_band_chain_behind_an_alias.txt`: bounds of size 1, a growth of 512 and an
alias of scale 2^23 behind it, 3.8e-6). Both are wrong in either position of `implied_band`
and in the engine before the option; their tests are pending with the milestone that the
review proposes (M4), which the design does not name. The third model of that review,
`models/tests/A4_skew_columns_7701400149608.txt`, is the model of a seed of
`gprs_fuzz --skew --columns` on which the band of rounding loses the optimum -16/3 (a residue
row of class A4 that a free singleton column no longer takes away; pending for M2, with a
sibling that passes at the tolerance share).
Three of the tests that milestone M3 wrote as pending for another milestone pass since M1 and
M3 are merged and are enabled: `numeric_A5_skew_huge_equations_4300500178824`,
`numeric_A5_skew_open_ends_4300500047988` (written for M2) and
`numeric_B2_after_zero_cost_singleton` (written for M1). With the band of rounding the first
two pass through `column_crossing` at `row_judges`, the third through `singleton_rounding` at
`row`; at the tolerance share all three pass whatever the switches of M1 are, as in the engine
before the repair (results/numeric/m1m3_hold/tests/three_tests.txt). The A5 residue row is
still written: with the band of rounding the first model is wrong with the row rules or bound
propagation off, where the engine before the two milestones is right (two pending tests for
M2, `..._off_row_rules` and `..._off_propagation`, each with a sibling that passes at the
tolerance share; results/numeric/m1m3).
`models/tests/A5_skew_huge_parallel_9200500011310.txt` is the one seed of gate G4 of the merge
whose result is wrong for the model that the presolve got and right in the engine before:
the same residue row, on which M3 alone reports "infeasible" and the merged engine, with
`column_crossing` at `row_judges`, returns the optimum -605 for -608 (pending for M2, with a
sibling that passes at the tolerance share).

The tests of the band while its default is held (results/numeric/m1m3_hold). A test whose
subject is the band of rounding sets it (`--implied-band rounding` in the table, a line
`options.implied_band` in the written test, `with_rounding()` in `tests/test_numeric_band.cpp`),
and keeps the name it had while rounding was the default: the five tests of the models of
milestone M3 (`numeric_B4_band_chain`, `numeric_UB1_band_times_alias_scale`,
`numeric_BCH6_band_chain_of_six`, `numeric_XL1_band_after_singleton`, `numeric_band_bound`),
which pass; the three above; and the pending tests of what the band of rounding uncovers
(`numeric_A4_skew_columns_7701400149608`, `numeric_A5_skew_huge_parallel_9200500011310`, the
two option sets of `numeric_A5_skew_huge_equations_4300500178824` for M2,
`numeric_strengthened_planted_22_5039` for M4, `numeric_VS1_planted_11_7124` for M5). The
pending ones of M2 are what M2 has to close before the default moves. A test with the suffix
`_tolerance_share` sets that position, also while it is the default (`pinned_band` of
`unit_tests.py`), so no test of the band changes its meaning when the default moves. At the
default options the five models of M3 are open again: `numeric_<model>_default` is pending for
M3 and passes when the default is rounding, which is the sign to enable it.

Hand-written, in `tests/test_numeric_crossing_residue.cpp`, from the check of the hold
(results/numeric/m1m3_hold_review): two models of `gprs_fuzz` seeds on which the engine loses
an optimum at its default options, the band at the tolerance share
(`models/tests/A5_skew_dense_5500800142434.txt`, `--skew --columns`: 5/3 for 4/3;
`models/tests/A5_skew_huge_equations_5500500189686.txt`, `--skew-singletons`: 14 for 10). The
engine before the repair reports "infeasible" for both, which is wrong as well. It is the
residue row of class A5 with `column_crossing` at `row_judges` on it, as in
`A5_skew_huge_parallel_9200500011310`, without the band of rounding: bound propagation rounds
the lower bound of the integer column up in the units of the column, and the crossing with the
bound from the other side, which is no verdict in the units of the row, leaves the column at
that bound. Four pending tests for M2: each model at the default options and with
`column_crossing` at `column_tolerance`. The flags of `tools/option_flags.hpp` for the five
switches of the repair have a test of their own,
`switch_flags_of_the_repair_set_the_position_they_name` (`tests/test_oracle_switch_table.cpp`):
no test read the parser before, and one that took `--implied-band rounding` and set nothing
passed every test.
`tests/test_numeric_offset.cpp` has the offset pair (C2) writer by writer, and
`tests/test_numeric_exact.cpp` the exact arithmetic itself.
