Part 5 of the attack on the triage of the campaign seeds: skewed rows in the campaign.
Engine and oracle: 6cfddea0e (git archive export, release and assertion build of part 1).
Fuzz tool: tools/gprs_fuzz.cpp of this branch. All runs on this machine, one process each.

1. The options (tools/gprs_fuzz.cpp)
   --skew            in every row whose core is a multiple of the core of an earlier row, one
                     core coefficient of a column with small bounds times 1 + k 2^-38, k = 1..4
                     (3.6e-12 to 1.5e-11, 32,768 to 131,072 rounding units), in the model that
                     the presolve gets, not in the base model of the oracle
   --skew-singletons the same, and one more integer column with a coefficient of 2^-7 to
                     2^-14 in each such row, in both models
   --skew-kept       the same as --skew with the coefficient in the earlier row of a pair
   --parallel-skew-units <x>   options_t::parallel_skew_units for every presolve of the run
   GPRS_FUZZ_LIST=1  one line per oracle failure
   Without these options no model changes (the fuzz tool of 6cfddea0e and this one print the
   same on 15 profiles x 2,000 seeds, no option / --singletons / --columns).
   Two restrictions that the first runs forced (campaign v1, 42,000,000 release models, not
   used below): only cases without row and column factors are skewed, and the skewed term is
   at most oracle::solve_tolerance in the units of every row that is parallel to it. Next to a
   row with a factor of 2^20 the skew is 2e-5 in that row's units, beyond the tolerance, and
   the model that the presolve gets is infeasible where the base model is not.

2. The campaigns (campaign/, ../tools/campaign.sh)
   Release: 15 profiles x 700,000 seeds from 20000000000 = 10,500,000 models per run;
   1,628,339 of them with a skewed row, 2,585,547 skewed rows. Assertion: 15 x 260,000 seeds
   from 21000000000 = 3,900,000 models per run; 603,206 with a skewed row, 957,541 rows.
   Six runs per build: the three options with the limit at 64 units and without a limit.
   63,000,000 release and 23,400,000 assertion models; 43,200,000 with each limit.
   In all twelve runs: no assertion, no process that did not finish, 0 failures of the
   structure check, 0 changed of 17,935,670 second presolves of a fixed point, 0 failed side
   points and accepted points (profiles scale_pair and scale_chain, which the options leave).

   Oracle failures, and their triage (below):
                               limit 64                      no limit
     release                   all   engine  generator      all   engine  generator
       --skew                  419      25      394          394      25      369
       --skew-singletons     4,487     188    4,299        4,058     161    3,897
       --skew-kept             342      23      319          327      23      304
     assertion
       --skew                  128       8      120          120       9      111
       --skew-singletons     1,687      76    1,610        1,509      61    1,447
       --skew-kept             105       8       97           99      10       89
   (one failure of each --skew-singletons assertion run is not classified: parallel
   21000057424, too many assignments for the exact solver.)

3. The triage of every failure (../tools/triage.sh, classify.py; triage_summary.txt,
   limits.txt, engine_class_at_64.txt)
   The oracle asks what the base model allows; the model that the presolve got agrees with
   it within 1e-9 in every row and not exactly. Each failing seed is traced on the trace
   build, and the model as the presolve got it and the last stored model are solved in
   rational arithmetic:
     engine     the result is wrong for the model that the presolve got, read exactly:
                infeasible reported for a model with a point (wrong_infeasible), a higher
                optimum (lost), or a result that is neither that of the model nor that of the
                base model (relaxed: the model, read exactly, is infeasible or has a higher
                optimum, and the result is a third value)
     generator  the result is that of the model read exactly, and the skew made the model
                another one than the base model: two equations skewed against each other
                meet in one point; next to an integer column a row that is 1e-11 off
                excludes a value. More than half of them are "presolve returned infeasible"
                for a model that is infeasible by 1e-11 and has the base optimum within 1e-9.
     oracle     none.
   Whether the generator class is the engine's as well is the owner's decision: rules.hpp (a)
   says infeasible means beyond the feasibility tolerance, and these models are inside it.

   The engine class at the limit of 64, 328 results in 43,200,000 models
   (engine_class_at_64.txt), by the step after which the stored model first has another
   exact outcome:
     204  infeasible reported, first step the doubleton equations
      32  optimum lost, first step the doubleton equations (1 more: the row rules)
      91  a third value (59 first step row rules, 14 doubleton, 12 singleton columns, 5 row
          tightening, 1 a point)
   82 of them have the default options (variants 0, 1, 2), all with --skew-singletons; with
   --skew and --skew-kept every one has variant 3, 4, 5 or 8.
   The mechanism of the 236 (seed_20000361780_exact_trace.txt, seed_20000211590_trace.txt,
   ../part3): the substitution of an alias into the skewed row leaves the skew as a
   coefficient of 1e-11 where the base model cancels, and a side that is one rounding off
   (1e-16). Bound propagation, a forcing row or a singleton row reads the quotient of the
   two, 1e-5, as a bound of an integer column, where a bound allows for 1e-6.
   No failure at the limit of 64 has the parallel rows as its first wrong step.

4. The limit against no limit, same seeds (limits.txt)
                             fail only with the limit      fail only without it
                             all   engine class            all   engine class
     release --skew           25      0                      0      0
     release --skew-singl.   437     31                      8      1
     release --skew-kept      16      0                      1      0
     assertion --skew          9      0                      1      1
     assertion --skew-singl. 179     15                      1      0
     assertion --skew-kept     8      0                      2      2
   Without the limit four results are wrong that are right with it (first wrong step the
   parallel rows: a kept row that is the skewed one, larger by the skew, takes a side or is
   closed; seed_20000017657_without_limit_exact_trace.txt). They are merges.
   WITH the limit 46 results are wrong that pass without it, all with --skew-singletons: the
   limit refuses the subtraction of the equation, the equation is then substituted by the
   doubleton rule, and that leaves the skew as a coefficient next to a rounded side
   (regression_of_the_subtraction_limit.txt; section 5 for the 31 of the release run). models/reg1.txt is one of them reduced to two
   rows: fa8430e24, ff6af6000 and d11c511b2 return the optimum -1, 6cfddea0e returns 4
   ("the reduced optimum is 4., the base optimum -1.", default options), 6cfddea0e without
   the limit returns -1. The model of the triage's own test of the subtraction limit
   (models/sub_skew_of_the_triage.txt) is the other way round: lost on the three earlier
   engines, kept by 6cfddea0e. Under these options the limit of the subtraction (de07247da)
   costs 46 right results in 14,400,000 models and saves none; the limit of the merge
   (3b535f870) saves 4 in 43,200,000 and costs none.
   What the limit refuses under these options: release --skew 1,808,972 findings of the
   parallel rows against 1,834,067 without it (-25,095); --skew-singletons 1,695,686 against
   1,728,663 and 1,903 results with a subtraction against 8,573; --skew-kept 1,809,183
   against 1,833,721. The two guards are reached.

5. The two wrong engines of the limit under these options (../tools/knob_mutants.sh,
   wrong_engines_of_the_limit.txt): each built with the release flags, linked with the fuzz
   tool of this branch and the oracle of 6cfddea0e, and run on the 10,500,000 release seeds
   of each option with the default limit. The engine itself fails under these options, so a
   verdict is a seed that fails with the wrong engine and passes with the engine.
   ps_takes_skewed (the merge takes sides from a skewed row):
     --skew             405 failures (engine 419): 0 only with the wrong engine, 14 only
                        with the engine
     --skew-singletons  4,491 (4,487): 4 only with the wrong engine, 0 only with the engine
     --skew-kept        335 (342): 1 only with the wrong engine, 8 only with the engine
     It has a verdict on 5 seeds of 31,500,000 models. One of them is a wrong result in exact
     arithmetic (parallel_equations 20000017657, --skew-singletons: infeasible reported for a
     model with the optimum 11); the other four are of the generator class (dense
     20000447248, huge_parallel 20000217526, parallel_equations 20000158044, default
     20000514400, classified on the engine without a limit). 22 seeds fail with the engine
     and pass with the wrong engine, all of the generator class.
     (The 437 seeds of --skew-singletons that fail only with the limit all fail with this
     wrong engine too: they are the subtraction's.)
   ps_subtracts_skewed (the equation is subtracted from a skewed core):
     --skew             408 (419): 0 only with the wrong engine, 11 only with the engine
     --skew-singletons  4,054 (4,487): 4 only with the wrong engine (all of the generator
                        class), 437 only with the engine, 31 of them of the engine class
     --skew-kept        334 (342): 0 only with the wrong engine, 8 only with the engine
     It has no verdict of the engine class: no result of it is wrong in exact arithmetic
     where the engine is right, and 31 results of the engine are wrong where it is right.
     Under these options the wrong engine is the better one. A base model without the skew
     cannot judge the subtraction of a skewed core anyway: the subtraction drops what the
     cores differ by, which is what the base model lacks, so the result agrees with the base
     model; the loss that the limit was made for needs a side that lies within the skew of
     a value of the singleton column (the triage's test model), which this generator, whose
     sides are integers, does not draw.
   Not done: the 505 tests against the two wrong engines (the triage has them: 7 and 2
   tests fail); the assertion build of the two; a trace build of each wrong engine for the
   classification of its own failures (the classes above are those of the engine without
   a limit on the same seeds).

6. The state without the subtraction limit, d11c511b2 (3b535f870 and the oracle; its engine
   is ps_subtracts_skewed): state_without_the_subtraction_limit.txt.
