ON THE PROJECT BRANCH (added with the integration, branch stage1c-m2-triage on 897d43eb0)

What was taken of the two works. Of the triage (branch stage1-extreme-seeds): 3b535f870, the
skew limit of a merge of two parallel rows, and d11c511b2, the three allowances of the oracle.
NOT taken: de07247da, the same limit for the subtraction of an equation. This attack showed
that it loses an optimum that the engine before keeps (part5/models/reg1.txt). Of this attack:
the skew options of tools/gprs_fuzz.cpp, the summary line of tools/run_campaign.sh, and this
directory.

How to read the notes below. They are the record of the attack as it was run, on the engine
of 6cfddea0e, which has both limits. They are not rewritten. On the project branch:
- "the engine", "6cfddea0e" and "with the limit" in the notes mean the engine with both
  limits. The engine of the project branch has the limit of the merge only. In the notes that
  state is called "d11c511b2", "the state without the subtraction limit" and, in the tables of
  wrong engines, "ps_subtracts_skewed" (the wrong engine that takes the subtraction limit off
  is the engine of this branch, as far as the parallel rows go).
- "--parallel-skew-units inf" and "without a limit" in the notes take both limits off. On
  this branch inf takes the limit of the merge off; the subtraction never reads it.
- Counts of the notes that hold for this branch's parallel rows: the lines ps_subtracts_skewed
  of part5/wrong_engines_of_the_limit.txt (release build, 10,500,000 models per option, limit
  at 64: 408, 4,054 and 334 oracle failures). There is no such run in the assertion build.
  The integration reran the three options on the merged engine, limit at 64 and off, on the
  same seeds: ../integrate_triage/part5/skew/table.txt (409, 4,064 and 335 at 64; every
  failure of ps_subtracts_skewed fails there too, 12 seeds more; exact triage of all of them).

Notes that rest on the subtraction limit, kept as the record of why it is not taken:
  part5/regression_of_the_subtraction_limit.txt   the 46 results that the limit turns wrong
  part5/README.txt, sections 4 to 6                the same, and the two wrong engines
  part5/limits.txt, part5/triage_summary.txt, part5/engine_class_at_64.txt, part5/campaign/
                                                   runs at 64 units have both limits
  part5/state_without_the_subtraction_limit.txt   the state that this branch integrates
  part2/README.txt 2 (c), part2/count/counts.txt   the columns sub_skew_stop and "subtractions
                                                   stopped" count a test this branch lacks
  part1/failing_first.txt, part1/build_and_tests.txt   505 tests: with the test
                                                   near_skewed_core_is_not_subtracted of
                                                   de07247da, which this branch does not have
  part4/wrong_engines_old_new_oracle.txt, part4/wrong_engines_comparison.txt   117 engines,
                                                   ps_subtracts_skewed among them
  VERDICT.txt                                      the verdict on all four commits

Tools that rested on the subtraction limit, adapted (tools/):
  patch_count.py    patches the subtraction with or without the limit; on this branch
                    sub_skew_stop stays 0. It also takes the report call of the merged
                    gprs_presolve.cpp. Applied to this tree and to the attack's tree, built
                    and run on this tree by the integration.
  knob_mutants.sh, knob_sets.sh   the wrong engines come from ENGINES (default
                    ps_takes_skewed): check/make_mutants.py of this branch has no
                    ps_subtracts_skewed. Not run by the integration.
Tools not adapted: the other scripts hold the paths of the attack's scratch directory and name
the commits they ran; they are the record of how each figure was made. mk.sh, hook_patch.py
and attack_trace.cpp build against this tree as they are (-DHAS_SKEW_OPTION
-DHAS_UNEQUAL_OPTION -DHAS_SKEW_KNOB); the trace tool has no flag for --probing or --switches.
d11c.sh and state_d11c.sh describe the state without the subtraction limit and need no change.

The models on the engine of this branch (trace build of the tree with assertions, default
options, the model as its own base model; run by the integration, and again with the release
build and the assertion build of both engines: ../integrate_triage/part4/stored_models.txt):
  part2  lost_model, lost_head_model: optimum kept (3b535f870).
         a_side60: LOST, "the reduced optimum is -402653183., the base optimum -402653184."
         (a pair below the limit; open). a_side0, a_side4: kept. a_side64, a_side68,
         a_side3000: the pair is left, kept.
         a_sub60, a_sub68: the equation is subtracted (the skew is not read) and t <= 199,
         where the model allows t = 200 (rationals); with the parallel rows off the doubleton
         substitution gives the same bound. Open. a_sub0: t <= 199 is right there.
  part3  probe2: optimum kept (lost on 97e798e44 and ff6af6000 by the parallel rows). probe1:
         kept. two_stage_b and decimal_c: LOST, "the reduced optimum is 0., the base optimum
         -3." (the substitution; open). skew_seed_9000001738: passes with default options
         (the campaign seed has variant 8).
  part5  reg1: optimum kept (the model that de07247da loses). sub_skew_of_the_triage: LOST,
         "the reduced optimum is -199.057, the base optimum -200.057" (the model that only
         de07247da keeps). The two losses are mirror images; the owner chose this one.
         skew_singletons_seed_20000211590: kept (lost with the subtraction limit).
         skew_singletons_seed_20000017657: kept (lost without the limit of the merge).
         skew_singletons_seed_20000361780: LOST, infeasible reported for a model with a point
         (the substitution; open, with and without either limit).

----------------------------------------------------------------------------------------------
The README of the attack, as written:

Attack on the triage of the campaign seeds (commit 6cfddea0e, branch stage1-extreme-seeds).
Branch of this work: review-stage1-extreme-seeds, on 6cfddea0e. Everything was run on this
machine (macOS, Apple clang, no CMake), from git archive exports of the engines; nothing on a
node. The engine and the oracle are not changed. Changed: tools/gprs_fuzz.cpp (the options
--skew, --skew-singletons, --skew-kept, --parallel-skew-units and GPRS_FUZZ_LIST) and
tools/run_campaign.sh (one more summary line).

VERDICT.txt  the verdict and the findings in short
part1/  clean build, 505 tests in both builds, the 22 seeds in both builds, the new tests
        failing against the parallel rows of the start commit, identity with the start
        commit on the 257 local dumps
part2/  the lost optimum redone in rational arithmetic; two models that lose an optimum with
        a skew below the limit; what the limit refuses at 0, 64, 4000 units and without one
part3/  other paths to a lost optimum without the parallel rows: four models, three arguments
part4/  the three allowances of the oracle: the rule on the seeds, wrong engines just outside,
        what the allowances reach, the wrong engines of make_mutants.py with the old and the
        new oracle, the candidate repair in the engine counted on the dumps
part5/  the skew options of gprs_fuzz, the campaigns with them at 64 units and without a
        limit, the triage of every failure in exact arithmetic, the two wrong engines of the
        limit under these options
tools/  the scripts and the trace tool of this work (none of the triage's)

Each part has a README.txt with the figures, the instance set of each and what was not done.

Not done in this work: nothing on a node and no campaign of the size of the node's; no CMake
build, no device code, no adapter; no engine repair and no new test in the test suite (the
models that fail are files under part2/, part3/ and part5/); no comparison of postsolve
hashes on the dumps; no solve of a dump; no timing; the register and HISTORY are not edited.
