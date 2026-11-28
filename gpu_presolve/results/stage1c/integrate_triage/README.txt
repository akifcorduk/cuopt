The accepted part of the seed triage on the project branch: runs of the integration.
Branch stage1c-m2-triage on 897d43eb0 (feat/gpu-presolve). Everything here was run on this
machine (macOS, Apple clang, no CMake), with own builds from clean exports (git archive) of
  base   897d43eb0, the engine of the project branch (switches of the singleton-column rules,
         simple probing, repaired parallel rows), 558 tests
  head   dad2f664e, the integrated engine: base with the skew limit of a merge of two parallel
         rows (3b535f870), the three oracle allowances (d11c511b2) and the skew options of
         tools/gprs_fuzz.cpp, 567 tests. The later commits of the branch add result files only.
Nothing ran on a node, with a solver, or through CMake. At most 3 processes at a time.

What was taken and what was left out: ../attack_extreme_seeds/README.txt (top) and
../triage_extreme_seeds/README.txt.

part2/  567 tests in both builds; all 160 wrong engines of check/make_mutants.py apply; the 33
        whose text lies in src/rules_parallel_rows.cpp through the tests in both builds, all
        caught (ps_takes_skewed by 7 tests); the fuzz tool without a skew option prints what
        the tool before printed; the copies of the campaign's tables in tools/gprs_ident.cpp.
part3/  identity of head and base: the 240 benchmark dumps and the 17 local dumps, default and
        primal-only, both builds, every field of tools/compare_runs.py: 0 differ. Random
        models, tools/gprs_ident.cpp: 4,200,000 per build, limit at 64 and off: 0 of 4,200
        chunk hashes differ.
part4/  the 22 seeds of the triage, the 18 of the first node campaign and the 11 of the second
        on both engines and both builds: head passes 102 of 102 runs. Which seeds still draw
        their model. The stored models of the triage and of the attack on both engines.
part5/  campaign/  head, --switches: release 60,000,120 and assertion 30,000,060 models over no
                   profile option, --singletons, --columns, --probing, and 30,000,060 and
                   15,000,030 more over --probing --columns and --probing --singletons: no
                   oracle failure, no structure failure, no second presolve that changes a
                   fixed point, no failed side point or accepted point, every process finished.
        skew/      head, 10,500,000 release models with each of --skew, --skew-singletons,
                   --skew-kept, limit at 64 and off, on the attack's seeds, next to the
                   attack's counts, with the exact triage of every failure at 64.
        counts.txt what the limit stops: nothing on the 257 dump files (at 64 and at 0) and
                   nothing on 12,000,000 random models as generated (at 64).
        merge_seeds.txt  two seeds of the merge of milestone M2: 82001192258 passes on head
                   (the offset allowance); 163040003575 fails on base and on head alike.
part6/  sizes on the 240 local dumps against the HiGHS reference m2_a: those of base.
tools/  the scripts of these runs. They hold the paths of the scratch directory of the work.

Wrong results that base has and head does not (part4/stored_models.txt): lost_head, probe2,
a_side64, a_side68, a_side3000, the model of campaign seed 20000017657. Wrong results that
both have, open (the same file and part5/skew): a_side60, sub_skew, a_sub60, a_sub68,
two_stage_b, decimal_c, the models of the seeds 20000361780 and 9000001738, seed 163040003575,
and 207 results of 31,500,000 skewed campaign models that are wrong in exact arithmetic for
the model that the presolve got (152 first wrong at the doubleton equations, 38 at the row
rules, 8 at the singleton columns, 6 at row tightening, 2 at the parallel rows, 1 a lost
point).

Not done: no node, no solver, no CMake build, no device code, no adapter; the 127 wrong
engines outside src/rules_parallel_rows.cpp were not run through the tests and no wrong engine
through a campaign; no timing; the skew runs in the assertion build; the exact triage of the
skew failures without a limit; the register of assumptions and HISTORY.md are not edited.
