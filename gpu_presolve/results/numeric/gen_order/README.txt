One model per seed on the Mac and on the node: the order of the draws of the generator
========================================================================================

2026-11-29. Base: 10a797db8 of feat/gpu-presolve. Branch gen-order: 40cfa89b9 (the fix, the
test, the scan), dcaadb5db (scripts) and the commit of this file (the results, and the
listings of two scripts: the drawing functions of the scan by place, the tallies of
stored_seeds.py by directory). No engine source changed (nothing under src or include), and
no compiled source after 40cfa89b9.
Machines. "The Mac": Apple clang 17.0.0, arm64, libc++, macOS 26.7.1, built with
build_host_local.sh (JOBS=2, at most two processes at a time). "The node": slot b, ipp2-0047,
GCC 14.4.0 (conda-forge), x86-64, libstdc++, built with CMake by tools/node_build_check.sh,
at most eight processes, no GPU. "Before" is the tool of 10a797db8 on the Mac and the build of
tag nm_hold on the node (ac40d4a39, whose tests/oracle.*, tools/*.cpp and tools/*.hpp are those
of 10a797db8: git diff of the two commits). "After" is the tool of 40cfa89b9 on the Mac and
the build of tag gen_fix on the node (dcaadb5db; the same compiled sources as 40cfa89b9).
Every number below was measured in this work; a count comes from the script that is named.

1. What was wrong
-----------------

One expression. tools/scale_cases.hpp, scale_chain_case, line 161 of 10a797db8:

    double from = -(double)rng.uniform(2, 9) + grid * rng.uniform(-1000, 1000);

The two draws are the operands of one +, and the language leaves their order to the compiler.
Apple clang draws the integer first (the order of the text), GCC 14.4 the steps.
Which seeds reach it: every seed of the profile scale_chain, in gprs_fuzz and in gprs_ident,
with every flag (the flags --singletons, --columns, --probing, --probing-wide, --skew,
--skew-singletons and --skew-kept change no model of this profile, and --switches and --pin
change options only). No other profile calls the function. The side `from` enters six of the
seven kinds of a model; the seventh (kind 0, an equation whose side is a number of tenths)
does not read it, which is why one seed in seven gave the same model on both machines.

Measured before the fix, seeds 5500000000000 to 5500000000999 of scale_chain, gprs_ident
--verbose, the Mac against the node (line by line, by a script): 861 lines have another hash
of the input model, 139 lines are equal, and no line with the same input model has another
result. (results/numeric/node_cross/README.txt has 862 for the same seeds; this count is 861.)
That GCC drew the steps first is measured, not assumed: the tool of 10a797db8 built on the
Mac with the two draws swapped into two statements (the steps, then the integer) gives, for
gprs_ident random 5500000000000 20000, the 300 chunk hashes of the node build before the fix
(results/numeric/node_cross/ident_x1/node_chunks.txt), all 300.

The profile scale_pair was not affected. results/numeric/node_cross/README.txt counts one
chunk of scale_pair among the 21 that differ; that is no difference of the generator.
Line 276 of ident_x1/mac_chunks.txt reads "13 scale_pair 5500000015000 560fcmodels 300000":
the line "models 300000" of the error output was written into the middle of the hash, and
line 277 holds its rest, "8ac0edeb3d8". The hash is 560fc8ac0edeb3d8 on both machines, and
the 1,000 verbose lines of that chunk are equal between the Mac and the node before the fix
(1,000 of 1,000, model and result). With that line put together, the two stored files have
280 equal chunks of 300, and the 20 that differ are those of scale_chain (counted by a
script).

2. How the generator was searched
---------------------------------

tools/draw_order_scan.py (its head has the rules). It reads the syntax tree that clang prints
for a source file and reports every expression with two or more operands that hold a draw: a
call of a member function of oracle::rng_t (next, uniform, chance), or a call of a function or
a lambda whose body, directly or through other calls, holds one. Each such expression gets a
class: UNSEQUENCED (operands of an arithmetic or comparison operator, two arguments of one
call, constructor arguments in parentheses), SINCE_CXX17 (an order that only C++17 fixed: an
assignment, << and >>, a subscript, the called object before its arguments), SEQUENCED (&&,
||, the comma operator, ?:, a list in braces). Declarators and statements are sequenced.

Run on the four translation units that hold the generator: tests/oracle.cpp, tools/gprs_fuzz.cpp,
tools/gprs_ident.cpp and tools/gprs_numeric.cpp, with the headers they include
(tests/oracle.hpp, tools/scale_cases.hpp, tools/switch_values.hpp, tools/option_flags.hpp).
That covers generate and its helpers, scale_pair_case and scale_chain_case, the profile
tables, with_columns and with_probing, add_singletons (--singletons), skew_rows (--skew,
--skew-singletons, --skew-kept), variant, draw_switches (--switches; --pin draws nothing) and
gen, code and run of gprs_numeric, which call these and draw nothing themselves.

  scan/generator_before.txt  10a797db8: 20 expressions with two or more operands that hold a
                             draw: 19 SEQUENCED, 1 UNSEQUENCED (the line above), none
                             SINCE_CXX17. 22 full expressions with two or more draw sites: 17
                             SEQUENCED, 4 NESTED (one draw is an argument of the call that
                             draws next: add_row(.., rng.chance(0.3) ? .. : ..)), 1
                             UNSEQUENCED. Exit code 1.
  scan/generator_after.txt   the fix: 19 SEQUENCED, nothing else. Exit code 0.
  The same two outputs with -DGPRS_ASSERT=1 (the expressions of gprs_assert are then on the
  tree): identical, compared with diff.

How it was made sure that nothing is missed:
- Every draw is counted twice. The scan reached 192 calls of uniform, chance and next on the
  tree (tests/oracle.cpp 93, tools/gprs_fuzz.cpp 26, tools/gprs_ident.cpp 17,
  tools/scale_cases.hpp 53, tools/switch_values.hpp 3), and the text of the same files, comments
  removed, has 192, file by file. A call behind a macro that expands to nothing, behind #if or
  in a template would show as a difference; the generator sources have no #if.
- A drawing function that is called through something the scan cannot follow is reported as
  ESCAPE: a function or a lambda that is named and not called, a lambda that no variable
  holds, a constructor that draws. None in the generator sources.
- The scan is tested on planted places: tools/draw_order_planted.cc marks 21 lines with the
  class that has to be reported (11 UNSEQUENCED of every kind above, 2 SINCE_CXX17, 4
  SEQUENCED, 3 ESCAPE, 1 CONVERSION) and has three lines that must not be reported (a nested
  draw, two declarators, a single draw next to a call). scan/planted.txt: 21 marked lines, 0
  differ.
- The calls were read by hand as well, function by function, before the scan existed; that
  reading found the same one place.
- The measurement of sections 4 and 5 is the check that does not depend on the scan.

What else can make a model depend on the machine, and why it does not here:
- A conversion of a floating-point value to an integer outside the range of the integer type
  (x86-64 and arm64 give different values). The scan lists every such conversion in a drawing
  function: three, all in tests/oracle.cpp (line 295, a quotient between 0 and
  max_coefficient; lines 381 and 382, a value clamped to max_side). All in range.
- A sort that is not stable, a hash container, a heap, a shuffle or a distribution of the
  standard library: libc++ and libstdc++ differ. The generator sources have two std::sort
  (tests/oracle.cpp 131, over the columns of one row, which are distinct; 730, over integers)
  and none of the others (grep for unordered_map, unordered_set, nth_element, partial_sort,
  priority_queue, make_heap, std::shuffle, random_shuffle, mt19937, random_device,
  uniform_int_distribution, uniform_real_distribution, std::hash, qsort, std::rand, srand and
  long double in tests/oracle.*, tools/*.hpp and tools/*.cpp: no line).
- Arithmetic that is not the same on both: every operation of the generator is +, -, *, /,
  floor, ceil, fabs, fmin, fmax, min, max, clamp, ldexp, frexp or a comparison, which have one
  result in IEEE 754; no pow, exp, log or sqrt (grep), no long double. Both builds compile
  with -ffp-contract=off.
- The generator of random numbers itself: splitmix64 on uint64_t (tests/oracle.cpp), held by
  the test oracle_rng_is_splitmix64.
- Two calls of functions that each make their own generator from the seed
  (pairs ? scale_pair_case(seed) : ...): they share no state, so their order has no effect.
- The other generator of the project, tools/numeric/campaign.py (the planted-class models),
  is Python, where the order of evaluation is that of the text. Its models were compared
  between the machines all the same, and with knobs they are not equal: section 8.

Not part of the generator, and not changed: the unit tests build random data of their own,
partly with generator types of their own. scan/tests.txt lists what the scan reports for the
33 test sources that name rng_t or generate: 13 UNSEQUENCED and 8 SINCE_CXX17 expressions in
seven sources. Three of the 13 are two calls of oracle::generate inside one check, each with
its own generator (no effect); ten draw twice from one generator (tests/test_e2e_planted.cpp
seven, tests/test_columns_shared.cpp, tests/test_doubleton_rule.cpp and
tests/test_parallel_rows.cpp one each), so those tests can check other random data with GCC
than with clang; whether they do was not measured. They pass on both machines. For eleven
test sources the scan is not complete (the counts of the tree and of the text differ:
generator types that it does not know).

3. The fix
----------

tools/scale_cases.hpp: the two draws are two statements in the order of the text, the integer
first, then the steps; the sum is computed from the two named values. Nothing else of the
generator changed. A comment at the place and one at the head of the file say why.

4. The Mac after the fix gives the models of before
---------------------------------------------------

tools/generator_check.sh <build> <out> 2, on the release build before and after:
- gprs_ident random <first> 20000 <mode> <flags> for the first seeds 5500000000000,
  8100000000000 and 20261129000000, the modes default, primal and off and the six flag sets
  none, --singletons, --columns, --probing, --probing-wide and --singletons --columns
  --probing: 54 runs, 300,000 models each (15 profiles), 16,200,000 presolves, one hash per
  profile and 1,000 seeds over the lines that start with the hash of the input model:
  16,200 chunk lines.
- gprs_fuzz 5500000000000 20000 <flags> with GPRS_FUZZ_LIST=1 (the complete output and a
  line for every oracle failure, so the output without it is a part of this one) for the nine
  flag sets none, --columns, --singletons, --probing --switches, --skew, --skew-singletons,
  --skew-kept, --probing-wide and --skew --columns: 300,000 models each; the output and the
  exit code.
compare.txt (tools/compare.py): the Mac before against the Mac after: 16,200 of 16,200 chunk
lines equal, 18 of 18 files of gprs_fuzz with equal SHA-256 (nine outputs, byte for byte, and
nine exit codes). mac_before/ holds the files; mac_after/sha256.txt equals
mac_before/sha256.txt.
The verbose lines of scale_chain, seeds 5500000000000 to 5500000000999: 1,000 of 1,000 equal
before and after on the Mac.

5. The node after the fix gives the Mac's models
------------------------------------------------

The same script on the node, release builds, eight processes (compare.txt):
- the Mac before against the node before: 15,120 of 16,200 chunk lines equal, 1,080 differ,
  all of the profile scale_chain (its 20 chunks in each of the 54 runs); the nine outputs of
  gprs_fuzz differ in 5 to 7 lines each (the tallies), the nine exit codes are equal.
- the Mac before against the node after: 16,200 of 16,200 chunk lines equal; 18 of 18 files
  of gprs_fuzz with equal SHA-256. node_after/sha256.txt equals mac_before/sha256.txt.
- the Mac after against the node after: the same, all equal.
The verbose lines of scale_chain, seeds 5500000000000 to 5500000000999, the Mac after against
the node after: 1,000 of 1,000 equal, model and result.
Nothing was left that differs, so no line had to be traced to a model or to a result, and
nothing here says that the engine depends on the machine: on the 16,200,000 presolves of
gprs_ident and the 2,700,000 models of gprs_fuzz both builds give the same lines.

6. The test
-----------

tests/test_generator_models.cpp, two tests.
generator_models_of_a_seed_are_the_stored_ones: for each of 11 flag sets (those of a gate
campaign: none, --columns, --singletons, --probing, --probing-wide, --skew, --skew-singletons,
--skew-kept, --skew --columns, --skew --columns --singletons, --skew-kept --columns) and each
of the 15 profiles, one hash over the cases of 1,000 seeds (500 from 5500000000000, 500 from
20261129000000): the model that the presolve gets, the base model, the factors and, for
scale_chain, the accepted point and the kind. 165 stored values, 165,000 cases. The values
were printed by the test built against the sources of 10a797db8 on the Mac (the Mac before).
generator_models_of_the_identity_tool_are_those_of_the_campaign_tool: the profile table,
--columns, --probing, --probing-wide, --singletons and variant() of tools/gprs_ident.cpp are
copies of tools/gprs_fuzz.cpp; the test makes the same models with both (15 profiles, 5 flag
sets, 1,000 seeds) and compares the options of 2,000 seeds.
Both tool sources are parts of the test file, each inside a namespace.

Runs (unit_tests.txt):
- the Mac, 40cfa89b9, assertion build and release build: 853 tests, 0 failed, 67 pending
  each. Before (10a797db8): 851 tests, 0 failed, 67 pending each; the lines of the two runs
  are the same but for the two new tests (diff).
- the node, tag gen_fix, 40cfa89b9 and dcaadb5db, release build and assertion build: 853
  tests, 0 failed, 67 pending each; "ENDED failed: none" both times. The stored values are the
  Mac's and pass with GCC.
- the test fails where it has to. On the Mac with the two draws swapped (sources of
  10a797db8): 11 reports, all for scale_chain, one per flag set; the second test passes. On
  the node, the test file built against tools/scale_cases.hpp of 10a797db8 and the objects of
  the gen_fix release build: exit code 1, 11 reports, all 11 for scale_chain. Both report the
  same hash for the profile, 826784e5f7a682b8 against the stored f3d20f14d105fab4: the node
  before the fix and the Mac with the draws swapped make the same models.
- the test built against the unchanged sources of 10a797db8 on the Mac passes: the table is
  the Mac before.

7. Stored failing seeds of scale_chain and scale_pair
-----------------------------------------------------

stored_seeds.txt (tools/stored_seeds.py over results/, tools/numeric/models, tests/ and the
directory of the catalogue, design_summaries/gpu_mip_presolve/numeric_defects; 6,826 files,
this directory left out).

The catalogue. CATALOGUE.md (288 lines) names neither profile: grep for scale_chain,
scale_pair, chain_case and pair_case finds no line. Where it writes "profile <name>" the name
is parallel_scale, huge_parallel, binary, default, parallel_equations, parallel, open_ends or
dense. The files beside it (models/, design/) hold no failure line of the two profiles
either. No stored failure of a node campaign is in scale_chain or scale_pair.

The result tables. 123 failure lines name a seed of one of the two profiles, 113 distinct
seeds, in two directories:
  results/stage1c/campaign/s1c_switch_table_mac     34 ACCEPTED lines of scale_chain (34
      seeds, 8213200000 to 177006450119) and 17 SIDES lines of scale_pair (17 seeds,
      8213200040 to 177004650150), in pin_only.failures.txt and repro.txt
  results/stage1c/campaign/s1c_switch_table_attack  48 ACCEPTED lines of scale_chain (45
      seeds, 370000000000 to 372000000141) and 24 SIDES lines of scale_pair (24 seeds,
      370000000007 to 372000000141), in skew_out.other_verdicts.txt
Machine: both ran on the Mac; each README says "on the Mac" and "Nothing ran on a node".
What they are: every one of the 123 lines is a run with a pinned value that is known not to
be valid (82 with parallel_keep_smaller_index, 41 with parallel_unequal_sides; none at the
options of the seed alone). They are the measurements that tools/switch_values.hpp cites.
Model files: none of the 113 seeds has a model file. Three have their case as C++ statements
in s1c_switch_table_mac/repro.txt (scale_pair 8213200040; scale_chain 8213200000 and
8214300025). The others exist as seeds only.
What the fix means for them: they were found on the Mac, and the Mac's models did not change,
so every one of them gives its model today, on the Mac and now on the node as well.

The tallies. A campaign prints a failure line only for the first failures of a process, so the
tallies of the verdicts that judge the two profiles were read too: 660 tally lines (sides and
accepted) in 40 directories, among them the node campaigns of results/stage1c/campaign and
results/numeric/node_cross. Three have a failure count above zero, all in
s1c_switch_table_mac (the Mac, pinned values). No node campaign counted a failure of the
verdicts sides or accepted.

What stays lost: a seed of scale_chain that a node campaign ran before 40cfa89b9 gave, in six
cases of seven, another model than the Mac gives for it, and that model can be made again
only with a GCC build of a commit before the fix (tag nm_hold on the node). No stored failure
needs that.

8. A finding outside the C++ generator: the planted-class models with knobs
-------------------------------------------------------------------------

The other generator of the project, tools/numeric/campaign.py (the planted-class models of the
exact judge), is Python: the order of evaluation is that of the text, so it has no place of
the kind above. It was compared between the machines all the same (tools/planted_hash.py: one
SHA-256 over the model files of the first 10,000 models of a seed; planted_mac.txt with
Python 3.14.4, planted_node.txt with Python 3.14.8), seeds 11, 23, 3002 and 3009:
- without a knob: the four hashes are equal, 40,000 models.
- with all eight knobs (k1 to k8, each with probability 0.5): the four hashes differ.
  Seed 11, model by model: 6 of the 10,000 models differ (indices 1756, 2341, 2466, 6042,
  6935, 8565), in 8 numbers, each by one unit in the last place (largest relative difference
  1.67e-16); no model has another shape. Two runs on the Mac give the same models.
- the cause is the power function of the C library: 10.0 ** x with an x that is no integer
  (campaign.py line 174, offset(), which the knobs k1, k2, k4, k5, k6 and k7 call, and line
  368, the size of knob k5). For 100,000 exponents drawn by random.Random(1).uniform(-1.0, 12.0) the
  exponents are equal on both machines and 168 of the 100,000 powers are not.
What it means: a planted model that a campaign names by seed and index is, with knobs, the
same model on both machines up to the last bit of a few numbers in about 6 models of 10,000.
A result that hangs on such a bit would not be reproduced. Not changed here: it is no order
of draws, and any repair (a power computed without the C library) gives the Mac other models
than today for some seeds, which is the owner's decision.

9. Files
--------

README.txt            this file
compare.txt           tools/compare.py for the pairs of sections 4 and 5
mac_before/           sha256.txt, ident_chunks.txt (16,200 lines) and the nine outputs and
                      exit codes of gprs_fuzz of the Mac build of 10a797db8: as they were
                      written in fuzz_raw.tar.gz, which is what sha256.txt is about, and to
                      read in fuzz/, where the commit hook took blanks from the ends of lines
                      in skew_columns.txt, skew_kept.txt and skew_singletons.txt
mac_after/, node_before/, node_after/   sha256.txt of each
scan/                 generator_before.txt, generator_after.txt, planted.txt, tests.txt
unit_tests.txt        the test counts of the builds, and the build check log of the node
planted_mac.txt, planted_node.txt   the hashes of the planted-class models
stored_seeds.txt      section 7
tools/                compare.py, stored_seeds.py, planted_hash.py
In the source tree: tools/draw_order_scan.py, tools/draw_order_planted.cc,
tools/generator_check.sh, tests/test_generator_models.cpp.

How to check again, on any machine with a build:
  tools/generator_check.sh <build dir> <out dir> [jobs]
  python3 results/numeric/gen_order/tools/compare.py Mac results/numeric/gen_order/mac_before \
    here <out dir>          (needs ident_chunks.txt and fuzz/ of both)
or compare <out dir>/sha256.txt with mac_before/sha256.txt.
On the Mac (clang): python3 tools/draw_order_scan.py tests/oracle.cpp tools/gprs_fuzz.cpp
tools/gprs_ident.cpp tools/gprs_numeric.cpp, exit code 0.

Left on the node (scratch; 9.8 GB of 200 were free afterwards): $DEPS/results/gen_order (4.4 MB:
node_before and node_after, the outputs of the check, and planted_node.txt); $DEPS/src/gen_fix
(304 MB, the source tree that tools/node_build_check.sh makes for a tag) and $DEPS/build/gen_fix
(49 MB, its two builds); $DEPS/results/build_check/gen_fix_*.log.

Not run: no campaign beyond the 20,000 seeds per profile above; gprs_fuzz from the first seed
5500000000000 only; no assertion build of the tools in the comparison (the unit tests ran on
both builds); no other compiler or machine than the two named; the draw-order scan on the
node (it needs clang).
