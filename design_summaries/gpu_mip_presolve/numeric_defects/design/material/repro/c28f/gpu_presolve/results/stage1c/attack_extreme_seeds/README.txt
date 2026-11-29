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
