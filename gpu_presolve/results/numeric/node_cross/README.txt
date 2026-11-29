Node against Mac, engine of the hold tip (ac40d4a39; the project head 642c9b068 has the same
engine sources), 2026-11-29.

nm_hold_x1/   tools/node_cross_check.sh nm_hold x1 5500000000000 200001 <this directory>,
              slot b of viking-prod-218, gcc 14.4.0, release build, three processes per set:
              the eleven flag sets of the verifier of the band hold (results/numeric/
              m1m3_hold_review), seed for seed. summary.txt: one line per set;
              <set>.failures.txt: the FAIL lines the tool lists; parts/: the complete output
              of every process.
              Oracle failures per set equal the Mac's (0, 0, 0, 0, 77, 804, 74, 6, 174, 96,
              171) and the 114 listed FAIL lines are the same lines. The complete outputs are
              NOT equal: the tallies differ a little (plain, part 0: reduced 513,583 on the
              Mac and 513,575 on the node of 1,000,005 models).
ident_x1/     gprs_ident random 5500000000000 20000 (300,000 models, 15 profiles, one hash
              per profile and 1,000 seeds) with the release tool of the Mac build of
              642c9b068 (mac_chunks.txt) and of the node build of ac40d4a39 (node_chunks.txt,
              slot b, ipp2-0047). 279 of 300 hashes are equal; the 21 that differ are the 20
              chunks of profile scale_chain and one of scale_pair. With --verbose on the first
              1,000 seeds: 862 of 1,000 lines of scale_chain differ, each in the hash of the
              INPUT model; no line with the same input model has another result.
What it shows: the engine built with GCC on x86-64 and with Apple clang on arm64 gives the
same result on every model that both machines generate alike. The generator of the profiles
scale_chain and (rarely) scale_pair, tools/scale_cases.hpp, gives other models on the two
machines for the same seed (two draws in one expression, whose order the compiler chooses).
