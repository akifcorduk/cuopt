numeric_design/critique-cost: cost critique of the three designs (ledger, exact, units). 2026-11-29.
Nothing in the repository was changed. Everything ran on this Mac, at most 2 jobs (one short overlap of a
single compile with 2 campaign jobs).

tools/run.py        <tool> <dump dir> <out json> <jobs> [NAME=VALUE ...]: status, hash, sizes, fixed point, engine seconds
tools/cmp.py        <base json> <other json>: hashes and sizes that differ, fixed points lost, the gate
                    (geometric mean over 237 instances of (reference nnz + 1) / (engine nnz + 1), reference
                    gpu_presolve/results/bench240/stage1c_refs/m2_a/summary.json; 1.00207 for the engine)
tools/timing.sh, tools/timing_sum.py   three interleaved passes of 8 positions on the 240, one process; out/time/
tools/fuzz.sh, tools/fuzzcmp.py        gprs_fuzz 7200000 200000 (3,000,000 models) with no flag and with --columns,
                    per prototype; out/fuzz/s1_*.txt, s2_*.txt; s1_ledgeraccount, s1_ledgernofreeze,
                    s1_ledgeracctnogate, s1_ledgeracctnounits are positions of the ledger prototype
tools/quality.py    equations and ranged rows of the reduced models (gprs_quality of the ledger prototype)
tools/rss.py        peak resident set size on three large dumps
tools/build.sh      library + gprs_presolve of a tree, release flags of build_host_local.sh, 2 jobs

exact_var/, build_exact_var/   the exact prototype plus two switches of mine:
                    GPRS_EXACT_SHARE=<s>  the final pass deletes a redundant row only within s * feas - rounding (design R9: 0.9)
                    GPRS_EXACT_UNITS=1    units of a row raised to 2 * depth + 3 by a substituted map (design R2, A3)
ledger_var/, build_ledger_var/ the ledger prototype plus GPRS_LEDGER_NOISE=<k> (every noise charge times k) and an
                    ACCOUNTS line (rows and columns with a nonzero account)
fuzz_exact/gprs_fuzz           gprs_fuzz of the exact prototype tree (the design step built none)
tests_exact/gprs_tests         the 558 unit tests of the exact prototype tree; out/tests_exact_m<mask>.txt

out/base240.json, base17.json                     engine of 897d43eb0 (repro/build897/release)
out/ledger240_*.json, ledger17_final.json         ledger prototype, off and proposed defaults + GPRS_LEDGER_REDUNDANT=1
out/exact240_m{0,1279,1535}.json, exact17_*.json  exact prototype
out/units240_b{0,2047}.json, units17_b2047.json   units prototype
out/xv240_*.json, xv17_*.json                     exact variant (share 0.9, design units)
out/lv240_n{1,100,10000,1000000}.json, lv17_*     ledger variant, noise scale; lv240_occ.json account occupancy
out/q_ledger_{off,final,widen}.json               equations / ranged rows
