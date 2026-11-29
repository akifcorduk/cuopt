numeric_design/design-units: the smallest-change design of the numerical repair, with a prototype.
Nothing in the repository was changed. Everything ran on this Mac, at most 2 jobs.

tree/                 git archive of 897d43eb0 (src, include, tests, tools, check) with the prototype applied
patches/p1..p9        the prototype as text replacements (later fixes were applied in place);
prototype.diff        the whole prototype against the archive of 897d43eb0 (src and include)
build.sh, rebuild.sh, build_trace.sh   release library, gprs_presolve, gprs_fuzz, the model driver and the step trace
GPRS_NUM=<bits>       the switches of the prototype, read once (include/gprs/numerics.hpp, namespace numsw):
                      1 row_rounding, 2 prop_rounding, 4 prop_crossing, 8 row_mass, 16 side_off, 32 transfer_units,
                      64 owed, 128 band_growth, 256 par_units, 512 own_term, 1024 bound_units. 0 is the engine as it is.
out/all2047.json,.txt the exact judge of ../repro/tools on every catalogue model, every switch on
out/table_2047.txt    one line per model and option set: before -> after
compare.py            before / after of two judge files
run_dumps.py, cmp_dumps.py, attrib.py   the 240 and the 17 dumps: sizes, hashes, the switch that changes an instance
out/d240_bits*.json, out/d17_bits*.json, out/time_*   those runs; three timing passes per position
campaign.sh, campaign2.sh, out/camp, out/camp2   27,000,000 random models of the 897 generator, switches off and on
run_seeds.sh, out/seeds_*.txt   the 34 campaign seeds through gprs_fuzz of the tree
out/tests_0.txt, out/tests_2047.txt   the 558 unit tests of the tree, switches off and on
models/               band_bound.txt (a new model: band of the implied-bound test times the coefficient of a
                      singleton row that became the bound), tiny_830892.txt, int_hole.txt, others
