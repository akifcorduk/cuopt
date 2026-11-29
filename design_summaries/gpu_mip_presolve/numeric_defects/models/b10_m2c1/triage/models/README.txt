Models of the triage of campaign m2c1, profile parallel_scale, seed 7000069906455.
Text form: "nrows ncols offset", per row "lower upper n (col value)*", per column
"lower upper cost type" (load_rows_first of numeric_defects/design/material/repro/tools/exact.py;
tri_driver --model reads it). Each file holds the BASE model; the row factors go to
oracle::make_case (tri_driver --row-scale <row> <factor>).

m2c1_base.txt                      the model of the seed (gprs_fuzz ... --switches --probing --profile parallel_scale,
                                   GPRS_FUZZ_SHOW=1); row scales {1, 1000003, 1, 1}
m2c1_seed_7000069906455.base.txt   the same as tri_driver gen prints it, with the scales as comment lines
m2c1_minimal.txt                   the smallest model found that keeps the failure: 2 rows, 2 columns, 4 nonzeros;
                                   row scales {1, 1000003}; fails with the row rules off (alone or in the seed's options)
min_a.txt                          m2c1_minimal.txt before its bound was opened (x0 <= 9)
m2c1_reduced_seed_options.txt      what deleting rows, columns and entries alone leaves of the seed's model under the
                                   options of the failing run (reduce.py): 3 rows, 2 columns, 6 nonzeros; row scales {1, 1000003, 1}
m2c1_reduced_rowrules_off.txt      the same reduction under the defaults with the row rules off: the same model
min_b.txt                          a 2 x 2 model of B10's form (the root's coefficient cancels, no propagation needed);
                                   row scales {1, 1000003}
b10_base.txt                       the model of B10's seed 163040003575 (--switches --probing --singletons);
                                   row scales {1, 1000003, 1}
b10_seed_163040003575.base.txt     the same with the scales as comment lines

The model of the seed as the campaign tool prints it:
  model_t base;
  base.nrows = 4;
  base.ncols = 5;
  base.row_start = {0, 4, 8, 11, 14};
  base.col_index = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 4, 1, 2, 4};
  base.value = {-3., 3., 3., 3., 3., -3., -3., -3., 3., 1., 11., 3., 3., 12.};
  base.row_lower = {-12., 12., 26., 27.};
  base.row_upper = {inf, inf, 26., 27.};
  base.col_lower = {-1e+22, -inf, 0., -1., 0.};
  base.col_upper = {inf, 9., 0., 2., 1.};
  base.cost = {1., 0., 0., -1., -3.};
  base.col_type = {0, 0, 1, 1, 1};
  base.objective_offset = 1.;
  oracle::case_t c = oracle::make_case(base, {1., 1000003., 1., 1.}, {1., 1., 1., 1., 1.});

The smallest model:
  model_t base;
  base.nrows = 2;
  base.ncols = 2;
  base.row_start = {0, 2, 4};
  base.col_index = {0, 1, 0, 1};
  base.value = {3., 11., 3., 12.};
  base.row_lower = {26., 27.};
  base.row_upper = {26., inf};
  base.col_lower = {-inf, 0.};
  base.col_upper = {inf, 1.};
  base.cost = {0., 0.};
  base.col_type = {0, 1};
  base.objective_offset = 0.;
  oracle::case_t c = oracle::make_case(base, {1., 1000003.}, {1., 1.});
  options_t options;  options.enabled[rule::row_rules] = false;
