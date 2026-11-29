Models of the triage of campaign m2c1 (--switches --probing --columns), profile parallel_scale,
seed 7000268437029, variant 9: "the reduced model is infeasible, the base model is optimal".

Text form: "nrows ncols offset", per row "lower upper n (col value)*", per column
"lower upper cost type" (load_rows_first of numeric_defects/design/material/repro/tools/exact.py;
tri_driver --model reads it). Each file holds the BASE model; the row factors go to
oracle::make_case (tri_driver --row-scale <row> <factor>).

base.txt                         the model of the seed; row scales {262144, 1, 1000003, 3, 1, 1}
seed_7000268437029.base.txt      the same as "tri_driver gen" prints it, with the scales as comment lines
minimal.txt                      the smallest model found that keeps the failure: 2 rows, 2 columns, 4 nonzeros;
                                 row scales {1, 1000003}; fails with max_rounds 1 (the one setting of the variant
                                 that is needed), with the options of the failing run, and at the defaults with
                                 the row rules off; passes at the defaults
min_3col.txt                     2 rows, 3 columns, 4 nonzeros: the seed's two rows without the fixed column
                                 (3 x0 + x1 = 37; 1000003 * (3 x0 - 3 x2 = 37)); the same verdicts as minimal.txt
min_3nnz.txt                     2 rows, 2 columns, 3 nonzeros (3 x0 + x1 = 37; 1000003 * (3 x0 = 37)): fails only
                                 with the row rules off (the singleton row goes to the row rules first otherwise)
reduced_maxrounds1.txt           what deleting rows, columns and entries alone leaves of the seed's model
                                 (reduce.py) under the defaults with max_rounds 1: 3 rows, 4 columns, 7 nonzeros;
                                 row scales {1, 1000003, 1}
reduced_seed_options.txt         the same under the options of the failing run: the same model
reduced_rowrules_off.txt         the same under the defaults with the row rules off: 3 rows, 3 columns, 6 nonzeros

The model of the seed as the campaign tool prints it (GPRS_FUZZ_SHOW=1):
  model_t base;
  base.nrows = 6;
  base.ncols = 8;
  base.row_start = {0, 3, 6, 9, 11, 13, 16};
  base.col_index = {1, 2, 4, 0, 2, 5, 0, 2, 6, 0, 2, 2, 3, 1, 2, 7};
  base.value = {2., 2., 2., 3., 3., 1., 3., 3., -3., 3., 3., -1., -1., -2., -2., -1.};
  base.row_lower = {-inf, 4., 4., 3., 11., -3.};
  base.row_upper = {3., 4., 4., inf, 11., inf};
  base.col_lower = {-inf, -inf, -11., 0., 0., 0., 0., 0.};
  base.col_upper = {inf, 9., -8., 1., 1., 1., 1., 1.};
  base.cost = {-2., -2., 1., -3., -3., -2., -3., 0.};
  base.col_type = {0, 1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = 0.;
  oracle::case_t c = oracle::make_case(base, {262144., 1., 1000003., 3., 1., 1.},
                                       {1., 1., 1., 1., 1., 1., 1., 1.});

The smallest model (minimal.txt):
  model_t base;
  base.nrows = 2;
  base.ncols = 2;
  base.row_start = {0, 2, 4};
  base.col_index = {0, 1, 0, 1};
  base.value = {3., 1., 3., 2.};
  base.row_lower = {37., 37.};
  base.row_upper = {37., 37.};
  base.col_lower = {-inf, 0.};
  base.col_upper = {inf, 1.};
  base.cost = {0., 0.};
  base.col_type = {0, 1};
  base.objective_offset = 0.;
  oracle::case_t c = oracle::make_case(base, {1., 1000003.}, {1., 1.});
  options_t options;  options.max_rounds = 1;
The presolve gets 3 x0 + x1 = 37 and 3000009 x0 + 2000006 x1 = 37000111 (x0 continuous and free,
x1 binary; the only point is x0 = 37/3, x1 = 0) and returns the one row
-1.7763621684707687e-09 <= 1000003 x1 <= -1.7763621684707687e-09 with the alias
x0 = -0.33333333333333331 x1 + 12.333333333333334.
