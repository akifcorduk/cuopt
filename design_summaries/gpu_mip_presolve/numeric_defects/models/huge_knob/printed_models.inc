// FAIL profile default seed 5300006477578 variant 8 switches singleton_cols_early: feasible point {0., 0., 2., -12., 2e+20, 0., 2e+20, 0.} of the model has objective -13., its crushed point the higher 0.
static oracle::case_t printed_default()
{
  model_t base;
  base.nrows = 4;
  base.ncols = 8;
  base.row_start = {0, 3, 6, 9, 11};
  base.col_index = {2, 3, 4, 0, 5, 7, 1, 2, 7, 2, 6};
  base.value = {-1., 2., 3., -1., 1., -2., -3., -2., -2., -1., 3.};
  base.row_lower = {-inf, -1., -4., -inf};
  base.row_upper = {inf, inf, inf, inf};
  base.col_lower = {0., 0., 2., -12., -inf, 0., -inf, -inf};
  base.col_upper = {2., 1., 4., -11., 2e+20, 1., 2e+20, inf};
  base.cost = {-1., -2., 1., 1., -2., 2., 2., 0.};
  base.col_type = {1, 1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = -3.;
  oracle::case_t c = oracle::make_case(
    base,
    {1., 1., 1., 1.},
    {1., 1., 1., 1., 1., 1., 1., 1.});
  return c;
}

// FAIL profile integer seed 5300006477578 variant 8 switches singleton_cols_early: feasible point {0., 0., 2., -12., 2e+20, 0., 2e+20, 0.} of the model has objective -13., its crushed point the higher 0.
static oracle::case_t printed_integer()
{
  model_t base;
  base.nrows = 4;
  base.ncols = 8;
  base.row_start = {0, 3, 6, 9, 11};
  base.col_index = {2, 3, 4, 0, 5, 7, 1, 2, 7, 2, 6};
  base.value = {-1., 2., 3., -1., 1., -2., -3., -2., -2., -1., 3.};
  base.row_lower = {-inf, -1., -4., -inf};
  base.row_upper = {inf, inf, inf, inf};
  base.col_lower = {0., 0., 2., -12., -inf, 0., -inf, -inf};
  base.col_upper = {2., 1., 4., -11., 2e+20, 1., 2e+20, inf};
  base.cost = {-1., -2., 1., 1., -2., 2., 2., 0.};
  base.col_type = {1, 1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = -3.;
  oracle::case_t c = oracle::make_case(
    base,
    {1., 1., 1., 1.},
    {1., 1., 1., 1., 1., 1., 1., 1.});
  return c;
}

// MISSED profile huge_equations seed 5300002070458 variant 8 switches singleton_cols_early status reduced: feasible point {1., -1e+20, 1., 9., 1e+20, 5., 0., -2.} of the model has objective -9., its crushed point the higher 3.
static oracle::case_t printed_huge_equations()
{
  model_t base;
  base.nrows = 1;
  base.ncols = 8;
  base.row_start = {0, 6};
  base.col_index = {0, 2, 3, 5, 6, 7};
  base.value = {1., -1., -1., 3., -2., 2.};
  base.row_lower = {2.};
  base.row_upper = {2.};
  base.col_lower = {1., -1e+20, 1., 9., -inf, -1e+20, 0., -3.};
  base.col_upper = {1.5, 4e+19, 3., 12., 1e+20, 10000000000., 1., -2.};
  base.cost = {0., 2., 0., 1., 2., -2., -2., -2.};
  base.col_type = {1, 1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = -12.;
  oracle::case_t c = oracle::make_case(
    base,
    {0.0625},
    {1., 1., 1., 1., 1., 1., 1., 1.});
  return c;
}
