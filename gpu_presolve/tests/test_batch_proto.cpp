/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The batch prototype of milestone M0 of the Stage 1 GPU plan (gprs/batch_proto.hpp): the
// hand-made models of the design round and of its independent check, in the positions of
// GPRS_BATCH, and the step files (gprs/step_dump.hpp). Every test sets the position it needs
// and puts the one it found back, so the other tests run with the switch as the process has it.

#include "harness.hpp"

#include <gprs/batch_proto.hpp>
#include <gprs/presolve.hpp>
#include <gprs/step_dump.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace gprs;

namespace {

struct mode_guard_t {
  int before;
  explicit mode_guard_t(int bits) : before(proto::mode()) { proto::set_mode(bits); }
  ~mode_guard_t() { proto::set_mode(before); }
};

struct builder_t {
  model_t m;
  builder_t() { m.row_start.push_back(0); }
  void col(double lower, double upper, bool integer = false)
  {
    m.col_lower.push_back(lower);
    m.col_upper.push_back(upper);
    m.cost.push_back(0.);
    m.col_type.push_back(integer);
    ++m.ncols;
  }
  void row(std::vector<int32_t> cols, std::vector<double> values, double lower, double upper)
  {
    for (size_t k = 0; k < cols.size(); ++k) {
      m.col_index.push_back(cols[k]);
      m.value.push_back(values[k]);
    }
    m.row_start.push_back(m.col_index.size());
    m.row_lower.push_back(lower);
    m.row_upper.push_back(upper);
    ++m.nrows;
  }
};

struct outcome_t {
  status_t status;
  // Largest violation of a row of the model by the postsolved point of the reduced model at
  // its lower bounds; -1 without a reduced model.
  double violation = -1.;
  std::vector<double> x;
};

outcome_t run(const model_t& m, int bits)
{
  mode_guard_t guard(bits);
  options_t opt;
  result_t r = presolve(m, opt);
  outcome_t out{r.status, -1., {}};
  if (r.status == status_t::infeasible || r.status == status_t::unbounded_or_infeasible) {
    return out;
  }
  std::vector<double> reduced(r.reduced.ncols);
  for (int32_t j = 0; j < r.reduced.ncols; ++j) {
    reduced[j] = std::isfinite(r.reduced.col_lower[j]) ? r.reduced.col_lower[j] : 0.;
  }
  r.postsolve.postsolve(reduced, out.x);
  out.violation = 0.;
  for (int32_t i = 0; i < m.nrows; ++i) {
    double activity = 0.;
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      activity += m.value[e] * out.x[m.col_index[e]];
    }
    double v = std::fmax(m.row_lower[i] - activity, activity - m.row_upper[i]);
    if (v > out.violation) { out.violation = v; }
  }
  return out;
}

// The four models of the code verifier (t_clamp2.cpp): two candidates of one round cross by
// more than the tolerance in the units of the column and by less in the units of their rows.
std::vector<model_t> clamp_models()
{
  std::vector<model_t> models;
  {
    builder_t b;
    b.col(-10., 10.);
    b.row({0}, {1e-3}, -inf, 5e-3);
    b.row({0}, {1e-3}, 5.0005e-3, inf);
    models.push_back(b.m);
  }
  {
    builder_t b;
    b.col(-10., 10.);
    b.row({0}, {1e-3}, 5.0005e-3, inf);
    b.row({0}, {1e-3}, -inf, 5e-3);
    models.push_back(b.m);
  }
  {
    builder_t b;
    b.col(-10., 10.);
    b.row({0}, {1e-6}, -inf, 5.4e-6);
    b.row({0}, {1e-6}, 5.6e-6, inf);
    models.push_back(b.m);
  }
  {
    builder_t b;
    b.col(0., 1., true);
    b.col(0., 1., true);
    b.col(0., 1., true);
    b.row({0, 1}, {1., 1.}, -inf, 0.);
    b.row({0, 2}, {-1e-7, 1.}, -inf, -1e-7);
    models.push_back(b.m);
  }
  return models;
}

// The four models of the validity critique (t_cross.cpp): the crossing is within the tolerance
// in the units of the column and far beyond it in the units of one row.
std::vector<model_t> cross_models()
{
  std::vector<model_t> models;
  {
    builder_t b;
    b.col(-1., 1.);
    b.row({0}, {1e4}, 5e-3, inf);
    b.row({0}, {1.}, -inf, 0.);
    models.push_back(b.m);
  }
  {
    builder_t b;
    b.col(-1., 1.);
    b.row({0}, {1.}, -inf, 0.);
    b.row({0}, {1e4}, 5e-3, inf);
    models.push_back(b.m);
  }
  {
    builder_t b;
    b.col(0., 0x1p-21);
    b.col(0., 1.);
    b.col(0., 1.);
    b.row({0, 1}, {1., 1.}, -inf, 0.);
    b.row({0, 2}, {8192., 1.}, 1. + 0x1p-8, inf);
    models.push_back(b.m);
  }
  {
    builder_t b;
    b.col(0., 0x1p-21);
    b.col(0., 1.);
    b.col(0., 1.);
    b.row({0, 2}, {8192., 1.}, 1. + 0x1p-8, inf);
    b.row({0, 1}, {1., 1.}, -inf, 0.);
    models.push_back(b.m);
  }
  return models;
}

constexpr int measured = proto::batch_propagation | proto::batch_row_rules | proto::ascending_lists;

}  // namespace

// AM-1: today's engine ends these models with a point inside the tolerance. The batch round
// without the amendment calls them infeasible, with it the column takes the upper candidate,
// the cut row stays and its next visit accepts the point in its own units.
GPRS_TEST(proto_am1_clamp_models)
{
  for (const model_t& m : clamp_models()) {
    outcome_t today = run(m, 0);
    GPRS_CHECK(today.status == status_t::reduced_to_empty);
    GPRS_CHECK(today.violation <= 1e-6);
    GPRS_CHECK(run(m, measured).status == status_t::infeasible);
    GPRS_CHECK(run(m, measured | proto::am2_round_first).status == status_t::infeasible);
    for (int bits : {measured | proto::am1_no_verdict,
                     measured | proto::am1_no_verdict | proto::am2_round_first}) {
      outcome_t batch = run(m, bits);
      GPRS_CHECK(batch.status == status_t::reduced_to_empty);
      GPRS_CHECK(batch.violation <= 1e-6);
      // The point can be another one than today's: the batch takes the upper candidate
      // (x = 5 in the second model), today's loop the candidate of the row it visits first.
      GPRS_CHECK(std::fabs(batch.violation - today.violation) <= 1e-12);
    }
  }
}

// The repair of the validity critique: without it (bit 32) a row whose candidate was cut is
// deleted and the point violates it by 5e-3 or 3.9e-3. With it the row stays and its next
// visit decides in its own units: infeasible, as the models are in exact arithmetic. Today's
// engine gives that or a point inside the tolerance, by the order of the rows.
GPRS_TEST(proto_cross_models)
{
  for (const model_t& m : cross_models()) {
    outcome_t today = run(m, 0);
    GPRS_CHECK(today.status == status_t::infeasible || today.violation <= 1e-6);
    outcome_t designer = run(m, measured | proto::no_repair);
    GPRS_CHECK(designer.status == status_t::reduced_to_empty);
    GPRS_CHECK(designer.violation > 1e-3);
    GPRS_CHECK(run(m, measured).status == status_t::infeasible);
    GPRS_CHECK(run(m, measured | proto::am1_no_verdict | proto::am2_round_first).status ==
               status_t::infeasible);
  }
}

// AM-2 (d): 1e4 x >= 20000.004 with x integer. Its candidate 2.0000004 rounds to 2; the row is
// honoured against the rounded candidate and deleted, in every position, and the call ends.
// The point x = 2 violates the row by 0.004: the defect of today's engine that the amendment
// names, the same in every position.
GPRS_TEST(proto_am2_integer_singleton_row)
{
  builder_t b;
  b.col(0., 10., true);
  b.row({0}, {1e4}, 20000.004, inf);
  outcome_t today = run(b.m, 0);
  GPRS_CHECK(today.status == status_t::reduced_to_empty);
  GPRS_CHECK_EQ(today.x[0], 2.);
  for (int bits : {measured,
                   measured | proto::am2_round_first,
                   measured | proto::am1_no_verdict | proto::am2_round_first}) {
    outcome_t batch = run(b.m, bits);
    GPRS_CHECK(batch.status == status_t::reduced_to_empty);
    GPRS_CHECK(batch.x == today.x);
  }
}

// Two rows that give one column the bounds -0 and +0: the first candidate in the order of the
// rows wins among equal values, as in today's loop, with and without rounding first.
GPRS_TEST(proto_signed_zero)
{
  for (bool minus_first : {true, false}) {
    builder_t b;
    b.col(-1., 1.);
    b.col(0., 1.);
    b.col(0., 1.);
    b.m.cost = {1., 1., 1.};
    if (minus_first) {
      b.row({0}, {-1.}, -inf, 0.);
      b.row({0}, {1.}, 0., inf);
    } else {
      b.row({0}, {1.}, 0., inf);
      b.row({0}, {-1.}, -inf, 0.);
    }
    b.row({0, 1, 2}, {1., 1., 1.}, 1., 2.5);
    options_t opt;
    opt.primal_only = true;
    uint64_t today  = presolve(b.m, opt).hash;
    for (int bits : {measured, measured | proto::am1_no_verdict | proto::am2_round_first}) {
      mode_guard_t guard(bits);
      GPRS_CHECK_EQ(presolve(b.m, opt).hash, today);
    }
  }
}

// A step file holds the state the step found: read back, it has the hash the file states.
GPRS_TEST(proto_step_file_round_trip)
{
  builder_t b;
  for (int32_t j = 0; j < 6; ++j) {
    b.col(0., 4. + j, j % 2 == 0);
  }
  b.row({0, 1, 2}, {1., 2., 1.}, -inf, 3.);
  b.row({1, 3}, {1., -1.}, 0., inf);
  b.row({2, 4, 5}, {2., 1., 1.}, 1., 6.);
  b.row({5}, {2.}, -inf, 3.);
  std::error_code ec;
  std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
  GPRS_REQUIRE(!ec);
  std::string name = "gprs_proto_step_test";
  {
    mode_guard_t guard(measured);
    proto::counters_t counters = proto::counters();
    proto::counters()          = proto::counters_t();
    step_dump::configure(dir.string(), "rows:0:0,prop:0:0", name);
    options_t opt;
    presolve(b.m, opt);
    step_dump::configure("", "none", name);
    proto::counters() = counters;
  }
  for (const char* family : {".rows", ".prop"}) {
    std::string path = (dir / (name + family + ".c0.s0.step")).string();
    step_dump::file_t file;
    std::string error;
    GPRS_REQUIRE(file.load(path, error));
    GPRS_CHECK_EQ(file.scalar<int32_t>("meta/batch_mode"), measured);
    GPRS_CHECK_EQ(file.get<int32_t>("list").size(), (size_t)4);
    model_t empty;
    empty.row_start.push_back(0);
    state_t st(empty, tolerances_t());
    GPRS_REQUIRE(step_dump::read_state(file, "before/", st, error));
    GPRS_CHECK_EQ(st.nrows, 4);
    GPRS_CHECK_EQ(st.ncols, 6);
    GPRS_CHECK_EQ(state_hash(st), file.word("meta/state_hash_before"));
    GPRS_CHECK(file.find("status/state_hash_after") != nullptr);
    GPRS_CHECK(file.find("after/col_lower") != nullptr);
    std::remove(path.c_str());
  }
  std::remove((dir / (name + ".steps.csv")).string().c_str());
}
