/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The models that a seed of the campaign tools stands for, held to stored values: a build on
// any machine fails here when its generator gives another model for a seed than the build that
// wrote the table. A failing seed of a campaign on one machine is reproduced on another only
// when both generate the same model for it, and they did not for the profile scale_chain until
// 2026-11-29: two draws in one sum, whose order the compiler chooses, came out in one order
// with Apple clang and in the other with GCC (results/numeric/gen_order/README.txt).
//
// The table holds, per set of flags of tools/gprs_fuzz.cpp that change the model of a seed and
// per profile, one hash over the cases of 1,000 seeds: the model that the presolve gets, the
// base model, the row and column factors and, for the profile scale_chain, the point and the
// kind that its generator hands to the verdicts. Its values are those of the Mac build (Apple
// clang, arm64) of commit 10a797db8, before the two draws got their statements.
//
// When a test of this file fails:
// - after a change that is meant to give a seed another model (a new knob that draws where it is
//   off, a profile changed in place): a seed of a stored campaign no longer gives its model. If
//   that is accepted, run the tests with GPRS_GENERATOR_MODELS_PRINT=1, which prints the table
//   of the build, and take it from a build that passed before the change.
// - without such a change, or on one machine only: the generator draws in an order that the
//   language does not fix, or depends on the machine in another way. tools/draw_order_scan.py
//   finds the first, tools/generator_check.sh and gprs_ident --verbose the seeds.
//
// tools/gprs_fuzz.cpp and tools/gprs_ident.cpp are parts of this file, each inside a namespace,
// so that the profiles, the flags and the copies of them in the identity tool are the ones the
// tools run. For that every header of the two tools is included here first: a header that one
// of them gets later has to be added to the list below.

#include "../check/structure_check.hpp"
#include "../tools/option_flags.hpp"
#include "../tools/scale_cases.hpp"
#include "../tools/switch_values.hpp"
#include "harness.hpp"
#include "oracle.hpp"

#include <gprs/io.hpp>
#include <gprs/presolve.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

// The parts of the tools that this file does not call. No pop, as in tools/gprs_numeric.cpp.
#pragma GCC diagnostic ignored "-Wunused-function"

namespace campaign_tool {
#include "../tools/gprs_fuzz.cpp"  // NOLINT
}  // namespace campaign_tool

namespace identity_tool {
#include "../tools/gprs_ident.cpp"  // NOLINT
}  // namespace identity_tool

using namespace gprs;
using gprs_tools::taken_t;
using oracle::case_t;
using oracle::generator_options_t;

namespace {

using hash_t = identity_tool::fnv_t;

template <typename value_t>
void add_all(hash_t& h, const std::vector<value_t>& values)
{
  h.add((uint64_t)values.size());
  for (const value_t& v : values) {
    h.add(v);
  }
}

void add_model(hash_t& h, const model_t& m)
{
  h.add(m.nrows);
  h.add(m.ncols);
  add_all(h, m.row_start);
  add_all(h, m.col_index);
  add_all(h, m.value);
  add_all(h, m.row_lower);
  add_all(h, m.row_upper);
  add_all(h, m.col_lower);
  add_all(h, m.col_upper);
  add_all(h, m.cost);
  add_all(h, m.col_type);
  h.add(m.objective_offset);
}

// The flags of gprs_fuzz that change the model of a seed.
struct flags_t {
  const char* name;
  bool columns;
  bool singletons;
  bool probing;
  bool wide;
  bool skew;
  bool skew_singletons;
  bool skew_kept;
};

// The eleven sets of a gate campaign (tools/node_cross_check.sh); --switches changes no model.
// The first five are the sets that gprs_ident has as well.
const flags_t flag_sets[] = {
  {"no flag", false, false, false, false, false, false, false},
  {"--columns", true, false, false, false, false, false, false},
  {"--singletons", false, true, false, false, false, false, false},
  {"--probing", false, false, true, false, false, false, false},
  {"--probing-wide", false, false, true, true, false, false, false},
  {"--skew", false, false, false, false, true, false, false},
  {"--skew-singletons", false, false, false, false, true, true, false},
  {"--skew-kept", false, false, false, false, true, false, true},
  {"--skew --columns", true, false, false, false, true, false, false},
  {"--skew --columns --singletons", true, true, false, false, true, false, false},
  {"--skew-kept --columns", true, false, false, false, true, false, true},
};
constexpr int32_t flag_set_count      = sizeof(flag_sets) / sizeof(flag_sets[0]);
constexpr int32_t identity_flag_count = 5;

const char* const profile_names[] = {"default",
                                     "integer",
                                     "equations",
                                     "parallel",
                                     "scaled",
                                     "open_ends",
                                     "dense",
                                     "binary",
                                     "parallel_equations",
                                     "bounded_continuous",
                                     "huge_parallel",
                                     "huge_equations",
                                     "parallel_scale",
                                     "scale_pair",
                                     "scale_chain"};
constexpr int32_t profile_count   = sizeof(profile_names) / sizeof(profile_names[0]);

// 500 seeds from each: the first seed of the comparison of the two machines and one more.
const uint64_t first_seeds[]     = {5500000000000ull, 20261129000000ull};
constexpr uint64_t seeds_per_run = 500;

// The functions of one tool that make the model of a seed.
struct tool_t {
  generator_options_t (*with_columns)(generator_options_t);
  generator_options_t (*with_probing)(generator_options_t, bool);
  case_t (*add_singletons)(const case_t&, uint64_t, const generator_options_t&);
};

const tool_t campaign = {
  campaign_tool::with_columns, campaign_tool::with_probing, campaign_tool::add_singletons};
const tool_t identity = {
  identity_tool::with_columns, identity_tool::with_probing, identity_tool::add_singletons};

// The hash over the cases of the seeds of one profile, each made as the main loop of the tool
// makes it; the skew options are those of gprs_fuzz.
uint64_t models_hash(const tool_t& tool,
                     const char* profile,
                     const generator_options_t& options,
                     const flags_t& f)
{
  hash_t h;
  generator_options_t generator = f.columns ? tool.with_columns(options) : options;
  bool pairs                    = !std::strcmp(profile, gprs_tools::scale_pair_profile);
  bool chains                   = !std::strcmp(profile, gprs_tools::scale_chain_profile);
  if (f.probing) { generator = tool.with_probing(generator, f.wide); }
  std::vector<double> accepted;
  taken_t taken = taken_t::no;
  campaign_tool::skew_counts_t counts;
  for (uint64_t first : first_seeds) {
    for (uint64_t seed = first; seed < first + seeds_per_run; ++seed) {
      case_t c = pairs    ? gprs_tools::scale_pair_case(seed)
                 : chains ? gprs_tools::scale_chain_case(seed, accepted, taken)
                          : oracle::generate(seed, generator);
      if (f.singletons && !pairs && !chains) { c = tool.add_singletons(c, seed, options); }
      if (f.skew && !pairs && !chains) {
        c = campaign_tool::skew_rows(c, seed, options, f.skew_singletons, f.skew_kept, counts);
      }
      add_model(h, c.model);
      add_model(h, c.base);
      add_all(h, c.row_scale);
      add_all(h, c.col_scale);
      if (chains) {
        add_all(h, accepted);
        h.add((int32_t)taken);
      }
    }
  }
  return h.h;
}

// By set of flags and by profile, in the order of flag_sets and of profile_names.
// clang-format off
const uint64_t stored[flag_set_count][profile_count] = {
  // no flag
  {
    0x9e8792fe63271be7ull, 0x5cf270d2a474f196ull, 0x511ed6cd1de40163ull, 0x23d3af7e6bc2c483ull,
    0x286743ecb88e5c1eull, 0x13c1bd1a31c129b0ull, 0x0511c10dc4fb248aull, 0x573e59c1e642a099ull,
    0xf8c3c4866f5fe642ull, 0x4e201f585c84fa92ull, 0x72dd414df44f7761ull, 0xd5bee69b1d710187ull,
    0xfdb52a58e086eeb1ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --columns
  {
    0x697367a87f204fd0ull, 0x3b6f551e071c875cull, 0x4e529c273e22051full, 0x62529464f2a321f2ull,
    0xe3be9101cc13a4dfull, 0xe4a338cfb9a40739ull, 0x87a01aca6e5dcaaeull, 0xfb8ece09998e694aull,
    0x667e264f20ac20c0ull, 0xc1b28cfc4fd75544ull, 0x3e2a509a66c643a6ull, 0xf7b5b189f6103e2aull,
    0x38e32831eb4ddb65ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --singletons
  {
    0xab20f89c424d213cull, 0x9d65aa7cfb07be3eull, 0x182bbf2134df4cbeull, 0x2ccf2d3d8acb5c5aull,
    0xf0d136d70454925dull, 0xbd92d98dd5e61a74ull, 0xe66d74f748a5620aull, 0xe6192e2a99152eabull,
    0xff291ea103bc346bull, 0x5d37bdd4079b4e16ull, 0x216a08b78f61d28aull, 0x4395cecd7f70486dull,
    0x28c9219535495a88ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --probing
  {
    0x9848fb73d701a790ull, 0x3677dbfb711261d6ull, 0x7b4ce6f6a6a7d89eull, 0x11d08162cafefc47ull,
    0x1a69dd4622b4368cull, 0xac8ec0154c89b356ull, 0xb0da64de199c5c5eull, 0x2e360154de8af1f9ull,
    0xbb88347c2903775dull, 0xbaba9469088c3d1full, 0x8c99199b35c6598bull, 0xe50c55b380b3f24eull,
    0xdd81cbc0271172e7ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --probing-wide
  {
    0xc95da7717f65ee04ull, 0x3677dbfb711261d6ull, 0x9e639b8bcece0320ull, 0x2c94ec49d51d3ca7ull,
    0x8e863c9d2cdae67dull, 0x0de7fc1f70275bbaull, 0xa3adc716b35747daull, 0xc63064a43bdc7b7full,
    0xd6ef54720480ba39ull, 0xfb36d921ef40646full, 0x0f8e5506cad4ab45ull, 0xd6feba6841da6408ull,
    0x7c76ca3e4ee25123ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --skew
  {
    0xb43bced9e71b671eull, 0xec0ab80e15e1dc0aull, 0x27fcdc9a0836527aull, 0x38413beac2788e1aull,
    0x286743ecb88e5c1eull, 0xd9a6227ce8c20758ull, 0xd9bc684487549e32ull, 0x2c531c99a11a67bcull,
    0x54b3c0c6a76d2987ull, 0xced04b10ea31d5ebull, 0xb9695d1ba93dc609ull, 0xb368dfd149a85196ull,
    0x0b4fd250c90c8798ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --skew-singletons
  {
    0xf65ff0e298174f60ull, 0x8209e1bfa6f221e4ull, 0xb7bafeff1a8f1164ull, 0xc9369ba3f2ae43eeull,
    0x286743ecb88e5c1eull, 0xeaad18b22b06cbacull, 0x2cc12942232fa92aull, 0x08eacdd70d3bbd9cull,
    0x2e3b7b3898359f8dull, 0x8036595ade22e5adull, 0xe1946529d35ea8e3ull, 0xb105f28dcebf951eull,
    0x0633fbeebbdc69caull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --skew-kept
  {
    0xc54736f828ade7c2ull, 0x03a83f41de10a5e7ull, 0x31ebc18870b38be2ull, 0xd3a697a8c5a84b1bull,
    0x286743ecb88e5c1eull, 0xfa74bac4c68ccc78ull, 0x8c137baf11b86d0bull, 0xd33cf7ecf656f059ull,
    0x12f36070ce273787ull, 0x7633cf72465a6eaaull, 0xc732ac8021427de1ull, 0x62cb583dca3a777full,
    0x3f4d0815b4ebde85ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --skew --columns
  {
    0x63f9db2fc3746ad8ull, 0xd8d4a3a62344eb24ull, 0xa220c10adf90e563ull, 0xe0e611b594ac3a33ull,
    0xe3be9101cc13a4dfull, 0x78fffdbd375e1068ull, 0xa6048fb4d8d8db1bull, 0x353888e93e0dedffull,
    0xf158d3b18d744285ull, 0xfec9ed0083478fb5ull, 0xc9ea61a5fa6f9b6bull, 0xa1b6bd00702c6a4full,
    0xac822d1ee02500b0ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --skew --columns --singletons
  {
    0xe8f2d327328adea6ull, 0x1169eefdd5dc4787ull, 0xbc44656110fe3034ull, 0xac0fa60b9390c55cull,
    0x6abc65a71703236cull, 0xa9c83db655d35734ull, 0x3f986f15619500a6ull, 0x41b82988ebc04fe9ull,
    0xa9a03d5a542d1debull, 0x4cbb6b2c7e6114efull, 0x0e529a7c92ed45b0ull, 0xa40ee50db72390d6ull,
    0xdabb54d4db263184ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
  // --skew-kept --columns
  {
    0x380e0a9ec4847015ull, 0xd3b6abed4f8677b1ull, 0x24ce05717ebabb6bull, 0xbf9e7d1821e1fd66ull,
    0xe3be9101cc13a4dfull, 0x25d56f5ae1da830cull, 0x77cf0c11d061e25eull, 0x06f80054b5c024afull,
    0x4e73a14e44f6af55ull, 0x473a0f67af162c91ull, 0xd77e3034e4e430b2ull, 0x4f10805c3dd9e37full,
    0x1fb88ef09a15ec81ull, 0xfb89640766f951a9ull, 0xf3d20f14d105fab4ull,
  },
};
// clang-format on

// The fields that variant() of the tools sets.
void add_options(hash_t& h, const options_t& o)
{
  h.add((uint8_t)o.primal_only);
  for (bool on : o.enabled) {
    h.add((uint8_t)on);
  }
  for (bool on : o.sub_enabled) {
    h.add((uint8_t)on);
  }
  h.add((int32_t)o.merge_integers);
  h.add((double)o.rebuild_dead_fraction);
  h.add((double)o.rebuild_fixed_fraction);
  for (const budget_t& b : o.budget) {
    h.add((double)b.passes);
    h.add((double)b.stall_passes);
    h.add((int64_t)b.floor);
  }
  h.add((int64_t)o.max_rounds);
  h.add((int64_t)o.max_cascade_passes);
  h.add((int64_t)o.parallel_bucket_limit);
  h.add((double)o.pivot_growth_limit);
  h.add((double)o.saved_row_factor);
  h.add((double)o.alias_scale_limit);
  h.add((double)o.probing_balance);
}

}  // namespace

GPRS_TEST(generator_models_of_a_seed_are_the_stored_ones)
{
  std::vector<campaign_tool::profile_t> profiles = campaign_tool::profiles();
  GPRS_REQUIRE((int32_t)profiles.size() == profile_count);
  bool print = std::getenv("GPRS_GENERATOR_MODELS_PRINT") != nullptr;
  for (int32_t f = 0; f < flag_set_count; ++f) {
    if (print) { std::printf("  // %s\n  {", flag_sets[f].name); }
    for (int32_t p = 0; p < profile_count; ++p) {
      GPRS_REQUIRE(!std::strcmp(profiles[p].name, profile_names[p]));
      uint64_t h = models_hash(campaign, profiles[p].name, profiles[p].options, flag_sets[f]);
      if (print) {
        std::printf("%s0x%016llxull,", p % 4 == 0 ? "\n    " : " ", (unsigned long long)h);
      } else if (h != stored[f][p]) {
        char text[300];
        std::snprintf(text,
                      sizeof(text),
                      "profile %s, %s: the models of the seeds are not the stored ones (hash "
                      "%016llx, stored %016llx); see the top of this file",
                      profile_names[p],
                      flag_sets[f].name,
                      (unsigned long long)h,
                      (unsigned long long)stored[f][p]);
        test::fail(__FILE__, __LINE__, text);
      }
    }
    if (print) { std::printf("\n  },\n"); }
  }
}

// The profile table, --columns, --probing, --singletons and the options of a seed are copies in
// tools/gprs_ident.cpp: a model of the identity tool is the model of the campaign tool.
GPRS_TEST(generator_models_of_the_identity_tool_are_those_of_the_campaign_tool)
{
  std::vector<campaign_tool::profile_t> profiles = campaign_tool::profiles();
  std::vector<identity_tool::profile_t> copies   = identity_tool::profiles();
  GPRS_REQUIRE(profiles.size() == copies.size());
  for (size_t p = 0; p < profiles.size(); ++p) {
    GPRS_REQUIRE(!std::strcmp(profiles[p].name, copies[p].name));
    for (int32_t f = 0; f < identity_flag_count; ++f) {
      uint64_t ours   = models_hash(campaign, profiles[p].name, profiles[p].options, flag_sets[f]);
      uint64_t theirs = models_hash(identity, copies[p].name, copies[p].options, flag_sets[f]);
      if (ours != theirs) {
        test::fail(__FILE__,
                   __LINE__,
                   std::string("profile ") + profiles[p].name + ", " + flag_sets[f].name +
                     ": gprs_ident makes other models than gprs_fuzz");
      }
    }
  }
  for (uint64_t first : first_seeds) {
    for (uint64_t seed = first; seed < first + 2 * seeds_per_run; ++seed) {
      hash_t ours, theirs;
      add_options(ours, campaign_tool::variant(seed));
      add_options(theirs, identity_tool::variant(seed));
      GPRS_CHECK_EQ(ours.h, theirs.h);
    }
  }
}
