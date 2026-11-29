/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The comparison of two states, array by array: "device equals host" is tested with it. A test
// aid: no part of the engine calls it.

#include <gprs/state.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace gprs {

// The arrays of state_t that a state build fills, all on its memory resource:
// for_each_state_array visits them first, in the order of state.hpp.
constexpr int32_t state_arrays = 45;
// The arrays that are reserved and empty (the row account): visited next.
constexpr int32_t reserved_state_arrays = 2;

namespace detail {

template <typename State, typename F>
void visit_frontier(State& frontier, const char* name, F& visit)
{
  std::string label = std::string(name) + ".pending";
  visit(label.c_str(), frontier.pending);
  for (size_t l = 0; l < frontier.list.size(); ++l) {
    label = std::string(name) + ".list[" + std::to_string(l) + "]";
    visit(label.c_str(), frontier.list[l]);
  }
}

// State is state_t or const state_t.
template <typename State, typename F>
void visit_state_arrays(State& st, F& visit)
{
  visit("csr.start", st.csr.start);
  visit("csr.used", st.csr.used);
  visit("csr.capacity", st.csr.capacity);
  visit("csr.size", st.csr.size);
  visit("csr.index", st.csr.index);
  visit("csr.value", st.csr.value);
  visit("csr.twin", st.csr.twin);
  visit("csc.start", st.csc.start);
  visit("csc.used", st.csc.used);
  visit("csc.capacity", st.csc.capacity);
  visit("csc.size", st.csc.size);
  visit("csc.index", st.csc.index);
  visit("csc.value", st.csc.value);
  visit("csc.twin", st.csc.twin);
  visit("row_lower", st.row_lower);
  visit("row_upper", st.row_upper);
  visit("row_alive", st.row_alive);
  visit("row_free_size", st.row_free_size);
  visit("row_version", st.row_version);
  visit("row_singletons", st.row_singletons);
  visit("min_act.hi", st.min_act.hi);
  visit("min_act.lo", st.min_act.lo);
  visit("min_act.inf_count", st.min_act.inf_count);
  visit("min_act.inf_slot", st.min_act.inf_slot);
  visit("min_act.max_term", st.min_act.max_term);
  visit("min_act.updates", st.min_act.updates);
  visit("max_act.hi", st.max_act.hi);
  visit("max_act.lo", st.max_act.lo);
  visit("max_act.inf_count", st.max_act.inf_count);
  visit("max_act.inf_slot", st.max_act.inf_slot);
  visit("max_act.max_term", st.max_act.max_term);
  visit("max_act.updates", st.max_act.updates);
  visit("col_lower", st.col_lower);
  visit("col_upper", st.col_upper);
  visit("cost", st.cost);
  visit("col_type", st.col_type);
  visit("col_status", st.col_status);
  visit("down_locks", st.down_locks);
  visit("up_locks", st.up_locks);
  visit("implied_lower", st.implied_lower);
  visit("implied_upper", st.implied_upper);
  visit("implied_lower_row", st.implied_lower_row);
  visit("implied_upper_row", st.implied_upper_row);
  visit("implied_lower_version", st.implied_lower_version);
  visit("implied_upper_version", st.implied_upper_version);
  visit("row_left", st.row_left);
  visit("row_err", st.row_err);
  visit_frontier(st.row_frontier, "row_frontier", visit);
  visit_frontier(st.col_frontier, "col_frontier", visit);
}

}  // namespace detail

// Calls visit(name, array) for every array member of a state: the state_arrays arrays that a
// build fills and the reserved_state_arrays reserved ones, all on its memory resource
// (array_t), then of each of the two frontiers the mask (a vector) and every list (a vector).
// `name` is the member as the source writes it ("csc.twin", "row_frontier.list[3]") and is valid
// during the call only. This is the one list of the array members of state_t: a member that is
// added to state_t gets its line here, or in the scalars of compare_states (state_compare.cpp does
// not compile until it has one of the two). Not visited: lane_scratch, whose content is no part of
// a state.
template <typename F>
void for_each_state_array(state_t& st, F&& visit)
{
  detail::visit_state_arrays(st, visit);
}
template <typename F>
void for_each_state_array(const state_t& st, F&& visit)
{
  detail::visit_state_arrays(st, visit);
}

// What compare_states found for one array of the list.
struct array_difference_t {
  std::string name;
  // Elements in each state; a difference of the lengths is the difference of the array, and
  // its elements are then not compared.
  int64_t length_a = 0;
  int64_t length_b = 0;
  // Elements whose bytes differ, and the first of them (-1 when none).
  int64_t different = 0;
  int64_t first     = -1;
  // NaN in a floating-point array, per state, and the first in either (-1 when none).
  int64_t nan_a     = 0;
  int64_t nan_b     = 0;
  int64_t first_nan = -1;
};

struct state_comparison_t {
  // Arrays of the list that were compared: the same number for every two states of today's
  // list sizes.
  int32_t arrays = 0;
  // The arrays with a difference or a NaN, in the order of the list.
  std::vector<array_difference_t> differences;
  // The scalars that differ, each as "name: a against b".
  std::vector<std::string> scalars;
  // NaN in all floating-point arrays of both states.
  int64_t nan = 0;
  bool equal  = false;
};

// Walks the list of for_each_state_array over both states: for each array the lengths first and
// then the bytes (memcmp), the lists in their order, the two masks; then the scalars (sizes,
// tolerances, the offset pair, the counters of live rows, columns and entries, the three change
// counters, the number of lists) and the length of lane_scratch. A NaN in a floating-point array
// of either state is a failure of its own, also where both states hold the same bits: no stored
// double of a state is a NaN.
// Not compared: the content of lane_scratch, slot_visits and the memory resource.
state_comparison_t compare_states(const state_t& a, const state_t& b);

// The same; `report` gets one line per array and per scalar that differs and is empty when the
// states are equal. True when they are equal.
bool compare_states(const state_t& a, const state_t& b, std::string& report);

}  // namespace gprs
