/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gprs/assert.hpp>
#include <gprs/probe.hpp>

#include <cstdlib>
#include <cstring>

namespace gprs {
namespace probe {

int g_mode = -1;

int init_mode()
{
  const char* text = std::getenv("GPRS_PROBE");
  g_mode           = text ? std::atoi(text) : 0;
  if (g_mode < 0) { g_mode = 0; }
  return g_mode;
}

void set_mode(int value) { g_mode = value < 0 ? 0 : value; }

uint32_t g_step_cap = 0;

void set_step_cap(uint32_t value) { g_step_cap = value == 0 ? UINT32_MAX : value; }

uint32_t init_step_cap()
{
  const char* text = std::getenv("GPRS_STEP_CAP");
  set_step_cap(text ? (uint32_t)std::strtoul(text, nullptr, 10) : 16);
  return g_step_cap;
}

namespace {

struct slot_t {
  const char* name = nullptr;
  int64_t value    = 0;
};

slot_t g_slots[max_counters];
int g_used = 0;

}  // namespace

int64_t& counter(const char* name)
{
  for (int k = 0; k < g_used; ++k) {
    if (g_slots[k].name == name) { return g_slots[k].value; }
  }
  for (int k = 0; k < g_used; ++k) {
    if (std::strcmp(g_slots[k].name, name) == 0) { return g_slots[k].value; }
  }
  gprs_assert(g_used < max_counters);
  g_slots[g_used].name  = name;
  g_slots[g_used].value = 0;
  return g_slots[g_used++].value;
}

void reset_counters()
{
  for (int k = 0; k < g_used; ++k) {
    g_slots[k].value = 0;
  }
}

int counters(const char** names, int64_t* values, int capacity)
{
  int n = g_used < capacity ? g_used : capacity;
  for (int k = 0; k < n; ++k) {
    names[k]  = g_slots[k].name;
    values[k] = g_slots[k].value;
  }
  return n;
}

}  // namespace probe
}  // namespace gprs
