/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#ifdef GPRS_TRACE

// Measurement only; see include/gprs/trace.hpp.

#include <gprs/state.hpp>
#include <gprs/trace.hpp>

#include <cstring>

namespace gprs {
namespace trace {

tracer_t g;

namespace {

inline double since(clock_t_::time_point t)
{
  return std::chrono::duration<double>(clock_t_::now() - t).count();
}

inline int32_t line_of(uint8_t kind) { return kind == k_row ? 0 : 1; }

// Batches of a greedy pass in the order of the units, 64 at most; a unit that conflicts with a
// unit of each of them is counted as over.
struct colouring_t {
  int64_t in_batch[64]  = {};
  int64_t weight_batch1 = 0;
  int64_t over          = 0;
  int32_t batches       = 0;

  void take(uint64_t forbidden, int64_t weight, int32_t& colour)
  {
    if (~forbidden == 0) {
      ++over;
      colour = -1;
      return;
    }
    colour = __builtin_ctzll(~forbidden);
    ++in_batch[colour];
    if (colour == 0) { weight_batch1 += weight; }
    if (colour + 1 > batches) { batches = colour + 1; }
  }

  int64_t upto(int32_t n) const
  {
    int64_t sum = 0;
    for (int32_t b = 0; b < n && b < 64; ++b) {
      sum += in_batch[b];
    }
    return sum;
  }
};

using scheme_t = tracer_t::scheme_t;

// The batches of a unit that are closed to it under the scheme, as a mask.
// Reservation (the table of DESIGN.md section 4): a write conflicts with every read and write
// of the cell by another unit. Strict: two units conflict when both touch the same row or the
// same column, whatever they do with it. Merge: as reservation, but two writes of one cell
// conflict only when one of them is exclusive.
// Floored: a unit also comes after the batch of every earlier unit that wrote a cell it reads,
// so that it is never placed before the change it was found on.
uint64_t forbidden(const scheme_t& s, size_t begin, size_t end)
{
  uint64_t mask = 0;
  int32_t floor = 0;
  for (size_t k = begin; k < end; ++k) {
    uint8_t kind   = g.tag[k] & m_kind;
    bool write     = g.tag[k] & m_write;
    bool exclusive = g.tag[k] & m_exclusive;
    uint32_t id    = g.cell[k];
    if (s.floored && !write && s.wbatch[kind][id] > floor) { floor = s.wbatch[kind][id]; }
    if (s.rule == 1) {
      mask |= s.lmask[line_of(kind)][id];
    } else if (s.rule == 0) {
      mask |= s.wmask[kind][id];
      if (write) { mask |= s.rmask[kind][id]; }
    } else if (!write) {
      mask |= s.wmask[kind][id];
    } else if (exclusive) {
      mask |= s.wmask[kind][id] | s.rmask[kind][id];
    } else {
      mask |= s.xmask[kind][id] | s.rmask[kind][id];
    }
  }
  if (floor >= 64) { return ~(uint64_t)0; }
  if (floor > 0) { mask |= ((uint64_t)1 << floor) - 1; }
  return mask;
}

void mark(scheme_t& s, size_t begin, size_t end, int32_t colour)
{
  uint64_t bit  = colour >= 0 ? (uint64_t)1 << colour : 0;
  uint8_t batch = colour >= 0 ? colour + 1 : 65;
  for (size_t k = begin; k < end; ++k) {
    uint8_t kind = g.tag[k] & m_kind;
    bool write   = g.tag[k] & m_write;
    uint32_t id  = g.cell[k];
    if (s.rule == 1) { s.lmask[line_of(kind)][id] |= bit; }
    if (write) {
      if (s.rule != 1) { s.wmask[kind][id] |= bit; }
      if (s.rule == 2 && (g.tag[k] & m_exclusive)) { s.xmask[kind][id] |= bit; }
      if (s.floored && s.wbatch[kind][id] < batch) { s.wbatch[kind][id] = batch; }
    } else if (s.rule != 1) {
      s.rmask[kind][id] |= bit;
    }
  }
}

void reset(scheme_t& s)
{
  for (size_t k = 0; k < g.cell.size(); ++k) {
    uint8_t kind = g.tag[k] & m_kind;
    uint32_t id  = g.cell[k];
    if (s.rule == 1) {
      s.lmask[line_of(kind)][id] = 0;
    } else {
      s.wmask[kind][id] = 0;
      s.rmask[kind][id] = 0;
      if (s.rule == 2) { s.xmask[kind][id] = 0; }
    }
    if (s.floored) { s.wbatch[kind][id] = 0; }
  }
}

void analyse_units()
{
  size_t n_units = g.unit_end.size();
  if (n_units == 0) { return; }
  constexpr int32_t level_bins    = 8;
  int64_t level_units[level_bins] = {}, level_weight[level_bins] = {}, level_work[level_bins] = {};
  int64_t max_level = 0, weight = 0, footprint = g.cell.size(), unit_work = 0;
  colouring_t colouring[6];
  uint32_t max_on_line  = 0;
  int32_t max_line_kind = 0;
  size_t begin          = 0;
  for (size_t u = 0; u < n_units; ++u) {
    size_t end = g.unit_end[u];
    int64_t w  = g.unit_weight[u];
    weight += w;

    // Chain: one more than the largest level of an earlier unit that wrote a cell this one reads.
    int32_t level = 0;
    for (size_t k = begin; k < end; ++k) {
      uint8_t kind = g.tag[k] & m_kind;
      if (!(g.tag[k] & m_write) && g.wlevel[kind][g.cell[k]] > level) {
        level = g.wlevel[kind][g.cell[k]];
      }
    }
    ++level;
    if (level > max_level) { max_level = level; }
    int32_t bin = level <= level_bins ? level - 1 : level_bins - 1;
    ++level_units[bin];
    level_weight[bin] += w;
    level_work[bin] += g.unit_work[u];
    unit_work += g.unit_work[u];
    for (size_t k = begin; k < end; ++k) {
      uint8_t kind = g.tag[k] & m_kind;
      uint32_t id  = g.cell[k];
      if ((g.tag[k] & m_write) && g.wlevel[kind][id] < level) { g.wlevel[kind][id] = level; }
      int32_t line = line_of(kind);
      if (g.lstamp[line][id] != (uint32_t)(u + 1)) {
        g.lstamp[line][id] = (uint32_t)(u + 1);
        uint32_t c         = ++g.lcount[line][id];
        if (c > max_on_line) {
          max_on_line   = c;
          max_line_kind = line;
        }
      }
    }
    for (int32_t i = 0; i < 6; ++i) {
      int32_t colour;
      colouring[i].take(forbidden(g.scheme[i], begin, end), w, colour);
      mark(g.scheme[i], begin, end, colour);
    }
    begin = end;
  }
  for (size_t k = 0; k < g.cell.size(); ++k) {
    uint8_t kind       = g.tag[k] & m_kind;
    uint32_t id        = g.cell[k];
    g.wlevel[kind][id] = 0;
    int32_t line       = line_of(kind);
    g.lstamp[line][id] = 0;
    g.lcount[line][id] = 0;
  }
  for (scheme_t& s : g.scheme) {
    reset(s);
  }
  std::fprintf(g.out,
               "U,%d,%zu,%lld,%lld,%lld",
               g.call_id,
               n_units,
               (long long)weight,
               (long long)footprint,
               (long long)max_level);
  for (int32_t b = 0; b < level_bins; ++b) {
    std::fprintf(g.out, ",%lld", (long long)level_units[b]);
  }
  for (int32_t b = 0; b < level_bins; ++b) {
    std::fprintf(g.out, ",%lld", (long long)level_weight[b]);
  }
  for (const colouring_t& c : colouring) {
    std::fprintf(g.out,
                 ",%d,%lld,%lld,%lld,%lld,%lld,%lld",
                 c.batches,
                 (long long)c.in_batch[0],
                 (long long)c.weight_batch1,
                 (long long)c.upto(3),
                 (long long)c.upto(10),
                 (long long)c.upto(64),
                 (long long)c.over);
  }
  std::fprintf(g.out, ",%u,%d,%lld", max_on_line, max_line_kind, (long long)unit_work);
  for (int32_t b = 0; b < level_bins; ++b) {
    std::fprintf(g.out, ",%lld", (long long)level_work[b]);
  }
  std::fprintf(g.out, "\n");
}

}  // namespace

void open(const char* path, int level, const char* name, int32_t nrows, int32_t ncols, int64_t nnz)
{
  g       = tracer_t();
  g.level = level;
  if (level <= 0) { return; }
  g.out = std::fopen(path, "w");
  if (!g.out) {
    g.level = 0;
    return;
  }
  std::fprintf(g.out, "H,%s,%d,%d,%lld,%d\n", name, nrows, ncols, (long long)nnz, level);
  if (level > 1) {
    for (uint8_t kind = 0; kind < kinds; ++kind) {
      g.wlevel[kind].assign(kind == k_row ? nrows : ncols, 0);
    }
    for (int32_t line = 0; line < 2; ++line) {
      g.lstamp[line].assign(line == 0 ? nrows : ncols, 0);
      g.lcount[line].assign(line == 0 ? nrows : ncols, 0);
    }
    for (int32_t i = 0; i < 6; ++i) {
      scheme_t& s = g.scheme[i];
      s.rule      = i % 3;
      s.floored   = i >= 3;
      for (uint8_t kind = 0; kind < kinds; ++kind) {
        size_t n = kind == k_row ? nrows : ncols;
        if (s.rule != 1) {
          s.wmask[kind].assign(n, 0);
          s.rmask[kind].assign(n, 0);
        }
        if (s.rule == 2) { s.xmask[kind].assign(n, 0); }
        if (s.floored) { s.wbatch[kind].assign(n, 0); }
      }
      if (s.rule == 1) {
        s.lmask[0].assign(nrows, 0);
        s.lmask[1].assign(ncols, 0);
      }
    }
  }
}

void close()
{
  if (g.out) { std::fclose(g.out); }
  g = tracer_t();
}

void part(const char* name, double seconds, int64_t a, int64_t b, int64_t c)
{
  if (!g.out) { return; }
  std::fprintf(g.out,
               "P,%s,%d,%d,%.9f,%lld,%lld,%lld\n",
               name,
               g.round,
               g.pass,
               seconds,
               (long long)a,
               (long long)b,
               (long long)c);
}

void begin_call(int32_t rule)
{
  if (!g.out) { return; }
  ++g.call_id;
  g.rule    = rule;
  g.in_call = true;
  g.listed  = 0;
  g.items   = 0;
  g.fanout  = 0;
  std::memset(g.extra, 0, sizeof(g.extra));
  std::memset(g.secs, 0, sizeof(g.secs));
  std::memset(g.depth_hist, 0, sizeof(g.depth_hist));
  g.depth_max = 0;
  g.depth_sum = 0;
  g.gen       = -1;
  g.unit_open = false;
  g.cell.clear();
  g.tag.clear();
  g.unit_end.clear();
  g.unit_weight.clear();
  g.unit_work.clear();
}

void generation(int64_t listed, int64_t live, int64_t nnz, int64_t findings, int64_t work)
{
  if (!g.out || !g.in_call) { return; }
  if (g.gen >= 0) {
    g.gen_records.push_back(tracer_t::gen_record_t{g.gen,
                                                   g.gen_listed,
                                                   g.gen_live,
                                                   g.gen_nnz,
                                                   g.items - g.gen_items0,
                                                   findings - g.gen_find0,
                                                   work - g.gen_work0,
                                                   since(g.gen_begin)});
  }
  if (listed < 0) {
    g.gen = -1;
    return;
  }
  ++g.gen;
  g.gen_listed = listed;
  g.gen_live   = live;
  g.gen_nnz    = nnz;
  g.gen_find0  = findings;
  g.gen_work0  = work;
  g.gen_items0 = g.items;
  g.gen_begin  = clock_t_::now();
}

void end_call(const char* name,
              int64_t findings,
              int64_t records,
              int64_t work,
              double seconds,
              bool stopped,
              bool limited,
              int64_t rows_removed,
              int64_t cols_removed,
              int64_t nnz_removed,
              int64_t rows_before,
              int64_t cols_before,
              int64_t nnz_before)
{
  if (!g.out) { return; }
  int32_t gens = g.gen + 1;
  if (g.gen >= 0) { generation(-1, 0, 0, findings, work); }
  for (const tracer_t::gen_record_t& r : g.gen_records) {
    std::fprintf(g.out,
                 "G,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%.9f\n",
                 g.call_id,
                 r.gen,
                 (long long)r.listed,
                 (long long)r.live,
                 (long long)r.nnz,
                 (long long)r.items,
                 (long long)r.findings,
                 (long long)r.work,
                 r.seconds);
  }
  g.gen_records.clear();
  std::fprintf(g.out,
               "C,%d,%s,%d,%d,%lld,%lld,%lld,%lld,%lld,%.9f,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%d,"
               "%lld",
               g.call_id,
               name,
               g.round,
               g.pass,
               (long long)g.listed,
               (long long)g.items,
               (long long)findings,
               (long long)records,
               (long long)work,
               seconds,
               (int)stopped,
               (int)limited,
               (long long)rows_removed,
               (long long)cols_removed,
               (long long)nnz_removed,
               (long long)rows_before,
               (long long)cols_before,
               (long long)nnz_before,
               gens,
               (long long)g.fanout);
  for (int64_t e : g.extra) {
    std::fprintf(g.out, ",%lld", (long long)e);
  }
  for (double s : g.secs) {
    std::fprintf(g.out, ",%.9f", s);
  }
  std::fprintf(g.out, "\n");
  if (g.depth_max > 0) {
    std::fprintf(
      g.out, "D,%d,%lld,%lld", g.call_id, (long long)g.depth_max, (long long)g.depth_sum);
    for (int64_t h : g.depth_hist) {
      std::fprintf(g.out, ",%lld", (long long)h);
    }
    std::fprintf(g.out, "\n");
  }
  if (g.level > 1) { analyse_units(); }
  g.in_call   = false;
  g.unit_open = false;
  g.cell.clear();
  g.tag.clear();
  g.unit_end.clear();
  g.unit_weight.clear();
  g.unit_work.clear();
}

void unit_end(int64_t weight, int64_t work)
{
  if (!g.unit_open) { return; }
  g.unit_open = false;
  if (g.unit_writes == 0) {
    g.cell.resize(g.unit_begin_pos);
    g.tag.resize(g.unit_begin_pos);
    return;
  }
  g.unit_end.push_back(g.cell.size());
  g.unit_weight.push_back(weight);
  g.unit_work.push_back(work);
}

void read_row_bounds(const state_t& st, int32_t row)
{
  if (!g.unit_open) { return; }
  add(k_row, row);
  const line_store_t& csr = st.csr;
  for (int64_t e = csr.begin(row); e < csr.end(row); ++e) {
    if (!csr.live(e) || csr.index[e] == g.skip_col) { continue; }
    add(k_col_bounds, csr.index[e]);
  }
}

void read_row_cols(const state_t& st, int32_t row, bool entries)
{
  if (!g.unit_open) { return; }
  add(k_row, row);
  if (!entries) { return; }
  const line_store_t& csr = st.csr;
  for (int64_t e = csr.begin(row); e < csr.end(row); ++e) {
    if (!csr.live(e) || !st.is_live(csr.index[e])) { continue; }
    add(k_col_entries, csr.index[e]);
  }
}

int32_t single_written_col()
{
  if (!g.unit_open) { return -1; }
  int32_t col = -1;
  for (size_t k = g.unit_begin_pos; k < g.cell.size(); ++k) {
    if (!(g.tag[k] & m_write)) { continue; }
    if ((g.tag[k] & m_kind) != k_col_bounds) { return -1; }
    if (col >= 0 && (uint32_t)col != g.cell[k]) { return -1; }
    col = (int32_t)g.cell[k];
  }
  return col;
}

void forest_depth(int32_t depth)
{
  if (!g.out) { return; }
  if (depth > g.depth_max) { g.depth_max = depth; }
  g.depth_sum += depth;
  int32_t bin = depth <= 1      ? 0
                : depth == 2    ? 1
                : depth <= 4    ? 2
                : depth <= 8    ? 3
                : depth <= 16   ? 4
                : depth <= 64   ? 5
                : depth <= 1024 ? 6
                                : 7;
  ++g.depth_hist[bin];
}

}  // namespace trace
}  // namespace gprs

#endif  // GPRS_TRACE
