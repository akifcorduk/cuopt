// Verifier's trace helpers (own code). Active when the environment variable VTRACE is set.
#pragma once
#include <gprs/state.hpp>
#include <cstdio>
#include <cstdlib>
namespace gprs {
inline bool vtrace_on()
{
  static int on = std::getenv("VTRACE") ? 1 : 0;
  return on != 0;
}
inline void vtrace_state(const state_t& st, const char* title)
{
  if (!vtrace_on()) { return; }
  std::fprintf(stderr, "  [state %s] offset %.17g\n", title, st.objective_offset.hi + st.objective_offset.lo);
  for (int32_t i = 0; i < st.nrows; ++i) {
    if (!st.row_alive[i]) { std::fprintf(stderr, "    row %d deleted\n", i); continue; }
    std::fprintf(stderr, "    row %d: %.17g <=", i, st.row_lower[i]);
    for (int64_t e = st.csr.begin(i); e < st.csr.end(i); ++e) {
      if (!st.csr.live(e)) { continue; }
      int32_t j = st.csr.index[e];
      std::fprintf(stderr, " %+.17g[%a] x%d%s", st.csr.value[e], st.csr.value[e], j, st.is_live(j) ? "" : "(fixed)");
    }
    std::fprintf(stderr, " <= %.17g[%a]\n", st.row_upper[i], st.row_upper[i]);
    std::fprintf(stderr, "      min_act hi %a lo %a inf %d max_term %.6g updates %u | max_act hi %a lo %a inf %d max_term %.6g updates %u | size %d\n",
                 st.min_act.hi[i], st.min_act.lo[i], st.min_act.inf_count[i], st.min_act.max_term[i], st.min_act.updates[i],
                 st.max_act.hi[i], st.max_act.lo[i], st.max_act.inf_count[i], st.max_act.max_term[i], st.max_act.updates[i], (int)st.csr.size[i]);
  }
  for (int32_t j = 0; j < st.ncols; ++j) {
    std::fprintf(stderr, "    col %d %s %s: [%.17g (%a), %.17g (%a)] cost %.17g implied [%.17g, %.17g]\n", j,
                 st.col_status[j] == col_status_t::live ? "live" : st.col_status[j] == col_status_t::fixed ? "fixed" : "removed",
                 st.is_integer(j) ? "int" : "cont", st.col_lower[j], st.col_lower[j], st.col_upper[j], st.col_upper[j], st.cost[j],
                 st.implied_lower[j], st.implied_upper[j]);
  }
}
}  // namespace gprs
#define VT(...) do { if (gprs::vtrace_on()) { std::fprintf(stderr, __VA_ARGS__); } } while (0)
