T='tree/gpu_presolve/'
def sub(path, old, new, count=1):
    s=open(T+path).read()
    assert s.count(old)>=1, (path, old[:70])
    assert count==0 or s.count(old)==count, (path, old[:70], s.count(old))
    s=s.replace(old,new)
    open(T+path,'w').write(s)
sub('include/gprs/numerics.hpp', '''constexpr uint32_t par_units      = 256;  // parallel rows: shares in integer-column units''',
'''constexpr uint32_t par_units      = 256;  // parallel rows: shares in integer-column units
constexpr uint32_t own_term       = 512;  // the error of a rest does not count the own term''')
sub('src/implied.hpp', '''  k.error = activity_error(updates, act.max_term[row]);
  if (k.error > tol.activity_error_share * tol.feasibility * std::fabs(k.a)) {
    guarded = true;
    return false;
  }
  // The side is off by a known amount''', '''  k.error = activity_error(updates, act.max_term[row]);
  if (infinite == 0 && tol.on(numsw::own_term)) {
    // The error bound counts the term that was taken out. Where that term is the largest of
    // the activity and the bound is more than the rounding of the candidate, the rest is
    // summed by itself: its error is that of its own terms.
    double own = upper_side ? min_activity_bound(k.a, st.col_lower[col], st.col_upper[col])
                            : max_activity_bound(k.a, st.col_lower[col], st.col_upper[col]);
    double residual = dd_residual(k.side, k.rest);
    if (std::fabs(k.a * own) >= act.max_term[row] &&
        k.error > candidate_rounding_units * rounding_unit * std::fabs(residual)) {
      dd_t rest;
      double max_term = 0.;
      uint32_t terms  = 0;
      for (int64_t s = st.csr.begin(row); s < st.csr.end(row); ++s) {
        if (!st.csr.live(s) || s == e) { continue; }
        int32_t j    = st.csr.index[s];
        double value = st.csr.value[s];
        double bound = upper_side ? min_activity_bound(value, st.col_lower[j], st.col_upper[j])
                                  : max_activity_bound(value, st.col_lower[j], st.col_upper[j]);
        dd_add_product(rest, value, bound);
        max_term = std::fmax(max_term, std::fabs(value * bound));
        ++terms;
      }
      k.rest  = rest;
      k.error = activity_error(terms, max_term);
    }
  }
  if (k.error > tol.activity_error_share * tol.feasibility * std::fabs(k.a)) {
    guarded = true;
    return false;
  }
  // The side is off by a known amount''')
print('ok')
