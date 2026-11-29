/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "test_numeric_support.hpp"

#include "../check/structure_check.hpp"

#include <gprs/assert.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gprs {
namespace numeric {

namespace {

using digits_t = std::vector<uint32_t>;

void trim(digits_t& a)
{
  while (!a.empty() && a.back() == 0) {
    a.pop_back();
  }
}

int compare_digits(const digits_t& a, const digits_t& b)
{
  if (a.size() != b.size()) { return a.size() < b.size() ? -1 : 1; }
  for (size_t i = a.size(); i-- > 0;) {
    if (a[i] != b[i]) { return a[i] < b[i] ? -1 : 1; }
  }
  return 0;
}

digits_t add_digits(const digits_t& a, const digits_t& b)
{
  digits_t out(std::max(a.size(), b.size()) + 1, 0);
  uint64_t carry = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    uint64_t sum = carry + (i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0);
    out[i]       = (uint32_t)sum;
    carry        = sum >> 32;
  }
  trim(out);
  return out;
}

// a - b for a >= b.
digits_t sub_digits(const digits_t& a, const digits_t& b)
{
  digits_t out(a.size(), 0);
  int64_t borrow = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    int64_t diff = (int64_t)a[i] - borrow - (i < b.size() ? b[i] : 0);
    borrow       = diff < 0;
    out[i]       = (uint32_t)(diff + (borrow << 32));
  }
  trim(out);
  return out;
}

digits_t mul_digits(const digits_t& a, const digits_t& b)
{
  if (a.empty() || b.empty()) { return {}; }
  digits_t out(a.size() + b.size(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t carry = 0;
    for (size_t j = 0; j < b.size(); ++j) {
      uint64_t cur = (uint64_t)a[i] * b[j] + out[i + j] + carry;
      out[i + j]   = (uint32_t)cur;
      carry        = cur >> 32;
    }
    out[i + b.size()] = (uint32_t)carry;
  }
  trim(out);
  return out;
}

int leading_zeros(uint32_t v)
{
  int n = 0;
  while (!(v & 0x80000000u)) {
    v <<= 1;
    ++n;
  }
  return n;
}

// u = q * v + r with r < v, for v != 0: Knuth's algorithm D.
void divmod_digits(const digits_t& u, const digits_t& v, digits_t& q, digits_t& r)
{
  size_t m = u.size(), n = v.size();
  if (compare_digits(u, v) < 0) {
    q.clear();
    r = u;
    return;
  }
  if (n == 1) {
    q.assign(m, 0);
    uint64_t rest = 0;
    for (size_t j = m; j-- > 0;) {
      uint64_t cur = (rest << 32) | u[j];
      q[j]         = (uint32_t)(cur / v[0]);
      rest         = cur % v[0];
    }
    r.assign(1, (uint32_t)rest);
    trim(q);
    trim(r);
    return;
  }
  const uint64_t base = 0x100000000ull;
  int s               = leading_zeros(v[n - 1]);
  digits_t vn(n), un(m + 1);
  for (size_t i = n - 1; i > 0; --i) {
    vn[i] = (uint32_t)((v[i] << s) | ((uint64_t)v[i - 1] >> (32 - s)));
  }
  vn[0] = v[0] << s;
  un[m] = (uint32_t)((uint64_t)u[m - 1] >> (32 - s));
  for (size_t i = m - 1; i > 0; --i) {
    un[i] = (uint32_t)((u[i] << s) | ((uint64_t)u[i - 1] >> (32 - s)));
  }
  un[0] = u[0] << s;
  q.assign(m - n + 1, 0);
  for (size_t jj = m - n + 1; jj-- > 0;) {
    size_t j      = jj;
    uint64_t top  = ((uint64_t)un[j + n] << 32) | un[j + n - 1];
    uint64_t qhat = top / vn[n - 1];
    uint64_t rhat = top % vn[n - 1];
    while (qhat >= base || qhat * vn[n - 2] > ((rhat << 32) | un[j + n - 2])) {
      --qhat;
      rhat += vn[n - 1];
      if (rhat >= base) { break; }
    }
    int64_t k = 0, t = 0;
    for (size_t i = 0; i < n; ++i) {
      uint64_t p = qhat * vn[i];
      t          = (int64_t)un[i + j] - k - (int64_t)(p & 0xffffffffull);
      un[i + j]  = (uint32_t)t;
      k          = (int64_t)(p >> 32) - (t >> 32);
    }
    t         = (int64_t)un[j + n] - k;
    un[j + n] = (uint32_t)t;
    q[j]      = (uint32_t)qhat;
    if (t < 0) {
      --q[j];
      uint64_t carry = 0;
      for (size_t i = 0; i < n; ++i) {
        uint64_t sum = (uint64_t)un[i + j] + vn[i] + carry;
        un[i + j]    = (uint32_t)sum;
        carry        = sum >> 32;
      }
      un[j + n] += (uint32_t)carry;
    }
  }
  r.assign(n, 0);
  for (size_t i = 0; i + 1 < n; ++i) {
    r[i] = (uint32_t)((un[i] >> s) | ((uint64_t)un[i + 1] << (32 - s)));
  }
  r[n - 1] = un[n - 1] >> s;
  trim(q);
  trim(r);
}

digits_t gcd_digits(digits_t a, digits_t b)
{
  digits_t q, r;
  while (!b.empty()) {
    divmod_digits(a, b, q, r);
    a.swap(b);
    b.swap(r);
  }
  return a;
}

digits_t shift_left(const digits_t& a, int64_t bits)
{
  if (a.empty()) { return {}; }
  size_t words = bits / 32;
  int rest     = bits % 32;
  digits_t out(a.size() + words + 1, 0);
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t cur = (uint64_t)a[i] << rest;
    out[i + words] |= (uint32_t)cur;
    out[i + words + 1] |= (uint32_t)(cur >> 32);
  }
  trim(out);
  return out;
}

int64_t bit_length(const digits_t& a)
{
  if (a.empty()) { return 0; }
  return 32 * (int64_t)a.size() - leading_zeros(a.back());
}

digits_t digits_of(uint64_t v)
{
  digits_t out = {(uint32_t)v, (uint32_t)(v >> 32)};
  trim(out);
  return out;
}

integer_t add(const integer_t& a, const integer_t& b)
{
  integer_t out;
  if (a.negative == b.negative) {
    out.digits   = add_digits(a.digits, b.digits);
    out.negative = a.negative;
  } else {
    int c = compare_digits(a.digits, b.digits);
    if (c == 0) { return out; }
    out.digits   = c > 0 ? sub_digits(a.digits, b.digits) : sub_digits(b.digits, a.digits);
    out.negative = c > 0 ? a.negative : b.negative;
  }
  if (out.digits.empty()) { out.negative = false; }
  return out;
}

integer_t mul(const integer_t& a, const integer_t& b)
{
  integer_t out;
  out.digits   = mul_digits(a.digits, b.digits);
  out.negative = !out.digits.empty() && a.negative != b.negative;
  return out;
}

int compare(const integer_t& a, const integer_t& b)
{
  if (a.negative != b.negative) { return a.negative ? -1 : 1; }
  int c = compare_digits(a.digits, b.digits);
  return a.negative ? -c : c;
}

rational_t normalized(integer_t num, integer_t den)
{
  rational_t out;
  if (num.digits.empty()) { return out; }
  if (den.negative) {
    den.negative = false;
    num.negative = !num.negative;
  }
  digits_t g = gcd_digits(num.digits, den.digits);
  if (g.size() != 1 || g[0] != 1) {
    digits_t q, r;
    divmod_digits(num.digits, g, q, r);
    num.digits = q;
    divmod_digits(den.digits, g, q, r);
    den.digits = q;
  }
  out.num = num;
  out.den = den;
  return out;
}

integer_t one()
{
  integer_t v;
  v.digits = {1};
  return v;
}

}  // namespace

rational_t::rational_t() : den(one()) {}

rational_t::rational_t(int64_t value) : den(one())
{
  num.negative = value < 0;
  num.digits   = digits_of(value < 0 ? 0 - (uint64_t)value : (uint64_t)value);
}

rational_t rational_t::of(double value)
{
  gprs_assert(std::isfinite(value));
  if (value == 0.) { return rational_t(); }
  int exponent    = 0;
  double fraction = std::frexp(std::fabs(value), &exponent);
  // |value| = mantissa * 2^(exponent - 53) with an integer mantissa below 2^53.
  uint64_t mantissa = (uint64_t)std::ldexp(fraction, 53);
  exponent -= 53;
  integer_t num, den = one();
  num.negative = value < 0;
  num.digits   = digits_of(mantissa);
  if (exponent >= 0) {
    num.digits = shift_left(num.digits, exponent);
  } else {
    den.digits = shift_left(den.digits, -exponent);
  }
  return normalized(num, den);
}

rational_t rational_t::parse(const char* text)
{
  const char* slash = std::strchr(text, '/');
  bool plain        = std::strspn(text, "-0123456789/") == std::strlen(text);
  if (!plain) { return of(std::strtod(text, nullptr)); }
  auto whole = [](const char* from, const char* to) {
    integer_t v;
    integer_t ten;
    ten.digits    = {10};
    const char* p = from;
    bool negative = p < to && *p == '-';
    if (negative) { ++p; }
    for (; p < to; ++p) {
      integer_t digit;
      if (*p != '0') { digit.digits = {(uint32_t)(*p - '0')}; }
      v = add(mul(v, ten), digit);
    }
    v.negative = negative && !v.digits.empty();
    return v;
  };
  const char* end = text + std::strlen(text);
  integer_t num   = whole(text, slash ? slash : end);
  integer_t den   = slash ? whole(slash + 1, end) : one();
  gprs_assert(!den.digits.empty());
  return normalized(num, den);
}

bool rational_t::is_integer() const { return den.digits.size() == 1 && den.digits[0] == 1; }

double rational_t::value() const
{
  if (is_zero()) { return 0.; }
  // q = floor(|num| * 2^shift / den) with 55 or 56 bits, and whether a rest is left.
  int64_t shift = 55 - (bit_length(num.digits) - bit_length(den.digits));
  digits_t n    = shift > 0 ? shift_left(num.digits, shift) : num.digits;
  digits_t d    = shift < 0 ? shift_left(den.digits, -shift) : den.digits;
  digits_t q, r;
  divmod_digits(n, d, q, r);
  uint64_t bits = q.empty() ? 0 : q[0] | (q.size() > 1 ? (uint64_t)q[1] << 32 : 0);
  bool sticky   = !r.empty();
  int64_t drop  = bit_length(q) - 53;
  uint64_t kept = bits >> drop;
  uint64_t rest = bits & ((1ull << drop) - 1);
  uint64_t half = 1ull << (drop - 1);
  if (rest > half || (rest == half && (sticky || (kept & 1)))) { ++kept; }
  double out = std::ldexp((double)kept, (int)(drop - shift));
  return num.negative ? -out : out;
}

rational_t rational_t::floor() const
{
  if (is_integer()) { return *this; }
  digits_t q, r;
  divmod_digits(num.digits, den.digits, q, r);
  rational_t out;
  out.num.digits   = q;
  out.num.negative = num.negative && !q.empty();
  // The division rounds the magnitude down: a negative value is one below.
  return num.negative ? out - rational_t(1) : out;
}

rational_t rational_t::ceil() const { return -((-*this).floor()); }

rational_t rational_t::abs() const
{
  rational_t out   = *this;
  out.num.negative = false;
  return out;
}

std::string rational_t::text() const
{
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.17g", value());
  std::string out = buffer;
  if (of(value()) != *this) { out += " (rounded)"; }
  return out;
}

rational_t operator+(const rational_t& a, const rational_t& b)
{
  return normalized(add(mul(a.num, b.den), mul(b.num, a.den)), mul(a.den, b.den));
}

rational_t operator-(const rational_t& a)
{
  rational_t out = a;
  if (!out.is_zero()) { out.num.negative = !out.num.negative; }
  return out;
}

rational_t operator-(const rational_t& a, const rational_t& b) { return a + (-b); }

rational_t operator*(const rational_t& a, const rational_t& b)
{
  return normalized(mul(a.num, b.num), mul(a.den, b.den));
}

rational_t operator/(const rational_t& a, const rational_t& b)
{
  gprs_assert(!b.is_zero());
  return normalized(mul(a.num, b.den), mul(a.den, b.num));
}

int compare(const rational_t& a, const rational_t& b)
{
  return compare(mul(a.num, b.den), mul(b.num, a.den));
}

exact_model_t exact_model(const model_t& model, double offset_low)
{
  auto limit = [](double v) {
    limit_t l;
    l.finite = std::isfinite(v);
    if (l.finite) { l.value = rational_t::of(v); }
    return l;
  };
  exact_model_t m;
  for (int32_t j = 0; j < model.ncols; ++j) {
    exact_col_t c;
    c.lower   = limit(model.col_lower[j]);
    c.upper   = limit(model.col_upper[j]);
    c.integer = model.col_type[j] != 0;
    c.cost    = rational_t::of(model.cost[j]);
    m.cols.push_back(c);
  }
  for (int32_t i = 0; i < model.nrows; ++i) {
    exact_row_t r;
    for (int64_t e = model.row_start[i]; e < model.row_start[i + 1]; ++e) {
      r.cols.push_back(model.col_index[e]);
      r.values.push_back(rational_t::of(model.value[e]));
    }
    r.lower = limit(model.row_lower[i]);
    r.upper = limit(model.row_upper[i]);
    m.rows.push_back(r);
  }
  m.offset = rational_t::of(model.objective_offset) + rational_t::of(offset_low);
  return m;
}

const char* outcome_name(outcome_t outcome)
{
  switch (outcome) {
    case outcome_t::optimal: return "optimal";
    case outcome_t::infeasible: return "infeasible";
    case outcome_t::unbounded: return "unbounded";
    default: return "limit";
  }
}

namespace {

struct bounds_t {
  limit_t lower, upper;
};

struct lp_result_t {
  outcome_t outcome = outcome_t::infeasible;
  rational_t value;
  std::vector<rational_t> x;
};

// min cost * x over the rows and the bounds: exact.lp of tools/numeric/exact.py, step by step.
lp_result_t lp(const std::vector<bounds_t>& bounds,
               const std::vector<exact_row_t>& rows,
               const std::vector<rational_t>& cost)
{
  lp_result_t out;
  size_t n = bounds.size();
  // x[j] = shift[j] + sum of sign * y[k] over its terms, y >= 0.
  struct term_t {
    int32_t y;
    int sign;
  };
  std::vector<rational_t> shift(n);
  std::vector<std::vector<term_t>> terms(n);
  int32_t ny = 0;
  // sense -1: <=, 0: =, 1: >=; coefficients over y.
  struct constraint_t {
    std::vector<rational_t> coef;
    int sense;
    rational_t rhs;
  };
  std::vector<constraint_t> cons;
  // The upper bounds of boxed columns, as rows over one y each, in column order before the
  // rows of the model.
  struct box_t {
    int32_t y;
    rational_t width;
  };
  std::vector<box_t> boxes;
  for (size_t j = 0; j < n; ++j) {
    const bounds_t& b = bounds[j];
    if (b.lower.finite && b.upper.finite) {
      if (b.lower.value > b.upper.value) { return out; }
      shift[j] = b.lower.value;
      if (b.lower.value < b.upper.value) {
        terms[j].push_back({ny, 1});
        boxes.push_back({ny, b.upper.value - b.lower.value});
        ++ny;
      }
    } else if (b.lower.finite) {
      shift[j] = b.lower.value;
      terms[j].push_back({ny++, 1});
    } else if (b.upper.finite) {
      shift[j] = b.upper.value;
      terms[j].push_back({ny++, -1});
    } else {
      terms[j].push_back({ny, 1});
      terms[j].push_back({ny + 1, -1});
      ny += 2;
    }
  }
  // The constraints in the order of exact.lp: a box row is made when its column is visited,
  // and every column comes before every row of the model.
  for (const box_t& box : boxes) {
    constraint_t c;
    c.coef.assign(ny, rational_t());
    c.coef[box.y] = rational_t(1);
    c.sense       = -1;
    c.rhs         = box.width;
    cons.push_back(c);
  }
  for (const exact_row_t& row : rows) {
    std::vector<rational_t> coef(ny);
    rational_t constant;
    for (size_t e = 0; e < row.cols.size(); ++e) {
      const rational_t& a = row.values[e];
      if (a.is_zero()) { continue; }
      int32_t j = row.cols[e];
      constant  = constant + a * shift[j];
      for (const term_t& t : terms[j]) {
        coef[t.y] = t.sign > 0 ? coef[t.y] + a : coef[t.y] - a;
      }
    }
    bool empty = true;
    for (const rational_t& v : coef) {
      empty = empty && v.is_zero();
    }
    if (empty) {
      if ((row.lower.finite && constant < row.lower.value) ||
          (row.upper.finite && constant > row.upper.value)) {
        return out;
      }
      continue;
    }
    if (row.lower.finite && row.upper.finite && row.lower.value == row.upper.value) {
      cons.push_back({coef, 0, row.lower.value - constant});
    } else {
      if (row.lower.finite && row.upper.finite && row.lower.value > row.upper.value) { return out; }
      if (row.upper.finite) { cons.push_back({coef, -1, row.upper.value - constant}); }
      if (row.lower.finite) { cons.push_back({coef, 1, row.lower.value - constant}); }
    }
  }
  std::vector<rational_t> cy(ny);
  rational_t cost_constant;
  for (size_t j = 0; j < n; ++j) {
    if (cost[j].is_zero()) { continue; }
    cost_constant = cost_constant + cost[j] * shift[j];
    for (const term_t& t : terms[j]) {
      cy[t.y] = t.sign > 0 ? cy[t.y] + cost[j] : cy[t.y] - cost[j];
    }
  }
  size_t m       = cons.size();
  int32_t nslack = 0;
  for (const constraint_t& c : cons) {
    nslack += c.sense != 0;
  }
  int32_t total = ny + nslack;
  // Columns: y, one slack per inequality, an artificial where a row has no basic slack; the
  // last entry of a row is its right-hand side.
  std::vector<std::vector<rational_t>> tab;
  std::vector<int32_t> basis;
  std::vector<uint8_t> need_art;
  int32_t slack_at = ny;
  for (const constraint_t& c : cons) {
    std::vector<rational_t> row(total);
    for (int32_t k = 0; k < ny; ++k) {
      row[k] = c.coef[k];
    }
    rational_t rhs = c.rhs;
    if (c.sense != 0) { row[slack_at] = rational_t(c.sense < 0 ? 1 : -1); }
    if (rhs.sign() < 0) {
      for (rational_t& v : row) {
        v = -v;
      }
      rhs = -rhs;
    }
    if (c.sense != 0 && row[slack_at] == rational_t(1)) {
      basis.push_back(slack_at);
      need_art.push_back(0);
    } else {
      basis.push_back(-1);
      need_art.push_back(1);
    }
    if (c.sense != 0) { ++slack_at; }
    row.push_back(rhs);
    tab.push_back(row);
  }
  int32_t nart = 0;
  for (uint8_t a : need_art) {
    nart += a;
  }
  int32_t width = total + nart;
  for (size_t i = 0; i < m; ++i) {
    rational_t rhs = tab[i].back();
    tab[i].pop_back();
    tab[i].resize(width);
    tab[i].push_back(rhs);
  }
  int32_t art_at = total;
  for (size_t i = 0; i < m; ++i) {
    if (need_art[i]) {
      tab[i][art_at] = rational_t(1);
      basis[i]       = art_at++;
    }
  }
  auto pivot = [&](size_t i, int32_t j) {
    rational_t p = tab[i][j];
    for (rational_t& v : tab[i]) {
      if (!v.is_zero()) { v = v / p; }
    }
    for (size_t r = 0; r < tab.size(); ++r) {
      if (r == i || tab[r][j].is_zero()) { continue; }
      rational_t f = tab[r][j];
      for (size_t k = 0; k < tab[r].size(); ++k) {
        if (!tab[i][k].is_zero()) { tab[r][k] = tab[r][k] - f * tab[i][k]; }
      }
    }
    basis[i] = j;
  };
  // Bland's rule over the first `allowed` columns. False when the objective is unbounded.
  auto run = [&](const std::vector<rational_t>& c, int32_t allowed) {
    while (true) {
      int32_t enter = -1;
      for (int32_t j = 0; j < allowed && enter < 0; ++j) {
        if (std::find(basis.begin(), basis.end(), j) != basis.end()) { continue; }
        rational_t reduced = c[j];
        for (size_t i = 0; i < tab.size(); ++i) {
          if (!tab[i][j].is_zero() && !c[basis[i]].is_zero()) {
            reduced = reduced - c[basis[i]] * tab[i][j];
          }
        }
        if (reduced.sign() < 0) { enter = j; }
      }
      if (enter < 0) { return true; }
      int64_t leave = -1;
      rational_t best;
      for (size_t i = 0; i < tab.size(); ++i) {
        if (tab[i][enter].sign() <= 0) { continue; }
        rational_t ratio = tab[i].back() / tab[i][enter];
        int c0           = leave < 0 ? -1 : compare(ratio, best);
        if (leave < 0 || c0 < 0 || (c0 == 0 && basis[i] < basis[leave])) {
          best  = ratio;
          leave = i;
        }
      }
      if (leave < 0) { return false; }
      pivot(leave, enter);
    }
  };
  if (nart > 0) {
    std::vector<rational_t> c1(width);
    for (int32_t k = total; k < width; ++k) {
      c1[k] = rational_t(1);
    }
    run(c1, width);
    rational_t left;
    for (size_t i = 0; i < tab.size(); ++i) {
      if (basis[i] >= total) { left = left + tab[i].back(); }
    }
    if (!left.is_zero()) { return out; }
    for (size_t i = 0; i < tab.size();) {
      if (basis[i] >= total) {
        int32_t j = 0;
        while (j < total && tab[i][j].is_zero()) {
          ++j;
        }
        if (j == total) {
          tab.erase(tab.begin() + i);
          basis.erase(basis.begin() + i);
          continue;
        }
        pivot(i, j);
      }
      ++i;
    }
  }
  std::vector<rational_t> c2(width);
  for (int32_t k = 0; k < ny; ++k) {
    c2[k] = cy[k];
  }
  if (!run(c2, total)) {
    out.outcome = outcome_t::unbounded;
    return out;
  }
  std::vector<rational_t> y(width);
  for (size_t i = 0; i < tab.size(); ++i) {
    y[basis[i]] = tab[i].back();
  }
  out.outcome = outcome_t::optimal;
  out.x.resize(n);
  for (size_t j = 0; j < n; ++j) {
    out.x[j] = shift[j];
    for (const term_t& t : terms[j]) {
      out.x[j] = t.sign > 0 ? out.x[j] + y[t.y] : out.x[j] - y[t.y];
    }
  }
  out.value = cost_constant;
  for (int32_t k = 0; k < ny; ++k) {
    if (!cy[k].is_zero()) { out.value = out.value + cy[k] * y[k]; }
  }
  return out;
}

}  // namespace

exact_solution_t exact_solve(const exact_model_t& m,
                             const std::vector<rational_t>* cost_in,
                             int32_t node_limit)
{
  exact_solution_t out;
  std::vector<rational_t> cost;
  if (cost_in) {
    cost = *cost_in;
  } else {
    for (const exact_col_t& c : m.cols) {
      cost.push_back(c.cost);
    }
  }
  std::vector<bounds_t> root;
  for (const exact_col_t& c : m.cols) {
    bounds_t b{c.lower, c.upper};
    if (c.integer) {
      if (b.lower.finite) { b.lower.value = b.lower.value.ceil(); }
      if (b.upper.finite) { b.upper.value = b.upper.value.floor(); }
    }
    root.push_back(b);
  }
  bool has_best = false;
  rational_t best;
  std::vector<rational_t> best_x;
  std::vector<std::vector<bounds_t>> stack = {root};
  int32_t nodes                            = 0;
  while (!stack.empty()) {
    std::vector<bounds_t> bounds = stack.back();
    stack.pop_back();
    if (++nodes > node_limit) {
      out.outcome = outcome_t::limit;
      return out;
    }
    lp_result_t r = lp(bounds, m.rows, cost);
    if (r.outcome == outcome_t::infeasible) { continue; }
    if (r.outcome == outcome_t::unbounded) {
      out.outcome = outcome_t::unbounded;
      return out;
    }
    if (has_best && r.value >= best) { continue; }
    int64_t branch = -1;
    for (size_t j = 0; j < m.cols.size() && branch < 0; ++j) {
      if (m.cols[j].integer && !r.x[j].is_integer()) { branch = j; }
    }
    if (branch < 0) {
      has_best = true;
      best     = r.value;
      best_x   = r.x;
      continue;
    }
    rational_t below           = r.x[branch].floor();
    std::vector<bounds_t> down = bounds, up = bounds;
    down[branch].upper.finite = true;
    down[branch].upper.value  = below;
    up[branch].lower.finite   = true;
    up[branch].lower.value    = below + rational_t(1);
    rational_t half           = rational_t(1) / rational_t(2);
    if (r.x[branch] - below > half) {
      stack.push_back(down);
      stack.push_back(up);
    } else {
      stack.push_back(up);
      stack.push_back(down);
    }
  }
  if (!has_best) { return out; }
  out.outcome = outcome_t::optimal;
  out.value   = best + m.offset;
  out.x       = best_x;
  return out;
}

exact_model_t relaxed(const exact_model_t& m, const rational_t& tol)
{
  exact_model_t r = m;
  for (exact_col_t& c : r.cols) {
    if (c.lower.finite) { c.lower.value = c.lower.value - tol; }
    if (c.upper.finite) { c.upper.value = c.upper.value + tol; }
  }
  for (exact_row_t& row : r.rows) {
    if (row.lower.finite) { row.lower.value = row.lower.value - tol; }
    if (row.upper.finite) { row.upper.value = row.upper.value + tol; }
  }
  return r;
}

violation_t violations(const exact_model_t& m, const std::vector<rational_t>& x)
{
  violation_t v;
  for (size_t i = 0; i < m.rows.size(); ++i) {
    const exact_row_t& row = m.rows[i];
    rational_t activity;
    for (size_t e = 0; e < row.cols.size(); ++e) {
      activity = activity + row.values[e] * x[row.cols[e]];
    }
    rational_t off;
    if (row.lower.finite && activity < row.lower.value) { off = row.lower.value - activity; }
    if (row.upper.finite && activity > row.upper.value && activity - row.upper.value > off) {
      off = activity - row.upper.value;
    }
    if (off > v.row) {
      v.row       = off;
      v.worst_row = i;
    }
  }
  for (size_t j = 0; j < m.cols.size(); ++j) {
    const exact_col_t& c = m.cols[j];
    rational_t off;
    if (c.lower.finite && x[j] < c.lower.value) { off = c.lower.value - x[j]; }
    if (c.upper.finite && x[j] > c.upper.value && x[j] - c.upper.value > off) {
      off = x[j] - c.upper.value;
    }
    if (off > v.bound) {
      v.bound     = off;
      v.worst_col = j;
    }
    if (c.integer) {
      rational_t down = x[j] - x[j].floor(), up = x[j].ceil() - x[j];
      rational_t away = down < up ? down : up;
      if (away > v.integer) { v.integer = away; }
    }
  }
  return v;
}

rational_t objective(const exact_model_t& m, const std::vector<rational_t>& x)
{
  rational_t value = m.offset;
  for (size_t j = 0; j < m.cols.size(); ++j) {
    if (!m.cols[j].cost.is_zero()) { value = value + m.cols[j].cost * x[j]; }
  }
  return value;
}

namespace {

const rational_t& tolerance()
{
  static const rational_t tol = rational_t(1) / rational_t(1000000);
  return tol;
}

bool carries_model(status_t s)
{
  return s == status_t::reduced || s == status_t::unchanged || s == status_t::reduced_to_empty ||
         s == status_t::limit;
}

std::string text_of(const exact_solution_t& s)
{
  std::string out = outcome_name(s.outcome);
  if (s.outcome == outcome_t::optimal) { out += " " + s.value.text(); }
  return out;
}

void report(at_t at, const std::string& what) { test::fail(at.file, at.line, what); }

// Of what a test presupposes of its model.
void premise(at_t at, const std::string& what) { test::fail_premise(at.file, at.line, what); }

}  // namespace

judged_t judge(const model_t& model, const options_t& options)
{
  return judge_result(model, options, presolve(model, options));
}

judged_t judge_result(const model_t& model, const options_t& options, const result_t& result)
{
  gprs_assert(well_formed(model));
  judged_t j;
  exact_model_t m = exact_model(model);
  j.exact         = exact_solve(m);
  j.relaxed       = exact_solve(relaxed(m, tolerance()));
  j.result        = result;
  j.carries       = carries_model(j.result.status);
  if (!j.carries) { return j; }
  const result_t& r                = j.result;
  exact_model_t red                = exact_model(r.reduced, r.objective_offset_low);
  j.reduced                        = exact_solve(red);
  gprs_check::structure_report_t s = gprs_check::structure_check(model, r, options);
  j.structure_silent               = s.composed && s.lost_integers == 0 && s.bound_failures == 0 &&
                       s.row_failures == 0 && s.kept_failures == 0 && s.added_failures == 0 &&
                       s.box_failures == 0 && s.objective_failures == 0;
  // The test points of judge.py: the optimal point and, for up to 12 columns, a point with
  // the smallest and one with the largest value of each column.
  std::vector<std::pair<std::string, std::vector<rational_t>>> points;
  if (j.reduced.outcome == outcome_t::optimal) { points.push_back({"optimum", j.reduced.x}); }
  size_t n = red.cols.size();
  if ((j.reduced.outcome == outcome_t::optimal || j.reduced.outcome == outcome_t::unbounded) &&
      n <= 12) {
    for (size_t k = 0; k < n; ++k) {
      for (int sign : {1, -1}) {
        std::vector<rational_t> cost(n);
        cost[k]            = rational_t(sign);
        exact_solution_t p = exact_solve(red, &cost);
        if (p.outcome == outcome_t::optimal) {
          points.push_back({(sign > 0 ? "min x" : "max x") + std::to_string(k), p.x});
        }
      }
    }
  }
  std::vector<double> z, x;
  for (const auto& point : points) {
    z.clear();
    for (const rational_t& v : point.second) {
      z.push_back(v.value());
    }
    r.postsolve.postsolve(z, x);
    std::vector<rational_t> exact_x;
    for (double v : x) {
      exact_x.push_back(rational_t::of(v));
    }
    violation_t v = violations(m, exact_x);
    if (point.first == "optimum") {
      j.optimal_point     = x;
      j.has_optimal_point = true;
      j.optimal_objective = objective(m, exact_x);
    }
    if (v.row > j.worst.row) {
      j.worst.row       = v.row;
      j.worst.worst_row = v.worst_row;
      j.worst_point     = point.first;
    }
    if (v.bound > j.worst.bound) {
      j.worst.bound     = v.bound;
      j.worst.worst_col = v.worst_col;
    }
    if (v.integer > j.worst.integer) { j.worst.integer = v.integer; }
    ++j.points;
  }
  return j;
}

model_t make_model(const std::vector<col_text_t>& cols,
                   const std::vector<row_text_t>& rows,
                   double offset)
{
  model_t m;
  m.ncols = cols.size();
  m.nrows = rows.size();
  for (const col_text_t& c : cols) {
    m.col_lower.push_back(c.lower);
    m.col_upper.push_back(c.upper);
    m.col_type.push_back(c.integer);
    m.cost.push_back(c.cost);
  }
  m.row_start.push_back(0);
  for (const row_text_t& r : rows) {
    m.row_lower.push_back(r.lower);
    m.row_upper.push_back(r.upper);
    for (const entry_text_t& e : r.entries) {
      m.col_index.push_back(e.col);
      m.value.push_back(e.value);
    }
    m.row_start.push_back(m.value.size());
  }
  m.objective_offset = offset;
  return m;
}

void expect_exact(const judged_t& j, outcome_t outcome, const char* value, at_t at)
{
  if (j.exact.outcome != outcome) {
    premise(at,
            std::string("the model is ") + text_of(j.exact) +
              " in exact arithmetic, the test says " + outcome_name(outcome));
    return;
  }
  if (outcome != outcome_t::optimal) { return; }
  rational_t stated = rational_t::parse(value);
  if (j.exact.value != stated) {
    premise(at,
            "the exact optimum of the model is " + j.exact.value.text() + ", the test says " +
              stated.text());
  }
}

void expect_reduced_optimum(const judged_t& j, const char* value, at_t at)
{
  rational_t stated = rational_t::parse(value);
  if (!j.carries) {
    report(at,
           std::string("status ") + status_name(j.result.status) +
             " for a model with the optimum " + stated.text());
    return;
  }
  if (j.reduced.outcome != outcome_t::optimal) {
    report(at, "the reduced model is " + text_of(j.reduced) + ", the optimum is " + stated.text());
    return;
  }
  rational_t size = stated.abs() > rational_t(1) ? stated.abs() : rational_t(1);
  rational_t eq   = rational_t(1) / rational_t(1000000000);
  if ((j.reduced.value - stated).abs() > eq * size) {
    report(at,
           "reduced optimum " + j.reduced.value.text() + ", exact " + stated.text() + " (status " +
             status_name(j.result.status) + ")");
  }
  // The value of the reduced model has to be the value of its point in the model.
  if (j.has_optimal_point && (j.optimal_objective - stated).abs() > eq * size) {
    report(at,
           "the postsolved optimal point of the reduced model has the objective " +
             j.optimal_objective.text() + ", the optimum is " + stated.text());
  }
}

void expect_points(const judged_t& j, at_t at)
{
  if (!j.carries) { return; }
  const rational_t& tol = tolerance();
  if (j.worst.row > tol || j.worst.bound > tol || j.worst.integer > tol) {
    char text[200];
    std::snprintf(text,
                  sizeof(text),
                  "a postsolved point of the reduced model is off: row %.9g (row %d, point %s), "
                  "bound %.9g (col %d), integer %.3g; %d points",
                  j.worst.row.value(),
                  j.worst.worst_row,
                  j.worst_point.c_str(),
                  j.worst.bound.value(),
                  j.worst.worst_col,
                  j.worst.integer.value(),
                  j.points);
    report(at, text);
  }
}

void expect_feasible(const judged_t& j, at_t at)
{
  if (!j.carries) {
    report(at,
           std::string("status ") + status_name(j.result.status) + " for a model that is " +
             text_of(j.exact) + " (relaxed by 1e-6: " + text_of(j.relaxed) + ")");
  } else if (j.reduced.outcome == outcome_t::infeasible) {
    report(at,
           std::string("the reduced model is infeasible (status ") + status_name(j.result.status) +
             ") for a model that is " + text_of(j.exact) +
             " (relaxed by 1e-6: " + text_of(j.relaxed) + ")");
  }
}

void expect_no_infeasible_status(const judged_t& j, at_t at)
{
  if (j.result.status != status_t::infeasible) { return; }
  report(at,
         "status infeasible for a model that is " + text_of(j.exact) +
           " (relaxed by 1e-6: " + text_of(j.relaxed) + ")");
}

void expect_infeasible(const judged_t& j, at_t at)
{
  if (j.result.status == status_t::infeasible) { return; }
  if (j.carries && j.reduced.outcome == outcome_t::infeasible) { return; }
  report(at,
         std::string("status ") + status_name(j.result.status) +
           (j.carries ? ", reduced model " + text_of(j.reduced) : std::string()) +
           " for a model that is " + text_of(j.exact) + " (relaxed by 1e-6: " + text_of(j.relaxed) +
           ")");
}

void expect_unbounded(const judged_t& j, at_t at)
{
  if (j.result.status == status_t::unbounded_or_infeasible) { return; }
  if (j.carries && j.reduced.outcome == outcome_t::unbounded) { return; }
  report(at,
         std::string("status ") + status_name(j.result.status) +
           (j.carries ? ", reduced model " + text_of(j.reduced) : std::string()) +
           " for a model that is unbounded");
}

void expect_structure(const judged_t& j, at_t at)
{
  if (j.carries && !j.structure_silent) { report(at, "the structure check is not silent"); }
}

}  // namespace numeric
}  // namespace gprs
