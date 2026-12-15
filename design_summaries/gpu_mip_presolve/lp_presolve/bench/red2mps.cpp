// red2mps <export dir> <out.mps>
// Turns the reduced LP that gpu_preprocessor_export_reduced writes (meta.txt and binary CSR,
// cost, bounds and row sides) into a free-format MPS file, so that another solver can read it.
// Rows without any finite side are left out. The objective constant goes into the RHS of the
// objective row with the opposite sign, as MPS defines it.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

template <class T>
static std::vector<T> read_bin(const std::string& path, size_t count)
{
  std::vector<T> v(count);
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    std::cerr << "cannot open " << path << "\n";
    exit(2);
  }
  if (count > 0) { in.read((char*)v.data(), (std::streamsize)(sizeof(T) * count)); }
  if (!in) {
    std::cerr << "short read " << path << "\n";
    exit(2);
  }
  return v;
}

static bool finite_side(double v) { return std::isfinite(v) && std::fabs(v) < 1e20; }

int main(int argc, char** argv)
{
  if (argc != 3) {
    std::cerr << "usage: red2mps <export dir> <out.mps>\n";
    return 2;
  }
  const std::string dir = argv[1];
  std::ifstream meta(dir + "/meta.txt");
  if (!meta.is_open()) {
    std::cerr << "no meta.txt\n";
    return 2;
  }
  long rows = 0, cols = 0, nnz = 0, bits = 32;
  double constant = 0;
  std::string key;
  std::string line;
  while (std::getline(meta, line)) {
    std::istringstream ls(line);
    ls >> key;
    if (key == "reduced_rows") ls >> rows;
    if (key == "reduced_cols") ls >> cols;
    if (key == "reduced_nnz") ls >> nnz;
    if (key == "offset_bits") ls >> bits;
    if (key == "obj_constant") ls >> constant;
  }
  std::vector<int64_t> ptr((size_t)rows + 1, 0);
  if (rows > 0) {
    if (bits == 64) {
      ptr = read_bin<int64_t>(dir + "/A_rowPtr_i64.bin", (size_t)rows + 1);
    } else {
      const auto p32 = read_bin<int32_t>(dir + "/A_rowPtr_i32.bin", (size_t)rows + 1);
      for (size_t i = 0; i < p32.size(); ++i) {
        ptr[i] = p32[i];
      }
    }
  }
  const auto col = read_bin<int32_t>(dir + "/A_colVal_i32.bin", (size_t)nnz);
  const auto val = read_bin<double>(dir + "/A_nzVal_f64.bin", (size_t)nnz);
  const auto c   = read_bin<double>(dir + "/c_f64.bin", (size_t)cols);
  const auto l   = read_bin<double>(dir + "/l_f64.bin", (size_t)cols);
  const auto u   = read_bin<double>(dir + "/u_f64.bin", (size_t)cols);
  const auto lo  = read_bin<double>(dir + "/AL_f64.bin", (size_t)rows);
  const auto hi  = read_bin<double>(dir + "/AU_f64.bin", (size_t)rows);

  // Column view by counting.
  std::vector<int64_t> cptr((size_t)cols + 1, 0);
  for (long k = 0; k < nnz; ++k) {
    ++cptr[(size_t)col[k] + 1];
  }
  for (long j = 0; j < cols; ++j) {
    cptr[j + 1] += cptr[j];
  }
  std::vector<int32_t> crow((size_t)nnz);
  std::vector<double> cval((size_t)nnz);
  {
    std::vector<int64_t> next(cptr.begin(), cptr.end() - 1);
    for (long r = 0; r < rows; ++r) {
      for (int64_t k = ptr[r]; k < ptr[r + 1]; ++k) {
        const int64_t p = next[col[k]]++;
        crow[p]         = (int32_t)r;
        cval[p]         = val[k];
      }
    }
  }

  FILE* out = fopen(argv[2], "w");
  if (out == nullptr) {
    std::cerr << "cannot write " << argv[2] << "\n";
    return 2;
  }
  std::vector<char> buffer(1 << 24);
  setvbuf(out, buffer.data(), _IOFBF, buffer.size());
  std::vector<char> kind((size_t)rows, 'N');
  long free_rows = 0;
  fprintf(out, "NAME reduced\nROWS\n N OBJ\n");
  for (long r = 0; r < rows; ++r) {
    const bool has_lo = finite_side(lo[r]);
    const bool has_hi = finite_side(hi[r]);
    if (has_lo && has_hi) {
      kind[r] = lo[r] == hi[r] ? 'E' : 'R';
    } else if (has_hi) {
      kind[r] = 'L';
    } else if (has_lo) {
      kind[r] = 'G';
    } else {
      ++free_rows;
      continue;
    }
    fprintf(out, " %c R%ld\n", kind[r] == 'R' ? 'L' : kind[r], r);
  }
  fprintf(out, "COLUMNS\n");
  for (long j = 0; j < cols; ++j) {
    bool any = false;
    if (c[j] != 0) {
      fprintf(out, " C%ld OBJ %.17g\n", j, c[j]);
      any = true;
    }
    for (int64_t p = cptr[j]; p < cptr[j + 1]; ++p) {
      if (kind[crow[p]] == 'N') { continue; }
      fprintf(out, " C%ld R%d %.17g\n", j, crow[p], cval[p]);
      any = true;
    }
    // A column without entries still has to exist.
    if (!any) { fprintf(out, " C%ld OBJ 0\n", j); }
  }
  fprintf(out, "RHS\n");
  if (constant != 0) { fprintf(out, " RHS OBJ %.17g\n", -constant); }
  for (long r = 0; r < rows; ++r) {
    if (kind[r] == 'N') { continue; }
    const double rhs = kind[r] == 'G' ? lo[r] : hi[r];
    if (rhs != 0) { fprintf(out, " RHS R%ld %.17g\n", r, rhs); }
  }
  bool ranges = false;
  for (long r = 0; r < rows; ++r) {
    if (kind[r] != 'R') { continue; }
    if (!ranges) {
      fprintf(out, "RANGES\n");
      ranges = true;
    }
    fprintf(out, " RNG R%ld %.17g\n", r, hi[r] - lo[r]);
  }
  fprintf(out, "BOUNDS\n");
  for (long j = 0; j < cols; ++j) {
    const bool has_l = finite_side(l[j]);
    const bool has_u = finite_side(u[j]);
    if (!has_l && !has_u) {
      fprintf(out, " FR BND C%ld\n", j);
    } else if (has_l && has_u && l[j] == u[j]) {
      fprintf(out, " FX BND C%ld %.17g\n", j, l[j]);
    } else {
      if (!has_l) {
        fprintf(out, " MI BND C%ld\n", j);
      } else if (l[j] != 0) {
        fprintf(out, " LO BND C%ld %.17g\n", j, l[j]);
      }
      if (has_u) { fprintf(out, " UP BND C%ld %.17g\n", j, u[j]); }
    }
  }
  fprintf(out, "ENDATA\n");
  fclose(out);
  printf("red2mps rows %ld cols %ld nnz %ld free_rows_dropped %ld constant %.17g\n",
         rows,
         cols,
         nnz,
         free_rows,
         constant);
  return 0;
}
