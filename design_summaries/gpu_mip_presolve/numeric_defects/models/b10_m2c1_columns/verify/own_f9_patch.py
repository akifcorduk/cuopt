#!/usr/bin/env python3
"""The verifier's own sketch of the side shift of F9 on the plain engine (not the design's prototype).
Environment VF9: 0 the engine; 1 the offset of a map as a double-double (offset + offset_low, offset_low =
fma(-offset, child, rhs) / child), side' = side - a * (offset + offset_low) summed without rounding and rounded
once; 2 the prototype's form: today's shift, then minus fl(a * offset_low). Maps of depth 1 only (deeper maps
keep offset_low = 0). usage: own_f9_patch.py <gpu_presolve tree>"""
import sys, pathlib
root = pathlib.Path(sys.argv[1])
def edit(rel, anchor, new, before=False, replace=False):
    p = root / rel; s = p.read_text()
    if s.count(anchor) != 1: sys.exit(f"{rel}: anchor found {s.count(anchor)} times: {anchor!r}")
    s = s.replace(anchor, new if replace else ((new + anchor) if before else (anchor + new)))
    p.write_text(s)

edit("include/gprs/postsolve.hpp", "struct alias_map_t {\n  int32_t col;\n  int32_t root;\n  int32_t row;\n  double scale;\n  double offset;\n",
     "  double offset_low = 0.;  // VF9 sketch\n")
edit("src/alias_forest.cpp", "struct edge_map_t {\n  bool admissible;\n  double scale;\n  double offset;\n",
     "  double offset_low = 0.;\n")
edit("src/alias_forest.cpp", "  map.offset = edge.rhs / child_coef;\n",
     "  if (!st.is_integer(child) && std::isfinite(map.offset)) {\n"
     "    map.offset_low = std::fma(-map.offset, child_coef, edge.rhs) / child_coef;\n"
     "  }\n")
edit("src/alias_forest.cpp", "          maps.push_back(alias_map_t{touched[v], touched[root], edge.row, scale[v], offset[v]});\n",
     "          maps.push_back(alias_map_t{touched[v], touched[root], edge.row, scale[v], offset[v],\n"
     "                                     u == root ? map.offset_low : 0.});\n", replace=True)
edit("src/alias_apply.hpp", "#include <cmath>\n",
     "#include <cstdlib>\n"
     "namespace gprs {\n"
     "inline int vf9_mode() { static int m = std::getenv(\"VF9\") ? std::atoi(std::getenv(\"VF9\")) : 0; return m; }\n"
     "// The sum of n doubles, exact as an expansion (Shewchuk grow), then added from the small end.\n"
     "inline double vf9_sum(const double* t, int n)\n"
     "{\n"
     "  double e[16]; int m = 0;\n"
     "  for (int k = 0; k < n; ++k) {\n"
     "    double q = t[k]; int out = 0;\n"
     "    for (int i = 0; i < m; ++i) { double err; double s = two_sum(q, e[i], err); if (err != 0.) { e[out++] = err; } q = s; }\n"
     "    e[out++] = q; m = out;\n"
     "  }\n"
     "  double s = 0.;\n"
     "  for (int i = 0; i < m; ++i) { s += e[i]; }\n"
     "  return s;\n"
     "}\n"
     "inline double vf9_side(double side, double a, double offset, double offset_low)\n"
     "{\n"
     "  double e1, e2;\n"
     "  double p1 = two_prod(a, offset, e1), p2 = two_prod(a, offset_low, e2);\n"
     "  double t[5] = {-e2, -e1, -p2, -p1, side};\n"
     "  return vf9_sum(t, 5);\n"
     "}\n"
     "}  // namespace gprs\n")
edit("src/alias_apply.hpp", "    if (map.offset != 0.) { st.shift_row_sides(row, a, map.offset); }\n",
     "    if (map.offset != 0.) {\n"
     "      double old_lower = st.row_lower[row], old_upper = st.row_upper[row];\n"
     "      st.shift_row_sides(row, a, map.offset);\n"
     "      if (vf9_mode() == 1 && map.offset_low != 0.) {\n"
     "        if (old_lower > -inf) { st.row_lower[row] = vf9_side(old_lower, a, map.offset, map.offset_low); }\n"
     "        if (old_upper < inf) { st.row_upper[row] = vf9_side(old_upper, a, map.offset, map.offset_low); }\n"
     "      } else if (vf9_mode() == 2 && map.offset_low != 0.) {\n"
     "        double low = a * map.offset_low;\n"
     "        if (old_lower > -inf) { st.row_lower[row] -= low; }\n"
     "        if (old_upper < inf) { st.row_upper[row] -= low; }\n"
     "      }\n"
     "    }\n", replace=True)
print("patched", root)
