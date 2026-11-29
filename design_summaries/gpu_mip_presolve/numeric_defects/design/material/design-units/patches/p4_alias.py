T='tree/gpu_presolve/'
def sub(path, old, new, count=1):
    s=open(T+path).read()
    assert s.count(old)>=1, (path, old[:70])
    assert count==0 or s.count(old)==count, (path, old[:70], s.count(old))
    s=s.replace(old,new)
    open(T+path,'w').write(s)

# ---- the map carries what its offset is off by and the coefficient of its column in its row
sub('include/gprs/postsolve.hpp', '''struct alias_map_t {
  int32_t col;
  int32_t root;
  int32_t row;
  double scale;
  double offset;
};''', '''struct alias_map_t {
  int32_t col;
  int32_t root;
  int32_t row;
  double scale;
  double offset;
  // Units repair: what the offset can be off by, and the size of the coefficient of col in
  // the edge row (a move of the root by d moves that row by child_coef * |scale| * d).
  double offset_error = 0.;
  double child_coef   = 1.;
};''')

sub('src/alias_forest.cpp', '''struct edge_map_t {
  bool admissible;
  double scale;
  double offset;
};''', '''struct edge_map_t {
  bool admissible;
  double scale;
  double offset;
  // The two quotients as rounded.
  double scale_error  = 0.;
  double offset_error = 0.;
  double child_coef   = 1.;
};''')
sub('src/alias_forest.cpp', '''  map.scale  = -parent_coef / child_coef;
  map.offset = edge.rhs / child_coef;
  if (st.is_integer(child)) {''', '''  map.scale  = -parent_coef / child_coef;
  map.offset = edge.rhs / child_coef;
  map.child_coef = std::fabs(child_coef);
  if (std::fma(map.scale, child_coef, parent_coef) != 0.) {
    map.scale_error = rounding_unit * std::fabs(map.scale);
  }
  if (std::fma(map.offset, child_coef, -edge.rhs) != 0.) {
    map.offset_error = rounding_unit * std::fabs(map.offset);
  }
  if (st.is_integer(child)) {''')
sub('src/alias_forest.cpp', '''    map.scale  = scale;
    map.offset = offset;
  } else {''', '''    map.scale  = scale;
    map.offset = offset;
    map.scale_error = map.offset_error = 0.;
  } else {''')
sub('src/alias_forest.cpp', '''  std::vector<double> scale(n), offset(n);''', '''  std::vector<double> scale(n), offset(n), offset_error(n);''')
sub('src/alias_forest.cpp', '''      scale[root]  = 1.;
      offset[root] = 0.;''', '''      scale[root]  = 1.;
      offset[root] = 0.;
      offset_error[root] = 0.;''')
sub('src/alias_forest.cpp', '''          scale[v]                 = map.scale * scale[u];
          offset[v]                = map.scale * offset[u] + map.offset;
          if (!map.admissible || !usable(scale[v], offset[v])) {
            roots.push_back(v);
            continue;
          }
          maps.push_back(alias_map_t{touched[v], touched[root], edge.row, scale[v], offset[v]});''', '''          scale[v]                 = map.scale * scale[u];
          offset[v]                = map.scale * offset[u] + map.offset;
          if (!map.admissible || !usable(scale[v], offset[v])) {
            roots.push_back(v);
            continue;
          }
          {
            // The composition as rounded: the product, the sum, and what the two parts were
            // off by before.
            double product_error, sum_error;
            double product = two_prod(map.scale, offset[u], product_error);
            two_sum(product, map.offset, sum_error);
            offset_error[v] = std::fabs(map.scale) * offset_error[u] + map.offset_error +
                              map.scale_error * std::fabs(offset[u]) + std::fabs(product_error) +
                              std::fabs(sum_error);
          }
          maps.push_back(alias_map_t{touched[v], touched[root], edge.row, scale[v], offset[v],
                                     offset_error[v], map.child_coef});''')
print('ok')
