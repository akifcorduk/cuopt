#!/usr/bin/env bash
# Row factor of row 1 and row order, under the failing run's options and under defaults + row rules off.
drv="$1"
S=7000069906455
echo "== row factor of row 1 (failing options | defaults+row_rules off | defaults)"
for f in 1 2 3 7 1000 65536 65537 262144 524288 562949 600000 999999 1000000 1000003 1048576 2097152 10000000 100000000 1000000000; do
  a=$("$drv" seed $S parallel_scale --probing --draw $S --rowscale 1 $f --quiet | tail -1)
  b=$("$drv" seed $S parallel_scale --probing --defaults --off row_rules --rowscale 1 $f --quiet | tail -1)
  c=$("$drv" seed $S parallel_scale --probing --defaults --rowscale 1 $f --quiet | tail -1)
  sides=$("$drv" seed $S parallel_scale --probing --draw $S --rowscale 1 $f | grep -A4 "^reduced:" | grep "row" | sed -E 's/^ *row ([0-9]+): ([^ ]+) .*/\1:\2/' | tr '\n' ' ')
  printf 'factor %-11s | %-62s | %-62s | %-12s | reduced sides %s\n' "$f" "${a#oracle: }" "${b#oracle: }" "${c#oracle: }" "$sides"
done
echo "== factor 1000003 on another row (failing options)"
for r in 0 2 3; do
  for f in 1000003; do
    a=$("$drv" seed $S parallel_scale --probing --draw $S --rowscale 1 1 --rowscale $r $f --quiet | tail -1)
    printf 'row %s x %s (row 1 x 1): %s\n' "$r" "$f" "${a#oracle: }"
    a=$("$drv" seed $S parallel_scale --probing --draw $S --rowscale $r $f --quiet | tail -1)
    printf 'row %s x %s (row 1 x 1000003): %s\n' "$r" "$f" "${a#oracle: }"
  done
done
echo "== all 24 row orders (failing options | defaults+row_rules off | defaults)"
for p in 0,1,2,3 0,1,3,2 0,2,1,3 0,2,3,1 0,3,1,2 0,3,2,1 1,0,2,3 1,0,3,2 1,2,0,3 1,2,3,0 1,3,0,2 1,3,2,0 2,0,1,3 2,0,3,1 2,1,0,3 2,1,3,0 2,3,0,1 2,3,1,0 3,0,1,2 3,0,2,1 3,1,0,2 3,1,2,0 3,2,0,1 3,2,1,0; do
  a=$("$drv" seed $S parallel_scale --probing --draw $S --perm $p --quiet | tail -1)
  b=$("$drv" seed $S parallel_scale --probing --defaults --off row_rules --perm $p --quiet | tail -1)
  c=$("$drv" seed $S parallel_scale --probing --defaults --perm $p --quiet | tail -1)
  printf 'order %s | %-62s | %-62s | %s\n' "$p" "${a#oracle: }" "${b#oracle: }" "${c#oracle: }"
done
