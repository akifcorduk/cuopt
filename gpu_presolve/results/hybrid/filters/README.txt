Start filters of the rule families, host side ("the GPU finds, the CPU applies")
==============================================================================

Branch hybrid/filters-host, commit 763b4abbc6ef44d7b034fd1a225213752cddbcc4 (base 1d644f1bf).
Code: include/gprs/filters.hpp, src/filters.cpp, options_t::start_filters (default off),
gprs_presolve --start-filters. Every number below is of that commit.

What was measured
-----------------
off: the engine as it is. on: --start-filters, the filters computed on the host. The seconds
of the filters are reported apart ("filter"): they are the part that a device kernel takes.
"apply" is what the host does with their results (lists from the masks, buckets of the
parallel rows from the sorted keys) and stays on the host.

Reductions, Mac (release build, tools/run_engine.py, one repetition, compare_runs.py):
  mac_reductions_240.csv  the 240 benchmark dumps: status, reduced sizes, hash, off and on
  mac_reductions_17.csv   the 17 local dumps
Seconds, node ipp2-0050 (48 CPUs, load average 3.8 to 5.2 from other work, one process at a
time under the lock of the timing runs, off and on alternating, 3 passes, smallest value per
instance and item; tools/filter_time.py, tables by tools/filter_table.py):
  node_nine_table.txt               the nine largest MIPLIB dumps ($DEPS/csr_dumps)
  node_nine_per_instance.csv
  node_nine_per_instance_families.txt  per instance and family: seconds, listed, findings
  node_nine.jsonl                   every run of the nine (54 lines)
  node_bench240_from_1e6_table.txt  the 30 of the 240 with at least 1e6 nonzeros
  node_bench240_all_table.txt       all 240
  node_bench240_per_instance.csv
The 1440 runs of the 240 are on the scratch of the node:
$DEPS/results/hybrid/filters/bench240.jsonl (3 MB).

Columns of the tables: off, on = seconds of the family; gone % = share of the off seconds
that is gone with the filters; filter = seconds of the family's filter on the host;
listed % = share of the rows (columns for dual_fixing and singleton_cols) on the start list.

Reductions
----------
Mac: 257 instances compared (240 + 17). 256 have the same status and the same reduced model
bit for bit (model hash). The node gives the same on the 240 (239 equal, the same one
differs) and on the nine (9 equal).

The one that differs, neos-2075418-temuka (349602 x 122304, 7.6M nonzeros): off returns
"unchanged" and no fixed point, on returns "reduced" with a fixed point (same sizes, 119658
rows edited by row tightening). Cause: a budget. Without the filters row tightening spends
its stall budget (22871072 work units, two passes over the model without a finding) before
it reaches the first row it can edit, stops, and the round ends. With the filters it starts
at the 119658 rows that its filter names. Not a missed finding: on does more.

Three more instances have the same reduced model and other counters, for the same reason (a
family that stops on its budget without the filters, or stops later with them, so the same
reductions fall into other passes): 30n20b8 (rounds 3 | 2), co-100 (16 rows are deleted by
the row rules instead of merged by the parallel rows), traininstance2 (rebuilds 3 | 2).

With the option off the engine of this branch gives, on the 257 Mac dumps, what the base
commit gives in every key that compare_runs.py compares (hash, rounds, work, findings per
family).

The assertion build with --start-filters ran the 257 Mac dumps without a failed assertion
(the state is checked for consistency after every phase).

Seconds
-------
Rule seconds = the summed seconds of the ten families. Node ipp2-0050, minimum of 3 passes.

                                   nine largest      30 of the 240     all 240
                                   (703M nonzeros)   from 1e6 nnz
                                                     (114M nonzeros)   (151M nonzeros)
  rule seconds off                     46.11             7.14            10.86
  rule seconds on                      33.66             4.20             6.28
  gone                                 27.0%            41.2%            42.2%
  filter seconds (host, to a device)   17.97             5.40             7.11
    of them the sort of the keys        0.75             0.15             0.23
  applying the filters (stays)          1.46             0.24             0.41
  state build                          35.20             4.96             6.72
  engine off                           93.47            14.27            20.68
  engine on, filters on the host      100.66            16.96            23.62
  engine on less its filter seconds    82.70            11.56            16.51
    against engine off                -11.5%           -19.0%           -20.2%

Per family, nine largest (seconds off, on, share gone, filter seconds, share listed):
  row_rules        2.99   2.55   15.0%   0.28    5.7%
  propagation      8.88   5.79   34.9%   3.95    8.9%
  tightening       8.44   5.17   38.7%   6.29   37.6%
  doubleton        5.26   5.21    1.0%   0.08   20.0%
  parallel_rows   12.43   7.07   43.2%   6.86    4.1%
  dual_fixing      2.34   2.32    1.0%   0.15    0.4%
  simple_probing   0.17   0.14   17.9%   0.08    0.0%
  singleton_cols   5.49   5.33    2.9%   0.18   13.4%
Per family, 30 of the 240 from 1e6 nonzeros:
  row_rules        0.70   0.61   13.2%   0.07    3.0%
  propagation      2.19   1.36   38.0%   1.52   19.5%
  tightening       2.12   1.03   51.2%   2.53    4.9%
  doubleton        0.33   0.30    7.9%   0.02    1.5%
  parallel_rows    1.39   0.53   62.2%   1.20    4.2%
  dual_fixing      0.06   0.05   16.0%   0.02    1.6%
  simple_probing   0.22   0.19   11.2%   0.02    0.4%
  singleton_cols   0.14   0.12    9.2%   0.02    3.4%

Per instance, nine largest (rule seconds off | on):
  usafa                1.29 | 0.44     t11nonreg            3.61 | 3.35
  a2864-99blp          0.38 | 0.38     neos-4332810-sesia  15.91 | 13.41
  neos-3740487-motru   2.14 | 0.62     dlr2                10.82 | 9.81
  square47             0.69 | 0.69     hawaiiv10-130        8.95 | 4.88
                                       neos-4535459-waipa   2.33 | 0.08

What the numbers say
- Where a model reduces little the first full scan is the rule time, and it goes: waipa
  (257M nonzeros) 2.33 s to 0.08 s, motru 2.14 to 0.62, usafa 1.29 to 0.44.
- Where the families find much (sesia: 13M findings of the row rules, dlr2: 26M of dual
  fixing) the time is the work of the reductions and stays.
- A family is not saved the rows that events list again. On t11nonreg the filters of row
  tightening and of the parallel rows list 0.0% of the rows, and the two families keep 0.95 s
  of 1.04 s and 0.93 s of 0.97 s: every row they visit was listed by an event (the row rules
  make 1.3M findings there before their first call). On hawaii the parallel rows keep 2.2 s
  of 3.5 s with 0.0% of the rows listed. Which events list them was not traced.
- square47 gains nothing (0.69 s | 0.69 s; square41 of the 240 likewise): 96% of its rows are
  listed for the row rules and bound propagation, and on the Mac bound propagation and row
  tightening stop on their stall budget in the first round with and without the filters.
- The filters of row tightening and of the parallel rows cost the host 6.29 s and 6.86 s on
  the nine, against 8.44 s and 12.43 s for all calls of the two families without the
  filters. With the filters on the host the engine is 7.7% slower on the nine (100.66 s
  against 93.47 s); the option pays only when a device takes the filters.
- The state build is 35.2 s of 93.5 s on the nine.

Repeat
------
Node: python3 tools/filter_time.py <gprs_presolve> <dump dir> 3 <out.jsonl>, then
python3 tools/filter_table.py <out.jsonl> [--min-nnz 1000000] [--csv <file>].
Mac: tools/run_engine.py twice, the second time with --tool-arg=--start-filters, then
tools/compare_runs.py <off> <on> --ignore rules,start,column_counts,columns,probing (the
work counts of the families differ by design; "rounds", "rebuilds" and "parallel_rows" are
compared and are where three instances with the same reduced model differ).

Not done
--------
No device kernel. No filter for dual_cols and parallel_cols (the families are not built; their
lists stay full). The filters of the row rules (forcing rows), of simple probing and of the
singleton columns are the tests that need no entry of the row; what the family then finds
in a listed row is not predicted. No filter is evaluated again after the build: rows that
events list are visited as before. The start filters were run with the host state build
only. neos-2075418-temuka, the one model that differs, was not put through the solution
check.
