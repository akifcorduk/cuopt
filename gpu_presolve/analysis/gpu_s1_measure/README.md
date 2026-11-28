# Width, depth and tail of the Stage 1 work: the scripts of the measurement step

Milestone M0 of the Stage 1 GPU plan (`design_summaries/gpu_mip_presolve/stage1_gpu_design/PLAN.md`,
amendment AM-33). These are the scripts of the measurement step of the design round of
2026-11-28, copied from its scratch directory. Changed since (task "prototype-node"):
`extra_tables.py` skips a size class without an instance (the testbed sets have none below 5e4
nonzeros) and no longer says that the host seconds are those of the Mac. They read the traces that an engine
built with the compile flag `GPRS_TRACE` writes (`include/gprs/trace.hpp`).

- `parse_traces.py <level 1 dir> <level 2 dir> <prefix>` writes `<prefix>calls.csv`,
  `generations.csv`, `parts.csv`.
- `analyse.py <level 1 dir> <level 2 dir> <label> <prefix>` writes `<prefix>tables.txt` and
  `<prefix>instances.csv`.
- `extra_tables.py` writes the extra tables from the CSV files.
- `csv_columns.txt` names every column.

A run, as the measurement step made it (three jobs; the trace build is `build_host_local.sh`
with `GPRS_TRACE_BUILD=1`, or CMake with `-DGPRS_TRACE=ON`):

```bash
GPRS_TRACE=1 python3 tools/run_engine.py --tool <trace build>/gprs_presolve --jobs 3 \
  --dumps <dumps> --testbed testbed/benchmark240.json --set all --reps 3 --out <runs>/l1
GPRS_TRACE=2 python3 tools/run_engine.py --tool <trace build>/gprs_presolve --jobs 3 \
  --dumps <dumps> --testbed testbed/benchmark240.json --set all --reps 1 --out <runs>/l2
python3 analysis/gpu_s1_measure/parse_traces.py <runs>/l1 <runs>/l2 bench240_
python3 analysis/gpu_s1_measure/analyse.py <runs>/l1 <runs>/l2 "<label>" bench240_
```

Level 1 gives the seconds (the smallest of the repetitions per record), level 2 the footprints
of the findings. The counts do not depend on the machine; the seconds do.
