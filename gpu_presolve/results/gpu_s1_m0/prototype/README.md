# Milestone M0 of the Stage 1 GPU plan, task "prototype": results

Branch `m0/prototype`, started from the project branch `feat/gpu-presolve` at `aa757b81f`.
Every figure here is measured. Instance sets: "the 240" are the MIPLIB benchmark dumps, "the 17"
the local dumps of the Mac. Seconds from the Mac and from the node are never mixed.

## `mac/` (Apple M3 Pro, release build of `build_host_local.sh`, three jobs at a time)

- `bench240_<position>.csv`, `local17_<position>.csv`: one row per instance (status, hash,
  sizes, rounds, calls, work, findings and records of every family, seconds, the counters of the
  prototype) for the positions of `GPRS_BATCH`: `off` (unset), 0, 7, 15 (7 + AM-1), 23 (7 +
  AM-2), 31 (both), 39 (7 without the repair of the crossing rule). Written by
  `tools/m0_proto_check.sh`. The seconds are of one pass under load and are not a timing.
- `bench240_compare.txt`, `local17_compare.txt`: the comparisons (`tools/m0_proto_compare.py`):
  the position off against the stored runs of the project branch, and the positions against
  each other.
- `steps/`: the step files of three of the 17 (`tools/m0_step_dump.sh`): the index of every
  batch step (`<instance>.steps.csv`), the replay of every step file with the number of arrays
  that differ and the host seconds of the step (`<instance>.replay.txt`), and the sizes of the
  step files (`file_sizes.txt`). The step files themselves are not stored.
- `trace_bench240_*`: the instrumented engine (compile flag `GPRS_TRACE`) on the 240, levels 1
  and 2, one pass each: the CSV files of `analysis/gpu_s1_measure` (its table file is not
  stored: a pre-commit hook takes a figure in it for a version number; `analyse.py` writes it
  again from the traces), and
  `trace_bench240_reproduction.txt`, the comparison with the files of the measurement step of
  the design round (every count equal; seconds differ, they are one pass under three jobs).

## `node/` (the GPU node, host only, no GPU used)

Written by `tools/m0_proto_node.sh`: the tests of the three builds, the same comparisons on the
240 against the stored node run of the project branch, and the step files of one instance with
their replays.
