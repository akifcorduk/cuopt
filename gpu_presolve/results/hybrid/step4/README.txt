Hybrid step 4a: a device phase that applies reductions in bulk before any host state exists
============================================================================================

Code      branch hybrid/step4 of the fork (base c8302db9d, hybrid/main). The tools that ran were
          built from ff98f33837144ef1e2f7f2f611f83132a11ad415 (tools/m2_build.sh hy4, parts
          release and device, into $DEPS/build/m2_hy4; the later commits of the branch change
          scripts and this directory only).
Machine   ipp2-0047, dev container of slot b: 48 CPUs, one NVIDIA H200 (144 GB), CUDA 12.9.86,
          g++ 14.4.0. GPU idle, one process at a time in the timed passes. The load average of
          the node was 5 to 7 when the steps started (work in other containers; step 3 had 2
          to 4). 2026-11-30.
Sets      nine  = $DEPS/csr_dumps (the nine largest, 16e6 to 257e6 nonzeros)
          dev   = $DEPS/csr_dumps_dev (35 dumps; 31 of them are the dev set of the checks)
          bench = $DEPS/csr_dumps_bench (the 240)
          "from 1e6" = from 1e6 nonzeros: all nine, 30 of the 240, 12 of the 35.
Sides     a  CPU        gprs_presolve (host tool), default options
          b  CPU huge   gprs_presolve --huge-pages
          c  hybrid     gprs_presolve_device --state-build device --start-filters (step 3)
          d  hybrid + device phase   c with --device-rounds
          for the reduced sizes only: cpu_filters = gprs_presolve --start-filters
Times     seconds of the engine (result_t::seconds: for d from the upload of the model to the
          composed result, without reading the dump), the smallest of three passes per instance
          and side; a pass runs a, b, c, d in turn on each dump (node_runs.sh,
          tools/hybrid_step4_run.py). A split is that of the fastest pass of the instance.

Files
  tables.txt        every table below in full
  timing.csv        per set, instance and side: every item of the split
  sizes.csv         per instance: reduced sizes of the CPU tool with --start-filters and of d,
                    status, phase kept or dropped, rounds, hash equal
  correctness.csv   per set, instance and pass of d: status, sizes, hash, phase, rounds
  check_*.txt       the lines of check/run_check.py (one per instance, then the counts)
  check_phase.txt   per check set: statuses, what the phase did, checks passed and failed
  build_m2_hy4.txt  the build report (checksums of the tools, compile lines)
  node_runs_log.txt the log of the node runs
  node_runs.sh, make_tables.sh   what ran on the node, and how the tables were made

@@BODY@@
