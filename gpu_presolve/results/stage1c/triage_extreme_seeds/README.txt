Evidence files of the triage of the campaign seeds (commit 6cfddea0e, branch
stage1-extreme-seeds, four commits on ff6af6000). Report of that work:
design_summaries/gpu_mip_presolve/stage1c_reports/m2/triage_extreme_seeds.json.

ON THE PROJECT BRANCH (added with the integration, branch stage1c-m2-triage on 897d43eb0)
Every run in this directory is of the engine of de07247da: the parallel-row repair ff6af6000
with the skew limit of a merge (3b535f870), the oracle allowances (d11c511b2) and the skew
limit of the subtraction of an equation (de07247da). The project branch takes the first two
and NOT de07247da (see ../attack_extreme_seeds/VERDICT.txt), and its engine has the switches
of the singleton-column rules and simple probing, which the triage's tree did not have. So:
- seeds/: the models of the 22 seeds as the presolve got them. They do not depend on the
  engine, and the merged fuzz tool still draws every one of them
  (../integrate_triage/part4/same_models.txt). sub_skew.txt is the hand-made model of
  de07247da: the engine of this branch loses its optimum (-199.057 for -200.057), as the
  engines before de07247da do. lost_head.txt is kept by the limit of the merge.
- campaign/: 281,200,008 models without a failure, engine of de07247da, no --probing and no
  --switches. The generator draws no skewed rows, so these runs do not reach either limit.
  The integration ran its own campaigns on the merged engine (../integrate_triage/part5).
- identity/: the 257 dump lines of the engine of de07247da, equal to those of ff6af6000. The
  attack found d11c511b2 equal to it on the 257 dumps with default options. The integration
  compared the merged engine with 897d43eb0 itself (../integrate_triage/part3).
- wrong_engines.txt: 117 wrong engines against the triage's tree and its 505 tests. The line
  ps_subtracts_skewed is of an engine that this branch does not have: what that wrong engine
  does is what the engine of this branch does. check/make_mutants.py of this branch has 160
  wrong engines; ps_takes_skewed is the one that this work added.

campaign/        the totals of twelve runs of tools/run_campaign.sh with 3 processes; log.txt
                 has the first seed and the seeds per profile of each
identity/        one line per dump for the 240 benchmark dumps and the 17 local dumps, default
                 and primal-only: status, sizes, reduced-model hash, stack hash, fixed-point
                 flag, dual findings, rounds, findings per family
wrong_engines.txt   each wrong engine with 1,440,000 campaign models (seeds 8000000000 on,
                 32,000 per profile, no option, --singletons, --columns) and the tests
seeds/           list.txt: name, profile, seed, option. Model format: rows, columns, offset;
                 per row lower, upper, number of entries, then column and value of each; per
                 column lower, upper, cost, type. a1_m0model.txt: seed 32077278 as milestone
                 M0 generated it. b_shrunk.txt: seed 403349198 shrunk. lost_head.txt and
                 sub_skew.txt: the two hand-made models.
