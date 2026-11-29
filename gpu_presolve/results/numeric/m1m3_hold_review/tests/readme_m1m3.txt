OK      G3 main: right in the base, wrong in merged, all sets: README 398 | files 398
OK      G3 main: of them at the default options: README 41 | files 41
OK      G3 main: with the singleton columns off: README 3 | files 3
OK      G3 main: range in the other eight sets: README (32, 68) | files (32, 68)
        per set: default 41, primal 32, off_row_rules 40, off_propagation 68, off_tightening 40, off_doubleton 47, off_parallel_rows 41, off_dual_fixing 45, off_simple_probing 41, off_singleton_cols 3
OK      G3 main: wrong in the base and right now: README 467597 | files 467597
OK      G3 main: exact base | merged: README (6468564, 6673969) | files (6468564, 6673969)
OK      G3 main: tol base | merged: README (2225657, 2487451) | files (2225657, 2487451)
OK      G3 main: WRONG base | merged: README (1305758, 838559) | files (1305758, 838559)
OK      G3 main: results with a point off base | merged: README (158956, 8002) | files (158956, 8002)
OK      G3 main: verdict_hard base | merged: README (741736, 426880) | files (741736, 426880)
OK      G3 main, default options: WRONG, point off, verdict_hard base: README (133234, 16595, 73389) | files (133234, 16595, 73389)
OK      G3 main, default options: WRONG, point off, verdict_hard merged: README (87340, 569, 43120) | files (87340, 569, 43120)
OK      G3 main (turned file): e->W + t->W: README 398 | files 398
OK      G3 main (turned file): W->e + W->t: README 467597 | files 467597
OK      G3 triage main: results judged again: README 398 | files 398
OK      G3 triage main: of M1 | of M3 | other: README (47, 351, 0) | files (47, 351, 0)
OK      G3 triage main, M1: verdict hard, verdict soft, point hidden, point lost: README (24, 14, 8, 1) | files (24, 14, 8, 1)
OK      G3 triage main, M1: kinds beyond those four: README 0 | files 0
OK      G3 triage main, M3: verdict hard, verdict soft, no reading, points off: README (217, 104, 26, 4) | files (217, 104, 26, 4)
        M3 kinds as the file has them: {'verdict hard': 217, 'verdict soft': 104, 'no_reading': 26, 'point lost': 4}
        at the default options: of M1 3, of M3 38
        points of M1 that are off (triage_main.txt), amount, model, set, kind:
          1.2e-06  seed 335 model 6443  off_propagation  point lost
          1.2e-06  seed 342 model 5169  off_propagation  point hidden
          0.0009  seed 303 model 10510  default  point hidden
          0.0009  seed 303 model 10510  off_dual_fixing  point hidden
          0.0009  seed 303 model 10510  off_parallel_rows  point hidden
          0.0009  seed 303 model 10510  off_simple_probing  point hidden
          0.0009  seed 303 model 10510  off_singleton_cols  point hidden
          0.0009  seed 303 model 10510  off_tightening  point hidden
          0.0009  seed 303 model 10510  primal  point hidden
OK      G3 triage knobs: all | M1 | M3: README (211, 155, 56) | files (211, 155, 56)
OK      G3 triage knobs: at the default options: README 25 | files 25
        kinds: M1 point hidden 143, M1 verdict hard 12, M3 point lost 1, M3 reduced_infeasible 50, M3 verdict hard 2, M3 verdict soft 3
        points of M1 that are off: 143, smallest 1.03211e-06, largest 2.59761e-05, above 2e-6: 25
OK      G3 triage s0: all | M1 | M3: README (7, 1, 6) | files (7, 1, 6)
        kinds: M1 verdict hard 1, M3 no_reading 1, M3 verdict hard 3, M3 verdict soft 2
OK      G3 triage knobs41: all | M1 | M3: README (12, 9, 3) | files (12, 9, 3)
        kinds: M1 point hidden 9, M3 reduced_infeasible 3
        points of M1 that are off: 9, smallest 1.08063e-06, largest 0.00708008, above 2e-6: 1
OK      G4: oracle failures base|M1|M3|merged, --skew: README (115, 92, 127, 101) | files (115, 92, 127, 101)
OK      G4: the same, --skew-singletons: README (1181, 806, 1186, 810) | files (1181, 806, 1186, 810)
OK      G4: the same, --skew-kept: README (77, 54, 78, 55) | files (77, 54, 78, 55)
OK      G4: the same, --probing-wide: README (50, 4, 50, 4) | files (50, 4, 50, 4)
OK      G4: the same, --skew --columns: README (201, 154, 314, 236) | files (201, 154, 314, 236)
OK      G4: seeds that fail in merged and not in the base, five sets: README (9, 4, 1, 0, 83) | files (9, 4, 1, 0, 83)
OK      G4: their sum (the 97 of the decision): README 97 | files 97
OK      G4: seeds that M3 alone adds: README (12, 5, 1, 0, 114) | files (12, 5, 1, 0, 114)
OK      G4: of them gone in merged: README (3, 1, 0, 0, 31) | files (3, 1, 0, 0, 31)
OK      G4: the 132 and the 35 of 'Interactions': README (132, 35) | files (132, 35)
OK      G4: models in nine sets: README 27000135 | files 27000135
OK      G4: second presolves of merged, changed: README (5527253, 0) | files (5527253, 0)
OK      G4: structure failures of merged: README 0 | files 0
OK      G4: lowest findings ratio: README 0.996 | files 0.996
        skew_columns simple_probing: 1005 -> 1001
OK      G4 judged: wrong base|M1|M3|merged, skew: README (2, 0, 4, 0) | files (2, 0, 4, 0)
OK      G4 judged: wrong base|M1|M3|merged, skew_singletons: README (34, 5, 35, 6) | files (34, 5, 35, 6)
OK      G4 judged: wrong base|M1|M3|merged, skew_kept: README (11, 3, 11, 3) | files (11, 3, 11, 3)
OK      G4 judged: wrong base|M1|M3|merged, skew_columns: README (8, 0, 17, 0) | files (8, 0, 17, 0)
OK      G4 judged: wrong base|M1|M3|merged, probing_wide: README (46, 0, 46, 0) | files (46, 0, 46, 0)
OK      G4 judged: wrong in merged and right in the base: README 1 | files 1
OK      G4 judged: verdict class in merged and not in the base, --skew and --skew --columns: README (2, 13) | files (2, 13)
OK      G4 judged: verdict class, base | merged: README (842, 95) | files (842, 95)
NOTE    'wrong by the exact judgement and new against the base: M3 alone 12' (Interactions): the stored table has no line per seed for M3 alone; the totals give at least 12
0 figures differ
