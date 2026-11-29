Model files of the attack, in the format of the probe of the parallel-row attack
("ncols nrows", per column "lower upper integer cost", per row "lower upper n (col value)*",
hex doubles).

stack_c.txt  2 p + x1 + x2 = 2 and 2 p + x1 + x2 >= 2 + 8e-7; p, x2 binary, x1 in
             [0, 1 - 9.5e-7]; costs 1, 0.25, 0.125. The parallel rows remove the second row
             (8e-7 off); simple probing takes the first with its gap of 9.5e-7; the reduced
             point p = 0 stands for a point at which the second row is off by 1.75e-6.
             fa8430e24, d0b01d5e8, ff6af6000: right (the first row stays). 97e798e44 and
             2f4e9b408: the point is off by 1.75e-6, default and primal-only, both builds.
stack_a.txt  the same without the costs of x1 and x2: x1 is a zero-cost singleton column.
             Every engine is off by 1.75e-6, the base fa8430e24 included (tightening of the
             side and the zero-cost singleton column take the row that the parallel rows
             kept), and the merged engine through simple probing.
both_800068.txt  found by tools/interplay.py (family both, seed 800068). Among its rows
             8 x1 >= 2.4e-6 and -4.5 x0 + 1.5 x1 + x4 = 0, x0 and x1 binary, x4 in [2e-7, 3].
             Simple probing takes the equation with its gap of 2e-7 (x1 = x0), and the reduced
             point x0 = 0 stands for x1 = 0: the first row, which the base removed with the
             bound of x1 rounded to 0, is off by 2.4e-6. fa8430e24, d0b01d5e8, ff6af6000: no
             tested point fails. 97e798e44, 2f4e9b408 and this branch: 2 of 2 off by 2.4e-6.
