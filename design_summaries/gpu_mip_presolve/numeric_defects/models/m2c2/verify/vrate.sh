#!/usr/bin/env bash
# Own rate measurement (vdrv rate; not the triage's run_rate.sh), two processes at a time.
#  (1) profile parallel_scale --singletons, the options of the failing run on every seed
#      (variant(7100182910335) + growth_ratio_continuous), 2 x 10,000,000 own seeds from 9830000000000,
#      with the residue counter (VCOUNT=1);
#  (2) the same without --singletons, 2 x 5,000,000 seeds from 9835000000000;
#  (3) campaign style (each seed its own variant and drawn switches): gprs_fuzz --profile parallel_scale
#      --singletons --switches, 2 x 10,000,000 seeds from 9840000000000.
O="--variant 7100182910335 --draw 7100182910335"
( time VCOUNT=1 ./build/v/vdrv rate 9830000000000 10000000 parallel_scale --singletons $O > rate/fixed.singletons.1.txt 2> rate/fixed.singletons.1.err ) 2> rate/fixed.singletons.1.time &
( time VCOUNT=1 ./build/v/vdrv rate 9830010000000 10000000 parallel_scale --singletons $O > rate/fixed.singletons.2.txt 2> rate/fixed.singletons.2.err ) 2> rate/fixed.singletons.2.time &
wait
VCOUNT=1 ./build/v/vdrv rate 9835000000000 5000000 parallel_scale $O > rate/fixed.plain.1.txt 2> rate/fixed.plain.1.err &
VCOUNT=1 ./build/v/vdrv rate 9835005000000 5000000 parallel_scale $O > rate/fixed.plain.2.txt 2> rate/fixed.plain.2.err &
wait
./build/v/gprs_fuzz 9840000000000 10000000 --profile parallel_scale --singletons --switches > rate/campaign.1.txt 2>&1 &
./build/v/gprs_fuzz 9840010000000 10000000 --profile parallel_scale --singletons --switches > rate/campaign.2.txt 2>&1 &
wait
echo finished > rate/finished.txt
