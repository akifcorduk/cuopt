#!/bin/bash
# three interleaved passes, one process at a time
D=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench
cd /private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_design/critique-cost
mkdir -p out/time
for p in 1 2 3; do
python3 tools/run.py ../repro/build897/release/gprs_presolve $D out/time/base_$p.json 1
python3 tools/run.py ../design-ledger/proto/build/release/gprs_presolve $D out/time/ledger_off_$p.json 1 GPRS_LEDGER=0
python3 tools/run.py ../design-ledger/proto/build/release/gprs_presolve $D out/time/ledger_on_$p.json 1 GPRS_LEDGER_REDUNDANT=1
python3 tools/run.py ../design-exact/build/gprs_presolve $D out/time/exact_off_$p.json 1 GPRS_EXACT=0
python3 tools/run.py ../design-exact/build/gprs_presolve $D out/time/exact_1279_$p.json 1 GPRS_EXACT=1279
python3 tools/run.py ../design-exact/build/gprs_presolve $D out/time/exact_1535_$p.json 1 GPRS_EXACT=1535
python3 tools/run.py ../design-units/build/release/gprs_presolve $D out/time/units_off_$p.json 1 GPRS_NUM=0
python3 tools/run.py ../design-units/build/release/gprs_presolve $D out/time/units_on_$p.json 1 GPRS_NUM=2047
done
echo TIMING_DONE
