#!/usr/bin/env bash
# repro_r3_boundary.sh — one-shot reproduction of "R3_边界与变异测试留档.md".
# Generates dtype/boundary/mutation cases and runs all 181 on gem5.
#
#   docker exec -it -u zjw ame-env bash
#   bash /work/repro_r3_boundary.sh
#
# Expected (as archived 2026-12-07):
#   dtype-cases:     PASS=95  FAIL=0 OTHER=0
#   boundary-cases:  PASS=45  FAIL=0 OTHER=0
#   mutation-v2:     FAIL=41  (survived=0)
set -uo pipefail
cd /work/r3-cases

python3 /tmp/gen_dtype_cases.py dtype-cases | head -1
python3 /tmp/gen_boundary_cases.py boundary-cases | head -1
python3 /tmp/gen_mutation_cases.py mutation-v2 | head -1

export AME_GEM5=/work/src/AME_gem5
cd /work/guide/isa

run_dir() {
    local dir="$1" results="$2"
    export ZTT_RESULTS="/work/r3-cases/$results"
    local pass=0 fail=0 other=0
    : > "/work/r3-cases/$results.txt"
    for f in /work/r3-cases/$dir/*.json; do
        name=$(basename "$f")
        out=$(timeout 180 bash run.sh case "$f" 2>&1)
        local why=""
        if echo "$out" | grep -q '^PASS case'; then
            pass=$((pass+1)); status=PASS
        elif echo "$out" | grep -q '^FAIL '; then
            fail=$((fail+1)); status=FAIL
            why=$(echo "$out" | grep -am1 '^FAIL ')
        else
            other=$((other+1)); status=OTHER
            why=$(echo "$out" | tail -1)
        fi
        echo "$name $status $why" >> "/work/r3-cases/$results.txt"
    done
    echo "$dir: PASS=$pass FAIL=$fail OTHER=$other"
}

mkdir -p /work/r3-cases/dtype-results /work/r3-cases/boundary-results /work/r3-cases/mutation-v2-results
run_dir dtype-cases dtype-results
run_dir boundary-cases boundary-results
run_dir mutation-v2 mutation-v2-results
echo DONE
