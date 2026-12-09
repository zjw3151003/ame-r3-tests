#!/usr/bin/env bash
# repro_r3.sh — one-shot reproduction of "R3_任务交付.md".
# Runs: 39-case rerun, 12 multitype, 95 dtype, 45 boundary, 41 mutation,
# and the 19-op verify + lower probe on the latest buddy main build.
#
#   docker exec -it -u zjw ame-env bash
#   bash /work/repro_r3.sh
#
# Expected:
#   rerun:      PASS=39 FAIL=0
#   multitype:  PASS=12 FAIL=0
#   dtype:      PASS=95 FAIL=0 OTHER=0
#   boundary:   PASS=45 FAIL=0 OTHER=0
#   mutation:   PASS=1 FAIL=40 OTHER=0   (sole PASS = expected survivor C3 mmean)
#   verify-main FINAL: parse-ok=19 parse-failed=0
#   madd.ew lower: exit=0 ; translate: exit=139 (SEGV, recorded as-is)
set -uo pipefail
export AME_GEM5=/work/src/AME_gem5
cd /work/guide/isa

run_dir() {
    local dir="$1" results="$2"
    export ZTT_RESULTS="/work/r3-cases/$results"
    local pass=0 fail=0 other=0
    : > "/work/r3-cases/$results.txt"
    for f in /work/r3-cases/$dir/*.json; do
        name=$(basename "$f")
        out=$(timeout 180 bash /work/guide/isa/run.sh case "$f" 2>&1)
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

# ---- 1. i32 rerun (39 cases) ----
echo "== 1. rerun (39) =="
run_dir gen rerun-results

# ---- 2. multitype (12 cases) ----
echo "== 2. multitype (12) =="
run_dir multitype multitype-results

# ---- 3. dtype matrix (95) ----
echo "== 3. dtype (95) =="
run_dir dtype-cases dtype-results

# ---- 4. boundary (45) ----
echo "== 4. boundary (45) =="
run_dir boundary-cases boundary-results

# ---- 5. mutation (41) ----
echo "== 5. mutation (41) =="
run_dir mutation-v2 mutation-v2-results

# ---- 6. latest buddy main: 19-op verify + lower probe ----
echo "== 6. dialect verify (buddy main) =="
B=/work/build-latest/buddy-build/bin
if [ -x "$B/buddy-opt" ]; then
    bash /tmp/verify_main2.sh 2>/dev/null | grep -E "verify-main" || true
    bash /tmp/verify_main4.sh 2>/dev/null | grep -E "verify-main|x-variant"
    cd /tmp && bash /tmp/verify_main4.sh >/dev/null 2>&1 || true
else
    echo "buddy main not built; see 附录 A of R3_任务交付.md"
fi
echo DONE
