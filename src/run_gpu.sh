#!/usr/bin/env bash
# GPU experiments of Section 6.6 (two configurations at 128-bit LWE security),
# run on an NVIDIA RTX A6000 on 12 December 2026.
# Usage:  bash run_gpu.sh     (takes several hours; run it in tmux or screen, or as
#                              nohup bash run_gpu.sh > run_gpu.out 2>&1 &)
# The output of every step is written to results_1212/logs/<step>.log, and the start and end
# of every step are recorded in results_1212/logs/status.txt.
# A failed step is recorded and the script continues with the next one; if selftest or bigcheck
# fails, the script stops.
# When the results in results/gpu_20261212 were produced, this script was named run_1212.sh.
set -u
cd "$(dirname "$0")"
PY=${PY:-python3}
OUT=${OUT:-results_1212}
mkdir -p "$OUT/logs"
STATUS="$OUT/logs/status.txt"
echo "=== $(date '+%F %T') run_gpu.sh started" >> "$STATUS"

run() {   # run <step name> <arguments of fhecet_bench_gpu.py ...>
  local name=$1
  shift
  echo "=== $(date '+%F %T') start $name" | tee -a "$STATUS"
  "$PY" -u fhecet_bench_gpu.py "$@" 2>&1 | tee "$OUT/logs/$name.log"
  local rc=${PIPESTATUS[0]}
  echo "=== $(date '+%F %T') end $name (exit $rc)" | tee -a "$STATUS"
  return "$rc"
}

# 0. Self-test: every GPU operation is compared bit by bit with the CPU program fhecet_bench.py,
#    and every experiment is run once with tiny parameters
run selftest selftest --seed 1212 || { echo "selftest failed: stop" | tee -a "$STATUS"; exit 1; }

# 1. One checked run of every algorithm for n = 2900, q = 2^64, kappa = 256; prints the estimated
#    durations of the following steps
run bigcheck_n2900 bigcheck --n 2900 --logq 64 --kappa 256 --out "$OUT" --seed 121201 \
  || { echo "bigcheck failed: stop" | tee -a "$STATUS"; exit 1; }

# 2. Running times and communication (Table 9)
run timing_n1400_k256 timing --n 1400 --logq 32 --kappa 256 --repeat 5 --warmup 1 \
  --out "$OUT" --tag n1400_k256 --seed 121202
run timing_n2900_k256 timing --n 2900 --logq 64 --kappa 256 --repeat 5 --warmup 1 \
  --out "$OUT" --tag n2900_k256 --seed 121203

# 3. Supported multiplicative depth (Table 7)
run depth_n1400_k256 depth --n 1400 --logq 32 --kappa 256 --max-depth 2 --keys 3 \
  --trials-eq 200 --trials-neq 100 --out "$OUT" --tag n1400_k256 --seed 121204
run depth_n2900_k256 depth --n 2900 --logq 64 --kappa 256 --max-depth 3 --keys 3 \
  --trials-eq 200 --trials-neq 100 --out "$OUT" --tag n2900_k256 --seed 121205

# 4. Error rates: several keys, constants and circuits, equal messages and three kinds of unequal
#    messages (Table 8)
run errors_n1400 errors --n 1400 --logq 32 --kappa 128 256 --keys 3 \
  --trials-eq 1000 --trials-neq 200 --ct-reuse 50 --progress --out "$OUT" --tag n1400 --seed 121206
run errors_n2900_k256 errors --n 2900 --logq 64 --kappa 256 --keys 3 \
  --trials-eq 600 --trials-neq 200 --ct-reuse 100 --progress --out "$OUT" --tag n2900_k256 --seed 121207

# 5. Summary: one table per configuration (Tables 6 to 9)
run summary summary --dir "$OUT" --tag 1212

echo "=== $(date '+%F %T') run_gpu.sh finished" | tee -a "$STATUS"
