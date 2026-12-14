#!/usr/bin/env bash
# CPU experiments of Section 6 for n = 64 to 512 (Tables 2 to 5); the results reported in the paper
# are in results/cpu_20261128 at the top of the repository.
# When these results were produced, this script was named run_all.sh.
#
#   bash run_cpu.sh                 all experiments
#   QUICK=1 bash run_cpu.sh         a short run (a few minutes) to check that everything works
#   THREADS=8 bash run_cpu.sh       limit the number of BLAS threads, e.g. on a shared server
#   REPEAT=5 bash run_cpu.sh        repetitions per operation in the timing runs (default 10)
#   PY=/path/to/python bash run_cpu.sh
#
# Results are written to results/<date_time>/ ; progress.log records when each step started.
set -eo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
REPEAT=${REPEAT:-10}
OUT=results/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
TH=""
if [ -n "${THREADS:-}" ]; then TH="--threads $THREADS"; fi

log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/progress.log"; }

log "self-test"
$PY fhecet_bench.py selftest $TH 2>&1 | tee "$OUT/selftest.log"

if [ -n "${QUICK:-}" ]; then
  log "quick timing run"
  $PY fhecet_bench.py timing --n 64 --logq 16 32 64 --repeat 3 --out "$OUT" --tag quick $TH 2>&1 | tee "$OUT/timing_quick.log"
  log "quick error-rate run"
  $PY fhecet_bench.py errors --n 64 --logq 32 --trials 20 --out "$OUT" --tag quick $TH 2>&1 | tee "$OUT/errors_quick.log"
  log "done"
  exit 0
fi

# 1. Running times and communication: Tables 2 to 4
for n in 64 128 256 512; do
  log "timing n=$n"
  $PY fhecet_bench.py timing --n $n --logq 16 32 64 --helpers 10 --kappa 128 --r 1 \
      --repeat "$REPEAT" --out "$OUT" --tag n$n $TH 2>&1 | tee "$OUT/timing_n$n.log"
done

# 2. False-negative and false-positive rates with kappa = 128 and r = 1 (Table 5)
log "error rates n=64,128"
$PY fhecet_bench.py errors --n 64 128 --logq 16 32 64 --kappa 128 --trials 200 \
    --out "$OUT" --tag k128_n64_128 $TH 2>&1 | tee "$OUT/errors_k128_n64_128.log"
log "error rates n=256"
$PY fhecet_bench.py errors --n 256 --logq 32 64 --kappa 128 --trials 50 \
    --out "$OUT" --tag k128_n256 $TH 2>&1 | tee "$OUT/errors_k128_n256.log"

# 3. Check of the false-positive bound with small kappa (Section 6.5). These values of kappa are NOT secure;
#    they only make false positives frequent enough to be measured.
log "false-positive check with small kappa"
$PY fhecet_bench.py errors --n 64 --logq 32 --kappa 4 8 --trials 2000 --scenarios fresh \
    --ct-reuse 20 --out "$OUT" --tag fp_small_kappa $TH 2>&1 | tee "$OUT/errors_fp_small_kappa.log"

log "done"
