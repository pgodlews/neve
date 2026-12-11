#!/usr/bin/env bash
# Seasonal validation: for each month of a year, fetch 4 days starting on the 15th,
# benchmark days 0 and 3, keep the CSVs, delete the data. Resumable: a month whose
# results exist is skipped, so a spot eviction or restart just carries on.
#
# usage: cloud/validate.sh WORK_DIR RESULTS_DIR [YEAR] [WORKERS]
#   WORK_DIR    fast scratch disk (data lives here briefly, ~7 GB per month)
#   RESULTS_DIR persistent disk; CSVs and logs end up here
set -euo pipefail
WORK=$1; RES=$2; YEAR=${3:-2024}; WORKERS=${4:-$(nproc)}
CODECS=hier2,ctx3,sz3,sz3-lr,sz3-interp,sz3-xyt,zfp,sperr,quant+dt+pcodec
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$WORK" "$RES"
for M in 01 02 03 04 05 06 07 08 09 10 11 12; do
  OUT="$RES/$YEAR-$M"
  if [ -f "$OUT/.done" ]; then echo "$YEAR-$M done already"; continue; fi
  D="$WORK/$YEAR-$M-15"
  echo "== $YEAR-$M: fetch $(date -u +%T)"
  uv run --project "$HERE" python "$HERE/src/fetch_week.py" "$D" "$YEAR-$M-15T00" 96
  echo "== $YEAR-$M: bench $(date -u +%T)"
  (cd "$HERE/src" && uv run --project "$HERE" python -m neve.bench "$D" "$OUT" \
      --days 0,3 --codecs "$CODECS" --workers "$WORKERS")
  sha256sum "$D"/*.npy > "$OUT/source.sha256"
  rm -rf "$D"
  touch "$OUT/.done"
done
echo "== all months done $(date -u +%T)"
