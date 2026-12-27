#!/bin/bash
# Study 2 runner. Usage: ./run.sh [smoke|a|b|analyse|all]   (default: all). Safe to stop and start again: finished work is kept.
set -eo pipefail; cd "$(dirname "$0")"; MODE=${1:-all}; R=results; [ "$MODE" = smoke ] && R=results_smoke
if [ ! -x .venv/bin/python ]; then ${PYTHON:-python3} -m venv .venv; .venv/bin/pip -q install --upgrade pip
  .venv/bin/pip -q install torch numpy scipy matplotlib safetensors "tokenizers<1" huggingface_hub; fi
PY=.venv/bin/python; mkdir -p $R/A $R/B weights logs
if command -v shasum >/dev/null; then shasum -a 256 -c FROZEN2.sha256 || { echo "A frozen file was changed. Log changes in DEVIATIONS.md."; exit 1; }; fi
KEEP=""; command -v caffeinate >/dev/null && KEEP="caffeinate -i"      # keeps the Mac awake during the run
if [ "$MODE" = smoke ]; then
  $KEEP $PY core/stage_a.py $R/A --smoke 2>&1 | tee logs/smoke_a.log
  $PY real/get_data.py weights ouro14; $KEEP $PY real/stage_b.py ouro14 learned weights $R/B --smoke 2>&1 | tee logs/smoke_b.log
  $PY analyse2.py $R > logs/smoke_analyse.log 2>&1 && echo "SMOKE TEST PASSED (numbers in $R are throwaway)"; exit 0; fi
if [ "$MODE" = a ] || [ "$MODE" = all ]; then $KEEP $PY core/stage_a.py $R/A 2>&1 | tee -a logs/stage_a.log; fi
if [ "$MODE" = b ] || [ "$MODE" = all ]; then
  for m in ouro14 ouro26 huginn; do $PY real/get_data.py weights $m
    for g in learned rule; do [ "$m$g" = huginnlearned ] && continue
      $KEEP $PY real/stage_b.py $m $g weights $R/B ${DEVICE:+--device $DEVICE} 2>&1 | tee -a logs/stage_b_${m}_$g.log; done; done; fi
$PY analyse2.py $R | tee logs/analyse.log
(cd $R && zip -q -r ../results_study2.zip . -x '*.pt' '*.tmp') && echo "Results packed in results_study2.zip"
