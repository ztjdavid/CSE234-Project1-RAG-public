#!/usr/bin/env bash
# Run main.py + retrieval eval + claude-sonnet-4-6 judge N times to estimate
# the noise floor of the generation score under the locked winner config.
# Each iteration writes its own validation_output, retrieval_metrics, and
# judge_metrics JSONs so we have full per-question data for later analysis.
#
# Usage:
#   bash run_winner_repeats.sh           # default: 5 iterations
#   bash run_winner_repeats.sh 3         # 3 iterations
#
# Env vars inherited; if missing we fall back to ~/api-key.txt.
set -euo pipefail

N="${1:-5}"
TS="$(date +%Y%m%d-%H%M%S)"
LOG="logs/winner_repeats_${TS}.log"

if [[ -z "${TRITONAI_API_KEY:-}" ]]; then
    export TRITONAI_API_KEY="$(cat ~/api-key.txt)"
fi
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    export OPENAI_API_KEY="$TRITONAI_API_KEY"
fi

mkdir -p logs
echo "[$(date)] starting $N repeats; log = $LOG" | tee "$LOG"

for i in $(seq 1 "$N"); do
    OUT="logs/validation_output_main_winner_run${i}.json"
    RET_OUT="logs/retrieval_metrics_main_winner_run${i}.json"
    JUDGE_OUT="logs/judge_metrics_main_winner_run${i}.json"

    echo "[$(date)] --- iteration $i / $N: generation ---" | tee -a "$LOG"
    python main.py \
        --input validation-set-golden-qa-pairs.json \
        --output "$OUT" \
        >>"$LOG" 2>&1

    echo "[$(date)] --- iteration $i / $N: retrieval ---" | tee -a "$LOG"
    python Metrics/evaluate_retrieval.py \
        --output "$OUT" \
        --validation validation-set-golden-qa-pairs.json \
        > "$RET_OUT" 2>>"$LOG"

    echo "[$(date)] --- iteration $i / $N: judge ---" | tee -a "$LOG"
    python Metrics/run_judge.py \
        --output "$OUT" \
        --validation validation-set-golden-qa-pairs.json \
        --model claude-sonnet-4-6 \
        --base-url https://tritonai-api.ucsd.edu/v1 \
        > "$JUDGE_OUT" 2>>"$LOG"

    # Extract the [judge] summary line for this iteration into the log.
    grep "\[judge\]" "$LOG" | tail -1 | tee -a "$LOG"
done

echo "[$(date)] done. wrote $N each of validation_output / retrieval_metrics / judge_metrics under logs/" | tee -a "$LOG"
