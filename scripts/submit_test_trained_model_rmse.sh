#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ARG="${1:?Usage: $0 REPO_RELATIVE_RUN_DIR}"
DEVICE="${ACKS2_DEVICE:-cuda}"

case "$RUN_ARG" in
  /*|*..*) echo "RUN_DIR must stay inside the repository" >&2; exit 2 ;;
esac
[[ "$DEVICE" =~ ^(cpu|cuda(:[0-9]+)?)$ ]] || {
  echo "ACKS2_DEVICE must be cpu, cuda, or cuda:N" >&2
  exit 2
}

RUN_DIR="$ROOT/$RUN_ARG"
for file in config.yaml best_model.pth; do
  [[ -f "$RUN_DIR/$file" ]] || {
    echo "Missing $RUN_ARG/$file" >&2
    exit 2
  }
done

TEST_INDEX_ARGS=()
if [[ -f "$RUN_DIR/test_indexes.json" ]]; then
  TEST_INDEX_ARGS=(--test-indexes "$RUN_ARG/test_indexes.json")
elif [[ ! -f "$RUN_DIR/trainer.pth" ]]; then
  echo "Missing $RUN_ARG/test_indexes.json or $RUN_ARG/trainer.pth" >&2
  exit 2
fi

cd "$ROOT"
LOG="$RUN_ARG/test_evaluate_rmse.log"
python -m nequip.scripts.evaluate \
  --train-dir "$RUN_ARG" \
  --metrics-config configs/evaluation/test_rmse.yaml \
  "${TEST_INDEX_ARGS[@]}" \
  --device "$DEVICE" \
  --log "$LOG"

awk '
  /--- Final result: ---/ { capture = 1; next }
  capture && /^[[:space:]]*$/ { if (found) exit; next }
  capture && /=/ { print; found = 1 }
  END { if (!found) exit 1 }
' "$LOG" > "$RUN_ARG/metrics_test.txt"

echo "Wrote $LOG and $RUN_ARG/metrics_test.txt"
