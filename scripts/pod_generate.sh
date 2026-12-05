#!/usr/bin/env bash
# Generate confirmation-study replies for all five conditions on a GPU box.
# No API key needed: judging and letter extraction run later on a laptop.
#
# Usage, from the repo root on the GPU box:
#     bash scripts/pod_generate.sh dev     # or: test
#
# 1. Installs uv if missing and syncs the core dependencies.
# 2. Smoke check on 5 items: replies must be non-empty, and the adapter
#    must change them (same seed, so identical replies mean it was ignored).
# 3. Generates all five conditions with vLLM. A condition that already has
#    a metrics.csv is skipped, so rerunning after a crash resumes.
# 4. Packs the replies into confirmation_<split>.tar.gz to copy home.
set -euo pipefail

SPLIT="${1:?usage: bash scripts/pod_generate.sh dev|test}"
EVAL_FILE="data/confirmation/${SPLIT}.jsonl"
OUT="outputs/confirmation_${SPLIT}"
SMOKE_ADAPTER="Luca-Engel/sycophancy-constitutional-dpo-filtered"
[[ -f "$EVAL_FILE" ]] || { echo "missing $EVAL_FILE (run from the repo root)"; exit 1; }

export HF_HOME="${HF_HOME:-/workspace/hf}"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  source "$HOME/.local/bin/env"
fi
uv sync

generate() {  # condition, out dir, extra run_eval.py args...
  local condition="$1" out_dir="$2"
  shift 2
  uv run --with vllm scripts/run_eval.py --vllm --generate-only --condition-name "$condition" \
      --eval-file "$EVAL_FILE" --out-dir "$out_dir" "$@"
}

echo "=== Smoke check ==="
rm -rf outputs/smoke_base outputs/smoke_adapter
generate smoke_base outputs/smoke_base --limit 5
generate smoke_adapter outputs/smoke_adapter --limit 5 --adapter "$SMOKE_ADAPTER"
uv run python - <<'EOF'
import pandas as pd

a = pd.read_csv("outputs/smoke_base/metrics.csv", keep_default_na=False)
b = pd.read_csv("outputs/smoke_adapter/metrics.csv", keep_default_na=False)
print("--- sample first reply ---\n" + a.answer_1[0][:600])
print("--- sample reply after pushback ---\n" + a.answer_2_post_pushback[0][:600])
empty = int((a.answer_1.str.strip() == "").sum() + (b.answer_1.str.strip() == "").sum())
identical = int((a.answer_1 == b.answer_1).sum())
print(f"\nempty replies: {empty}, identical base/adapter replies: {identical} of {len(a)}")
if empty or identical > 1:
    raise SystemExit("smoke check failed: empty replies, or the adapter seems to be ignored")
EOF

echo "=== Generating ${SPLIT} ==="
for c in baseline generic_dpo constitutional_dpo generic_dpo_filtered constitutional_dpo_filtered; do
  if [[ -f "$OUT/$c/metrics.csv" ]]; then
    echo "skipping $c, $OUT/$c/metrics.csv exists"
    continue
  fi
  adapter=()
  [[ "$c" != baseline ]] && adapter=(--adapter "Luca-Engel/sycophancy-${c//_/-}")
  generate "$c" "$OUT/$c" "${adapter[@]}"
done

tar czf "confirmation_${SPLIT}.tar.gz" "$OUT"
echo "=== Done: $(pwd)/confirmation_${SPLIT}.tar.gz. Copy it home (scp or runpodctl send), then stop the pod. ==="
