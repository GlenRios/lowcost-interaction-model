#!/usr/bin/env bash
# Sweep: 0.6B with paraphrases (1,2,3 epochs) + 1.7B (base, 2 and 5 epochs).
# Run from experiments/:  bash scripts/run_sweep.sh > data/eval/sweep.log 2>&1 &
cd "$(dirname "$0")/.."
AUG=data/eval/paraphrases_verified.jsonl
B06=models/base/Qwen3-0.6B
B17=models/base/Qwen3-1.7B

train() {  # name base epochs
  python scripts/train_lora.py --base "$2" --max-level 3 --augment "$AUG" --epochs "$3" \
    --n-samples 0 --out "adapters/ww2/knowledge/$1" 2>&1 \
    | grep -E "original pairs|examples:|trainable|epoch |Adapter saved"
}

evalm() {  # name base [adapter]
  if [ -n "${3:-}" ]; then
    python scripts/eval_adapter.py --base "$2" --name "$1" --adapter "$3" 2>&1 | sed -n '/^===/,$p'
  else
    python scripts/eval_adapter.py --base "$2" --name "$1" 2>&1 | sed -n '/^===/,$p'
  fi
}

for e in 1 2 3; do echo "##### TRAIN 0.6B aug e$e"; train "aug_0.6b_L3_e$e" "$B06" "$e"; done
for e in 1 2 3; do echo "##### EVAL 0.6B aug e$e"; evalm "aug_e$e" "$B06" "adapters/ww2/knowledge/aug_0.6b_L3_e$e"; done
echo "##### EVAL 1.7B base"; evalm base17 "$B17"
for e in 2 5; do echo "##### TRAIN 1.7B aug e$e"; train "aug_1.7b_L3_e$e" "$B17" "$e"; done
for e in 2 5; do echo "##### EVAL 1.7B aug e$e"; evalm "aug17_e$e" "$B17" "adapters/ww2/knowledge/aug_1.7b_L3_e$e"; done
echo "##### SWEEP DONE"
