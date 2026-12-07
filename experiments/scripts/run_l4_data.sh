#!/usr/bin/env bash
# Level-4 data: rewordings (make_eval_set) + verification (verify_paraphrases). NEEDS the teacher.
# Run from experiments/:  nohup bash scripts/run_l4_data.sh > data/eval/l4_data.log 2>&1 &
cd "$(dirname "$0")/.."
if ! curl -s localhost:8080/health | grep -q ok; then
  echo "ERROR: llama-server is not answering on port 8080. Start the teacher first."; exit 1
fi
echo "##### GENERATE level-4 rewordings"
python scripts/make_eval_set.py --min-level 4 --max-level 4 --out data/eval/paraphrases_L4.jsonl 2>&1 | grep -E "accepted items|^\[|Done|ERROR|Error|Traceback"
echo "##### VERIFY level-4 rewordings"
python scripts/verify_paraphrases.py --inp data/eval/paraphrases_L4.jsonl --out data/eval/paraphrases_L4_verified.jsonl 2>&1 | grep -E "items,|^\[|Done|ERROR|Error|Traceback"
echo "##### DATA DONE"
