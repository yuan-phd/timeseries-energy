#!/bin/bash
# Step 16b chain: foundation-model batch 2 (resumable) with its end-of-batch sanity checks,
# then the joint evaluation of all models (results/final/, local). Run from the repository root:
#   nohup caffeinate -dimsu scripts/step16b.sh > logs/step16b.out 2>&1 &
# A failed configuration stops only that configuration; an abort (data, inputs, leakage check)
# stops the chain before the evaluation; rerunning this script resumes.
cd "$(dirname "$0")/.." || exit 1
BASE=$(conda info --base)
FM="$BASE/envs/afrr4-fm/bin/python"
AN="$BASE/envs/afrr4/bin/python"
echo "$(date) step16b: batch 2 start"
OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 PYTHONPATH=. "$FM" -m tsenergy.fm_run run --batch 2
echo "$(date) step16b: batch 2 driver exit $?"
if [ -f results/fm_batch2_abort.json ]; then
  echo "$(date) step16b: batch 2 aborted; evaluation not run (see results/fm_batch2_abort.json)"
  exit 1
fi
echo "$(date) step16b: joint evaluation start"
OMP_NUM_THREADS=1 PYTHONPATH=. "$AN" -m tsenergy.final_eval --jobs 8 --allow-failed-units
rc=$?
echo "$(date) step16b: joint evaluation exit $rc"
exit $rc
