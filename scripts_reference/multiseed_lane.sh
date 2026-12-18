#!/bin/bash
set -e
set -o pipefail
cd "$(dirname "$0")/.."   # repository root
source "$(conda info --base)/etc/profile.d/conda.sh"

LANE=$1        # e.g. "A" or "B", just for logging
DEVICE=$2      # cuda:0 or cuda:1
shift 2
JOBS=("$@")    # list of "city:seed" pairs for this lane

LOGDIR=logs; mkdir -p "$LOGDIR"
SUMMARY=$LOGDIR/multiseed_lane_${LANE}_summary.txt
> "$SUMMARY"

declare -A TRAIN_CITIES
TRAIN_CITIES[sin]="tor sea mel"
TRAIN_CITIES[tor]="sin sea mel"
TRAIN_CITIES[sea]="sin tor mel"
TRAIN_CITIES[mel]="sin tor sea"

conda activate gtminer_agent
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

for job in "${JOBS[@]}"; do
    city="${job%%:*}"
    seed="${job##*:}"
    cities=${TRAIN_CITIES[$city]}
    adapter_dir="phase_b_lora_adapter_7b_ms_heldout_${city}_seed${seed}"

    echo "" | tee -a "$SUMMARY"
    echo "############### lane $LANE: held-out=$city seed=$seed, training on: $cities ###############" | tee -a "$SUMMARY"

    python finetune_agent.py --model_id "Qwen/Qwen2.5-7B-Instruct" --train_cities $cities \
        --max_per_city 900 --calibration_frac 0.15 --epochs 2 --batch_size 4 --grad_accum 4 --lr 1e-4 \
        --seed "$seed" --out_dir "$adapter_dir" --device "$DEVICE" \
        2>&1 | tee "$LOGDIR/ms_train_${city}_s${seed}.log" | grep -E "step 2[08]0/|step 1[08]0/|epoch .* done|Saved|trainable|examples used" | tee -a "$SUMMARY"

    python calibrate_agent.py --adapter_dir "$adapter_dir" --target_risk 0.15 --delta 0.1 --device "$DEVICE" \
        2>&1 | tee "$LOGDIR/ms_calibrate_${city}_s${seed}.log" | tail -10 | tee -a "$SUMMARY"

    python eval_finetuned_agent.py --city "$city" --adapter_dir "$adapter_dir" \
        --out_path "phase_b_agent_ms_${city}_s${seed}.json" --device "$DEVICE" \
        2>&1 | tee "$LOGDIR/ms_eval_${city}_s${seed}.log" | tail -10 | tee -a "$SUMMARY"

    tau=$(python3 -c "import json; print(json.load(open('${adapter_dir}_safety_floor.json'))['tau'])")

    python combine_phase_b.py --city "$city" --agent_path "phase_b_agent_ms_${city}_s${seed}.json" \
        --safety_floor "$tau" \
        2>&1 | tee "$LOGDIR/ms_combine_${city}_s${seed}.log" | grep -E "cheap-tier only|cascade \+ consistency" | tee -a "$SUMMARY"
done

echo "" | tee -a "$SUMMARY"
echo "MULTISEED_LANE_${LANE}_DONE" | tee -a "$SUMMARY"
