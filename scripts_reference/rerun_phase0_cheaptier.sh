#!/bin/bash
# Phase 0 of the GRACE experiment re-run: train the cheap-tier BERT classifier
# for each of the 4 cities using the original, unmodified GTMiner training
# code (train_GTMiner.py). train.py always writes to config.save_path_kgc
# ("saved_models/kgc_model.pkl", a single fixed path with no per-city name),
# so this wrapper renames the checkpoint after each run instead of editing
# config.py.
#
# IMPORTANT: model_functions.py's validate() branches on `device == 'cuda'`
# (an exact string match, not a startswith check) to decide whether to call
# .cpu() before .numpy() -- passing --device cuda:0 / cuda:1 silently takes
# the CPU branch on a GPU tensor and crashes. Do NOT pass a cuda:N device
# string to train_GTMiner.py. Instead pin each parallel job to one physical
# GPU via CUDA_VISIBLE_DEVICES and always pass plain --device cuda.
cd "$(dirname "$0")/.."   # repository root
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gtminer38

LOGDIR=logs_rerun
mkdir -p "$LOGDIR"

train_one() {
  city=$1
  gpu=$2
  echo "[$(date)] START cheap-tier training: city=$city gpu=$gpu"
  CUDA_VISIBLE_DEVICES=$gpu python train_GTMiner.py \
    --city "$city" \
    --lm bert \
    --lr 3e-5 \
    --n_epochs 10 \
    --batch_size 32 \
    --max_len 128 \
    --device cuda \
    --finetuning \
    --do_extend \
    --do_repair \
    --save_model \
    > "$LOGDIR/cheaptier_${city}.log" 2>&1
  status=$?
  if [ $status -ne 0 ]; then
    echo "[$(date)] FAILED cheap-tier training: city=$city (exit $status) -- see $LOGDIR/cheaptier_${city}.log"
    return $status
  fi
  if [ ! -f saved_models/kgc_model.pkl ]; then
    echo "[$(date)] FAILED cheap-tier training: city=$city -- no checkpoint written despite exit 0"
    return 1
  fi
  mv saved_models/kgc_model.pkl "saved_models/kgc_model_${city}.pkl"
  echo "[$(date)] DONE cheap-tier training: city=$city -> saved_models/kgc_model_${city}.pkl"
}

# Balance the two largest/two smallest cities across the two GPUs.
( train_one sin 0 && train_one mel 0 ) &
PID0=$!
( train_one tor 1 && train_one sea 1 ) &
PID1=$!

FAIL=0
wait $PID0 || FAIL=1
wait $PID1 || FAIL=1

if [ $FAIL -ne 0 ]; then
  echo "[$(date)] Phase 0 FAILED for at least one city -- check logs above before proceeding to Phase 1."
  exit 1
fi
echo "[$(date)] Phase 0 (cheap-tier training, all 4 cities) complete."
ls -la saved_models/
