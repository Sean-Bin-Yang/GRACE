# GRACE
Code for the paper "Risk-Controlled, Cost-Aware, and Consistent Geospatial Knowledge Graph Construction".

GRACE builds a geospatial Knowledge Graph (KG) from candidate pairs of points of interest (POIs). It works as a **calibrated two-tier cascade**. A cheap classifier labels every candidate pair. Only the pairs it cannot label reliably are escalated to a fine-tuned LLM. A consistency solver then turns the merged predictions into a KG without contradictions. GRACE comes with a **statistical risk guarantee**: the error rate of the accepted cheap-tier predictions is bounded by a user-chosen target `alpha` with probability at least `1 - delta`.

## Framework
GRACE is composed of:

1. A **Cheap Tier**: a BERT link-prediction classifier, which predicts a relation (`same_as`, `inside`, `serves`, `no_relationship`) for every candidate triple *(h, r, t)*.
2. **Risk-Controlled Routing**: a confidence threshold certified on validation data with Learn-Then-Test (LTT, Clopper-Pearson bounds with Bonferroni or fixed-sequence correction). Cheap predictions above the threshold are accepted. The rest are escalated.
3. An **LLM Tier**: Qwen2.5-7B-Instruct with a LoRA adapter, trained leave-one-city-out on hard training pairs. The LLM gets two precomputed tool outputs in its prompt: haversine distance and name similarity. It has its own calibrated **safety floor**. A **viability gate** turns the LLM off for a city when it does not beat the cheap tier on that city's escalated validation pairs.
4. **Consistency Enforcement**: an optimal branching on the `same_as` quotient graph plus the `same_as`/`inside` composition rule. It runs in O(E log V) (`fast_branching.py`).

## Requirements
GRACE uses two conda environments.

**Cheap tier** (`grace38`):
- Python 3.8
- PyTorch 1.9.0
- HuggingFace Transformers 4.9.2
- numpy 1.23.1, scipy 1.8.0, pandas, scikit-learn, networkx, wget

```
conda create -n grace38 python=3.8 && conda activate grace38
pip install torch==1.9.0 transformers==4.9.2 numpy==1.23.1 scipy==1.8.0 pandas scikit-learn networkx wget
```

**LLM tier and GRACE pipeline** (`grace_agent`):
- Python 3.10
- PyTorch 2.7 (CUDA 11.8)
- HuggingFace Transformers 5.x, PEFT 0.20, Accelerate 1.x
- numpy 2.2, scipy 1.15, networkx 3.4

```
conda create -n grace_agent python=3.10 && conda activate grace_agent
pip install -r requirements.txt
```
`HF_HOME` can point to any cache directory for the Qwen2.5-7B-Instruct weights.

## Setup
All code is in this repository. Run every command from the repository root unless stated otherwise. Only the benchmark data has to be downloaded (see Data).

## Data
GRACE uses the geospatial Knowledge Graph Completion benchmark of four cities. The splits are stored in `data/KGC/{sin,tor,sea,mel}/{train,valid,test}.csv` (Singapore, Toronto, Seattle, Melbourne). They are not included here. Download them from the [GTMiner repository](https://github.com/PasqualeTurin/GTMiner) and place them under `data/KGC/` in this repository:

```
git clone https://github.com/PasqualeTurin/GTMiner.git /tmp/GTMiner
mkdir -p data && cp -r /tmp/GTMiner/data/KGC data/
```
Triples are represented as follows:

```
<entity:head> \t <entity:tail> \t <relation:r>
```
Relations with corresponding ID are stored in `config.py`.

Intermediate files (`phase_b_*.json`, `phase_c_*.json`) are written to the repository root.

## Pipeline
Possible values for `--city` are `sin`, `tor`, `sea`, `mel`. Run the pipeline once per city.

### 1. Train the cheap tier (env `grace38`)
```
CUDA_VISIBLE_DEVICES=0 python train_GRACE.py \
  --city sin \
  --lm bert \
  --lr 3e-5 \
  --n_epochs 10 \
  --batch_size 32 \
  --max_len 128 \
  --device cuda \
  --finetuning \
  --do_extend \
  --do_repair \
  --save_model
mv saved_models/kgc_model.pkl saved_models/kgc_model_sin.pkl
```
Pass `--device cuda` exactly and select the GPU with `CUDA_VISIBLE_DEVICES`. GRACE consumes the raw (pre-refinement) predictions of this classifier. `scripts_reference/rerun_phase0_cheaptier.sh` runs all four cities.

### 2. Export cheap-tier predictions and certify the routing threshold (env `grace38`)
```
python export_valid_preds.py --city sin
python export_escalated.py --city sin --target_risk 0.05 --delta 0.1
python export_valid_escalated_rows.py --city sin
python export_full_rows.py --city sin
python export_finetune_data.py --city sin --target_risk 0.05 --delta 0.1
```
- `--target_risk`: The risk target `alpha` for accepted cheap-tier predictions.
- `--delta`: The allowed failure probability of the guarantee.

These scripts write, in order: validation predictions, test predictions with the LTT threshold and escalated test pairs, escalated validation pairs, all test pairs (for the escalate-everything baseline), and hard training examples for LoRA. LTT is implemented in `calibration.py` (Bonferroni) and `fixed_sequence_ltt.py` (fixed sequence).

### 3. Fine-tune the LLM tier and calibrate its safety floor (env `grace_agent`)
The adapter for target city `c` is trained only on the hard examples of the other three cities:
```
python finetune_agent.py \
  --model_id Qwen/Qwen2.5-7B-Instruct \
  --train_cities tor sea mel \
  --max_per_city 900 \
  --calibration_frac 0.15 \
  --epochs 2 \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 1e-4 \
  --seed 0 \
  --out_dir adapters/phase_b_lora_adapter_7b_ms_heldout_sin_seed0 \
  --device cuda:0

python calibrate_agent.py \
  --adapter_dir adapters/phase_b_lora_adapter_7b_ms_heldout_sin_seed0 \
  --target_risk 0.15 \
  --delta 0.1 \
  --device cuda:0
```
- `--train_cities`: The source cities. Leave out the target city.
- `--max_per_city`: Cap on hard training examples per source city.
- `--calibration_frac`: Fraction held out (never trained on) to calibrate the safety floor.
- `--lora_r`, `--lora_alpha`: LoRA rank and scaling (defaults 16 and 32).

The calibrated safety floor is written to `<adapter_dir>_safety_floor.json`. `scripts_reference/multiseed_lane.sh` runs steps 3–5 for a list of `city:seed` jobs.

### 4. LLM inference on escalated pairs (env `grace_agent`)
```
python eval_finetuned_agent.py --city sin \
  --adapter_dir adapters/phase_b_lora_adapter_7b_ms_heldout_sin_seed0 \
  --out_path phase_b_agent_ms_sin_s0.json --device cuda:0

python eval_finetuned_agent.py --city sin \
  --in_path phase_c_valid_escalated_sin.json \
  --adapter_dir adapters/phase_b_lora_adapter_7b_ms_heldout_sin_seed0 \
  --out_path phase_c_valid_agent_sin.json --device cuda:0
```
The first command labels the escalated test pairs. The second labels the escalated validation pairs, which the viability gate uses. The prompt (system prompt and per-pair prompt) is in `run_agent_tier_calibrated.py`. The tool functions are in `run_agent_tier.py`.

### 5. Merge and consistency (CPU)
```
python combine_phase_b.py --city sin --agent_path phase_b_agent_ms_sin_s0.json --safety_floor <tau>
```
`<tau>` is the value in `<adapter_dir>_safety_floor.json`. This combiner does not apply the viability gate; the gate (enable the LLM only if it beats the cheap tier on escalated validation pairs) is applied in `experiments/revlib.py` (`delta_val`). The consistency solver is `consistency.py` (`solve(..., method='quotient', same_as_inside_rule=True)`).

Unit tests:
```
python test_calibration.py
python test_consistency.py
```

### 6. Evaluation (CPU)
The paper configuration is `GRACE_GRID=fixed GRACE_METHOD=quotient`. Run from `experiments/`, with `GRACE_CACHE` pointing to the folder that holds the `phase_b_*` / `phase_c_*` files:
```
cd experiments
export GRACE_GRID=fixed GRACE_METHOD=quotient GRACE_CACHE=..
python e5_main_10seeds.py
```
This reports precision, recall, F1, LLM call rate and the escalate-everything baseline over LoRA seeds 0–9. Results are written to `experiments/results/`.

Other experiment scripts in `experiments/`:
- `e1_risk_control.py`: risk control over 500 random re-splits of calibration and test data (Bonferroni LTT, fixed-sequence LTT, naive threshold).
- `e12_split_robustness.py`: random, entity-disjoint and spatial-block re-splits.
- `e14_cluster_ltt.py`: cluster-robust LTT.
- `e27a_shift_naive.py`: LTT vs. fixed confidence thresholds on shifted splits.
- `e20a_cheap_stage.py`, `e20b_llm_stage.py`, `e20c_merge_stage.py`: measured end-to-end throughput (cheap tier, LLM tier with a merged LoRA and shared KV cache, merge and consistency).

### Baseline
Geo-ER:
```
python geoer_neighbors.py --city sin
python geoer_baseline.py --city sin
```

## Additional code
Besides the main pipeline above, the repository holds the code for every baseline, ablation and analysis in the paper and its supplementary material. Each script describes its purpose and usage in its header docstring.

**Baselines** (repository root)
- Zero-shot / agent LLMs: `eval_urbankgent_zeroshot.py`, `eval_graphjudge_zeroshot.py`, `eval_reflection_agent.py`, `eval_tool_agent.py`, `eval_fewshot_agent.py`, `run_external_system.py`
- Routing and cascades: `bargain_baseline.py`, `escalate_all_multiseed.py`, `naive_calibration_baseline.py`, `naive_gate_routing.py`, `heuristic_baseline.py`
- Others: `geoer_*.py` (Geo-ER), `transe_baseline.py` (TransE)

**Ablations and analyses** (repository root)
- Calibration: `eval_calibration.py`, `calibration_sample_efficiency.py`, `target_risk_sweep.py`, `delta_conf_sweep.py`, `safety_floor_sweep*.py`, `viability_bootstrap.py`, `reconstruct_calibration_split.py`, `score_calibration_split_*.py`
- Consistency: `eval_consistency.py`, `eval_sameas_inside_ablation.py`, `time_consistency_speedup.py`, `csv_relation_stats.py`
- Cheap-tier variants: `train_geolm_wrapper.py`, `eval_geolm.py`, `eval_encoder_valid.py`, `train_datasize*.py`, `prepare_datasize_dirs.py`, `eval_datasize_robustness.py`, `train_cheaptier_zeroshot.py`, `eval_crosscity_zeroshot.py`, `train_decomposed_zeroshot.py`, `eval_decomposed_zeroshot.py`, `prepare_zs_pool.py`, `export_*_zeroshot.py`
- LLM tier: `finetune_agent_dann.py`, `compare_agent_seeds.py`, `compare_agent_versions.py`, `measure_agent_latency.py`, `select_model.py`

**Experiments** (`experiments/`)
- `revlib.py` is the shared loader. `e<N>_*.py` are the individual experiments (risk control, Pareto curves, viability, split robustness, cluster-robust LTT, graph-scale stress, throughput, SkyEx-T and HAIDES baselines, target-city LoRA, real-world Overture graph, polygons, label audit, monitoring, review budget, and others). `run_*.sh` are the drivers we used to run them.
- `train_cheaptier_seed.py` and `run_cheaptier_seeds.sh` train seeded cheap-tier checkpoints.
- `haides_lib/` is the bucketing library used by the HAIDES baseline. `v2/` holds the driver for the final configuration (`run_all_v2.sh`) and `paper_numbers.py`.
- Results are written to `experiments/v2/results/`, and large intermediate files to `outputs/`. Some experiments read the results of earlier ones (for example, `e41_triple_certificate.py` needs the E20 throughput run).

## Acknowledgements
The cheap-tier code (`config.py`, `functions.py`, `model_functions.py`, `models.py`, `refinement.py`, `train.py`) is adapted from GTMiner, and the benchmark data is GTMiner's ("Mining Geospatial Relationships from Text", SIGMOD 2023, https://github.com/PasqualeTurin/GTMiner). The Geo-ER baseline follows https://github.com/PasqualeTurin/Geo-ER.
