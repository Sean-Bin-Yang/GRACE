"""Automated agent-backbone model selection.

Usage:
  python select_model.py --config model_candidates.json [--budget_ms_per_pair 200] [--permissive_only]
"""
import argparse
import json
import re

LICENSE_TABLE = {
    'Qwen/Qwen2.5-1.5B-Instruct': 'permissive',   # Apache-2.0
    'Qwen/Qwen2.5-3B-Instruct': 'permissive',     # Apache-2.0
    'Qwen/Qwen2.5-7B-Instruct': 'permissive',     # Apache-2.0
    'Qwen/Qwen2.5-14B-Instruct': 'permissive',    # Apache-2.0
    'microsoft/Phi-3.5-mini-instruct': 'permissive',  # MIT
    'deepseek-ai/deepseek-llm-7b-chat': 'permissive',  # MIT (newer DeepSeek releases)
    'mistralai/Mistral-7B-Instruct-v0.3': 'permissive',  # Apache-2.0
    'THUDM/glm-4-9b-chat': 'permissive',          # open weights, check per-release terms
    'google/gemma-2-9b-it': 'custom',             # Gemma terms of use, not plain Apache/MIT
    'meta-llama/Llama-3.1-8B-Instruct': 'custom',  # Llama Community License, not "open source" in the strict sense
}


def parse_training_seconds(log_path):
    """Extract the final 'elapsed=X.Ys' value from a finetune_agent.py log."""
    last = None
    try:
        with open(log_path) as f:
            for line in f:
                m = re.search(r'elapsed=([\d.]+)s', line)
                if m:
                    last = float(m.group(1))
    except FileNotFoundError:
        return None
    return last


def load_candidate(name, safety_floor_path, agent_json_path, train_log_path, model_id):
    with open(safety_floor_path) as f:
        cal = json.load(f)
    with open(agent_json_path) as f:
        agent = json.load(f)

    quality = cal.get('calibration_macro_f1')
    if quality is None:
        raise ValueError(
            f'{safety_floor_path} has no calibration_macro_f1 -- this candidate was calibrated with an '
            f'older version of calibrate_agent.py; re-run calibrate_agent.py for it to use select_model.py.'
        )

    inference_s_per_pair = agent['elapsed_seconds'] / max(agent['n_escalated'], 1)
    training_s = parse_training_seconds(train_log_path)

    return {
        'name': name,
        'model_id': model_id,
        'license': LICENSE_TABLE.get(model_id, 'unknown'),
        'quality_calibration_macro_f1': quality,
        'safety_floor_tau': cal.get('tau'),
        'training_seconds_one_time': training_s,
        'inference_ms_per_pair': inference_s_per_pair * 1000,
    }


def pareto_frontier(candidates):
    """candidates: list of dicts with 'quality_calibration_macro_f1' (higher better)
    and 'inference_ms_per_pair' (lower better). Returns the subset not
    dominated by any other candidate on both axes simultaneously."""
    frontier = []
    for c in candidates:
        dominated = False
        for other in candidates:
            if other is c:
                continue
            better_or_equal_quality = other['quality_calibration_macro_f1'] >= c['quality_calibration_macro_f1']
            better_or_equal_cost = other['inference_ms_per_pair'] <= c['inference_ms_per_pair']
            strictly_better_somewhere = (
                other['quality_calibration_macro_f1'] > c['quality_calibration_macro_f1']
                or other['inference_ms_per_pair'] < c['inference_ms_per_pair']
            )
            if better_or_equal_quality and better_or_equal_cost and strictly_better_somewhere:
                dominated = True
                break
        if not dominated:
            frontier.append(c)
    return sorted(frontier, key=lambda c: c['inference_ms_per_pair'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True,
                         help='JSON list of {name, safety_floor_path, agent_json_path, train_log_path, model_id}')
    parser.add_argument('--budget_ms_per_pair', type=float, default=None,
                         help='if set, recommend the highest-quality candidate within this inference-time budget')
    parser.add_argument('--permissive_only', action='store_true',
                         help='restrict to Apache-2.0/MIT-style permissive licenses (commercial-deployment-friendly)')
    hp = parser.parse_args()

    with open(hp.config) as f:
        specs = json.load(f)

    candidates = []
    for spec in specs:
        try:
            candidates.append(load_candidate(**spec))
        except (FileNotFoundError, ValueError) as e:
            print(f'Skipping {spec.get("name")}: {e}')

    if not candidates:
        print('No usable candidates found.')
        return

    if hp.permissive_only:
        before = len(candidates)
        candidates = [c for c in candidates if c['license'] == 'permissive']
        print(f'--permissive_only: kept {len(candidates)}/{before} candidates\n')

    print(f"{'name':14s} {'model_id':38s} {'license':11s} {'cal macro-F1':>13s} {'train (s)':>10s} {'infer (ms/pair)':>16s}")
    for c in sorted(candidates, key=lambda c: -c['quality_calibration_macro_f1']):
        train_s = f"{c['training_seconds_one_time']:.0f}" if c['training_seconds_one_time'] else 'n/a'
        print(f"{c['name']:14s} {c['model_id']:38s} {c['license']:11s} "
              f"{c['quality_calibration_macro_f1']*100:12.2f}% {train_s:>10s} {c['inference_ms_per_pair']:15.1f}")

    frontier = pareto_frontier(candidates)
    print(f'\n=== Pareto frontier (quality vs. inference cost) ===')
    for c in frontier:
        print(f"  {c['name']:14s} quality={c['quality_calibration_macro_f1']*100:.2f}%  "
              f"cost={c['inference_ms_per_pair']:.1f} ms/pair  license={c['license']}")

    if hp.budget_ms_per_pair is not None:
        within_budget = [c for c in candidates if c['inference_ms_per_pair'] <= hp.budget_ms_per_pair]
        if within_budget:
            best = max(within_budget, key=lambda c: c['quality_calibration_macro_f1'])
            print(f"\n>>> Recommended (best quality within {hp.budget_ms_per_pair} ms/pair budget): "
                  f"{best['name']} ({best['model_id']}), "
                  f"calibration macro-F1={best['quality_calibration_macro_f1']*100:.2f}%")
        else:
            print(f'\n>>> No candidate fits within the {hp.budget_ms_per_pair} ms/pair budget.')


if __name__ == '__main__':
    main()
