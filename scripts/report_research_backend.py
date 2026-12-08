"""Summarize saved experiments without editing the verified release or paper."""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
import shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_research_backend import save


def summarize(values):
    a=np.array(values,dtype=float)
    return dict(mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else None,count=len(a),std_definition='sample standard deviation (ddof=1)')


def report(out):
    def read(relative,default=None):
        path=out/relative
        return json.loads(path.read_text()) if path.exists() else default
    manifest=read('experiment_manifest.json',{})
    baseline=read('baseline/temporal_baseline.json',{})
    default_baseline=read('baseline/original_default_architecture_reproduced.json',{})
    prediction=read('prediction/heldout_results.json',{})
    ppo=read('reinforcement_learning/policy_results.json',{})
    mappings=read('nsga2/physics_scored_results.json',[])
    bases=read('reinforcement_learning/baselines.json',{})
    metrics=dict(physics='mechanism',source='uncalibrated physics-informed synthetic data',
                 scientifically_validated=False,baseline={},prediction={},nsga2={},ppo={},integrated={})
    metrics['dataset']=read('dataset_audit/dataset_identity.json',{})
    metrics['hardware']=manifest.get('hardware',{})
    metrics['execution_failures']=manifest.get('failures',[])
    metrics['detail_files']={
        'dataset_audit':'dataset_audit/audit.json','validation_selection':'prediction/selection_locked.json',
        'prediction':'prediction/heldout_results.json','mapping':'nsga2/physics_scored_results.json',
        'policy':'reinforcement_learning/policy_results.json','policy_baselines':'reinforcement_learning/baselines.json',
        'pipeline_trace':'integrated/trace.json','replay':'integrated/replay_verification.json'}
    for family,runs in baseline.items():
        metrics['baseline'][family]={key:summarize([r['metrics']['composite'][key] for r in runs.values()]) for key in ['mae','rmse','r2']}
    metrics['original_default_architecture_baseline']={family:{key:summarize([r['metrics']['composite'][key] for r in runs.values()]) for key in ['mae','rmse','r2']} for family,runs in default_baseline.items()}
    for family,runs in prediction.items():
        metrics['prediction'][family]=dict(composite={key:summarize([r['metrics']['composite'][key] for r in runs.values()]) for key in ['mae','rmse','r2']},
            mechanisms={name:{key:summarize([r['metrics']['physical'][name][key] for r in runs.values()]) for key in ['mae','rmse','r2','nrmse_train_std']} for name in ['nbti','hci','tddb']},
            inference_ms_median_per_seed=summarize([np.median(r['inference_ms']) for r in runs.values()]))
        metrics['prediction'][family]['per_seed_details']={seed:r['metrics'] for seed,r in runs.items()}
    for scenario in mappings:
        for strategy,horizons in scenario['outcomes'].items():
            metrics['nsga2'].setdefault(strategy,{})
            for horizon in horizons:
                metrics['nsga2'][strategy].setdefault(horizon,{})
    for strategy,horizons in metrics['nsga2'].items():
        for horizon in horizons:
            for key in ['final_peak','final_mean','mean_damage_increment','peak_damage_increment','final_aging_variance','peak_temperature_k','latency_cycles','energy_pj']:
                horizons[horizon][key]=summarize([s['outcomes'][strategy][horizon][key] for s in mappings])
            horizons[horizon]['uncertainty_unit']='held-out scenario, one optimization seed'
    metrics['mapping_paired_vs_round_robin']={}
    for strategy in metrics['nsga2']:
        comparisons={}
        for key in ['mean_damage_increment','final_peak']:
            ratios=[]
            for scenario in mappings:
                reference=scenario['outcomes']['round_robin']['10'][key]
                if reference>0:ratios.append(100*(reference-scenario['outcomes'][strategy]['10'][key])/reference)
            comparisons[key+'_reduction_percent']=summarize(ratios)
        metrics['mapping_paired_vs_round_robin'][strategy]=comparisons
    keys=['return_sum','final_peak','mean_damage_increment','peak_damage_increment','final_aging_variance','peak_temperature_k','mean_latency_ratio','mean_energy_ratio']
    for strategy,rows in bases.items():
        metrics['ppo'][strategy]={key:summarize([r[key] for r in rows]) for key in keys}
        metrics['ppo'][strategy]['uncertainty_unit']='held-out scenario (fixed policy)'
    for strategy,runs in ppo.items():
        metrics['ppo'][strategy]={key:summarize([np.mean([r[key] for r in run['evaluation']]) for run in runs.values()]) for key in keys}
        metrics['ppo'][strategy]['uncertainty_unit']='training seed, scenario means within seed'
        if strategy=='ppo_with_temporal':
            metrics['integrated']={key:summarize([np.mean([r[key] for r in run['integrated_nsga2_ppo']]) for run in runs.values()]) for key in keys}
    metrics['reference_predictors']=read('prediction/reference_baselines.json',{})
    metrics['ablation']=read('ablation/history_sensitivity.json',{})
    metrics['test_evidence']={p.name:p.read_text().splitlines()[-1:] for p in (out/'logs').glob('*pytest*.log')}
    metrics['limitations']=[
        'No measured silicon calibration or external validation; no unsupported process variation/recovery is enabled.',
        'Constant 0.8 V; the eight model inputs contain no voltage feature. No voltage-generalization claim.',
        'Thermal state is an activity/energy-dependent steady-state compact proxy. Temperature accelerates damage, but aging does not dynamically update leakage/frequency in these experiments.',
        'Four observed hours and ten forecast hours, 512 independent trajectories; modest CUDA training budget and three training seeds.',
        'The 64-dimensional, one-transformer-layer common encoder is a controlled compute configuration; it is not the released 256-dimensional legacy model.',
        'Baseline test scores were recorded before refinement as requested. New candidate test evaluation is deferred until validation selection is saved. This is one fixed split, not a new independent confirmation dataset.',
        'Marginal randomized-scheduler forecasts are used as future background risk plus candidate physics damage; they are not learned conditional mapping forecasts.',
        'All mapping outcomes are re-scored by independent mechanism rollout; risk score reduction is not treated as physical improvement.',
        'The direct-physics search and physics random search have simulator access. Current raw component state is an ideal-monitor assumption, not an available hardware measurement.',
        'PPO training uses three workloads; policy test uses two unseen workloads and disjoint initial trajectories. The predictor itself sees all five workload families during training.',
        'PPO checkpoint validation uses three sampled validation episodes per check; checkpoint selection is noisy and convergence is not established by this budget.',
        'PPO normalization preserves categorical workload indicators and clips normalized continuous observations to +/-10. The uncorrected partial policy is retained separately and excluded from comparisons.',
        'The node-only ablation removes the full spatial stack, including its normalization and attention; it does not isolate message passing alone.',
        'Feasibility here means valid layer-to-cluster assignments. Memory capacity and migration costs are not modeled; latency/energy thresholds in the policy reward are soft penalties.',
        'Control episodes hold workload fixed, unlike randomized future mappings in predictor training; 50-hour evaluations extrapolate beyond the 10-hour training episode.',
        'Integrated NSGA-II + PPO is sequential composition, not joint training. Six held-out control scenarios are too few for broad optimization superiority claims.',
        'No hardware migration cost model exists; remapping costs are excluded. Latency/energy are analytical simulator estimates, not hardware measurements.',
        'TDDB variance is very low. Negative per-mechanism R2 is retained and indicates error exceeding a test-mean predictor.',
        'Inverse NBTI/HCI units are raw degradation proxies using 0.2/0.1 label factors; do not interpret them as calibrated volts or current loss.',
    ]
    save(out/'final_metrics.json',metrics)
    lines=['# Final mechanism research backend results','',
        'All results below come from executed experiments on physics-informed synthetic data. Backend execution and synthetic-model fit do not establish silicon validation.','',
        '## FILES_CHANGED','',subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True).strip(),'','## MERGE_AUDIT','',
        'See backend_audit.md. Released physics, checkpoints, tables and paper were preserved. Existing duplicate drivers remain for compatibility. Mechanism caches now fingerprint physics configuration.','',
        '## BASELINE_RESULTS','',
        'The original 113-test suite passed before refinement. Released legacy predictor and trajectory metrics reproduced within the documented tolerance; that verifier does not establish NSGA-II or PPO performance. The two-epoch 64-sample mechanism run is a smoke run, not a trained scientific comparison.','',
        '| Common 64-wide encoder baseline | Composite MAE (mean ± SD) | RMSE | R² |','|---|---:|---:|---:|']
    def fmt(m):return f"{m['mean']:.6g} ± {m['std']:.3g}" if m['std'] is not None else f"{m['mean']:.6g}"
    for family,r in metrics['baseline'].items():lines.append(f"| {family} | {fmt(r['mae'])} | {fmt(r['rmse'])} | {fmt(r['r2'])} |")
    if metrics['original_default_architecture_baseline']:
        lines+=['','Additional reproduced baseline: existing 256-wide, two-transformer-layer checkpoints, originally selected by validation, were loaded and re-evaluated on the identical fingerprinted dataset and split. They were not retrained; their original training budgets differ from the controlled 64-wide comparison. CPU-versus-recorded metrics are checked to an explicit 1e-5 tolerance and differences are saved.','',
            '| Existing default model | Composite MAE | RMSE | R² |','|---|---:|---:|---:|']
        for family,r in metrics['original_default_architecture_baseline'].items():lines.append(f"| {family} | {fmt(r['mae'])} | {fmt(r['rmse'])} | {fmt(r['r2'])} |")
    lines+=['','## IMPROVEMENTS_IMPLEMENTED','',
        '- Safe CLI help, cache invalidation by mechanism configuration, strict research mapping evaluation, exact NSGA-II hypervolume and cache reset per scenario.',
        '- Validation-only candidate training and persisted selection; train-fitted target scales and positive cumulative head preserve the spatial/GRU encoder.',
        '- Causal history forecasts enter NSGA-II risk scoring and PPO observations/rebalance action; independent stateful physics supplies reported outcomes.',
        '- PPO shared-environment observation reset, persistent seeded RNG, disjoint policy validation states, and an opt-in cumulative damage reward.',
        '- PPO complete-episode return accounting across rollouts; preserved workload categories and clipped continuous observation normalization.',
        '', '## TEMPORAL_PREDICTION_RESULTS','',
        'Identical held-out trajectories across models; means and sample standard deviations across three training seeds. NRMSE is RMSE divided by the training-target standard deviation for that mechanism. Composite is dimensionless 0.4 NBTI + 0.35 HCI + 0.25 TDDB.','',
        '| Validation-selected model | Composite MAE | RMSE | R² |','|---|---:|---:|---:|']
    for family,r in metrics['prediction'].items():lines.append(f"| {family} | {fmt(r['composite']['mae'])} | {fmt(r['composite']['rmse'])} | {fmt(r['composite']['r2'])} |")
    if 'temporal' in metrics['baseline'] and 'scaled_temporal' in metrics['prediction']:
        before=metrics['baseline']['temporal']['mae']['mean'];after=metrics['prediction']['scaled_temporal']['composite']['mae']['mean']
        lines+=['',f'Actual before-versus-after composite MAE: {before:.8f} → {after:.8f} ({100*(before-after)/before:.2f}% reduction; a negative reduction means worse).',
                'This comparison combines the head/loss refinement and validation-selected learning rate. The candidate logs also retain same-LR comparisons.']
    lines+=['','| Model / mechanism | Physical-proxy MAE | RMSE | R² | NRMSE / train SD |','|---|---:|---:|---:|---:|']
    for family,r in metrics['prediction'].items():
        for name,m in r['mechanisms'].items():lines.append(f"| {family} / {name} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['r2'])} | {fmt(m['nrmse_train_std'])} |")
    lines+=['','| Non-learned reference | Composite MAE | RMSE | R² | Access assumptions |','|---|---:|---:|---:|---|']
    for name,r in metrics['reference_predictors'].items():
        m=r['composite']
        access='Observed history and exact synthetic preconditioning/physics model' if name.startswith('causal_history') else 'Ideal current damage monitor; physics coefficients for extrapolation'
        lines.append(f"| {name} | {m['mae']:.6g} | {m['rmse']:.6g} | {m['r2']:.6g} | {access} |")
    lines+=['','Full per-horizon, final-horizon, worst/high-aging errors, hotspot accuracy and raw prediction arrays are in prediction/. Ideal-monitor persistence and constant-current-stress physics are privileged references, not learned models.','',
        '## NSGA_II_RESULTS','',
        'Outcomes below use the independent physics evaluator over six held-out scenarios. Uncertainty is between scenarios; one search seed. Same-budget physics random search has simulator access; the temporal method uses a learned background-risk score.','',
        'The static mapping control uses current monitored damage and a one-interval physics rollout. The direct-physics control uses ten intervals without a learned background forecast. The static GNN is evaluated in prediction experiments, not used as the static mapping scorer.','',
        '| Mapping | 10 h mean damage increment | 50 h mean damage increment | 10 h final peak |','|---|---:|---:|---:|']
    for name,r in metrics['nsga2'].items():lines.append(f"| {name} | {fmt(r['10']['mean_damage_increment'])} | {fmt(r['50']['mean_damage_increment'])} | {fmt(r['10']['final_peak'])} |")
    if 'temporal_risk_nsga2' in metrics['nsga2']:
        temporal=metrics['nsga2']['temporal_risk_nsga2']['10']
        rr=metrics['nsga2']['round_robin']['10']
        conventional=metrics['nsga2']['conventional_all_to_one']['10']
        mean_change=100*(temporal['mean_damage_increment']['mean']/rr['mean_damage_increment']['mean']-1)
        peak_change=100*(1-temporal['final_peak']['mean']/rr['final_peak']['mean'])
        lines+=['',f"Temporal risk versus round-robin: mean damage increment changes by {mean_change:+.3f}%; final peak changes by {-peak_change:+.3f}% (ratios of scenario means). Conventional all-to-one final peak is {conventional['final_peak']['mean']:.9f}, versus {temporal['final_peak']['mean']:.9f} for temporal risk. Lower peak alone does not establish overall chip-health improvement.",
            'The search minimizes peak risk plus a variance penalty, latency and energy; mean damage is evaluated but is not a search objective. Initial damage and weak mapping headroom limit the peak result. No overall temporal-optimization superiority is claimed.']
    lines+=['','Budgets, feasible mappings, Pareto objectives, exact hypervolume histories and all physical trajectories are in nsga2/. The temporal score is a risk proxy; its value is not a physical forecast accuracy metric.','',
        '## PPO_RESULTS','',
        'Each PPO arm trains for 3,840 steps per seed, three seeds. Best checkpoint and matching observation normalizer are selected using policy validation contexts, never held-out contexts. Fixed baselines use scenario SD; learned policies use SD of seed-level scenario means.','',
        '| Policy | Mean damage increment | Peak damage increment | Episode return |','|---|---:|---:|---:|']
    for name,r in metrics['ppo'].items():lines.append(f"| {name} | {fmt(r['mean_damage_increment'])} | {fmt(r['peak_damage_increment'])} | {fmt(r['return_sum'])} |")
    lines+=['','## INTEGRATED_PIPELINE_RESULTS','',
        'Executed path: causal simulator history → history-based mechanism predictor → background forecast → existing NSGA-II mapper → trained PPO policy starting from the selected mapping → independent stateful mechanism transitions. The integrated policy is composed with NSGA-II at evaluation time, not jointly trained.']
    if metrics['integrated']:lines+=['',f"Integrated mean damage increment: {fmt(metrics['integrated']['mean_damage_increment'])}; peak damage increment: {fmt(metrics['integrated']['peak_damage_increment'])}."]
    lines+=['','## ABLATION_RESULTS','',
        'Static versus temporal prediction, original versus scaled/cumulative head, normal versus perturbed history, static versus temporal risk NSGA-II, PPO with/without temporal inputs, NSGA-II without RL, PPO without NSGA-II and composed NSGA-II + PPO are recorded separately. See ablation/, prediction/, nsga2/ and reinforcement_learning/.','',
        '## GENERATED_FIGURES','']
    figures=read('figures/mechanism/figure_manifest.json',[])
    lines.append(f'{len(figures)} figures, each PNG at 300 DPI and PDF, with numerical-source paths in figures/mechanism/figure_manifest.json. Comparable PE heatmaps use shared scales; the actual 4×4 array is used.')
    lines+=['','## TEST_RESULTS','']
    for p in sorted((out/'logs').glob('*pytest*.log')):
        summaries=[line for line in p.read_text().splitlines() if 'passed' in line or 'failed' in line or 'ERROR' in line]
        lines.append(f"- {p.name}: {summaries[-1] if summaries else 'see log'}")
    lines+=['','## REPRODUCTION_COMMANDS','','```bash',
        'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m pytest -q',
        '.venv/bin/python scripts/verify_results.py --physics legacy',
        '.venv/bin/python scripts/run_research_backend.py --stage audit',
        '.venv/bin/python scripts/run_research_backend.py --stage baseline',
        '.venv/bin/python scripts/run_research_backend.py --stage prediction',
        '.venv/bin/python scripts/run_research_backend.py --stage control',
        '.venv/bin/python scripts/run_research_backend.py --stage figures',
        '.venv/bin/python scripts/run_research_backend.py --stage replay',
        '.venv/bin/python scripts/replay_research_control.py',
        '.venv/bin/python scripts/replay_research_policies.py',
        '.venv/bin/python scripts/report_research_backend.py','```','',
        'The baseline stage is deliberately a from-scratch run. Use a separate --output-dir and change dataset.root in a copied config for a new independent experiment. Reproducing the selected inference needs only the saved checkpoints, effective configuration, split indices and dataset cache; no unrelated checkpoint is resumed.','',
        '## REMAINING_LIMITATIONS','']
    lines.extend(f'- {x}' for x in metrics['limitations'])
    lines+=['','Completed experiments are those with saved numerical outputs above. A larger dataset, independently held-out confirmation, joint counterfactual mapping predictor, calibrated hardware costs, and long-budget/multi-seed optimization are not completed or claimed.',
        '', 'Runnable extended budget (not executed in this study):', '', '```bash',
        '.venv/bin/python scripts/run_research_backend.py --config configs/final_research_extended.yaml --output-dir outputs/final_research_extended --stage all',
        '.venv/bin/python scripts/report_research_backend.py --output-dir outputs/final_research_extended', '```',
        '', 'The extended configuration uses 2,048 trajectories, 80 predictor epochs and 19,200 PPO steps per seed. It keeps outputs separate. Calibration and conditional counterfactual model training require additional data/model design and are not represented as runnable completed experiments.',
        '', 'Execution issues retained for review: the original CLI help incident is documented in backend_audit.md; a control-smoke setup metadata error was fixed; the prediction runner was interrupted once for the same metadata serialization fix and reused completed candidates. Logs and experiment_manifest.json retain these events.']
    (out/'final_summary.md').write_text('\n'.join(lines)+'\n')
    # A separate paper supplement preserves the verified legacy manuscript.
    paper=ROOT/'paper/mechanism_backend_results.tex'
    # Keep the paper source compact: a measured table, limitations and artifact references.
    tex=['% Generated from outputs/final_research/final_metrics.json; do not edit values.',
        '\\section{Mechanism-based backend evaluation}',
        'These experiments use uncalibrated physics-informed synthetic trajectories, not measured silicon.',
        '\\begin{tabular}{lrrr} Model & Composite MAE & RMSE & $R^2$ \\\\ \\hline']
    for family,r in metrics['prediction'].items():tex.append(f"{family.replace('_',' ')} & {r['composite']['mae']['mean']:.6f} & {r['composite']['rmse']['mean']:.6f} & {r['composite']['r2']['mean']:.6f} \\\\")
    tex+=['\\end{tabular}',
        'Three training seeds and one fixed held-out trajectory split are used. The temporal mapping score combines a learned background forecast with simulated candidate damage; it is not a learned counterfactual mapping forecast. All selected mappings and policies are scored using stateful mechanism physics. Six control scenarios and short PPO budgets limit optimization conclusions.',
        'The complete per-mechanism metrics, physical units, limitations, uncertainty definitions, commands and artifact paths are in \\texttt{outputs/final\\_research/final\\_summary.md}.']
    paper.write_text('\n'.join(tex)+'\n')
    source_names=set(subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines())
    source_names.update(subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=ROOT,text=True).splitlines())
    source_hashes={}
    for name in sorted(source_names):
        src=ROOT/name
        if src.is_file() and src.suffix in ['.py','.yaml','.yml','.md','.tex','.sh','.slurm','.json','.txt']:
            dst=out/'configs/source_snapshot'/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
            source_hashes[name]=hashlib.sha256(src.read_bytes()).hexdigest()
    save(out/'configs/source_snapshot_manifest.json',source_hashes)
    (out/'configs/source_diff.patch').write_text(subprocess.check_output(['git','diff','--binary'],cwd=ROOT,text=True))
    artifact_hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file() and p.suffix in ['.json','.npz','.csv','.yaml','.pdf','.png','.pt','.md','.py','.tex','.patch'] and 'preserved' not in p.parts and p.name not in ['experiment_manifest.json','artifact_hashes.json']}
    save(out/'artifact_hashes.json',artifact_hashes)
    manifest['artifact_hash_manifest']=str(out/'artifact_hashes.json')
    manifest['artifact_inventory_scope']='Output tree includes pre-existing preserved artifacts; only explicit final_metrics/figure/source references define this experiment.'
    manifest['source_snapshot']=str(out/'configs/source_snapshot_manifest.json')
    manifest['final_metrics']=str(out/'final_metrics.json')
    manifest['completed_experiments']=dict(prediction_models=list(prediction),mapping_scenarios=len(mappings),ppo_seeds={k:list(v) for k,v in ppo.items()},figure_count=len(figures))
    manifest['incomplete_experiments']=['external silicon calibration','larger independent confirmation dataset','joint counterfactual mapping forecast training','long-budget PPO optimization and multiple optimization seeds']
    save(out/'experiment_manifest.json',manifest)
    print(out/'final_summary.md')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',default='outputs/final_research')
    report(ROOT/parser.parse_args().output_dir)
