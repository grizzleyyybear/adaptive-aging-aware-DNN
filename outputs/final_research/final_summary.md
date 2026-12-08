# Final mechanism research backend results

All results below come from executed experiments on physics-informed synthetic data. Backend execution and synthetic-model fit do not establish silicon validation.

## FILES_CHANGED

M README.md
 M graph/graph_dataset.py
 M models/training_pipeline.py
 M optimization/nsga2_optimizer.py
 M rl/environment.py
 M rl/trainer.py
 M run_eval.py
?? configs/final_research.yaml
?? configs/final_research_extended.yaml
?? experiments/research_control.py
?? models/scaled_temporal_gnn.py
?? scripts/replay_original_temporal.py
?? scripts/replay_research_control.py
?? scripts/replay_research_policies.py
?? scripts/report_research_backend.py
?? scripts/run_research_backend.py
?? tests/test_research_backend.py
?? utils/temporal_runtime.py
?? visualization/research_backend_figures.py

## MERGE_AUDIT

See backend_audit.md. Released physics, checkpoints, tables and paper were preserved. Existing duplicate drivers remain for compatibility. Mechanism caches now fingerprint physics configuration.

## BASELINE_RESULTS

The original 113-test suite passed before refinement. Released legacy predictor and trajectory metrics reproduced within the documented tolerance; that verifier does not establish NSGA-II or PPO performance. The two-epoch 64-sample mechanism run is a smoke run, not a trained scientific comparison.

| Common 64-wide encoder baseline | Composite MAE (mean ± SD) | RMSE | R² |
|---|---:|---:|---:|
| static | 0.0284109 ± 7.71e-05 | 0.039345 ± 3.86e-05 | 0.621676 ± 0.000743 |
| temporal | 0.00615357 ± 0.000205 | 0.00813808 ± 0.000418 | 0.983786 ± 0.00167 |

Additional reproduced baseline: existing 256-wide, two-transformer-layer checkpoints, originally selected by validation, were loaded and re-evaluated on the identical fingerprinted dataset and split. They were not retrained; their original training budgets differ from the controlled 64-wide comparison. CPU-versus-recorded metrics are checked to an explicit 1e-5 tolerance and differences are saved.

| Existing default model | Composite MAE | RMSE | R² |
|---|---:|---:|---:|
| static | 0.0283418 ± 5.23e-05 | 0.0393268 ± 1.7e-05 | 0.622027 ± 0.000326 |
| temporal | 0.00538799 ± 1.47e-05 | 0.00733821 ± 0.000166 | 0.986835 ± 0.000591 |

## IMPROVEMENTS_IMPLEMENTED

- Safe CLI help, cache invalidation by mechanism configuration, strict research mapping evaluation, exact NSGA-II hypervolume and cache reset per scenario.
- Validation-only candidate training and persisted selection; train-fitted target scales and positive cumulative head preserve the spatial/GRU encoder.
- Causal history forecasts enter NSGA-II risk scoring and PPO observations/rebalance action; independent stateful physics supplies reported outcomes.
- PPO shared-environment observation reset, persistent seeded RNG, disjoint policy validation states, and an opt-in cumulative damage reward.
- PPO complete-episode return accounting across rollouts; preserved workload categories and clipped continuous observation normalization.

## TEMPORAL_PREDICTION_RESULTS

Identical held-out trajectories across models; means and sample standard deviations across three training seeds. NRMSE is RMSE divided by the training-target standard deviation for that mechanism. Composite is dimensionless 0.4 NBTI + 0.35 HCI + 0.25 TDDB.

| Validation-selected model | Composite MAE | RMSE | R² |
|---|---:|---:|---:|
| static | 0.0283236 ± 7.15e-05 | 0.0393519 ± 1.54e-05 | 0.621545 ± 0.000295 |
| temporal | 0.00472005 ± 3.22e-05 | 0.00627449 ± 4.19e-05 | 0.990378 ± 0.000129 |
| scaled_temporal | 0.00379177 ± 7.22e-05 | 0.00518782 ± 7.02e-05 | 0.993422 ± 0.000178 |
| scaled_temporal_node_only | 0.0062977 ± 0.00021 | 0.00836154 ± 0.000227 | 0.982905 ± 0.000935 |

Actual before-versus-after composite MAE: 0.00615357 → 0.00379177 (38.38% reduction; a negative reduction means worse).
This comparison combines the head/loss refinement and validation-selected learning rate. The candidate logs also retain same-LR comparisons.

| Model / mechanism | Physical-proxy MAE | RMSE | R² | NRMSE / train SD |
|---|---:|---:|---:|---:|
| static / nbti | 0.00851746 ± 3.62e-05 | 0.0109045 ± 2.18e-05 | 0.531115 ± 0.00187 | 0.700934 ± 0.0014 |
| static / hci | 0.00339231 ± 2.1e-05 | 0.00579216 ± 5.35e-06 | 0.649765 ± 0.000648 | 0.61362 ± 0.000567 |
| static / tddb | 0.00116492 ± 0.000122 | 0.00167745 ± 0.000168 | -123.684 ± 24.3 | 12.6706 ± 1.27 |
| temporal / nbti | 0.00173495 ± 8.22e-05 | 0.00237154 ± 6.38e-05 | 0.977812 ± 0.00119 | 0.152441 ± 0.0041 |
| temporal / hci | 0.000539689 ± 8.27e-06 | 0.000786548 ± 9.56e-06 | 0.993541 ± 0.000157 | 0.0833267 ± 0.00101 |
| temporal / tddb | 0.00214548 ± 0.00056 | 0.00303236 ± 0.000982 | -432.061 ± 238 | 22.9048 ± 7.42 |
| scaled_temporal / nbti | 0.00138581 ± 2.62e-05 | 0.00202664 ± 4.41e-05 | 0.983799 ± 0.000703 | 0.130271 ± 0.00283 |
| scaled_temporal / hci | 0.000353245 ± 1.69e-05 | 0.000537756 ± 3.81e-05 | 0.996971 ± 0.000432 | 0.0569698 ± 0.00404 |
| scaled_temporal / tddb | 5.02115e-06 ± 1.93e-07 | 1.14988e-05 ± 1.93e-07 | 0.994179 ± 0.000194 | 0.0868556 ± 0.00146 |
| scaled_temporal_node_only / nbti | 0.00254987 ± 0.000139 | 0.00340801 ± 0.00012 | 0.954163 ± 0.00325 | 0.219065 ± 0.00769 |
| scaled_temporal_node_only / hci | 0.000608521 ± 1.19e-05 | 0.00103216 ± 1.66e-05 | 0.988876 ± 0.000356 | 0.109347 ± 0.00175 |
| scaled_temporal_node_only / tddb | 1.86551e-05 ± 3.61e-06 | 2.68137e-05 ± 2.76e-06 | 0.968129 ± 0.00633 | 0.202536 ± 0.0208 |

| Non-learned reference | Composite MAE | RMSE | R² | Access assumptions |
|---|---:|---:|---:|---|
| ideal_monitor_persistence | 0.0036911 | 0.00734481 | 0.986816 | Ideal current damage monitor; physics coefficients for extrapolation |
| constant_current_stress_physics | 0.00338184 | 0.00706223 | 0.987811 | Ideal current damage monitor; physics coefficients for extrapolation |
| causal_history_constant_stress_physics | 0.00338184 | 0.00706223 | 0.987811 | Observed history and exact synthetic preconditioning/physics model |

Full per-horizon, final-horizon, worst/high-aging errors, hotspot accuracy and raw prediction arrays are in prediction/. Ideal-monitor persistence and constant-current-stress physics are privileged references, not learned models.

## NSGA_II_RESULTS

Outcomes below use the independent physics evaluator over six held-out scenarios. Uncertainty is between scenarios; one search seed. Same-budget physics random search has simulator access; the temporal method uses a learned background-risk score.

The static mapping control uses current monitored damage and a one-interval physics rollout. The direct-physics control uses ten intervals without a learned background forecast. The static GNN is evaluated in prediction experiments, not used as the static mapping scorer.

| Mapping | 10 h mean damage increment | 50 h mean damage increment | 10 h final peak |
|---|---:|---:|---:|
| conventional_all_to_one | 0.00214426 ± 0.000986 | 0.00541153 ± 0.00155 | 0.278015 ± 0.0829 |
| round_robin | 0.0050017 ± 0.00124 | 0.0132222 ± 0.00364 | 0.280703 ± 0.08 |
| static_aging_nsga2 | 0.00616461 ± 0.000487 | 0.0142218 ± 0.00137 | 0.278023 ± 0.0829 |
| temporal_risk_nsga2 | 0.0057206 ± 0.00102 | 0.013708 ± 0.00204 | 0.278014 ± 0.0829 |
| direct_physics_nsga2 | 0.00598645 ± 0.0012 | 0.0141773 ± 0.00281 | 0.278014 ± 0.0829 |
| random_search_physics | 0.00290978 ± 0.00151 | 0.00718682 ± 0.0036 | 0.278014 ± 0.0829 |

Temporal risk versus round-robin: mean damage increment changes by +14.373%; final peak changes by -0.958% (ratios of scenario means). Conventional all-to-one final peak is 0.278014530, versus 0.278013935 for temporal risk. Lower peak alone does not establish overall chip-health improvement.
The search minimizes peak risk plus a variance penalty, latency and energy; mean damage is evaluated but is not a search objective. Initial damage and weak mapping headroom limit the peak result. No overall temporal-optimization superiority is claimed.

Budgets, feasible mappings, Pareto objectives, exact hypervolume histories and all physical trajectories are in nsga2/. The temporal score is a risk proxy; its value is not a physical forecast accuracy metric.

## PPO_RESULTS

Each PPO arm trains for 3,840 steps per seed, three seeds. Best checkpoint and matching observation normalizer are selected using policy validation contexts, never held-out contexts. Fixed baselines use scenario SD; learned policies use SD of seed-level scenario means.

| Policy | Mean damage increment | Peak damage increment | Episode return |
|---|---:|---:|---:|
| hold | 0.0042116 ± 0.000623 | 0.00117763 ± 0.000608 | -7.59689 ± 1.26 |
| random | 0.00534014 ± 0.00115 | 0.00210373 ± 0.00203 | -9.41138 ± 3.42 |
| round_robin_rotate | 0.00589014 ± 0.00128 | 0.00210778 ± 0.00165 | -10.0938 ± 3.27 |
| greedy_current_aging | 0.00436362 ± 0.000941 | 0.000897835 ± 0.000709 | -7.4634 ± 0.983 |
| forecast_rebalance | 0.0042116 ± 0.000623 | 0.00117763 ± 0.000608 | -7.59689 ± 1.26 |
| nsga2_without_rl | 0.0057206 ± 0.00102 | 0 ± 0 | -10.6893 ± 4.09 |
| ppo_without_temporal | 0.00434374 ± 0.000123 | 0.000978279 ± 0.000174 | -7.55045 ± 0.0754 |
| ppo_with_temporal | 0.00453684 ± 0.000325 | 0.0015569 ± 0.00098 | -8.34294 ± 0.946 |

## INTEGRATED_PIPELINE_RESULTS

Executed path: causal simulator history → history-based mechanism predictor → background forecast → existing NSGA-II mapper → trained PPO policy starting from the selected mapping → independent stateful mechanism transitions. The integrated policy is composed with NSGA-II at evaluation time, not jointly trained.

Integrated mean damage increment: 0.00593623 ± 0.000471; peak damage increment: 0.000227638 ± 0.000394.

## ABLATION_RESULTS

Static versus temporal prediction, original versus scaled/cumulative head, normal versus perturbed history, static versus temporal risk NSGA-II, PPO with/without temporal inputs, NSGA-II without RL, PPO without NSGA-II and composed NSGA-II + PPO are recorded separately. See ablation/, prediction/, nsga2/ and reinforcement_learning/.

## GENERATED_FIGURES

34 figures, each PNG at 300 DPI and PDF, with numerical-source paths in figures/mechanism/figure_manifest.json. Comparable PE heatmaps use shared scales; the actual 4×4 array is used.

## TEST_RESULTS

- ablation_focused_pytest.log: 14 passed, 2 warnings in 22.93s
- baseline_pytest.log: 113 passed, 4 warnings in 154.75s (0:02:34)
- final_all_pytest.log: 129 passed, 4 warnings in 163.69s (0:02:43)
- final_backend_pytest.log: 128 passed, 4 warnings in 157.10s (0:02:37)
- final_complete_pytest.log: 126 passed, 4 warnings in 179.20s (0:02:59)
- final_focused_pytest.log: 13 passed, 2 warnings in 18.03s
- final_pytest.log: 125 passed, 4 warnings in 174.38s (0:02:54)
- normalization_pytest.log: 18 passed, 2 warnings in 27.87s
- ppo_correctness_pytest.log: 17 passed, 2 warnings in 20.16s

## REPRODUCTION_COMMANDS

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_results.py --physics legacy
.venv/bin/python scripts/run_research_backend.py --stage audit
.venv/bin/python scripts/run_research_backend.py --stage baseline
.venv/bin/python scripts/run_research_backend.py --stage prediction
.venv/bin/python scripts/run_research_backend.py --stage control
.venv/bin/python scripts/run_research_backend.py --stage figures
.venv/bin/python scripts/run_research_backend.py --stage replay
.venv/bin/python scripts/replay_research_control.py
.venv/bin/python scripts/replay_research_policies.py
.venv/bin/python scripts/report_research_backend.py
```

The baseline stage is deliberately a from-scratch run. Use a separate --output-dir and change dataset.root in a copied config for a new independent experiment. Reproducing the selected inference needs only the saved checkpoints, effective configuration, split indices and dataset cache; no unrelated checkpoint is resumed.

## REMAINING_LIMITATIONS

- No measured silicon calibration or external validation; no unsupported process variation/recovery is enabled.
- Constant 0.8 V; the eight model inputs contain no voltage feature. No voltage-generalization claim.
- Thermal state is an activity/energy-dependent steady-state compact proxy. Temperature accelerates damage, but aging does not dynamically update leakage/frequency in these experiments.
- Four observed hours and ten forecast hours, 512 independent trajectories; modest CUDA training budget and three training seeds.
- The 64-dimensional, one-transformer-layer common encoder is a controlled compute configuration; it is not the released 256-dimensional legacy model.
- Baseline test scores were recorded before refinement as requested. New candidate test evaluation is deferred until validation selection is saved. This is one fixed split, not a new independent confirmation dataset.
- Marginal randomized-scheduler forecasts are used as future background risk plus candidate physics damage; they are not learned conditional mapping forecasts.
- All mapping outcomes are re-scored by independent mechanism rollout; risk score reduction is not treated as physical improvement.
- The direct-physics search and physics random search have simulator access. Current raw component state is an ideal-monitor assumption, not an available hardware measurement.
- PPO training uses three workloads; policy test uses two unseen workloads and disjoint initial trajectories. The predictor itself sees all five workload families during training.
- PPO checkpoint validation uses three sampled validation episodes per check; checkpoint selection is noisy and convergence is not established by this budget.
- PPO normalization preserves categorical workload indicators and clips normalized continuous observations to +/-10. The uncorrected partial policy is retained separately and excluded from comparisons.
- The node-only ablation removes the full spatial stack, including its normalization and attention; it does not isolate message passing alone.
- Feasibility here means valid layer-to-cluster assignments. Memory capacity and migration costs are not modeled; latency/energy thresholds in the policy reward are soft penalties.
- Control episodes hold workload fixed, unlike randomized future mappings in predictor training; 50-hour evaluations extrapolate beyond the 10-hour training episode.
- Integrated NSGA-II + PPO is sequential composition, not joint training. Six held-out control scenarios are too few for broad optimization superiority claims.
- No hardware migration cost model exists; remapping costs are excluded. Latency/energy are analytical simulator estimates, not hardware measurements.
- TDDB variance is very low. Negative per-mechanism R2 is retained and indicates error exceeding a test-mean predictor.
- Inverse NBTI/HCI units are raw degradation proxies using 0.2/0.1 label factors; do not interpret them as calibrated volts or current loss.

Completed experiments are those with saved numerical outputs above. A larger dataset, independently held-out confirmation, joint counterfactual mapping predictor, calibrated hardware costs, and long-budget/multi-seed optimization are not completed or claimed.

Runnable extended budget (not executed in this study):

```bash
.venv/bin/python scripts/run_research_backend.py --config configs/final_research_extended.yaml --output-dir outputs/final_research_extended --stage all
.venv/bin/python scripts/report_research_backend.py --output-dir outputs/final_research_extended
```

The extended configuration uses 2,048 trajectories, 80 predictor epochs and 19,200 PPO steps per seed. It keeps outputs separate. Calibration and conditional counterfactual model training require additional data/model design and are not represented as runnable completed experiments.

Execution issues retained for review: the original CLI help incident is documented in backend_audit.md; a control-smoke setup metadata error was fixed; the prediction runner was interrupted once for the same metadata serialization fix and reused completed candidates. Logs and experiment_manifest.json retain these events.
