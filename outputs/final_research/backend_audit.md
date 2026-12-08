# Initial merged backend audit (2026-12-08)

Source: ff36e681; merge bc8c16be. The worktree was initially clean. This is an audit of physics-informed synthetic data, not silicon validation.

## Implemented

The 28-node graph has 16 MAC clusters, 8 SRAM banks, 4 routers and 92 directed edges. The effective PE array is 4x4. Mechanism physics preserves raw state through NBTI/HCI equivalent-time accumulation and Weibull TDDB hazard, with voltage acceleration, Arrhenius acceleration and compact per-node thermal feedback. Mechanism explicitly rejects process variation and recovery. Legacy formulas/checkpoints and reproduction paths are separate.

Each mechanism sample independently draws initial age and mapping/workload history: four observed intervals, then ten future intervals of 3600 seconds. Features have shape [28,4,8]; targets [28,10,3]. Input x equals the final history frame. Future labels are produced after cutoff and never inserted into history. Each sample is one independent trajectory, so graph-level splitting is trajectory-level splitting here. Feature normalization uses fixed physical constants, not dataset-fitted statistics. Activity and duty-cycle features duplicate each other; feature 2 has type-dependent semantics. Voltage is constant 0.8 V and absent from the 8-feature model: voltage generalization cannot be claimed. Initial age clipping and TDDB very low variance require audit.

CurrentMechanismTrajectoryGNN and TemporalMechanismTrajectoryGNN share the existing GCN/GAT/Transformer spatial encoder; the temporal arm uses a GRU. HybridGNNTransformer and TrajectoryPredictor are the released snapshot models. TrainingPipeline supplies seeded splits, AdamW, cosine scheduling, patience and checkpoint histories. Existing final temporal sweep writes test scores for all LR candidates; selection is validation-only but a stricter new runner should defer held-out evaluation until selection is locked.

NSGA-II uses integer layer-to-cluster mappings, seeded round-robin/all-to-one/random populations, rounded SBX/PM, pymoo nondominated sorting and crowding. Its current aging objective is instantaneous, not a temporal forecast. The cache is reused across workloads even though its key contains only mapping. Its custom hypervolume routine is not exact in 2/3 dimensions. Exceptions silently become penalty objectives.

PPO has 5 discrete mapping actions, graph aging/trajectory/workload/mapping/budget observations, stateful mechanism transitions, observation normalization, clipped objectives/value loss, GAE, entropy annealing and KL stopping. A learned history model is not integrated: runtime inference accepts only snapshot x. Mechanism reset starts with zero damage despite reference age features. Its fixed-reference reward is not a cumulative damage reward. PPO evaluate() resets the training environment mid-rollout, invalidating the next rollout observation. Reset without a seed discards the seeded RNG. These are correctness/integration issues, not evidence for policy performance.

## Evidence versus execution

The released legacy predictor and trajectory metrics were independently reproduced: predictor R2 ~0.9962, MAE ~0.0052; trajectory R2 ~0.9453, MAE ~0.0355. This validates reproduction of synthetic-model results only. The paper reports no calibrated silicon results and honestly records router-floor saturation and PPO's negative result. Baseline complete tests are running; their results will be appended. Existing temporal outputs and pre-merge diagnostics exist in ignored outputs directories, but their provenance/configurations must be rechecked before reuse. No compatible trained mechanism PPO checkpoint has been established.

## Redundancy and scope

Alternative pipeline, old plot, and training drivers remain; README identifies older plotting utilities as unused by the paper. Preserve these compatibility paths. Do not promote stale pre-merge metrics into new mechanism findings. Existing outputs/final_research files predate this run and are retained; new artifacts use subdirectories and new filenames. Keep the legacy paper and tables intact; add a separate mechanism research report.

## Baseline incident

Calling run_eval.py --help unexpectedly began the default training run because that script has no help handler. It was stopped immediately; predictor_best.pt and predictor_last.pt were restored from the clean HEAD before subsequent training. Released verification passed using the released checkpoint weights. Add a no-side-effect help regression test and verify protected file hashes at completion.

## Planned controlled corrections

First save current-model mechanism baselines and a small end-to-end pipeline. Then evaluate a train-scaled positive cumulative trajectory head while preserving the spatial/GRU encoder, fit statistics only on training trajectories, and select by validation. Add explicit temporal risk scoring to the existing NSGA-II and causal history forecasts to the existing PPO environment. Use independent stateful mechanism rollout for every reported mapping/policy outcome. Report any surrogate distribution shift, static/temporal ties, negative R2, small budgets and incomplete experiments explicitly.

## Baseline evidence appended

Original full suite: 113 passed, four warnings, 154.75 seconds. The released verifier reports ALL METRICS REPRODUCED. The mechanism end-to-end smoke uses 64 graphs, two predictor/trajectory epochs and 32 PPO steps; its learning thresholds do not pass and it is not a trained-model result. The new matched 64-wide static/temporal experiment uses 512 independent trajectories, seed 42, split seed 42, three initialization seeds (42,123,2026), 40 epochs, learning rate 0.001. Composite MAE: static 0.02841093 ± 0.00007708; temporal 0.00615357 ± 0.00020480 (sample SD). Temporal composite R2: 0.983786 ± 0.001670. The temporal baseline's TDDB R2 is strongly negative; composite fit conceals the low-variance mechanism error. Raw predictions and target arrays are saved per seed before refinements.

The original pre-merge final_research outputs remain at the root and are not mixed into these measurements. New figures are isolated under figures/mechanism. Hardware: RTX 3050 Laptop, approximately 4 GiB VRAM; PyTorch 2.14.0+cu130, CUDA available.

Thermal coupling clarification: the simulator has steady-state activity/energy-derived temperature, which accelerates aging. Accumulated aging does not dynamically update leakage or frequency in the evaluated configuration. No closed-loop aging-to-power feedback or calibrated floorplan thermal model is claimed.
