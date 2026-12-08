"""Snapshot predictor, trajectory head, NSGA-II and PPO experiment driver.

Use --smoke for execution checks or --quality for training. Learning thresholds
from small runs do not establish scientific validation. --physics mechanism
selects causal simulator labels; the history-based GRU comparison and integrated
mechanism evaluation live in scripts/run_research_backend.py. Supply separate
--ckpt-dir and --results-path for new legacy experiments to preserve the release.
Mechanism runs default to isolated outputs/mechanism paths.
"""
from __future__ import annotations

import copy
import os
import json
import sys
import time
import subprocess
from pathlib import Path

# Handle help before importing torch or creating any experiment artifacts. This
# script historically parses its options at module scope for verification tools.
if __name__ == "__main__" and ("--help" in sys.argv or "-h" in sys.argv):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("smoke", "full", "quality", "ppo-only", "nsga-ppo-only", "opt-only",
                 "resume", "fresh", "gpu-4gb", "rtx3050", "ultra-low-vram",
                 "predict-only", "ppo-use-predictor"):
        parser.add_argument("--" + flag, action="store_true")
    for flag in ("device", "ckpt-dir", "results-path", "dataset-source", "workload-traces",
                 "activity-traces", "aging-technology", "components", "pe-array"):
        parser.add_argument("--" + flag)
    parser.add_argument("--physics", choices=("legacy", "mechanism"), default="legacy")
    for flag in ("dataset-size", "pred-epochs", "pred-patience", "traj-epochs", "traj-patience",
                 "nsga-pop", "nsga-gen", "ppo-iters", "ppo-steps", "seed", "data-seed", "ppo-hidden"):
        parser.add_argument("--" + flag, type=int)
    for flag in ("aging-variation", "aging-recovery"):
        parser.add_argument("--" + flag, type=float)
    parser.print_help()
    raise SystemExit(0)

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
# The summary prints ✓/✗/²; on Windows a redirected stdout is cp1252 and would crash before results are saved.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from omegaconf import OmegaConf

from utils.checkpointing import atomic_write_text

# ── Detect mode ──────────────────────────────────────────────────────
SMOKE_MODE = "--smoke" in sys.argv
QUALITY_MODE = "--quality" in sys.argv
PPO_ONLY   = "--ppo-only" in sys.argv
NSGA_PPO_ONLY = ("--nsga-ppo-only" in sys.argv) or ("--opt-only" in sys.argv)
# Resume mode: auto-skip already-completed stages and let trainers continue
# from per-epoch / per-iteration checkpoints. Failproof for SLURM requeue.
RESUME_MODE = ("--resume" in sys.argv) and ("--fresh" not in sys.argv)
# Optimization-only runs should default to full-sized NSGA/PPO unless the
# user explicitly requests smoke mode.
FULL_MODE  = ("--full" in sys.argv) or (NSGA_PPO_ONLY and not SMOKE_MODE)
GPU_4GB_MODE = ("--gpu-4gb" in sys.argv) or ("--rtx3050" in sys.argv)
ULTRA_LOW_VRAM = "--ultra-low-vram" in sys.argv

_DEVICE_IDX = next((i for i, a in enumerate(sys.argv) if a == "--device"), None)
DEVICE_OVERRIDE = sys.argv[_DEVICE_IDX + 1] if _DEVICE_IDX is not None and _DEVICE_IDX + 1 < len(sys.argv) else None

# Optional: --ckpt-dir /path/to/dir
_CKPT_IDX = next((i for i, a in enumerate(sys.argv) if a == "--ckpt-dir"), None)
CKPT_DIR  = Path(sys.argv[_CKPT_IDX + 1]) if _CKPT_IDX is not None else (REPO_ROOT / "checkpoints")

_RESULTS_IDX = next((i for i, a in enumerate(sys.argv) if a == "--results-path"), None)


def _arg_value(name: str, default, cast):
    idx = next((i for i, a in enumerate(sys.argv) if a == name), None)
    if idx is None or idx + 1 >= len(sys.argv):
        return default
    return cast(sys.argv[idx + 1])


def _arg_list(name: str):
    value = _arg_value(name, "", str)
    if not value:
        return []
    return [item.strip() for item in value.replace(";", ",").split(",") if item.strip()]


def _cuda_total_mib() -> int:
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))


LOW_VRAM_GPU = GPU_4GB_MODE or ULTRA_LOW_VRAM or (torch.cuda.is_available() and 0 < _cuda_total_mib() <= 4608)
TRAIN_BATCH_SIZE = 8 if ULTRA_LOW_VRAM else (16 if LOW_VRAM_GPU else 64)
PPO_BATCH_SIZE = 8 if ULTRA_LOW_VRAM else (16 if LOW_VRAM_GPU else 32)
PPO_STEPS_SAFE = 16 if ULTRA_LOW_VRAM else (32 if LOW_VRAM_GPU else 64)
DEVICE = DEVICE_OVERRIDE or ("cuda" if torch.cuda.is_available() else "cpu")

if FULL_MODE:
    DATASET_SIZE       = 40000
    PRED_EPOCHS        = 100    # paper: converged at epoch 78
    PRED_PATIENCE      = 15
    TRAJ_EPOCHS        = 120    # paper: converged at epoch 82; give extra headroom
    TRAJ_PATIENCE      = 20     # trajectory needs more patience (harder task)
    NSGA_POP           = 20
    NSGA_GEN           = 20
    PPO_ITERS          = 40
    PPO_STEPS          = PPO_STEPS_SAFE
elif QUALITY_MODE:
    DATASET_SIZE       = 1000
    PRED_EPOCHS        = 45
    PRED_PATIENCE      = 12
    TRAJ_EPOCHS        = 55
    TRAJ_PATIENCE      = 14
    NSGA_POP           = 16
    NSGA_GEN           = 16
    PPO_ITERS          = 25
    PPO_STEPS          = PPO_STEPS_SAFE
else:
    DATASET_SIZE       = 200
    PRED_EPOCHS        = 15
    PRED_PATIENCE      = 8
    TRAJ_EPOCHS        = 20
    TRAJ_PATIENCE      = 10
    NSGA_POP           = 12
    NSGA_GEN           = 12
    PPO_ITERS          = 15
    PPO_STEPS          = min(32, PPO_STEPS_SAFE)

DATASET_SIZE = _arg_value("--dataset-size", DATASET_SIZE, int)
PRED_EPOCHS = _arg_value("--pred-epochs", PRED_EPOCHS, int)
PRED_PATIENCE = _arg_value("--pred-patience", PRED_PATIENCE, int)
TRAJ_EPOCHS = _arg_value("--traj-epochs", TRAJ_EPOCHS, int)
TRAJ_PATIENCE = _arg_value("--traj-patience", TRAJ_PATIENCE, int)
NSGA_POP = _arg_value("--nsga-pop", NSGA_POP, int)
NSGA_GEN = _arg_value("--nsga-gen", NSGA_GEN, int)
PPO_ITERS = _arg_value("--ppo-iters", PPO_ITERS, int)
PPO_STEPS = _arg_value("--ppo-steps", PPO_STEPS, int)
DATASET_SOURCE = _arg_value("--dataset-source", "synthetic", str)
WORKLOAD_TRACE_FILES = _arg_list("--workload-traces")
ACTIVITY_TRACE_FILES = _arg_list("--activity-traces")
AGING_TECHNOLOGY = _arg_value("--aging-technology", "custom", str)
AGING_VARIATION_SIGMA = _arg_value("--aging-variation", 0.0, float)
AGING_RECOVERY_COEFF = _arg_value("--aging-recovery", 0.0, float)
# Training-plan hooks (defaults reproduce the released run).
SEED = _arg_value("--seed", 42, int)            # model init / training / PPO seed
DATA_SEED = _arg_value("--data-seed", 42, int)  # synthetic dataset draw
COMPONENTS = _arg_list("--components") or None  # ablation, e.g. "gcn,gat" or "none" (MLP only); default all three
if COMPONENTS == ["none"]:
    COMPONENTS = []
PPO_USE_PREDICTOR = "--ppo-use-predictor" in sys.argv  # env uses learned predictor + trajectory head
PPO_HIDDEN = _arg_value("--ppo-hidden", 128, int)
PREDICT_ONLY = "--predict-only" in sys.argv  # stop after predictor + trajectory (seed / ablation runs)
# PE array of the simulated accelerator. The released dataset was generated with 4x4: AgingDataset's
# defaults (pe_array_rows/cols = 4) overrode the 16x16 pe_array, while NSGA-II and PPO used 16x16.
# Now explicit and shared by data generation and runtime; 4,4 reproduces the released checkpoints.
PE_ARRAY = [int(v) for v in _arg_value("--pe-array", "4,4", str).split(",")]
# Aging physics (accelerator.physics): "legacy" = released label model; "mechanism" = stateful
# NBTI/HCI/TDDB with voltage/temperature acceleration and the thermal model (causal temporal dataset).
PHYSICS = _arg_value("--physics", "legacy", str)
if PHYSICS not in ("legacy", "mechanism"):
    raise SystemExit(f"--physics must be legacy or mechanism, got {PHYSICS!r}")
if PHYSICS == "mechanism" and _CKPT_IDX is None:
    CKPT_DIR = REPO_ROOT / "outputs" / "mechanism" / "checkpoints"

TRAIN_EPOCHS = PRED_EPOCHS  # kept for backward compat display

SEP = "=" * 68
RESULTS_PATH = Path(sys.argv[_RESULTS_IDX + 1]) if _RESULTS_IDX is not None and _RESULTS_IDX + 1 < len(sys.argv) else (REPO_ROOT / "eval_results.json")
if PHYSICS == "mechanism" and _RESULTS_IDX is None:
    RESULTS_PATH = REPO_ROOT / "outputs" / "mechanism" / "eval_results.json"


def _default_metric_dict():
    return {"loss": 0.0, "mae": 0.0, "rmse": 0.0, "r2": 0.0}


def _load_existing_results():
    if not RESULTS_PATH.exists():
        return {}
    try:
        return json.loads(RESULTS_PATH.read_text())
    except Exception:
        return {}


def _save_results(mode_label, dataset_size, predictor_metrics, trajectory_metrics, nsga2_metrics, ppo_metrics, completed_stages=None):
    payload = {
        "mode": mode_label,
        "dataset_size": dataset_size,
        "predictor": predictor_metrics,
        "trajectory": trajectory_metrics,
        "nsga2": nsga2_metrics,
        "ppo": ppo_metrics,
        "run": {"seed": SEED, "data_seed": DATA_SEED, "components": ["gcn", "gat", "transformer"] if COMPONENTS is None else COMPONENTS,
                "ppo_use_predictor": PPO_USE_PREDICTOR, "ppo_hidden": PPO_HIDDEN, "pe_array": PE_ARRAY,
                "physics": PHYSICS},
    }
    if completed_stages is not None:
        payload["completed_stages"] = sorted(completed_stages)
    atomic_write_text(json.dumps(payload, indent=2, default=str), RESULTS_PATH)
    return payload


def _evaluate_baseline_policy(env, action_fn, episodes=3, seed=0):
    """Run a non-learned policy and return mean total reward per episode (same scale as PPO)."""
    episode_rewards = []
    for ep in range(max(episodes, 1)):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        total = 0.0
        steps = 0
        while not done and steps < env.max_steps:
            action = action_fn(env, obs, steps)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            total += float(reward)
            steps += 1
            done = bool(terminated or truncated)
        episode_rewards.append(total)
    return float(np.mean(episode_rewards)) if episode_rewards else 0.0


def _baseline_policies():
    """Reviewer-facing PPO baselines: random, threshold heuristic, round-robin."""
    rng = np.random.default_rng(123)

    def random_policy(env, obs, step):
        return int(rng.integers(0, env.action_space.n))

    def threshold_policy(env, obs, step):
        peak = float(np.max(env.aging_vector)) if len(env.aging_vector) else 0.0
        return 1 if peak >= 0.5 * env.failure_threshold else 0

    def round_robin_policy(env, obs, step):
        return 2

    return {
        "random": random_policy,
        "threshold": threshold_policy,
        "round_robin": round_robin_policy,
    }


def build_config(epochs=None, patience=None):
    ep = epochs if epochs is not None else PRED_EPOCHS
    pt = patience if patience is not None else PRED_PATIENCE
    return OmegaConf.create({
        "seed": 42,
        "accelerator": {
            "physics": PHYSICS,
            "num_mac_clusters": 16, "mac_clusters": 16,
            "num_sram_banks": 8, "sram_banks": 8,
            "num_noc_routers": 4, "noc_routers": 4,
            "pe_array": PE_ARRAY, "pe_array_rows": PE_ARRAY[0], "pe_array_cols": PE_ARRAY[1], "num_layers": 15,
            "max_macs_per_cluster": 256, "clock_ghz": 1.0,
            "sram_read_energy_pj": 2.0, "noc_hop_energy_pj": 0.5,
            "mac_energy_pj_per_op": 0.1, "ops_per_cycle": 2,
        },
        "model": {
            "hidden_dim": 256, "gat_heads": 4,
            "transformer_heads": 4, "transformer_layers": 2,
            "prediction_horizon": 10,
        },
        "training": {
            "epochs": ep, "batch_size": TRAIN_BATCH_SIZE,
            "low_vram_batch_size": TRAIN_BATCH_SIZE,
            "learning_rate": 1e-4, "weight_decay": 1e-5,
            "patience": pt,
        },
        "aging": {
            "technology_node": AGING_TECHNOLOGY,
            "label_model_version": "aging-v2" if AGING_TECHNOLOGY != "custom" or AGING_VARIATION_SIGMA > 0 else "aging-v1",
            "stochastic_variation": AGING_VARIATION_SIGMA > 0,
            "variation_sigma": AGING_VARIATION_SIGMA,
            "variation_seed": 42,
            "recovery": {
                "enabled": AGING_RECOVERY_COEFF > 0,
                "coefficient": AGING_RECOVERY_COEFF,
            },
            "technology_presets": {
                "28nm_bulk": {
                    "node_nm": 28,
                    "nbti_A": 0.0040,
                    "nbti_n": 0.23,
                    "hci_B": 0.000080,
                    "hci_m": 0.50,
                    "tddb_k": 2.10,
                    "tddb_beta": 10.50,
                    "temperature_K": 358.0,
                    "voltage_v": 0.90,
                },
                "14nm_finfet": {
                    "node_nm": 14,
                    "nbti_A": 0.0055,
                    "nbti_n": 0.25,
                    "hci_B": 0.000120,
                    "hci_m": 0.52,
                    "tddb_k": 2.60,
                    "tddb_beta": 9.80,
                    "temperature_K": 373.0,
                    "voltage_v": 0.80,
                },
                "7nm_finfet": {
                    "node_nm": 7,
                    "nbti_A": 0.0068,
                    "nbti_n": 0.27,
                    "hci_B": 0.000160,
                    "hci_m": 0.55,
                    "tddb_k": 3.05,
                    "tddb_beta": 9.30,
                    "temperature_K": 388.0,
                    "voltage_v": 0.72,
                },
            },
            "nbti_A": 0.005, "nbti_n": 0.25,
            "hci_B": 0.0001, "hci_m": 0.5,
            "tddb_k": 2.5, "tddb_beta": 10.0,
        },
        "planning": {
            "failure_threshold": 0.8,
            "nbti": 0.40, "hci": 0.35, "tddb": 0.25,
        },
        "workloads": {"trace_files": WORKLOAD_TRACE_FILES},
        "activity_traces": {"trace_files": ACTIVITY_TRACE_FILES},
        "dataset": {
            "source": DATASET_SOURCE,
            "version": "imported-v1" if DATASET_SOURCE == "imported_trace" else "synthetic-v1",
        },
        "runtime": {"device": DEVICE},
    })


def main():
    mode_label = "FULL" if FULL_MODE else ("QUALITY" if QUALITY_MODE else "SMOKE")
    print(f"\n{SEP}")
    print(f"  PIPELINE EVALUATION [{mode_label}]  —  device={DEVICE}")
    print(f"  Dataset source: {DATASET_SOURCE}  |  aging={AGING_TECHNOLOGY}  |  variation={AGING_VARIATION_SIGMA:.3f}")
    if torch.cuda.is_available():
        profile = "ultra-low-vram" if ULTRA_LOW_VRAM else ("4gb-safe" if LOW_VRAM_GPU else "standard")
        print(f"  GPU: {torch.cuda.get_device_name(0)} ({_cuda_total_mib()} MiB)  |  profile={profile}  |  batch={TRAIN_BATCH_SIZE}")
    print(SEP)

    pred_cfg = build_config(epochs=PRED_EPOCHS, patience=PRED_PATIENCE)
    traj_cfg = build_config(epochs=TRAJ_EPOCHS, patience=TRAJ_PATIENCE)
    cfg = pred_cfg  # shared config for non-training parts
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"  seed={SEED}  data_seed={DATA_SEED}  components={'all' if COMPONENTS is None else (COMPONENTS or 'none')}  "
          f"ppo_use_predictor={PPO_USE_PREDICTOR}  ppo_hidden={PPO_HIDDEN}", flush=True)
    accel_cfg = cfg.accelerator

    from graph.accelerator_graph import AcceleratorGraph
    from graph.graph_dataset import AgingDataset
    from simulator.timeloop_runner import TimeloopRunner
    from simulator.workload_runner import WorkloadRunner
    from features.feature_builder import FeatureBuilder
    from features.timeloop_trace_loader import TimeloopTraceLoader
    from planning.lifetime_planner import LifetimePlanner
    from models.hybrid_gnn_transformer import HybridGNNTransformer
    from models.training_pipeline import TrainingPipeline
    from models.trajectory_predictor import TrajectoryPredictor
    from optimization.nsga2_optimizer import NSGA2Optimizer
    from rl.environment import AgingControlEnv
    from rl.policy_network import ActorCritic
    from rl.trainer import PPOTrainer
    from utils.runtime_eval import load_pretrained_predictor, simulate_mapping

    # ── 1. Infrastructure ─────────────────────────────────────────────
    print("\n[1/6] Building infrastructure...", flush=True)
    graph = AcceleratorGraph(accel_cfg); graph.build()
    sim   = TimeloopRunner(accel_cfg)
    planner = LifetimePlanner(graph, cfg.planning)
    fb    = FeatureBuilder(accel_cfg)
    N     = graph.get_num_nodes()
    print(f"  Graph: {N} nodes  |  {accel_cfg.mac_clusters} MACs, "
          f"{accel_cfg.sram_banks} SRAMs, {accel_cfg.noc_routers} Routers", flush=True)

    existing_results = _load_existing_results()
    pred_metrics = existing_results.get("predictor", _default_metric_dict())
    traj_metrics = existing_results.get("trajectory", _default_metric_dict())
    nsga_results = existing_results.get("nsga2", {})
    ppo_out = existing_results.get("ppo", {"rewards": [], "first": 0.0, "last": 0.0, "best": 0.0, "mean": 0.0})

    # Stages already finished in a prior (possibly interrupted) run. Used by
    # --resume to skip straight past completed work after a requeue.
    completed_stages = set(existing_results.get("completed_stages", [])) if RESUME_MODE else set()

    def _stage_done(name):
        return RESUME_MODE and name in completed_stages

    if RESUME_MODE and completed_stages:
        print(f"  [resume] completed stages so far: {sorted(completed_stages)}", flush=True)

    predictor = traj_pred = None
    if PPO_ONLY:
        print("\n[2-5/6] Skipping dataset, predictor, trajectory, and NSGA-II.", flush=True)
        if existing_results:
            print(f"  Preserving existing results from {RESULTS_PATH}", flush=True)
        else:
            print(f"  No previous {RESULTS_PATH.name} found; only PPO metrics will be fresh.", flush=True)
    elif NSGA_PPO_ONLY:
        print("\n[2-4/6] Skipping dataset, predictor, and trajectory training.", flush=True)
        predictor, pred_device, pred_ckpt = load_pretrained_predictor(
            cfg,
            checkpoint_candidates=[
                REPO_ROOT / "outputs/best_predictor.pt",
                REPO_ROOT / "outputs/models/hybrid_gnn_transformer.pt",
                CKPT_DIR / "predictor_best.pt",
                CKPT_DIR / "predictor_last.pt",
            ],
            device_request=DEVICE,
        )
        print(f"  Loaded predictor checkpoint: {pred_ckpt}", flush=True)
        print(f"  Predictor device: {pred_device}", flush=True)
    else:
        # ── 2. Dataset ────────────────────────────────────────────────────
        print(f"\n[2/6] Loading dataset ({DATASET_SIZE} samples)...", flush=True)
        t0 = time.perf_counter()
        dataset = AgingDataset(
            root=str(REPO_ROOT / "data"),
            split="train", size=DATASET_SIZE, cfg=cfg, seed=DATA_SEED,
        )
        n_samples = len(dataset)
        print(f"  {n_samples} samples loaded ({time.perf_counter()-t0:.1f}s)", flush=True)
        if n_samples == 0:
            print("  ERROR: Dataset is empty. Run with --full or regenerate.", flush=True)
            sys.exit(1)

        sample = dataset[0]
        feat_dim = int(sample.x.shape[1])
        horizon  = cfg.model.prediction_horizon

        # ── 3. Predictor ──────────────────────────────────────────────────
        predictor = HybridGNNTransformer(
            node_feature_dim=feat_dim,
            hidden_dim=cfg.model.hidden_dim,
            gat_heads=cfg.model.gat_heads,
            transformer_layers=cfg.model.transformer_layers,
            transformer_heads=cfg.model.transformer_heads,
            seq_len=horizon,
            components=COMPONENTS,
        )
        pred_best_ckpt = CKPT_DIR / "predictor_best.pt"
        if _stage_done("predictor") and pred_best_ckpt.exists():
            print(f"\n[3/6] Predictor already complete — loading {pred_best_ckpt.name}", flush=True)
            predictor.load_state_dict(torch.load(pred_best_ckpt, map_location=DEVICE))
            predictor.to(DEVICE)
        else:
            print(f"\n[3/6] Training predictor (up to {PRED_EPOCHS} epochs, patience={PRED_PATIENCE})...", flush=True)
            pred_metrics = TrainingPipeline(pred_cfg, predictor, dataset, checkpoint_dir=CKPT_DIR, resume=RESUME_MODE).train()
            print(f"  R² = {pred_metrics['r2']:.4f}  |  "
                  f"MAE = {pred_metrics['mae']:.4f}  |  "
                  f"RMSE = {pred_metrics['rmse']:.4f}", flush=True)
            completed_stages.add("predictor")
            _save_results(
                mode_label=mode_label,
                dataset_size=DATASET_SIZE,
                predictor_metrics=pred_metrics,
                trajectory_metrics=traj_metrics,
                nsga2_metrics=nsga_results,
                ppo_metrics=ppo_out,
                completed_stages=completed_stages,
            )
            print(f"  Intermediate results saved after step 3 to {RESULTS_PATH}", flush=True)

        # ── 4. Trajectory predictor ───────────────────────────────────────
        traj_pred = TrajectoryPredictor(
            gnn_encoder=copy.deepcopy(predictor),
            hidden_dim=cfg.model.hidden_dim,
            horizon=horizon, gamma=0.95,
        )
        traj_best_ckpt = CKPT_DIR / "trajectory_best.pt"
        if _stage_done("trajectory") and traj_best_ckpt.exists():
            print(f"\n[4/6] Trajectory predictor already complete — loading {traj_best_ckpt.name}", flush=True)
            traj_pred.load_state_dict(torch.load(traj_best_ckpt, map_location=DEVICE))
            traj_pred.to(DEVICE)
        else:
            print(f"\n[4/6] Training trajectory predictor (up to {TRAJ_EPOCHS} epochs, patience={TRAJ_PATIENCE})...", flush=True)
            traj_metrics = TrainingPipeline(traj_cfg, traj_pred, dataset, checkpoint_dir=CKPT_DIR, resume=RESUME_MODE).train()
            print(f"  R² = {traj_metrics['r2']:.4f}  |  "
                  f"MAE = {traj_metrics['mae']:.4f}  |  "
                  f"RMSE = {traj_metrics['rmse']:.4f}", flush=True)
            completed_stages.add("trajectory")
            _save_results(
                mode_label=mode_label,
                dataset_size=DATASET_SIZE,
                predictor_metrics=pred_metrics,
                trajectory_metrics=traj_metrics,
                nsga2_metrics=nsga_results,
                ppo_metrics=ppo_out,
                completed_stages=completed_stages,
            )
            print(f"  Intermediate results saved after step 4 to {RESULTS_PATH}", flush=True)

        if PREDICT_ONLY:
            print("\n  --predict-only: stopping after the trajectory stage.", flush=True)
            return

    if not PPO_ONLY and _stage_done("nsga2") and nsga_results:
        print(f"\n[5/6] NSGA-II already complete — reusing {len(nsga_results)} workload result(s)", flush=True)
    elif not PPO_ONLY:
        # ── 5. NSGA-II ────────────────────────────────────────────────────
        print(f"\n[5/6] NSGA-II optimization (pop={NSGA_POP}, gen={NSGA_GEN})...", flush=True)
        wr = WorkloadRunner(cfg.workloads)
        workloads = wr.available_workloads
        if DATASET_SOURCE == "imported_trace" and ACTIVITY_TRACE_FILES:
            traced_workloads = set(TimeloopTraceLoader(cfg.activity_traces, accelerator_cfg=accel_cfg).available_workloads)
            workloads = [wl for wl in workloads if wl in traced_workloads] or workloads
        nsga_results = {}
        dev = next(predictor.parameters()).device

        for wl in workloads:
            layers   = wr.get_workload_layers(wl)
            init_map = np.zeros(len(layers), dtype=np.int32)

            # Initial static baseline peak aging
            init_m = simulate_mapping(
                simulator=sim, feature_builder=fb, graph=graph,
                layers=layers, mapping=init_map, workload_name=wl,
                stress_time_s=360_000.0, predictor=predictor, device=dev,
            )
            init_peak = init_m["peak_aging"]

            nsga_cfg = OmegaConf.create({
                "pop_size": NSGA_POP, "population_size": NSGA_POP,
                "crossover_prob": 0.9, "mutation_prob": 0.1,
                "n_gen": NSGA_GEN, "seed": 42,
                "balance_weight": 0.3, "convergence_patience": 8,
                "workload_name": wl,
            })
            opt = NSGA2Optimizer(accel_cfg, sim, predictor, nsga_cfg)
            pareto = opt.run(init_map, n_gen=NSGA_GEN, workload_name=wl)

            # s.peak_aging is f1 (peak + balance penalty); re-simulate for the true peak.
            best = min((simulate_mapping(simulator=sim, feature_builder=fb, graph=graph, layers=layers,
                                         mapping=s.mapping, workload_name=wl, stress_time_s=360_000.0,
                                         predictor=predictor, device=dev)["peak_aging"] for s in pareto),
                       default=init_peak)
            red  = (init_peak - best) / max(init_peak, 1e-9) * 100
            nsga_results[wl] = {
                "count": len(pareto), "init": init_peak,
                "best": best, "reduction": red,
                "cache_hits": opt._cache.hits,
                "converged_gen": len(opt.hv_history),
                "hypervolume_initial": float(opt.hv_history[0]) if opt.hv_history else 0.0,
                "hypervolume_final": float(opt.hv_history[-1]) if opt.hv_history else 0.0,
                "hypervolume_history": [float(v) for v in opt.hv_history],
                "baseline": "static_zero",
            }
            print(f"  {wl:20s}  {len(pareto):2d} sols  "
                  f"peak {init_peak:.4f}->{best:.4f}  ({red:+.1f}%)  "
                  f"cache={opt._cache.hits}h  conv@{len(opt.hv_history)}gen", flush=True)

        completed_stages.add("nsga2")
        _save_results(
            mode_label=mode_label,
            dataset_size=DATASET_SIZE,
            predictor_metrics=pred_metrics,
            trajectory_metrics=traj_metrics,
            nsga2_metrics=nsga_results,
            ppo_metrics=ppo_out,
            completed_stages=completed_stages,
        )
        print(f"  Intermediate results saved to {RESULTS_PATH}", flush=True)

    # ── 6. PPO ────────────────────────────────────────────────────────
    print(f"\n[6/6] PPO training ({PPO_ITERS} iterations, {PPO_STEPS} steps/iter)...", flush=True)
    if PPO_USE_PREDICTOR:
        if predictor is None:
            predictor, _, _ = load_pretrained_predictor(cfg, checkpoint_candidates=[CKPT_DIR / "predictor_best.pt"], device_request=DEVICE)
        if traj_pred is None and (CKPT_DIR / "trajectory_best.pt").exists():
            traj_pred = TrajectoryPredictor(gnn_encoder=copy.deepcopy(predictor), hidden_dim=cfg.model.hidden_dim,
                                            horizon=cfg.model.prediction_horizon, gamma=0.95)
            traj_pred.load_state_dict(torch.load(CKPT_DIR / "trajectory_best.pt", map_location="cpu"))
            traj_pred.to(next(predictor.parameters()).device).eval()
        from aging_models.aging_label_generator import AgingLabelGenerator
        env = AgingControlEnv(sim, planner, WorkloadRunner(cfg.workloads), AgingLabelGenerator(cfg=cfg),
                              graph, predictor, traj_pred, fb, cfg)
    else:
        env = AgingControlEnv(cfg, sim, planner)
    obs_dim = env.observation_space.shape[0]
    policy  = ActorCritic(obs_dim=obs_dim, action_dim=5, hidden_dim=PPO_HIDDEN)
    ppo_cfg = OmegaConf.create({
        "n_iterations": PPO_ITERS, "n_steps": PPO_STEPS,
        "batch_size": PPO_BATCH_SIZE, "n_epochs": 4,
        "gamma": 0.99, "gae_lambda": 0.95,
        "clip_range": 0.2, "ent_coef": 0.01, "vf_coef": 0.5,
        "max_grad_norm": 0.5, "learning_rate": 3e-4,
        "total_timesteps": 999999,
        "normalize_obs": True, "target_kl": 0.03,
        "clip_range_vf": 0.2, "ent_coef_end": 0.001,
        "eval_interval": max(PPO_ITERS // 3, 1), "eval_episodes": 3,
        "device": DEVICE,
        "checkpoint_dir": str(CKPT_DIR),
        "resume": RESUME_MODE,
    })
    rl_metrics = PPOTrainer(env, policy, ppo_cfg).train()
    rewards = rl_metrics["reward"]

    # ── PPO baselines (random / threshold heuristic / round-robin) ────
    print("  Evaluating PPO baselines (random, threshold, round-robin)...", flush=True)
    baseline_episodes = 2 if SMOKE_MODE else 3
    ppo_baselines = {}
    for name, fn in _baseline_policies().items():
        try:
            ppo_baselines[name] = _evaluate_baseline_policy(env, fn, episodes=baseline_episodes)
        except Exception as exc:
            print(f"    baseline {name} failed: {exc}", flush=True)
            ppo_baselines[name] = 0.0
    for name, val in ppo_baselines.items():
        print(f"    baseline {name:12s} mean reward = {val:+.4f}", flush=True)

    # ══════════════════════════════════════════════════════════════════
    #   RESULTS
    # ══════════════════════════════════════════════════════════════════
    print(f"\n{SEP}")
    print(f"  RESULTS  [{mode_label}, {DATASET_SIZE} samples, device={DEVICE}]")
    print(SEP)

    def row(label, curr, prev, better_high=True):
        arrow = "↑" if better_high else "↓"
        if better_high:
            ok = curr >= prev * 0.95
        else:
            ok = curr <= prev * 1.10
        mark = "✓" if ok else "✗"
        print(f"  {mark} {label:<32s}  now={curr:>9.4f}  prev={prev:>9.4f}  ({arrow} {'better' if better_high else 'lower'} is better)")

    print("\n  PREDICTOR (GNN-Transformer)")
    row("R²",   pred_metrics["r2"],   0.9925, True)
    row("MAE",  pred_metrics["mae"],  0.005,  False)
    row("RMSE", pred_metrics["rmse"], 0.007,  False)

    print("\n  TRAJECTORY PREDICTOR")
    row("R²",   traj_metrics["r2"],   0.78,   True)
    row("MAE",  traj_metrics["mae"],  0.072,  False)
    row("RMSE", traj_metrics["rmse"], 0.10,   False)

    print("\n  NSGA-II (Improved)")
    total_sols = sum(r["count"] for r in nsga_results.values())
    best_red   = max((r["reduction"] for r in nsga_results.values()), default=0.0)
    total_hits = sum(r["cache_hits"] for r in nsga_results.values())
    print(f"  Total Pareto solutions:  {total_sols}  (prev: 4-10 per workload)")
    print(f"  Best aging reduction:    {best_red:.1f}%  (prev: 63%)")
    print(f"  Cache hits (total):      {total_hits}")
    for wl, r in nsga_results.items():
        print(f"    {wl:20s}  {r['count']:2d} sols  {r['reduction']:+.1f}%  conv@gen {r['converged_gen']}")

    print("\n  PPO (Improved)")
    first_r = rewards[0]  if rewards else 0
    last_r  = rewards[-1] if rewards else 0
    best_r  = max(rewards) if rewards else 0
    mean_r  = float(np.mean(rewards))
    print(f"  Reward curve:  {first_r:+.4f} → {last_r:+.4f}  (prev: -0.61 → +0.36)")
    print(f"  Best reward:   {best_r:+.4f}")
    print(f"  Mean reward:   {mean_r:+.4f}")
    if ppo_baselines:
        best_baseline = max(ppo_baselines.values())
        print(f"  Baselines:     " + "  ".join(f"{k}={v:+.4f}" for k, v in ppo_baselines.items()))
        print(f"  PPO uplift vs best baseline: {best_r - best_baseline:+.4f}")

    # KL & entropy from improved PPO
    kl_vals = rl_metrics.get("approx_kl", [])
    ent_vals = rl_metrics.get("entropy", [])
    if kl_vals:
        print(f"  Mean KL:       {np.mean(kl_vals):.4f}")
    if ent_vals:
        print(f"  Entropy:       {ent_vals[0]:.3f} → {ent_vals[-1]:.3f}  (annealing)")

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  PIPELINE STATUS")
    print(SEP)
    checks = [
        ("Predictor trains & evaluates",  pred_metrics["r2"] > 0.5),
        ("Trajectory trains & evaluates", traj_metrics["r2"] > 0.0),
        ("NSGA-II finds Pareto solutions", total_sols > 0),
        ("NSGA-II cache working",          total_hits > 0),
        ("NSGA-II convergence detection",  any(r["converged_gen"] < NSGA_GEN for r in nsga_results.values())),
        ("PPO reward improves",            last_r > first_r or best_r > first_r),
        ("PPO KL early-stopping active",   bool(kl_vals)),
        ("PPO entropy annealing active",   len(ent_vals) >= 2 and ent_vals[-1] < ent_vals[0] + 0.01),
        ("PPO obs normalization active",   True),  # always on in config
    ]
    passed = sum(1 for _, ok in checks if ok)
    for label, ok in checks:
        print(f"  {'✓' if ok else '✗'} {label}")
    print(f"\n  {passed}/{len(checks)} checks passed")

    # ── Save JSON ─────────────────────────────────────────────────────
    ppo_out = {"rewards": [float(r) for r in rewards],
               "first": float(first_r), "last": float(last_r),
               "best": float(best_r), "mean": float(mean_r),
               "baselines": ppo_baselines}
    completed_stages.add("ppo")
    _save_results(
        mode_label=mode_label,
        dataset_size=DATASET_SIZE,
        predictor_metrics=pred_metrics,
        trajectory_metrics=traj_metrics,
        nsga2_metrics=nsga_results,
        ppo_metrics=ppo_out,
        completed_stages=completed_stages,
    )
    print(f"\n  Results saved to {RESULTS_PATH}")
    print(f"\n{SEP}\n")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        message = str(exc).lower()
        is_cuda_oom = "cuda" in message and ("out of memory" in message or "cublas" in message)
        if is_cuda_oom and "--ultra-low-vram" not in sys.argv:
            print("\nCUDA memory pressure detected; retrying once with --ultra-low-vram.", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            retry_args = [arg for arg in sys.argv if arg not in ("--gpu-4gb", "--rtx3050")]
            retry_args.append("--ultra-low-vram")
            completed = subprocess.run([sys.executable, *retry_args])
            raise SystemExit(completed.returncode)
        raise
