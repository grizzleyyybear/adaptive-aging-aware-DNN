import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
import wandb
import numpy as np
import logging
import time
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import spearmanr
from omegaconf import DictConfig

from evaluation.trajectory_metrics import compute_mechanism_trajectory_metrics

from utils.device import (
    configure_torch_runtime,
    dataloader_kwargs,
    describe_device,
    get_device_request,
    is_low_vram_cuda,
    resolve_device,
    use_non_blocking,
)
from utils.checkpointing import atomic_torch_save, safe_torch_load

log = logging.getLogger(__name__)

class TrainingPipeline:
    """
    Standardizes training loop for the GNN models.
    """
    def __init__(
        self,
        config: DictConfig,
        model: nn.Module,
        dataset,
        checkpoint_dir=None,
        resume: bool | None = None,
        split_seed: int | None = None,
    ):
        """split_seed=None keeps the released behaviour: split seed 42, shuffling from the
        global torch RNG, and resume from {prefix}state.pt. An explicit split_seed (the
        controlled temporal experiments) seeds both the split and the shuffle order and,
        unless resume is given, always trains from scratch so sweeps never reuse a stale run."""
        self.config = config
        self.model = model
        self.dataset = dataset
        self.resume = (split_seed is None) if resume is None else bool(resume)
        self.split_seed = 42 if split_seed is None else int(split_seed)
        self.device = resolve_device(get_device_request(self.config))
        configure_torch_runtime(self.device)
        self.non_blocking = use_non_blocking(self.device)
        self.loader_kwargs = dataloader_kwargs(self.device)
        self.model.to(self.device)
        log.info("TrainingPipeline using %s", describe_device(self.device))
        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        
        # Configure hyperparameters
        train_cfg = self.config.get('training', {})
        self.epochs = train_cfg.get('epochs', 100)
        self.batch_size = train_cfg.get('batch_size', 32)
        self.lr = train_cfg.get('learning_rate', train_cfg.get('lr', 1e-3))
        self.patience = train_cfg.get('patience', 10)
        self.weight_decay = train_cfg.get('weight_decay', 1e-4)
        if is_low_vram_cuda(self.device):
            low_vram_batch = int(train_cfg.get('low_vram_batch_size', 16))
            self.batch_size = min(int(self.batch_size), low_vram_batch)
        
        # We need a proper Train/Val/Test split since the base dataset object doesn't do it automatically
        total_len = len(dataset)
        if total_len == 0:
            raise ValueError("TrainingPipeline requires a non-empty dataset")

        if total_len == 1:
            train_len, val_len, test_len = 1, 0, 0
        elif total_len == 2:
            train_len, val_len, test_len = 1, 0, 1
        else:
            train_len = max(int(0.8 * total_len), 1)
            val_len = max(int(0.1 * total_len), 1)
            test_len = total_len - train_len - val_len
            if test_len <= 0:
                test_len = 1
                if train_len > val_len:
                    train_len -= 1
                else:
                    val_len -= 1
        
        # For simplicity in Phase 2 unless specifically requested, we use random split
        generator = torch.Generator().manual_seed(self.split_seed)
        train_set, val_set, test_set = torch.utils.data.random_split(dataset, [train_len, val_len, test_len], generator=generator)

        self._train_loader_generator = (
            None if split_seed is None else torch.Generator().manual_seed(self.split_seed)
        )
        self.train_loader = DataLoader(
            train_set,
            batch_size=self.batch_size,
            shuffle=True,
            generator=self._train_loader_generator,
            **self.loader_kwargs,
        )
        self.val_loader = DataLoader(val_set, batch_size=self.batch_size, shuffle=False, **self.loader_kwargs)
        self.test_loader = DataLoader(test_set, batch_size=self.batch_size, shuffle=False, **self.loader_kwargs)
        
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs)
        
        # Handle loss based on model type (single step vs trajectory)
        if hasattr(self.model, 'trajectory_loss'):
            self.criterion = self.model.trajectory_loss
            self.is_trajectory = True
        else:
            self.criterion = nn.MSELoss()
            self.is_trajectory = False

        # Models may declare their inputs/targets/checkpoint names (temporal models do).
        self.uses_x_history = bool(getattr(self.model, 'uses_x_history', False))
        default_target_name = 'y_trajectory' if self.is_trajectory else 'y'
        default_prefix = 'trajectory_' if self.is_trajectory else 'predictor_'
        self.target_name = getattr(self.model, 'target_name', default_target_name)
        self.checkpoint_prefix = getattr(self.model, 'checkpoint_prefix', default_prefix)
        # Kept separate from ``train()``'s return value so existing callers that
        # expect only test metrics remain compatible.
        self.training_history = []
        self.training_summary = {}

    def _forward_batch(self, batch):
        if self.uses_x_history:
            if not hasattr(batch, 'x_history'):
                raise ValueError("Temporal models require batch.x_history")
            return self.model(batch.x_history, batch.edge_index, batch.edge_attr, batch.batch)
        return self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)

    def _target_batch(self, batch):
        if not hasattr(batch, self.target_name):
            raise ValueError(f"Model target '{self.target_name}' is missing from the batch")
        return getattr(batch, self.target_name)

    def _compute_loss(self, preds, target):
        if preds.shape != target.shape:
            raise ValueError(
                "Prediction and target shapes must match exactly; "
                f"got {tuple(preds.shape)} and {tuple(target.shape)}"
            )
        return self.criterion(preds, target)

    def train(self, evaluate_test: bool = True) -> dict:
        # For trajectory: monitor R² (higher=better). For predictor: monitor loss (lower=better).
        best_val_loss = float('-inf') if self.is_trajectory else float('inf')
        best_epoch = None
        best_validation_loss = None
        patience_counter = 0
        start_epoch = 0
        stopped_early = False
        self.training_history = []

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        training_start = time.perf_counter()

        checkpoint_dir = self._checkpoint_dir if self._checkpoint_dir else Path("checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        prefix = self.checkpoint_prefix
        best_path = checkpoint_dir / f"{prefix}best.pt"
        last_path = checkpoint_dir / f"{prefix}last.pt"
        state_path = checkpoint_dir / f"{prefix}state.pt"

        # ── Resume from a previous (possibly interrupted) run ──────────────
        resume_state = safe_torch_load(state_path, map_location=self.device) if self.resume else None
        if resume_state is not None and resume_state.get("epochs") == self.epochs:
            try:
                self.model.load_state_dict(resume_state["model"])
                self.optimizer.load_state_dict(resume_state["optimizer"])
                self.scheduler.load_state_dict(resume_state["scheduler"])
                best_val_loss = resume_state.get("best_metric", best_val_loss)
                patience_counter = int(resume_state.get("patience_counter", 0))
                start_epoch = int(resume_state.get("epoch", 0))
                if resume_state.get("completed"):
                    log.info("[resume] %s already complete; loading best for eval", prefix.rstrip("_"))
                    if best_path.exists():
                        self.load_checkpoint(best_path)
                    return self.evaluate(split='test' if evaluate_test else 'val')
                log.info("[resume] %s resuming from epoch %d/%d (best=%.6f)",
                         prefix.rstrip("_"), start_epoch, self.epochs, best_val_loss)
            except Exception as exc:  # corrupt/incompatible state → start fresh
                log.warning("[resume] could not restore %s state (%s); starting fresh", prefix, exc)
                best_val_loss = float('-inf') if self.is_trajectory else float('inf')
                patience_counter = 0
                start_epoch = 0
        elif resume_state is not None:
            log.warning("[resume] epoch budget changed (%s != %s); ignoring old %s state",
                        resume_state.get("epochs"), self.epochs, prefix)

        def _save_state(epoch_done: int, completed: bool = False) -> None:
            atomic_torch_save({
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "epoch": epoch_done,
                "epochs": self.epochs,
                "best_metric": best_val_loss,
                "patience_counter": patience_counter,
                "is_trajectory": self.is_trajectory,
                "completed": completed,
            }, state_path)

        for epoch in range(start_epoch, self.epochs):
            # Training Phase
            self.model.train()
            train_loss = 0.0
            learning_rate = float(self.optimizer.param_groups[0]['lr'])

            for batch in self.train_loader:
                batch = batch.to(self.device, non_blocking=self.non_blocking)
                self.optimizer.zero_grad()

                preds = self._forward_batch(batch)
                target = self._target_batch(batch)
                loss = self._compute_loss(preds, target)

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                train_loss += loss.item() * batch.num_graphs

            train_loss /= max(len(self.train_loader.dataset), 1)
            self.scheduler.step()

            # Validation Phase
            val_metrics = self.evaluate(split='val')
            val_loss = val_metrics['loss']
            self.training_history.append({
                'epoch': epoch + 1,
                'train_loss': float(train_loss),
                'val_loss': float(val_loss),
                'val_mae': float(val_metrics['mae']),
                'val_rmse': float(val_metrics['rmse']),
                'val_r2': float(val_metrics['r2']),
                'learning_rate': learning_rate,
            })

            if wandb.run is not None:
                try:
                    wandb.log({
                        f"train/{prefix}loss": train_loss,
                        f"val/{prefix}loss": val_loss,
                        f"val/{prefix}mae": val_metrics['mae'],
                        f"val/{prefix}r2": val_metrics['r2'],
                        "epoch": epoch
                    })
                except Exception as e:
                    log.warning(f"W&B logging failed: {e}")

        # Early Stopping and model saving — monitor R² for trajectory, loss for predictor
            monitor_r2 = self.is_trajectory
            if monitor_r2:
                metric_val = val_metrics['r2']
                improved = metric_val > best_val_loss  # best_val_loss reused as best_r2
            else:
                metric_val = val_loss
                improved = metric_val < best_val_loss

            if improved:
                best_val_loss = float(metric_val)
                best_epoch = epoch + 1
                best_validation_loss = float(val_loss)
                patience_counter = 0
                atomic_torch_save(self.model.state_dict(), best_path)
            else:
                patience_counter += 1

            # Persist full training state every epoch so an interrupted job
            # (crash, preemption, walltime kill) resumes from here.
            atomic_torch_save(self.model.state_dict(), last_path)
            _save_state(epoch_done=epoch + 1, completed=False)

            if patience_counter >= self.patience:
                print(f"Early stopping at epoch {epoch}")
                stopped_early = True
                break

        # Mark training complete so a re-run skips straight to evaluation.
        _save_state(epoch_done=self.epochs, completed=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        training_seconds = time.perf_counter() - training_start
        peak_cuda_memory_bytes = (
            int(torch.cuda.max_memory_allocated(self.device)) if self.device.type == "cuda" else None
        )

        # Load best for final test eval
        if best_path.exists():
            self.load_checkpoint(best_path)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        evaluation_start = time.perf_counter()
        test_metrics = self.evaluate(split='test' if evaluate_test else 'val')
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        evaluation_seconds = time.perf_counter() - evaluation_start

        # best_epoch/history cover this process only; a resumed run reports the epochs it ran.
        self.training_summary = {
            'epochs_requested': int(self.epochs),
            'epochs_completed': len(self.training_history),
            'resumed_from_epoch': int(start_epoch),
            'best_epoch': best_epoch,
            'best_val_loss': best_validation_loss,
            'best_monitor_name': 'r2' if self.is_trajectory else 'loss',
            'best_monitor_value': best_val_loss if best_epoch is not None else None,
            'stopped_early': stopped_early,
            'training_seconds': float(training_seconds),
            'evaluation_seconds': float(evaluation_seconds),
            'evaluation_split': 'test' if evaluate_test else 'val',
            'peak_cuda_memory_bytes': peak_cuda_memory_bytes,
            'peak_cuda_memory_mb': (
                float(peak_cuda_memory_bytes / (1024 ** 2)) if peak_cuda_memory_bytes is not None else None
            ),
            'history': list(self.training_history),
        }

        return test_metrics
        
    def evaluate(self, split: str = 'test') -> dict:
        self.model.eval()
        loader = self.val_loader if split == 'val' else self.test_loader
        
        total_loss = 0.0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device, non_blocking=self.non_blocking)
                preds = self._forward_batch(batch)
                target = self._target_batch(batch)

                loss = self._compute_loss(preds, target)
                total_loss += loss.item() * batch.num_graphs
                
                all_preds.append(preds.cpu().numpy())
                all_targets.append(target.cpu().numpy())
                
        if len(loader.dataset) == 0 or not all_preds:
            return {
                'loss': 0.0,
                'mae': 0.0,
                'rmse': 0.0,
                'r2': 0.0
            }

        avg_loss = total_loss / max(len(loader.dataset), 1)
        
        preds_np = np.concatenate(all_preds, axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        
        if preds_np.ndim == 3 and targets_np.ndim == 3:
            # [nodes, horizon, mechanisms] targets of the temporal models
            trajectory_metrics = compute_mechanism_trajectory_metrics(preds_np, targets_np)
            aggregate = trajectory_metrics['aggregate']
            metrics = {
                'loss': avg_loss,
                'mae': float(aggregate['mae']),
                'rmse': float(aggregate['rmse']),
                'r2': float(aggregate['r2']),
                'trajectory_metrics': trajectory_metrics,
            }
            return metrics

        mae = mean_absolute_error(targets_np, preds_np)
        rmse = np.sqrt(mean_squared_error(targets_np, preds_np))
        r2 = r2_score(targets_np, preds_np)

        metrics = {
            'loss': avg_loss,
            'mae': float(mae),
            'rmse': float(rmse),
            'r2': float(r2)
        }
        metrics.update(self._extended_metrics(preds_np, targets_np))
        return metrics

    def _extended_metrics(self, preds_np: np.ndarray, targets_np: np.ndarray) -> dict:
        """Reviewer-facing metrics: rank correlation, baselines, and per-step errors."""
        extra: dict = {}
        pred_flat = preds_np.reshape(-1).astype(np.float64)
        target_flat = targets_np.reshape(-1).astype(np.float64)

        if pred_flat.size >= 2 and np.std(pred_flat) > 1e-12 and np.std(target_flat) > 1e-12:
            rho, _ = spearmanr(pred_flat, target_flat)
            extra['spearman'] = float(rho) if np.isfinite(rho) else 0.0
        else:
            extra['spearman'] = 0.0

        # Mean-predictor baseline: predict the per-column mean of the targets.
        mean_pred = np.broadcast_to(targets_np.mean(axis=0, keepdims=True), targets_np.shape)
        extra['baseline_mean_mae'] = float(mean_absolute_error(targets_np, mean_pred))
        extra['baseline_mean_rmse'] = float(np.sqrt(mean_squared_error(targets_np, mean_pred)))
        model_rmse = float(np.sqrt(mean_squared_error(targets_np, preds_np)))
        extra['skill_vs_mean'] = float(1.0 - model_rmse / extra['baseline_mean_rmse']) if extra['baseline_mean_rmse'] > 1e-12 else 0.0

        if self.is_trajectory and preds_np.ndim == 2 and preds_np.shape[1] > 1:
            horizon = preds_np.shape[1]
            per_step_mae, per_step_rmse, per_step_r2 = [], [], []
            for step in range(horizon):
                p = preds_np[:, step]
                t = targets_np[:, step]
                per_step_mae.append(float(mean_absolute_error(t, p)))
                per_step_rmse.append(float(np.sqrt(mean_squared_error(t, p))))
                per_step_r2.append(float(r2_score(t, p)) if np.std(t) > 1e-12 else 0.0)
            extra['per_step_mae'] = per_step_mae
            extra['per_step_rmse'] = per_step_rmse
            extra['per_step_r2'] = per_step_r2
            # Persistence baseline: predict step 0 target for the whole horizon.
            persistence = np.broadcast_to(targets_np[:, :1], targets_np.shape)
            extra['baseline_persistence_mae'] = float(mean_absolute_error(targets_np, persistence))
            extra['baseline_persistence_rmse'] = float(np.sqrt(mean_squared_error(targets_np, persistence)))
        return extra
        
    def load_checkpoint(self, path: Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location=self.device))
