# graph/graph_dataset.py — COMPLETE IMPLEMENTATION
"""
PyTorch Geometric InMemoryDataset for aging graph samples.
Compatible with torch_geometric==2.7.0
"""

from __future__ import annotations
import logging
import random
import hashlib
import json
from typing import Any, Callable, List, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from torch_geometric.data import Data, InMemoryDataset

from aging_models.aging_label_generator import physics_mode

logger = logging.getLogger(__name__)


class AgingDataset(InMemoryDataset):
    """
    Dataset of accelerator hardware graphs labeled with aging scores.

    Each Data object contains:
      x              : node features [N, 8]   float32
      edge_index     : graph edges   [2, E]   long
      edge_attr      : edge features [E, 2]   float32
      y              : aging score   [N, 1]   float32
      y_trajectory   : future aging  [N, k]   float32
      workload_emb   : one-hot       [W]      float32
      latency        : scalar        [1]      float32
      energy         : scalar        [1]      float32

    With accelerator.physics == "mechanism" each sample is instead a causal simulator
    sequence (HISTORY_LENGTH past intervals, then k future ones) and also carries:
      x_history              : past node features   [N, T, 8]  (x == x_history[:, -1])
      temperature_history_k  : past temperatures    [N, T]
      y_mechanisms           : [NBTI, HCI, TDDB]    [N, 3]
      y_mechanism_trajectory : future mechanisms    [N, k, 3]
    """

    WORKLOAD_LIST = [
        "ResNet-50", "MobileNetV2", "EfficientNet-B4", "BERT-Base", "ViT-B/16"
    ]
    FEATURE_DIM = 8
    # Schema of the mechanism-physics (temporal) samples; part of their cache name.
    FEATURE_SCHEMA_VERSION = 3
    LABEL_SCHEMA_VERSION = 8
    # Four real simulator intervals provide a compact causal context while
    # preserving the existing ten-step prediction horizon by default.
    HISTORY_LENGTH = 4
    HORIZON = 10
    SECONDS_PER_STEP = 3600.0
    DEFAULT_CFG = {
        "accelerator": {
            "physics": "legacy",
            "pe_array": [4, 4],
            "pe_array_rows": 4,
            "pe_array_cols": 4,
            "mac_clusters": 16,
            "sram_banks": 8,
            "noc_routers": 4,
            "num_layers": 10,
            "ambient_temperature_k": 318.15,
            "thermal_package_rth_k_per_w": 1.5,
            "thermal_local_rth_k_per_w": 60.0,
            "max_temperature_k": 398.15,
        },
        "workloads": [],
        "activity_traces": {
            "trace_files": [],
        },
        "dataset": {
            "source": "synthetic",
            "version": "synthetic-v1",
        },
        "aging": {
            "technology_node": "custom",
            "node_nm": 0,
            "label_model_version": "aging-v1",
            "stochastic_variation": False,
            "variation_sigma": 0.0,
            "variation_seed": 42,
            "recovery": {
                "enabled": False,
                "coefficient": 0.0,
            },
            "nbti_A": 0.005,
            "nbti_n": 0.25,
            "hci_B": 0.0001,
            "hci_m": 0.5,
            "tddb_k": 2.5,
            "tddb_beta": 10.0,
            # accelerator.physics == "mechanism" only
            "voltage_ref_v": 0.8,
            "temperature_ref_k": 373.0,
            "nbti_voltage_exp": 4.0,
            "nbti_ea_ev": 0.15,
            "hci_time_exp": 0.5,
            "hci_voltage_exp": 3.0,
            "hci_ea_ev": 0.10,
            "tddb_field_gamma": 2.5,
            "tddb_weibull_beta": 2.0,
            "tddb_eta_ref_s": 5_000_000.0,
            "tddb_field_ref": 0.8,
            "tddb_ea_ev": 0.30,
        },
        "planning": {
            "failure_threshold": 0.8,
            "nbti": 0.40,
            "hci": 0.35,
            "tddb": 0.25,
        },
        "model": {
            "prediction_horizon": 10,
        },
    }

    def __init__(
        self,
        root: str,
        split: str,          # 'train' | 'val' | 'test'
        size: int,
        cfg: Optional[DictConfig] = None,
        config: Optional[DictConfig] = None,
        transform: Optional[Callable] = None,
        seed: int = 42,
    ) -> None:
        user_cfg = cfg if cfg is not None else config
        user_cfg = user_cfg if user_cfg is not None else {}
        self._auto_generate = self._has_required_sections(user_cfg)
        self.split = split
        self.size = size
        base_cfg = OmegaConf.create(self.DEFAULT_CFG)
        if self._has_key(user_cfg, "workloads"):
            user_workloads = self._get_key(user_cfg, "workloads")
            if isinstance(user_workloads, (list, tuple)) or OmegaConf.is_list(user_workloads):
                base_cfg.workloads = []
            else:
                base_cfg.workloads = {}
        self.cfg = OmegaConf.merge(base_cfg, OmegaConf.create(user_cfg))
        self.seed = seed
        self._acc_cfg = self.cfg.accelerator
        self.physics = physics_mode(self.cfg)
        if self.physics == "mechanism":
            # Validate unsupported combinations even when a cache already exists.
            from aging_models.aging_label_generator import AgingLabelGenerator
            AgingLabelGenerator(cfg=self.cfg)
        self.horizon = int(self.cfg.model.get("prediction_horizon", self.HORIZON))
        self.dataset_source = str(self.cfg.dataset.get("source", "synthetic"))
        self.dataset_version = str(self.cfg.dataset.get("version", "synthetic-v1"))
        super().__init__(root=root, transform=transform)
        # PyG 2.7.0: load() replaces the old from_data_list pattern
        self.load(self.processed_paths[0])
        self._dynamic_samples: List[Data] = [self.get(i) for i in range(len(self))]

    @property
    def raw_file_names(self) -> List[str]:
        return []

    @property
    def processed_file_names(self) -> List[str]:
        n_mac = int(self._acc_cfg.get("mac_clusters", self._acc_cfg.get("num_mac_clusters", 64)))
        source = self._safe_cache_token(self.dataset_source)
        version = self._safe_cache_token(self.dataset_version)
        tech = self._safe_cache_token(str(self.cfg.aging.get("technology_node", "custom")))
        # Settings that change the samples but were not in the original name; appended only
        # when non-default so the released cache file name is unchanged.
        extra = ""
        # Effective PE array, resolved the way TimeloopRunner does (explicit rows/cols win over pe_array).
        pe = list(self._acc_cfg.get("pe_array", [16, 16]) or [16, 16])
        rows = int(self._acc_cfg.get("pe_array_rows", pe[0]))
        cols = int(self._acc_cfg.get("pe_array_cols", pe[1]))
        if (rows, cols) != (4, 4):  # 4x4 is what the released cache was generated with
            extra += f"_pe{rows}x{cols}"
        if self.horizon != self.HORIZON:
            extra += f"_h{self.horizon}"
        sigma = float(self.cfg.aging.get("variation_sigma", 0.0) or 0.0)
        if self.cfg.aging.get("stochastic_variation", False) and sigma > 0:
            extra += f"_var{sigma:g}"
        recovery = self.cfg.aging.get("recovery", {}) or {}
        if recovery.get("enabled", False) and float(recovery.get("coefficient", 0.0)) > 0:
            extra += f"_rec{float(recovery.get('coefficient')):g}"
        if self.seed != 42:
            extra += f"_s{self.seed}"
        if self.physics == "mechanism":
            extra += (f"_mechanism_fv{self.FEATURE_SCHEMA_VERSION}"
                      f"_labels_v{self.LABEL_SCHEMA_VERSION}_hist{self.HISTORY_LENGTH}")
            relevant = {name: OmegaConf.to_container(self.cfg.get(name, {}), resolve=True)
                        for name in ("accelerator", "aging", "planning", "workloads")}
            relevant["interval_seconds"] = self.SECONDS_PER_STEP
            digest = hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:16]
            extra += f"_cfg{digest}"
        return [f"aging_{source}_{version}_{tech}_{self.split}_{self.size}_mac{n_mac}_feat{self.FEATURE_DIM}{extra}.pt"]

    def download(self) -> None:
        return None

    def process(self) -> None:
        """
        Generate all graph samples and save as PyG dataset.
        Runs once; cached on disk afterward.
        """
        if not self._auto_generate or self.size <= 0:
            self._save_empty_dataset()
            logger.info("Initialized empty dataset cache at %s", self.processed_paths[0])
            return

        # Lazy imports to avoid circular deps
        from simulator.timeloop_runner import TimeloopRunner
        from simulator.workload_runner import WorkloadRunner
        from features.feature_builder import FeatureBuilder
        from features.timeloop_trace_loader import TimeloopTraceLoader
        from aging_models.aging_label_generator import AgingLabelGenerator
        from graph.accelerator_graph import AcceleratorGraph

        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        random.seed(self.seed)

        simulator = TimeloopRunner(self._acc_cfg)
        workload_runner = WorkloadRunner(self.cfg.workloads)
        trace_loader = TimeloopTraceLoader(self.cfg.activity_traces, accelerator_cfg=self._acc_cfg)
        feature_builder = FeatureBuilder(self._acc_cfg)
        aging_gen = AgingLabelGenerator(cfg=self.cfg)
        acc_graph = AcceleratorGraph(self._acc_cfg)
        acc_graph.build()
        num_nodes = acc_graph.get_num_nodes()
        workload_list = self._select_workload_list(workload_runner, trace_loader)
        source_id = self._source_id()
        label_meta = aging_gen.metadata()

        data_list: List[Data] = []
        logger.info(f"Generating {self.size} samples [{self.split}]...")
        if self.physics == "mechanism" and self.dataset_source == "imported_trace":
            raise ValueError("imported traces carry no temperatures; use accelerator.physics=legacy with them")

        for idx in tqdm(range(self.size), desc=f"AgingDataset[{self.split}]"):
            if self.physics == "mechanism":
                data_list.append(self._temporal_sample(
                    rng, simulator, workload_runner, feature_builder, aging_gen, acc_graph,
                    num_nodes, source_id, label_meta,
                ))
                continue

            # --- Select workload ---
            wl_name = workload_list[int(rng.integers(0, len(workload_list)))]
            wl_idx = workload_list.index(wl_name)
            layers = workload_runner.get_workload_layers(wl_name)
            n_layers = len(layers)

            # --- Random mapping ---
            mapping = rng.integers(
                0, int(self._acc_cfg.get("mac_clusters", self._acc_cfg.get("num_mac_clusters", 64))), size=n_layers
            ).astype(np.int32)

            # --- Simulate or load imported activity trace ---
            trace = trace_loader.get_trace(wl_name, rng) if self.dataset_source == "imported_trace" else None
            if trace is None:
                result = simulator.run_workload(layers, mapping)
                activity = {
                    "switching_activity": result.switching_activity,
                    "mac_utilization":    result.mac_utilization,
                    "sram_access_rate":   result.sram_access_rate,
                    "noc_traffic":        result.noc_traffic,
                }
                latency_cycles = result.total_latency_cycles
                energy_pj = result.total_energy_pj
                trace_numeric_id = -1
            else:
                activity = trace.activity_dict()
                latency_cycles = trace.total_latency_cycles
                energy_pj = trace.total_energy_pj
                trace_numeric_id = self._stable_id(trace.trace_id)

            # Vary stress time: 1 hour to 500 hours.
            stress_time = float(rng.uniform(3600, 1_800_000))

            # --- Node features [N, 8] ---
            node_features = feature_builder.build_node_features(
                activity_dict=activity,
                workload_name=wl_name,
                latency=latency_cycles,
                energy=energy_pj,
                stress_time_s=stress_time,
            )

            # --- Current aging score [N] ---
            aging_score = aging_gen.compute_aging_score(
                activity, stress_time
            )

            # --- Future trajectory [N, HORIZON] ---
            future_acts = []
            for h in range(self.horizon):
                noise = rng.normal(0, 0.01, size=activity["switching_activity"].shape)
                future_act = float(h + 1) / self.horizon
                future_acts.append({
                    "switching_activity": np.clip(
                        activity["switching_activity"] * (1.0 + future_act * 0.2) + noise,
                        0.0, 1.0
                    ).astype(np.float32),
                    "mac_utilization":    activity["mac_utilization"],
                    "sram_access_rate":   activity["sram_access_rate"],
                    "noc_traffic":        activity["noc_traffic"],
                })
            trajectory = aging_gen.generate_trajectory_labels(
                future_acts, stress_time
            )  # [HORIZON, N]

            # Transpose: [HORIZON, N] → [N, HORIZON]
            y_trajectory = torch.tensor(
                trajectory.T, dtype=torch.float32
            )  # [N, HORIZON]

            # --- Build PyG graph (edge_index must be [2, E] long) ---
            pyg_data = acc_graph.to_pyg(node_features)
            # Defensive assertion
            assert pyg_data.edge_index.shape[0] == 2, \
                f"edge_index shape error: {pyg_data.edge_index.shape}"
            assert pyg_data.edge_index.dtype == torch.long, \
                f"edge_index dtype error: {pyg_data.edge_index.dtype}"

            # --- Workload one-hot [W] ---
            wl_emb = torch.zeros(len(workload_list), dtype=torch.float32)
            wl_emb[wl_idx] = 1.0

            # --- Normalized scalars ---
            lat_norm = float(min(latency_cycles / 1e8, 1.0))
            eng_norm = float(min(energy_pj / 1e9, 1.0))

            # --- Mapping vector (capped at 64 entries) ---
            max_map_len = 64
            map_arr = mapping[:max_map_len].astype(np.float32)
            num_macs = int(self._acc_cfg.get("mac_clusters", self._acc_cfg.get("num_mac_clusters", 64)))
            map_arr = map_arr / max(num_macs - 1, 1)
            if len(map_arr) < max_map_len:
                map_arr = np.pad(map_arr, (0, max_map_len - len(map_arr)))
            mapping_tensor = torch.tensor(map_arr, dtype=torch.float32)

            data = Data(
                x=pyg_data.x,                          # [N, 8]
                edge_index=pyg_data.edge_index,        # [2, E] long
                edge_attr=pyg_data.edge_attr,          # [E, 2]
                y=torch.tensor(
                    aging_score, dtype=torch.float32
                ).unsqueeze(1),                        # [N, 1]
                y_trajectory=y_trajectory,             # [N, HORIZON]
                workload_emb=wl_emb,                   # [5]
                mapping=mapping_tensor,                # [64]
                stress_time=torch.tensor([stress_time], dtype=torch.float32),
                latency=torch.tensor([lat_norm]),      # [1]
                energy=torch.tensor([eng_norm]),       # [1]
                dataset_source_id=torch.tensor([source_id], dtype=torch.long),
                technology_node_nm=torch.tensor([label_meta["technology_node_nm"]], dtype=torch.long),
                label_model_version_id=torch.tensor([self._stable_id(label_meta["label_model_version"])], dtype=torch.long),
                sample_seed=torch.tensor([self.seed], dtype=torch.long),
                trace_id=torch.tensor([trace_numeric_id], dtype=torch.long),
                num_nodes=num_nodes,                   # explicit — required by PyG 2.7
            )
            data_list.append(data)

        # PyG 2.7.0 save API
        self.save(data_list, self.processed_paths[0])
        logger.info(
            f"Saved {len(data_list)} samples → {self.processed_paths[0]}"
        )

    def _temporal_sample(self, rng, simulator, workload_runner, feature_builder, aging_gen, acc_graph,
                         num_nodes: int, source_id: int, label_meta: dict) -> Data:
        """One causal sample under mechanism physics: HISTORY_LENGTH past simulator
        intervals (inputs) followed by `horizon` future ones (targets), with the raw
        NBTI/HCI/TDDB state carried across intervals."""
        num_macs = int(self._acc_cfg.get("mac_clusters", self._acc_cfg.get("num_mac_clusters", 64)))
        voltage_v = float(self._acc_cfg.get("voltage_v", self._acc_cfg.get("supply_voltage", 0.8)))

        # Initial age is applied once as raw preconditioning, never as a
        # delta time.  Subsequent state updates use SECONDS_PER_STEP only.
        initial_age_s = float(rng.uniform(3600, 1_800_000))
        workload_start = int(rng.integers(0, len(self.WORKLOAD_LIST)))
        state = None
        history_features: list[torch.Tensor] = []
        history_temperatures: list[np.ndarray] = []
        future_mechanisms: list[np.ndarray] = []
        future_composites: list[np.ndarray] = []
        cutoff_result = cutoff_mapping = cutoff_mechanisms = None
        cutoff_workload = ""

        # A seeded cycle through the existing workload pool guarantees
        # temporal variation without inventing a separate scheduler.
        for step in range(self.HISTORY_LENGTH + self.horizon):
            wl_idx = (workload_start + step) % len(self.WORKLOAD_LIST)
            wl_name = self.WORKLOAD_LIST[wl_idx]
            layers = workload_runner.get_workload_layers(wl_name)
            mapping = rng.integers(0, max(num_macs, 1), size=len(layers)).astype(np.int32)
            result = simulator.run_workload(layers, mapping)

            temperature_k = np.asarray(result.temperature_k, dtype=np.float32)
            if temperature_k.shape != (num_nodes,):
                raise ValueError(
                    f"simulator temperature_k must have shape ({num_nodes},), got {temperature_k.shape}"
                )
            activity = {
                "switching_activity": result.switching_activity,
                "mac_utilization": result.mac_utilization,
                "sram_access_rate": result.sram_access_rate,
                "noc_traffic": result.noc_traffic,
                "voltage": np.full(num_nodes, voltage_v, dtype=np.float32),
                "temperature_k": temperature_k,
            }

            if state is None:
                state = aging_gen.compute_raw_state(activity, initial_age_s)

            # The feature age represents the device age at this interval's
            # endpoint, matching the persistent state after this update.
            elapsed_age_s = initial_age_s + (step + 1) * self.SECONDS_PER_STEP
            node_features = feature_builder.build_node_features(
                activity_dict=activity,
                workload_name=wl_name,
                latency=result.total_latency_cycles,
                energy=result.total_energy_pj,
                stress_time_s=elapsed_age_s,
            )
            state = aging_gen.step_state(state, activity, self.SECONDS_PER_STEP)
            mechanisms = aging_gen.state_to_mechanisms(state)

            if step < self.HISTORY_LENGTH:
                history_features.append(node_features)
                history_temperatures.append(temperature_k)
                if step == self.HISTORY_LENGTH - 1:
                    cutoff_result = result
                    cutoff_mapping = mapping
                    cutoff_mechanisms = mechanisms
                    cutoff_workload = wl_name
            else:
                future_mechanisms.append(mechanisms)
                future_composites.append(aging_gen.combine_mechanisms(mechanisms))

        assert cutoff_result is not None and cutoff_mapping is not None and cutoff_mechanisms is not None
        x_history = torch.stack(history_features, dim=1)  # [N, T, 8]
        node_features = x_history[:, -1, :]
        temperature_history_k = torch.tensor(np.stack(history_temperatures, axis=1), dtype=torch.float32)
        mechanisms = cutoff_mechanisms
        aging_score = aging_gen.combine_mechanisms(mechanisms)
        y_mechanism_trajectory = torch.tensor(np.stack(future_mechanisms, axis=1), dtype=torch.float32)  # [N, H, 3]
        y_trajectory = torch.tensor(np.stack(future_composites, axis=1), dtype=torch.float32)  # [N, H]
        result, mapping, wl_name = cutoff_result, cutoff_mapping, cutoff_workload
        wl_idx = self.WORKLOAD_LIST.index(wl_name)
        stress_time = initial_age_s + self.HISTORY_LENGTH * self.SECONDS_PER_STEP

        pyg_data = acc_graph.to_pyg(node_features)
        assert pyg_data.edge_index.shape[0] == 2 and pyg_data.edge_index.dtype == torch.long

        wl_emb = torch.zeros(len(self.WORKLOAD_LIST), dtype=torch.float32)
        wl_emb[wl_idx] = 1.0
        lat_norm = float(min(result.total_latency_cycles / 1e8, 1.0))
        eng_norm = float(min(result.total_energy_pj / 1e9, 1.0))

        max_map_len = 64
        map_arr = mapping[:max_map_len].astype(np.float32) / max(num_macs - 1, 1)
        if len(map_arr) < max_map_len:
            map_arr = np.pad(map_arr, (0, max_map_len - len(map_arr)))

        return Data(
            x=pyg_data.x,                                   # [N, 8]
            x_history=x_history,                            # [N, HISTORY_LENGTH, 8]
            temperature_history_k=temperature_history_k,    # [N, HISTORY_LENGTH]
            edge_index=pyg_data.edge_index,                 # [2, E] long
            edge_attr=pyg_data.edge_attr,                   # [E, 2]
            y=torch.tensor(aging_score, dtype=torch.float32).unsqueeze(1),  # [N, 1]
            y_mechanisms=torch.tensor(mechanisms, dtype=torch.float32),     # [N, 3]
            y_trajectory=y_trajectory,                      # [N, HORIZON]
            y_mechanism_trajectory=y_mechanism_trajectory,  # [N, HORIZON, 3]
            workload_emb=wl_emb,                            # [5]
            mapping=torch.tensor(map_arr, dtype=torch.float32),  # [64]
            stress_time=torch.tensor([stress_time], dtype=torch.float32),
            latency=torch.tensor([lat_norm]),
            energy=torch.tensor([eng_norm]),
            dataset_source_id=torch.tensor([source_id], dtype=torch.long),
            technology_node_nm=torch.tensor([label_meta["technology_node_nm"]], dtype=torch.long),
            label_model_version_id=torch.tensor([self._stable_id(label_meta["label_model_version"])], dtype=torch.long),
            sample_seed=torch.tensor([self.seed], dtype=torch.long),
            trace_id=torch.tensor([-1], dtype=torch.long),
            num_nodes=num_nodes,
        )

    def add_sample(self, data: Data) -> None:
        self._dynamic_samples.append(data)

    def finalize_and_save(self) -> None:
        if self._dynamic_samples:
            self.save(self._dynamic_samples, self.processed_paths[0])
        else:
            self._save_empty_dataset()
        self.load(self.processed_paths[0])
        self._dynamic_samples = [self.get(i) for i in range(len(self))]

    @staticmethod
    def _has_required_sections(cfg: Any) -> bool:
        if cfg is None:
            return False
        if isinstance(cfg, dict):
            return "accelerator" in cfg and "workloads" in cfg
        try:
            return "accelerator" in cfg and "workloads" in cfg
        except TypeError:
            return hasattr(cfg, "accelerator") and hasattr(cfg, "workloads")

    @staticmethod
    def _has_key(cfg: Any, key: str) -> bool:
        if cfg is None:
            return False
        if isinstance(cfg, dict):
            return key in cfg
        try:
            return key in cfg
        except TypeError:
            return hasattr(cfg, key)

    @staticmethod
    def _get_key(cfg: Any, key: str) -> Any:
        if isinstance(cfg, dict):
            return cfg.get(key)
        try:
            return cfg.get(key)
        except AttributeError:
            return getattr(cfg, key, None)

    def _save_empty_dataset(self) -> None:
        torch.save((Data().to_dict(), {}, Data), self.processed_paths[0])

    def _select_workload_list(self, workload_runner: Any, trace_loader: Any) -> List[str]:
        if self.dataset_source == "imported_trace" and trace_loader.has_traces():
            traced = [name for name in trace_loader.available_workloads if workload_runner.get_workload_layers(name)]
            if traced:
                return traced
        return list(workload_runner.available_workloads or self.WORKLOAD_LIST)

    def _source_id(self) -> int:
        return 1 if self.dataset_source == "imported_trace" else 0

    @staticmethod
    def _stable_id(value: str) -> int:
        digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
        return int(digest, 16) % 2_147_483_647

    @staticmethod
    def _safe_cache_token(value: str) -> str:
        safe = "".join(ch if ch.isalnum() else "-" for ch in value.lower())
        return safe.strip("-") or "default"

# Alias for backward compatibility
AcceleratorGraphDataset = AgingDataset
