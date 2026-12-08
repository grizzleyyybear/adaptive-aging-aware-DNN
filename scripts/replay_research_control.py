"""Independently replay saved control mappings with mechanism physics only.

No learned model, risk score, PPO reward, or environment transition is used in the
replay. Saved mappings drive the simulator and raw aging state directly.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from omegaconf import OmegaConf
from graph.graph_dataset import AgingDataset
from aging_models.aging_label_generator import AgingLabelGenerator
from simulator.timeloop_runner import TimeloopRunner
from simulator.workload_runner import WorkloadRunner
from utils.runtime_eval import activity_dict_from_result
from utils.temporal_runtime import raw_state_from_normalized
from scripts.run_research_backend import save


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',default='outputs/final_research')
    out=ROOT/parser.parse_args().output_dir
    cfg=OmegaConf.load(out/'configs/effective.yaml')
    ds=AgingDataset(root=str(ROOT/cfg.dataset.root),split='train',size=cfg.dataset.size,cfg=cfg,seed=cfg.dataset.seed)
    ag=AgingLabelGenerator(cfg=cfg);assert ag.physics=='mechanism'
    sim=TimeloopRunner(cfg.accelerator);wr=WorkloadRunner(cfg.workloads)
    def replay(sample_index,workload,mappings):
        state=raw_state_from_normalized(ds[sample_index].y_mechanisms.numpy())
        layers=wr.get_workload_layers(workload);path=[]
        for mapping in mappings:
            mapping=np.array(mapping,dtype=np.int32)
            assert len(mapping)==len(layers) and np.all((mapping>=0)&(mapping<16))
            activity=activity_dict_from_result(sim.run_workload(layers,mapping),cfg.accelerator)
            state=ag.step_state(state,activity,3600)
            path.append(ag.combine_mechanisms(ag.state_to_mechanisms(state)))
        return np.stack(path,axis=1)
    evidence={'physics':'mechanism','learned_predictions_used_for_replay':False,'mapping':[],'policy':[]}
    nsga=json.loads((out/'nsga2/physics_scored_results.json').read_text())
    for scenario in nsga:
        for strategy,horizons in scenario['outcomes'].items():
            for horizon,entry in horizons.items():
                arrays=np.load(entry['artifact']);actual=replay(scenario['sample_index'],scenario['workload'],[arrays['mapping']]*int(horizon))
                error=float(np.max(np.abs(actual-arrays['trajectory'])))
                assert error<1e-10,error
                evidence['mapping'].append(dict(scenario=scenario['scenario'],strategy=strategy,horizon=int(horizon),max_abs_error=error))
    results=json.loads((out/'reinforcement_learning/policy_results.json').read_text())
    def check_rows(label,rows):
        for row in rows:
            actual=replay(row['sample_index'],row['workload'],row['mapping_path'])
            error=float(np.max(np.abs(actual-np.array(row['trajectory']))))
            assert error<1e-7,error  # environment stores composite observations in float32
            evidence['policy'].append(dict(policy=label,sample_index=row['sample_index'],steps=len(row['mapping_path']),max_abs_error=error))
    for name,runs in results.items():
        for seed,run in runs.items():
            for field in ['evaluation','long_horizon_evaluation','integrated_nsga2_ppo']:
                if run.get(field):check_rows(f'{name}/seed_{seed}/{field}',run[field])
    for filename in ['baselines.json','long_horizon_baselines.json']:
        for name,rows in json.loads((out/'reinforcement_learning'/filename).read_text()).items():check_rows(filename+'/'+name,rows)
    evidence['max_mapping_error']=max(r['max_abs_error'] for r in evidence['mapping'])
    evidence['max_policy_error']=max(r['max_abs_error'] for r in evidence['policy'])
    save(out/'integrated/independent_physics_replay.json',evidence)
    print(f"Replayed {len(evidence['mapping'])} mapping outcomes and {len(evidence['policy'])} policy episodes; max errors {evidence['max_mapping_error']:.3g}, {evidence['max_policy_error']:.3g}")
if __name__=='__main__':main()
