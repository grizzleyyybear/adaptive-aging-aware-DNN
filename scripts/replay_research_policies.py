"""Reload saved policies and matching normalizers and reproduce held-out actions."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from graph.graph_dataset import AgingDataset
from rl.policy_network import ActorCritic
from rl.trainer import PPOTrainer
from experiments.research_control import ContextEnv,context_from_sample,make_model,evaluate_policy,learned_action
from scripts.run_research_backend import save,fingerprint


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-dir',default='outputs/final_research')
    out=ROOT/ap.parse_args().output_dir
    cfg=OmegaConf.load(out/'configs/effective.yaml');cfg.environment.reward_mode='incremental_health';cfg.reward.w_latency=.2
    torch.set_num_threads(4)
    ds=AgingDataset(root=str(ROOT/cfg.dataset.root),split='train',size=cfg.dataset.size,cfg=cfg,seed=cfg.dataset.seed)
    split=json.loads((out/'reinforcement_learning/split.json').read_text())
    contexts=[context_from_sample(ds,i) for i in split['test_samples']]
    model,_=make_model(cfg,out)
    nsga=json.loads((out/'nsga2/physics_scored_results.json').read_text())
    initial_maps={s['sample_index']:np.load(s['outcomes']['temporal_risk_nsga2']['10']['artifact'])['mapping'] for s in nsga}
    results=json.loads((out/'reinforcement_learning/policy_results.json').read_text());evidence={}
    for family,runs in results.items():
        for seed,run in runs.items():
            config=OmegaConf.create(run['configuration'])
            env=ContextEnv(cfg,contexts,model if family=='ppo_with_temporal' else None)
            policy=ActorCritic(env.observation_space.shape[0],env.action_space.n,hidden_dim=int(config.hidden_dim))
            trainer=PPOTrainer(env,policy,config)
            checkpoint=Path(run['checkpoint']);normalizer=checkpoint.with_name('rl_policy_best_obs_norm.pt')
            trainer.policy.load_state_dict(torch.load(checkpoint,map_location=trainer.device,weights_only=True))
            state=torch.load(normalizer,map_location='cpu',weights_only=False)
            trainer.obs_normalizer.mean=np.asarray(state['mean']);trainer.obs_normalizer.var=np.asarray(state['var']);trainer.obs_normalizer.count=state['count']
            assert state['exclude_indices']==trainer.obs_norm_exclude.tolist()
            assert state['clip']==trainer.obs_clip
            trainer.policy.eval()
            for field,mapping in [('evaluation',None),('integrated_nsga2_ppo',initial_maps)]:
                if not run.get(field):continue
                replay=evaluate_policy(env,contexts,learned_action(trainer),seed=2000,initial_mappings=mapping)
                errors=[]
                for got,expected in zip(replay,run[field]):
                    assert got['actions']==expected['actions']
                    assert got['mapping_path']==expected['mapping_path']
                    err=float(np.max(np.abs(np.array(got['trajectory'])-np.array(expected['trajectory']))))
                    assert err<1e-7,err
                    errors.append(err)
                evidence[f'{family}/seed_{seed}/{field}']=dict(episodes=len(replay),actions_identical=True,
                    max_trajectory_error=max(errors),checkpoint_sha256=fingerprint(checkpoint),normalizer_sha256=fingerprint(normalizer))
            print(f'Replayed policy {family} seed {seed}',flush=True)
    save(out/'integrated/policy_checkpoint_replay.json',evidence)
if __name__=='__main__':main()
