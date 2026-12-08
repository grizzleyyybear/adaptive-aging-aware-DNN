"""Scientific and integration regressions for the opt-in mechanism backend."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from graph.accelerator_graph import AcceleratorGraph
from aging_models.aging_label_generator import AgingLabelGenerator
from simulator.timeloop_runner import TimeloopRunner
from simulator.workload_runner import WorkloadRunner
from utils.temporal_runtime import TemporalRiskEvaluator,forecast_history,raw_state_from_normalized
from optimization.nsga2_optimizer import _dominated_hypervolume,NSGA2Optimizer
from scripts.compare_static_temporal import load_config


def test_help_does_not_run_training(tmp_path):
    root=Path(__file__).resolve().parents[1]
    files=[root/'eval_results.json',root/'checkpoints/predictor_best.pt']
    before=[p.read_bytes() for p in files]
    result=subprocess.run([sys.executable,str(root/'run_eval.py'),'--help'],cwd=tmp_path,capture_output=True,text=True,timeout=15)
    assert result.returncode==0 and 'usage:' in result.stdout
    assert 'Training predictor' not in result.stdout
    assert before==[p.read_bytes() for p in files]
    assert not list(tmp_path.iterdir())


def test_exact_hypervolume_counts_nonoverlapping_slices():
    points=np.array([[1.,3.],[3.,1.]])
    assert _dominated_hypervolume(points,np.array([4.,4.]))==pytest.approx(5.)
    assert _dominated_hypervolume(points[::-1],np.array([4.,4.]))==pytest.approx(5.)


def test_raw_state_round_trip_and_clipping_rejection():
    cfg=load_config();ag=AgingLabelGenerator(cfg=cfg)
    raw=np.array([[.01,.02,.03],[.1,.05,.001]])
    normalized=ag.state_to_mechanisms(raw)
    np.testing.assert_allclose(raw_state_from_normalized(normalized),raw,rtol=1e-7)
    with pytest.raises(ValueError,match='Clipped'):
        raw_state_from_normalized(np.array([[1.,.2,.3]]))


class HistoryForecaster(torch.nn.Module):
    uses_x_history=True
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.ones(1))
    def forward(self,history,edge_index,edge_attr):
        return history[:,-1,0,None,None].repeat(1,10,3)*self.weight


def test_forecast_only_uses_observed_history():
    cfg=load_config();graph=AcceleratorGraph(cfg.accelerator);graph.build()
    frames=[torch.full((28,8),float(i)/10) for i in range(4)]
    forecast=forecast_history(HistoryForecaster(),graph,frames)
    np.testing.assert_allclose(forecast,.3,rtol=1e-6)
    with pytest.raises(ValueError):forecast_history(HistoryForecaster(),graph,frames[:3])


def test_temporal_forecast_changes_existing_optimizer_objective():
    cfg=load_config();sim=TimeloopRunner(cfg.accelerator);ag=AgingLabelGenerator(cfg=cfg)
    layers=WorkloadRunner(cfg.workloads).get_workload_layers('ResNet-50')
    initial=ag.initialize_state(28)
    low=TemporalRiskEvaluator(sim,ag,layers,initial,np.zeros((28,10)))
    high=TemporalRiskEvaluator(sim,ag,layers,initial,np.ones((28,10))*.2)
    mapping=np.arange(len(layers),dtype=np.int32)%16
    a,b=low(mapping),high(mapping)
    assert b['peak_aging']-a['peak_aging']==pytest.approx(.2)
    np.testing.assert_array_equal(a['physical_trajectory'],b['physical_trajectory'])
    with pytest.raises(ValueError):low(np.full(len(layers),16))
    for fn in (low,high):
        opt=NSGA2Optimizer(cfg.accelerator,sim,None,OmegaConf.create({'pop_size':4,'strict_evaluation':True}),aging_generator=ag,mapping_evaluator=fn)
        front=opt.run(mapping,n_gen=1,workload_name='ResNet-50')
        assert front and opt.n_evaluations==4
        assert all(np.all((s.mapping>=0)&(s.mapping<16)) for s in front)


def test_mechanism_cache_changes_with_physics_parameters(tmp_path):
    from graph.graph_dataset import AgingDataset
    cfg=load_config()
    a=AgingDataset(root=str(tmp_path),split="train",size=1,cfg=cfg,seed=42)
    altered=OmegaConf.merge(cfg,{'accelerator':{'voltage_v':.9}})
    b=AgingDataset(root=str(tmp_path),split="train",size=1,cfg=altered,seed=42)
    assert a.processed_file_names!=b.processed_file_names
    assert not torch.equal(a[0].y_mechanism_trajectory,b[0].y_mechanism_trajectory)
    with pytest.raises(ValueError,match='legacy only'):
        AgingDataset(root=str(tmp_path),split="train",size=1,cfg=OmegaConf.merge(cfg,{'aging':{'stochastic_variation':True,'variation_sigma':.1}}))


def test_future_horizon_cannot_change_observed_sample(tmp_path):
    from graph.graph_dataset import AgingDataset
    cfg=load_config()
    a=AgingDataset(root=str(tmp_path),split="train",size=1,cfg=cfg,seed=42)
    b=AgingDataset(root=str(tmp_path),split="train",size=1,cfg=OmegaConf.merge(cfg,{'model':{'prediction_horizon':1}}),seed=42)
    assert torch.equal(a[0].x_history,b[0].x_history)
    assert torch.equal(a[0].y_mechanism_trajectory[:,:1],b[0].y_mechanism_trajectory)


def test_research_reward_is_cumulative_health_and_history_is_causal():
    from rl.environment import AgingControlEnv
    from planning.lifetime_planner import LifetimePlanner
    from features.feature_builder import FeatureBuilder
    cfg=OmegaConf.merge(load_config(),{'environment':{'reward_mode':'incremental_health','max_episode_steps':2}})
    graph=AcceleratorGraph(cfg.accelerator);graph.build();sim=TimeloopRunner(cfg.accelerator)
    ag=AgingLabelGenerator(cfg=cfg)
    env=AgingControlEnv(sim,LifetimePlanner(graph,cfg.planning),None,ag,graph,None,None,FeatureBuilder(cfg.accelerator),cfg,forecast_model=HistoryForecaster())
    history=torch.zeros(28,4,8)
    initial=ag.initialize_state(28)
    obs,_=env.reset(seed=42,options={'fixed_workload':'ResNet-50','initial_state':initial,'history':history})
    before=[f.clone() for f in env.feature_history]
    _,reward,_,_,_=env.step(0)
    assert reward<=0
    assert torch.equal(env.feature_history[0],before[1])
    assert torch.equal(env.feature_history[-1],env._current_metrics['node_features'])
    assert np.any(env.mechanism_state>initial)


def test_scaled_head_positive_monotonic_and_batch_independent():
    from models.scaled_temporal_gnn import ScaledTemporalMechanismGNN
    from torch_geometric.data import Batch
    cfg=OmegaConf.merge(load_config(),{'model':{'hidden_dim':16,'temporal_hidden_dim':16,'transformer_layers':1,'dropout':0.0}})
    model=ScaledTemporalMechanismGNN.from_config(cfg,8).eval()
    model.fit_target_scale(torch.tensor([.1,.05,.0001]),torch.tensor([.03,.04,.0001]))
    graph=AcceleratorGraph(cfg.accelerator);graph.build()
    torch.manual_seed(3)
    history=torch.rand(28,4,8)
    item=graph.to_pyg(history[:,-1]);item.x_history=history
    batched=Batch.from_data_list([item,item])
    with torch.no_grad():
        one=model(history,item.edge_index,item.edge_attr)
        two=model(batched.x_history,batched.edge_index,batched.edge_attr,batched.batch)
    assert torch.all(one>=0) and torch.all(one[:,1:]>=one[:,:-1])
    torch.testing.assert_close(two[:28],one,rtol=1e-4,atol=1e-6)
    torch.testing.assert_close(two[28:],one,rtol=1e-4,atol=1e-6)


def test_validation_only_training_never_reads_test(tmp_path):
    from tests.test_resume import _tiny_dataset,_TinyNodeModel,_cfg
    from models.training_pipeline import TrainingPipeline
    pipeline=TrainingPipeline(_cfg(2),_TinyNodeModel(5),_tiny_dataset(),checkpoint_dir=tmp_path,resume=False)
    original=pipeline.evaluate
    def check(split='test'):
        assert split=='val','Hyperparameter selection must not read test targets'
        return original(split)
    pipeline.evaluate=check
    pipeline.train(evaluate_test=False)
    assert pipeline.training_summary['best_epoch'] is not None


def test_ppo_restarts_rollout_observation_after_shared_env_evaluation(tmp_path):
    from gymnasium import spaces
    from rl.policy_network import ActorCritic
    from rl.trainer import PPOTrainer
    class Env:
        observation_space=spaces.Box(-np.inf,np.inf,(2,),dtype=np.float32)
        action_space=spaces.Discrete(2)
        def reset(self,seed=None,options=None):
            self.state=0
            return np.zeros(2,dtype=np.float32),{}
        def step(self,action):
            self.state+=1
            return np.full(2,self.state,dtype=np.float32),.1,False,self.state>=4,{}
    env=Env()
    cfg=OmegaConf.create({'n_iterations':2,'n_steps':2,'batch_size':2,'n_epochs':1,
        'total_timesteps':4,'eval_interval':1,'eval_episodes':1,'device':'cpu',
        'checkpoint_dir':str(tmp_path),'resume':False,'normalize_obs':False})
    trainer=PPOTrainer(env,ActorCritic(2,2,hidden_dim=8),cfg)
    original=trainer._collect_rollouts
    seen=[]
    def collect(obs):
        assert obs[0]==env.state
        seen.append(float(obs[0]))
        return original(obs)
    trainer._collect_rollouts=collect
    trainer.train()
    assert seen==[0.,0.]


def test_spatial_future_risk_can_reverse_mapping_preference():
    cfg=load_config();sim=TimeloopRunner(cfg.accelerator);ag=AgingLabelGenerator(cfg=cfg)
    layers=WorkloadRunner(cfg.workloads).get_workload_layers('ResNet-50')
    initial=ag.initialize_state(28)
    choices=[np.full(len(layers),i,dtype=np.int32) for i in [0,1]]
    preferences=[]
    for hot_node in [0,1]:
        future=np.zeros((28,10));future[hot_node]=.6
        score=TemporalRiskEvaluator(sim,ag,layers,initial,future)
        preferences.append(int(np.argmin([score(m)['peak_aging'] for m in choices])))
    assert preferences==[1,0]


def test_mechanism_driver_defaults_are_isolated_from_release():
    root=Path(__file__).resolve().parents[1]
    code="import sys; sys.argv=['run_eval.py','--physics','mechanism']; import run_eval; assert 'outputs/mechanism' in str(run_eval.CKPT_DIR); assert 'outputs/mechanism' in str(run_eval.RESULTS_PATH)"
    result=subprocess.run([sys.executable,'-c',code],cwd=root,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr


def test_node_only_history_ablation_disables_all_graph_components():
    from scripts.run_research_backend import build_research_model
    cfg=OmegaConf.merge(load_config(),{'model':{'hidden_dim':16,'temporal_hidden_dim':16,'transformer_layers':1}})
    model=build_research_model(cfg,'scaled_temporal_node_only').eval()
    assert model.spatial_encoder.components==set()
    graph=AcceleratorGraph(cfg.accelerator);graph.build()
    torch.manual_seed(4)
    history=torch.rand(28,4,8);data=graph.to_pyg(history[:,-1])
    with torch.no_grad():
        a=model(history,data.edge_index,data.edge_attr)
        b=model(history,data.edge_index[:,:0],data.edge_attr[:0])
    torch.testing.assert_close(a,b)


def test_ppo_episode_return_carries_across_rollout_boundaries(tmp_path):
    from gymnasium import spaces
    from rl.trainer import PPOTrainer
    from rl.policy_network import ActorCritic
    class Env:
        observation_space=spaces.Box(-np.inf,np.inf,(2,),dtype=np.float32)
        action_space=spaces.Discrete(2)
        def reset(self):
            self.state=0;return np.zeros(2,dtype=np.float32),{}
        def step(self,action):
            self.state+=1
            return np.full(2,self.state,dtype=np.float32),1.,False,self.state==4,{}
    env=Env();obs,_=env.reset()
    trainer=PPOTrainer(env,ActorCritic(2,2,hidden_dim=8),OmegaConf.create({
        'n_steps':2,'device':'cpu','normalize_obs':False,'resume':False,
        'checkpoint_dir':str(tmp_path)}))
    first=trainer._collect_rollouts(obs)
    assert first.episode_rewards==[]
    second=trainer._collect_rollouts(first.next_obs)
    assert second.episode_rewards==[4.]


def test_ppo_normalization_preserves_unseen_categorical_features(tmp_path):
    from gymnasium import spaces
    from rl.trainer import PPOTrainer
    from rl.policy_network import ActorCritic
    class Env:
        observation_space=spaces.Box(-np.inf,np.inf,(3,),dtype=np.float32)
    trainer=PPOTrainer(Env(),ActorCritic(3,2,hidden_dim=8),OmegaConf.create({
        'device':'cpu','resume':False,'obs_clip':10.,'obs_norm_exclude':[2]}))
    for _ in range(3):trainer._normalize(np.array([0.,0.,0.],dtype=np.float32))
    observation=trainer._normalize(np.array([1.,1.,1.],dtype=np.float32),update=False)
    assert observation[2]==1.
    assert np.max(np.abs(observation[:2]))<=10.
