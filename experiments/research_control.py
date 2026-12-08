"""Mechanism-scored mapping and PPO experiments using the existing backends."""
from __future__ import annotations
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from aging_models.aging_label_generator import AgingLabelGenerator
from features.feature_builder import FeatureBuilder
from graph.accelerator_graph import AcceleratorGraph
from simulator.timeloop_runner import TimeloopRunner
from simulator.workload_runner import WorkloadRunner
from planning.lifetime_planner import LifetimePlanner
from optimization.nsga2_optimizer import NSGA2Optimizer
from rl.environment import AgingControlEnv
from rl.policy_network import ActorCritic
from rl.trainer import PPOTrainer
from utils.temporal_runtime import forecast_history, raw_state_from_normalized, TemporalRiskEvaluator
from experiments.static_temporal_comparison import build_static_model,build_temporal_model,set_experiment_seed
from scripts.run_research_backend import save,build_research_model


def context_from_sample(ds,index):
    d=ds[index]
    wl=ds.WORKLOAD_LIST[int(d.workload_emb.argmax())]
    wr=WorkloadRunner(ds.cfg.workloads)
    layers=wr.get_workload_layers(wl)
    return dict(sample_index=int(index),fixed_workload=wl,
        initial_state=raw_state_from_normalized(d.y_mechanisms.numpy()),
        initial_age_s=float(d.stress_time.item()),history=d.x_history.clone(),
        initial_mapping=np.rint(d.mapping[:len(layers)].numpy()*15).astype(np.int32))


class ContextEnv(AgingControlEnv):
    """Draw only training/validation contexts; explicit options select held-out cases."""
    def __init__(self,cfg,contexts,forecast=None):
        graph=AcceleratorGraph(cfg.accelerator);graph.build()
        sim=TimeloopRunner(cfg.accelerator)
        planner=LifetimePlanner(graph,cfg.planning)
        super().__init__(sim,planner,WorkloadRunner(cfg.workloads),AgingLabelGenerator(cfg=cfg),
            graph,None,None,FeatureBuilder(cfg.accelerator),cfg,forecast_model=forecast)
        self.contexts=contexts
        self.context_rng=np.random.default_rng(int(cfg.get('seed',42)))
        self.fixed_context=None
    def reset(self,seed=None,options=None):
        if options is None:
            if seed is not None:self.context_rng=np.random.default_rng(seed)
            options=self.fixed_context if self.fixed_context is not None else self.contexts[int(self.context_rng.integers(len(self.contexts)))]
        return super().reset(seed=seed,options=options)


def make_model(cfg,out):
    from models.scaled_temporal_gnn import ScaledTemporalMechanismGNN
    selected=json.loads((out/'prediction/runtime_selection.json').read_text())
    model=build_research_model(cfg,selected['family'],8).to(str(cfg.runtime.device))
    model.load_state_dict(torch.load(selected['checkpoint'],map_location=cfg.runtime.device,weights_only=True))
    model.eval()
    return model,selected


def mapping_study(cfg,ds,out,model,contexts):
    ag=AgingLabelGenerator(cfg=cfg);sim=TimeloopRunner(cfg.accelerator)
    graph=AcceleratorGraph(cfg.accelerator);graph.build()
    wr=WorkloadRunner(cfg.workloads)
    all_results=[]
    mappings={}
    for scenario,ctx in enumerate(contexts):
        start=time.perf_counter()
        wl=ctx['fixed_workload'];layers=wr.get_workload_layers(wl)
        current=ag.combine_mechanisms(ag.state_to_mechanisms(ctx['initial_state']))
        forecast=forecast_history(model,graph,[ctx['history'][:,i] for i in range(4)])
        physics=TemporalRiskEvaluator(sim,ag,layers,ctx['initial_state'],np.repeat(current[:,None],10,axis=1))
        temporal=TemporalRiskEvaluator(sim,ag,layers,ctx['initial_state'],forecast)
        static=TemporalRiskEvaluator(sim,ag,layers,ctx['initial_state'],current[:,None],horizon=1)
        rr=np.arange(len(layers),dtype=np.int32)%16
        chosen={'conventional_all_to_one':np.zeros(len(layers),dtype=np.int32),'round_robin':rr}
        searches={}
        for name,evaluator in [('static_aging_nsga2',static),('temporal_risk_nsga2',temporal),('direct_physics_nsga2',physics)]:
            ncfg=OmegaConf.merge(cfg.nsga2,{'strict_evaluation':True})
            optimizer=NSGA2Optimizer(cfg.accelerator,sim,None,ncfg,aging_generator=ag,mapping_evaluator=evaluator)
            front=optimizer.run(rr,n_gen=int(cfg.nsga2.n_gen),workload_name=wl)
            if not front:raise RuntimeError('Empty feasible NSGA-II front')
            # Same disclosed objective tie-break for each strategy; no held-out selection.
            best=min(front,key=lambda s:(s.peak_aging,s.latency,s.energy))
            chosen[name]=best.mapping.copy()
            searches[name]=dict(front=[x.to_dict() for x in front],hypervolume=optimizer.hv_history,
                n_evaluations=optimizer.n_evaluations,unique_evaluations=optimizer._cache.misses,
                candidate_calls=evaluator.calls,candidate_evaluations=list(evaluator.evaluations))
            searches[name]['objective_definitions']=dict(
                aging='terminal peak risk (or physics score) + balance_weight * terminal node variance',
                balance_weight=float(ncfg.balance_weight),latency='cycles / 1e8',energy='pJ / 1e9',
                directions='minimize all three; selected lexicographically by aging, latency, energy')
        # Match actual algorithm-evaluator budget; include the same structured seeds.
        budget=searches['temporal_risk_nsga2']['n_evaluations']
        rng=np.random.default_rng(int(cfg.nsga2.get('seed',42)))
        candidates=[rr,chosen['conventional_all_to_one'],*list(rng.integers(0,16,size=(max(budget-2,0),len(layers)),dtype=np.int32))]
        chosen['random_search_physics']=min(candidates,key=lambda x:physics(x)['peak_aging']).copy()
        for name,mapping in chosen.items():
            assert mapping.shape==(len(layers),) and np.all((mapping>=0)&(mapping<16))
        outcomes={}
        for name,mapping in chosen.items():
            outcomes[name]={}
            for horizon in [10,50]:
                evaluator=TemporalRiskEvaluator(sim,ag,layers,ctx['initial_state'],np.repeat(current[:,None],horizon,axis=1),horizon=horizon)
                metrics=evaluator(mapping)
                path=metrics.pop('physical_trajectory');raw=metrics.pop('raw_state');temp=metrics.pop('temperature_k')
                artifact=out/'nsga2'/f'scenario_{scenario}_{name}_h{horizon}.npz'
                np.savez_compressed(artifact,initial=current,trajectory=path,mapping=mapping,
                    temperature_k=temp,raw_state=raw,forecast=forecast)
                delta=path[:,-1]-current
                outcomes[name][str(horizon)]=dict(final_peak=float(path[:,-1].max()),final_mean=float(path[:,-1].mean()),
                    mean_damage_increment=float(delta.mean()),peak_damage_increment=float(path[:,-1].max()-current.max()),
                    final_aging_variance=float(path[:,-1].var()),peak_temperature_k=float(temp.max()),
                    latency_cycles=metrics['latency_cycles'],energy_pj=metrics['energy_pj'],artifact=str(artifact))
        mappings[ctx['sample_index']]={k:v.copy() for k,v in chosen.items()}
        result=dict(scenario=scenario,sample_index=ctx['sample_index'],workload=wl,
            current=current.tolist(),forecast=forecast.tolist(),searches=searches,outcomes=outcomes,
            budgets=dict(random_search=budget,nsga2={k:v['n_evaluations'] for k,v in searches.items()}),
            seconds=time.perf_counter()-start)
        result['forecast_influence']=dict(
            forecast_minus_current_final=(forecast[:,-1]-current).tolist(),
            temporal_vs_static_mapping_changed=not np.array_equal(chosen['temporal_risk_nsga2'],chosen['static_aging_nsga2']),
            temporal_vs_direct_physics_mapping_changed=not np.array_equal(chosen['temporal_risk_nsga2'],chosen['direct_physics_nsga2']),
            same_mapping_temporal_score=temporal(rr)['peak_aging'],
            same_mapping_physics_score=physics(rr)['peak_aging'])
        all_results.append(result)
        save(out/'nsga2/physics_scored_results.json',all_results)
        print(f'CONTROL mapping scenario={scenario} workload={wl} completed',flush=True)
    return mappings


def evaluate_policy(env,contexts,action_fn,seed=1000,initial_mappings=None):
    rows=[]
    for index,ctx in enumerate(contexts):
        options=dict(ctx)
        if initial_mappings is not None:options['initial_mapping']=initial_mappings[ctx['sample_index']]
        obs,_=env.reset(seed=seed+index,options=options)
        initial=env.aging_vector.copy();path=[];temperatures=[];mapping_path=[];rewards=[];lat=[];eng=[];actions=[]
        for step in range(env.max_steps):
            action=int(action_fn(env,obs,step,index))
            obs,reward,done,trunc,info=env.step(action)
            path.append(env.aging_vector.copy());temperatures.append(env._current_metrics['activity']['temperature_k'].copy())
            mapping_path.append(info['mapping']);rewards.append(reward);lat.append(info['latency_ratio']);eng.append(info['energy_ratio']);actions.append(action)
            if done or trunc:break
        path=np.stack(path,axis=1)
        rows.append(dict(sample_index=ctx['sample_index'],workload=ctx['fixed_workload'],initial=initial.tolist(),
            trajectory=path.tolist(),temperature_k=np.stack(temperatures,axis=1).tolist(),mapping_path=mapping_path,
            actions=actions,rewards=rewards,return_sum=float(sum(rewards)),
            final_peak=float(path[:,-1].max()),final_mean=float(path[:,-1].mean()),
            mean_damage_increment=float((path[:,-1]-initial).mean()),peak_damage_increment=float(path[:,-1].max()-initial.max()),
            final_aging_variance=float(path[:,-1].var()),peak_temperature_k=float(np.max(temperatures)),
            mean_latency_ratio=float(np.mean(lat)),mean_energy_ratio=float(np.mean(eng))))
    return rows


def learned_action(trainer):
    def act(env,obs,step,index):
        norm=trainer._normalize(obs,update=False)
        with torch.inference_mode():
            action,_,_=trainer.policy.act_deterministic(torch.tensor(norm,device=trainer.device).unsqueeze(0))
        return int(action.item())
    return act


def greedy_action(env,obs,step,index):
    # Uses observed aging, never future simulator ground truth.
    return 1


def run_control(cfg,ds,out):
    model,selected=make_model(cfg,out)
    split=json.loads((out/'dataset_audit/audit.json').read_text())['splits']
    all_contexts={s:[context_from_sample(ds,i) for i in ids] for s,ids in split.items()}
    train_wl=['ResNet-50','MobileNetV2','EfficientNet-B4']
    test_wl=['BERT-Base','ViT-B/16']
    train=[c for c in all_contexts['train'] if c['fixed_workload'] in train_wl]
    validation=[c for c in all_contexts['val'] if c['fixed_workload'] in train_wl]
    test=[]
    for wl in test_wl:test.extend([c for c in all_contexts['test'] if c['fixed_workload']==wl][:3])
    if not train or not validation or len(test)<2:raise ValueError('Insufficient disjoint control contexts')
    # Save the policy workload/state split before running any held-out policy.
    save(out/'reinforcement_learning/split.json',dict(training_workloads=train_wl,heldout_workloads=test_wl,
        training_samples=[x['sample_index'] for x in train],validation_samples=[x['sample_index'] for x in validation],
        test_samples=[x['sample_index'] for x in test],predictor_selection=selected['family'],
        caveat='PPO workloads are held out from PPO training; the predictor was trained on all five workload families.'))
    mapping_path=out/'nsga2/physics_scored_results.json'
    existing=json.loads(mapping_path.read_text()) if mapping_path.exists() else []
    # Reuse only complete scenarios with identical IDs and forecast arrays.
    compatible=len(existing)==len(test) and all(a['sample_index']==b['sample_index'] for a,b in zip(existing,test))
    graph=AcceleratorGraph(cfg.accelerator);graph.build()
    if compatible:
        for previous,ctx in zip(existing,test):
            fresh=forecast_history(model,graph,[ctx['history'][:,i] for i in range(4)])
            if not np.allclose(fresh,np.array(previous['forecast']),rtol=1e-6,atol=1e-7):compatible=False
    if compatible:
        mappings={row['sample_index']:{name:np.load(horizons['10']['artifact'])['mapping'].copy() for name,horizons in row['outcomes'].items()} for row in existing}
        print('CONTROL reused fingerprint-compatible complete mapping scenarios',flush=True)
    else:mappings=mapping_study(cfg,ds,out,model,test)
    rcfg=OmegaConf.create(OmegaConf.to_container(cfg,resolve=True))
    rcfg.environment.reward_mode='incremental_health'
    rcfg.reward.w_latency=.2
    results={}
    learned={}
    for forecast_name,forecast in [('ppo_without_temporal',None),('ppo_with_temporal',model)]:
        results[forecast_name]={}
        learned[forecast_name]={}
        for seed in cfg.training_seeds:
            set_experiment_seed(seed);rcfg.seed=seed
            env=ContextEnv(rcfg,train,forecast)
            env.reset(seed=seed)
            policy=ActorCritic(env.observation_space.shape[0],env.action_space.n,hidden_dim=int(cfg.ppo.hidden_dim))
            workload_offset=env.N+env.N*env.k_horizon
            pcfg=OmegaConf.merge(cfg.ppo,{'seed':seed,'checkpoint_dir':str(out/'checkpoints'/forecast_name/f'seed_{seed}'),'resume':False,
                'obs_clip':10.0,'obs_norm_exclude':list(range(workload_offset,workload_offset+env.W))})
            trainer=PPOTrainer(env,policy,pcfg)
            # Validation evaluation must use training-workload validation states.
            original_evaluate=trainer.evaluate
            def validation_evaluate(n_episodes=3):
                old=env.contexts
                env.contexts=validation
                try:return original_evaluate(n_episodes)
                finally:env.contexts=old
            trainer.evaluate=validation_evaluate
            start=time.perf_counter();logs=trainer.train();seconds=time.perf_counter()-start
            # Freeze normalizer and best validation-selected policy.
            ckpt=Path(pcfg.checkpoint_dir)/'rl_policy_best.pt'
            trainer.policy.load_state_dict(torch.load(ckpt,map_location=trainer.device,weights_only=True))
            norm=torch.load(ckpt.with_name('rl_policy_best_obs_norm.pt'),map_location='cpu',weights_only=False)
            trainer.obs_normalizer.mean=np.array(norm['mean']);trainer.obs_normalizer.var=np.array(norm['var']);trainer.obs_normalizer.count=norm['count']
            trainer.policy.eval()
            rows=evaluate_policy(env,test,learned_action(trainer),seed=2000)
            integrated=evaluate_policy(env,test,learned_action(trainer),seed=2000,
                initial_mappings={i:m['temporal_risk_nsga2'] for i,m in mappings.items()}) if forecast is not None else None
            long_cfg=OmegaConf.merge(rcfg,{'environment':{'max_episode_steps':50}})
            long_env=ContextEnv(long_cfg,train,forecast)
            long_rows=evaluate_policy(long_env,test,learned_action(trainer),seed=2000)
            results[forecast_name][str(seed)]=dict(training=logs,training_seconds=seconds,
                configuration=OmegaConf.to_container(pcfg,resolve=True),
                checkpoint=str(ckpt),evaluation=rows,long_horizon_evaluation=long_rows,integrated_nsga2_ppo=integrated)
            save(out/'reinforcement_learning/policy_results.json',results)
            learned[forecast_name][str(seed)]=trainer
            print(f'CONTROL trained {forecast_name} seed={seed}',flush=True)
    env=ContextEnv(rcfg,train,model)
    rng=np.random.default_rng(2000)
    baselines={}
    for name,fn in [('hold',lambda *args:0),('random',lambda *args:rng.integers(0,5)),
                    ('round_robin_rotate',lambda *args:2),('greedy_current_aging',greedy_action),
                    ('forecast_rebalance',lambda *args:4)]:
        baselines[name]=evaluate_policy(env,test,fn,seed=2000)
    # NSGA-II without RL: hold its selected initial mapping for the same episode.
    baselines['nsga2_without_rl']=evaluate_policy(env,test,lambda *args:0,seed=2000,
        initial_mappings={i:m['temporal_risk_nsga2'] for i,m in mappings.items()})
    save(out/'reinforcement_learning/baselines.json',baselines)
    long_env=ContextEnv(OmegaConf.merge(rcfg,{'environment':{'max_episode_steps':50}}),train,model)
    long_base={}
    for name,fn in [('hold',lambda *args:0),('random',lambda *args:rng.integers(0,5)),('round_robin_rotate',lambda *args:2),('greedy_current_aging',greedy_action)]:
        long_base[name]=evaluate_policy(long_env,test,fn,seed=2000)
    save(out/'reinforcement_learning/long_horizon_baselines.json',long_base)
    save(out/'integrated/trace.json',dict(physics='mechanism',predictor_checkpoint=selected['checkpoint'],
        forecast_usage='NSGA-II future-background-risk plus candidate physics damage; PPO history forecast in observation and action 4',
        independently_scored=True,scenarios=[dict(sample_index=c['sample_index'],workload=c['fixed_workload']) for c in test],
        limitation='Marginal random-scheduler forecasts are not conditional counterfactual mapping predictions. Policy episodes hold workload constant. The integrated policy starts from NSGA-II mapping but is not co-trained with NSGA-II.'))
