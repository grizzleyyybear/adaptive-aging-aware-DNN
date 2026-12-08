"""Reproducible mechanism-only backend experiments; released files are read-only.

Stages can be rerun independently. Validation candidates never evaluate the test
loader; selected configurations are locked to disk before held-out inference.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader
from graph.graph_dataset import AgingDataset
from models.training_pipeline import TrainingPipeline
from experiments.static_temporal_comparison import (
    build_static_model, build_temporal_model, set_experiment_seed, json_safe, split_membership,
)
from experiments.final_temporal_validation import dataset_fingerprint
from scripts.compare_static_temporal import load_config
from evaluation.trajectory_metrics import compute_mechanism_trajectory_metrics


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False) + '\n')


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_research_model(cfg,family,features=8):
    if family not in {'static','temporal','scaled_temporal','scaled_temporal_node_only'}:
        raise ValueError(f'Unknown model family: {family}')
    if family=='static':return build_static_model(cfg,features)
    if family=='temporal':return build_temporal_model(cfg,features)
    from models.scaled_temporal_gnn import ScaledTemporalMechanismGNN
    if family=='scaled_temporal_node_only':
        cfg=OmegaConf.merge(cfg,{'model':{'components':[]}})
    return ScaledTemporalMechanismGNN.from_config(cfg,features)


def collect(pipeline, split):
    preds, targets = [], []
    pipeline.model.eval()
    with torch.inference_mode():
        for batch in getattr(pipeline, split + '_loader'):
            batch = batch.to(pipeline.device)
            preds.append(pipeline._forward_batch(batch).cpu().numpy())
            targets.append(pipeline._target_batch(batch).cpu().numpy())
    return np.concatenate(preds), np.concatenate(targets)


def physical_metrics(pred, truth, train_std, nodes=28):
    """NBTI/HCI inverse factors recover clipped raw proxies, TDDB is probability.

    Saturated labels cannot recover unbounded raw damage. Never mix the physical
    dimensions into an aggregate physical R2. Composite remains dimensionless.
    """
    from sklearn.metrics import r2_score
    def stats(p, y):
        err = p.astype(float)-y.astype(float)
        return dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))),
                    r2=float(r2_score(y.reshape(-1), p.reshape(-1))) if np.var(y) > 0 else None)
    normalized = compute_mechanism_trajectory_metrics(pred, truth)
    composite_pred = pred @ np.array([.4, .35, .25])
    composite_true = truth @ np.array([.4, .35, .25])
    out = dict(normalized=normalized, composite=stats(composite_pred, composite_true), physical={})
    for i, (name, scale, unit) in enumerate(zip(('nbti','hci','tddb'),(.2,.1,1.),
                  ('raw NBTI degradation proxy','raw HCI degradation proxy','failure probability'))):
        p, y = pred[:,:,i]*scale, truth[:,:,i]*scale
        out['physical'][name] = dict(unit=unit, **stats(p,y),
            nrmse_train_std=float(np.sqrt(np.mean((pred[:,:,i]-truth[:,:,i])**2))/max(train_std[i],1e-12)),
            final_horizon=stats(p[:,-1],y[:,-1]),
            per_horizon=[stats(p[:,h],y[:,h]) for h in range(y.shape[1])])
    error = np.abs(composite_pred-composite_true)
    threshold = np.quantile(composite_true,.9)
    out['composite'].update(final_horizon=stats(composite_pred[:,-1],composite_true[:,-1]),
        worst_absolute_error=float(error.max()), high_degradation_mae=float(error[composite_true>=threshold].mean()))
    p = composite_pred.reshape(-1,nodes,truth.shape[1])
    y = composite_true.reshape(-1,nodes,truth.shape[1])
    out['hotspot_top1_accuracy'] = float((p.argmax(axis=1)==y.argmax(axis=1)).mean())
    out['monotonic_violation_fraction'] = float((np.diff(pred,axis=1)<-1e-7).mean())
    return out


def get_data(cfg, out):
    started = time.perf_counter()
    ds = AgingDataset(root=str(ROOT / cfg.dataset.root), size=int(cfg.dataset.size),
                      split='train',cfg=cfg,seed=int(cfg.dataset.seed))
    content_hash=dataset_fingerprint(ds)
    identity_path=out/'dataset_audit/dataset_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())['fingerprint']!=content_hash:
        raise RuntimeError('Dataset content changed within an existing experiment; use a new output directory')
    save(identity_path,dict(size=len(ds), seed=int(cfg.dataset.seed),
        fingerprint=content_hash, cache=ds.processed_paths[0], physics=ds.physics,
        generation_or_load_seconds=time.perf_counter()-started))
    assert ds.physics == 'mechanism'
    return ds


def audit(cfg, ds, out):
    from torch_geometric.data import Batch
    # Splits are graph trajectories: no sliding windows are extracted from shared sequences.
    g = torch.Generator().manual_seed(int(cfg.split_seed))
    perm = torch.randperm(len(ds),generator=g).tolist()
    n, v = int(.8*len(ds)),int(.1*len(ds))
    splits = {'train':perm[:n],'val':perm[n:n+v],'test':perm[n+v:]}
    all_x = np.stack([d.x_history.numpy() for d in ds])
    all_y = np.stack([d.y_mechanism_trajectory.numpy() for d in ds])
    current = np.stack([d.y_mechanisms.numpy() for d in ds])
    hashes = [hashlib.sha256(ds[i].x_history.numpy().tobytes()+ds[i].y_mechanism_trajectory.numpy().tobytes()).hexdigest() for i in range(len(ds))]
    dup = {f'{a}_{b}':len({hashes[i] for i in splits[a]} & {hashes[i] for i in splits[b]})
           for a,b in [('train','val'),('train','test'),('val','test')]}
    assert not any(dup.values()), dup
    assert all(torch.equal(d.x,d.x_history[:,-1]) for d in ds)
    b = Batch.from_data_list([ds[0],ds[1]])
    assert torch.equal(b.x_history[:ds[0].num_nodes],ds[0].x_history)
    assert (b.batch[b.edge_index[0]] == b.batch[b.edge_index[1]]).all()
    delta = np.diff(np.concatenate([current[:,:,None,:],all_y],axis=2),axis=2)
    assert delta.min()>=-1e-7
    summary = {'physics':'mechanism','source':'physics-informed synthetic; uncalibrated',
        'history_intervals':4,'forecast_intervals':10,'interval_seconds':3600,
        'splits':splits,'grouping':'one independently simulated complete trajectory per graph',
        'cross_split_duplicates':dup,'batching_verified':True,'causality':'generation loop writes input only for steps 0..3; targets only for steps 4..13',
        'minimum_increment':float(delta.min()),'voltage_v':.8,'voltage_generalization':False,
        'feature_0_equals_feature_3':bool(np.array_equal(all_x[:,:,:,0],all_x[:,:,:,3])),
        'age_feature_clipped_fraction':float((all_x[:,:,:,7]>=1).mean()),
        'mean_weighted_mechanism_contribution':(all_y.mean(axis=(0,1,2))*np.array([.4,.35,.25])).tolist(),
        'fitted_preprocessing':'none for fixed feature transforms; new target scaling fitted on training only',
        'target_stats':{name:dict(mean=float(all_y[...,i].mean()),std=float(all_y[...,i].std()),min=float(all_y[...,i].min()),max=float(all_y[...,i].max()),saturated_fraction=float((all_y[...,i]>=1).mean())) for i,name in enumerate(('nbti','hci','tddb'))},
        'split_target_means':{s:all_y[idx].mean(axis=(0,1,2)).tolist() for s,idx in splits.items()}}
    save(out/'dataset_audit/audit.json',summary)
    np.savez_compressed(out/'dataset_audit/numerical_data.npz',history=all_x,targets=all_y,current=current,
        temperatures=np.stack([d.temperature_history_k.numpy() for d in ds]),voltage=np.full(all_x.shape[:3],.8))
    return splits


def train_family(cfg, ds, out, family, lrs, seeds, evaluate=False, existing_runs=None):
    builder = lambda c,n:build_research_model(c,family,n)
    runs = dict(existing_runs or {})
    for lr in lrs:
        for seed in seeds:
            if not evaluate and f'{lr:g}_{seed}' in runs:
                continue
            rcfg=OmegaConf.create(OmegaConf.to_container(cfg,resolve=True))
            rcfg.training.learning_rate=float(lr)
            set_experiment_seed(seed)
            model=builder(rcfg,8)
            ckpt=out/'checkpoints'/family/f'lr_{lr:g}'/f'seed_{seed}'
            p=TrainingPipeline(rcfg,model,ds,checkpoint_dir=ckpt,resume=False,split_seed=int(cfg.split_seed))
            membership=split_membership(p)
            train_y=torch.cat([ds[i].y_mechanism_trajectory for i in membership['train']],dim=0)
            mean=train_y.mean((0,1))
            std=train_y.std((0,1),unbiased=False).clamp_min(1e-8)
            if family.startswith('scaled_temporal'):
                increment=(train_y[:,1:]-train_y[:,:-1]).mean((0,1)).clamp_min(1e-10)
                model.fit_target_scale(mean,std,increment)
                p.criterion=lambda prediction,target: (((prediction-target)/model.loss_scale)**2).mean()
            print(f'TRAIN {family} lr={lr:g} seed={seed}',flush=True)
            set_experiment_seed(seed)
            validation=p.train(evaluate_test=False)
            vp,vy=collect(p,'val')
            # Same unscaled physical-index MSE for family/LR selection.
            val_mse=float(np.mean((vp-vy)**2))
            run=dict(family=family,seed=seed,learning_rate=lr,validation_mse=val_mse,
                training=p.training_summary,checkpoint=str(ckpt/f'{model.checkpoint_prefix}best.pt'),
                parameter_count=sum(x.numel() for x in model.parameters()),
                train_target_mean=mean.tolist(),train_target_std=std.tolist(),splits=membership)
            run['model_config']=OmegaConf.to_container(rcfg.model,resolve=True)
            run['active_spatial_components']=sorted(model.spatial_encoder.components)
            if evaluate:
                pred,target=collect(p,'test')
                run['metrics']=physical_metrics(pred,target,std.numpy())
                dest=out/'baseline'/f'{family}_seed_{seed}.npz'
                np.savez_compressed(dest,predictions=pred,targets=target,indices=membership['test'])
            runs[f'{lr:g}_{seed}']=run
            save(out/('baseline' if evaluate else 'prediction')/f'{family}_candidates.json',runs)
            print(f'VALIDATION {family} lr={lr:g} seed={seed} mse={val_mse:.8g}',flush=True)
            del p,model
            torch.cuda.empty_cache()
    return runs


def baseline(cfg,ds,out):
    runs={}
    for family in ['static','temporal']:
        runs[family]=train_family(cfg,ds,out,family,[float(cfg.training.learning_rate)],list(cfg.training_seeds),True)
    save(out/'baseline/temporal_baseline.json',runs)


def prediction(cfg,ds,out):
    candidates={}
    for family in ['static','temporal','scaled_temporal','scaled_temporal_node_only']:
        # The existing baseline constitutes the first LR's full training runs.
        base_path=out/'baseline'/f'{family}_candidates.json'
        old=json.loads(base_path.read_text()) if base_path.exists() else {}
        candidate_path=out/'prediction'/f'{family}_candidates.json'
        if candidate_path.exists():
            previous=json.loads(candidate_path.read_text())
            for key,run in previous.items():
                if Path(run['checkpoint']).exists():
                    old[key]=run
        remaining=[float(lr) for lr in cfg.learning_rates if not all(f'{float(lr):g}_{s}' in old for s in cfg.training_seeds)]
        candidates[family]={**old,**(train_family(cfg,ds,out,family,remaining,list(cfg.training_seeds),existing_runs=old) if remaining else {})}
    selected={}
    for family,runs in candidates.items():
        means={str(lr):np.mean([r['validation_mse'] for r in runs.values() if r['learning_rate']==float(lr)]) for lr in cfg.learning_rates}
        lr=float(min(means,key=means.get))
        selected[family]=dict(learning_rate=lr,validation_mse_by_lr=means,
                            runs={str(r['seed']):r for r in runs.values() if r['learning_rate']==lr})
    # Selection decision is persisted BEFORE selected held-out inference.
    save(out/'prediction/selection_locked.json',selected)
    from models.scaled_temporal_gnn import ScaledTemporalMechanismGNN
    final={}
    for family,item in selected.items():
        final[family]={}
        for seed,run in item['runs'].items():
            model=build_research_model(cfg,family,8)
            model.load_state_dict(torch.load(run['checkpoint'],map_location='cpu',weights_only=True))
            p=TrainingPipeline(cfg,model,ds,checkpoint_dir=None,resume=False,split_seed=int(cfg.split_seed))
            pred,target=collect(p,'test')
            metrics=physical_metrics(pred,target,np.array(run['train_target_std']))
            np.savez_compressed(out/'prediction'/f'{family}_seed_{seed}.npz',predictions=pred,targets=target,indices=run['splits']['test'])
            # Batch-one timings include forward GPU work only; warm-up, explicit synchronization.
            one=ds[run['splits']['test'][0]].to(p.device)
            def forward():
                x=one.x_history if getattr(model,'uses_x_history',False) else one.x
                return model(x,one.edge_index,one.edge_attr)
            durations=[]
            with torch.inference_mode():
                for _ in range(5):forward()
                for _ in range(20):
                    if p.device.type=='cuda':torch.cuda.synchronize()
                    start=time.perf_counter();forward()
                    if p.device.type=='cuda':torch.cuda.synchronize()
                    durations.append((time.perf_counter()-start)*1000)
            final[family][seed]=dict(metrics=metrics,inference_ms=durations,checkpoint=run['checkpoint'])
            if getattr(model,'uses_x_history',False):
                diagnostics={}
                for perturbation in ['repeated_cutoff','reversed_history']:
                    values=[]
                    with torch.inference_mode():
                        for batch in p.test_loader:
                            batch=batch.to(p.device)
                            hist=batch.x_history
                            altered=hist[:,-1:].expand_as(hist) if perturbation=='repeated_cutoff' else hist.flip(1)
                            values.append(model(altered,batch.edge_index,batch.edge_attr,batch.batch).cpu().numpy())
                    diagnostics[perturbation]=physical_metrics(np.concatenate(values),target,np.array(run['train_target_std']))
                hist_path=out/'ablation/history_sensitivity.json'
                existing=json.loads(hist_path.read_text()) if hist_path.exists() else {}
                existing.setdefault(family,{})[seed]=diagnostics
                save(hist_path,existing)
            save(out/'prediction/heldout_results.json',final)
    indices=next(iter(next(iter(selected.values()))['runs'].values()))['splits']['test']
    cutoff=np.concatenate([ds[i].y_mechanisms.numpy() for i in indices])
    truth=np.concatenate([ds[i].y_mechanism_trajectory.numpy() for i in indices])
    persistence=np.repeat(cutoff[:,None,:],truth.shape[1],axis=1)
    # Persistence has privileged cutoff state; explicitly ideal-monitor reference.
    # Extrapolation uses current interval physics + observed raw state, no future labels.
    from aging_models.aging_label_generator import AgingLabelGenerator
    from simulator.timeloop_runner import TimeloopRunner
    from simulator.workload_runner import WorkloadRunner
    from utils.runtime_eval import activity_dict_from_result
    ag=AgingLabelGenerator(cfg=cfg);sim=TimeloopRunner(cfg.accelerator);wr=WorkloadRunner(cfg.workloads)
    extrap=[]
    causal_extrap=[]
    for i in indices:
        d=ds[i]; norm=d.y_mechanisms.numpy().astype(float)
        state=np.stack([norm[:,0]*.2,norm[:,1]*.1,-np.log1p(-np.minimum(norm[:,2],1-1e-12))],axis=1)
        wl=ds.WORKLOAD_LIST[int(d.workload_emb.argmax())]
        layers=wr.get_workload_layers(wl)
        mapping=np.rint(d.mapping[:len(layers)].numpy()*15).astype(int)
        activity=activity_dict_from_result(sim.run_workload(layers,mapping),cfg.accelerator)
        seq=[]
        for _ in range(10):
            state=ag.step_state(state,activity,3600);seq.append(ag.state_to_mechanisms(state))
        extrap.append(np.stack(seq,axis=1))
        # A reference using history inputs alone. This exploits the documented
        # synthetic preconditioning model, not a future or cutoff damage label.
        history=d.x_history.numpy()
        def observed_activity(frame):
            return dict(switching_activity=frame[:,0],mac_utilization=frame[:16,1],
                sram_access_rate=frame[16:24,2],noc_traffic=frame[24:,2],
                voltage=np.full(28,float(cfg.accelerator.voltage_v)),
                temperature_k=frame[:,4]*(float(cfg.accelerator.max_temperature_k)-float(cfg.accelerator.ambient_temperature_k))+float(cfg.accelerator.ambient_temperature_k))
        initial_age=max(float(np.exp(history[0,0,7]*np.log(1_800_000.0)))-3600,0)
        state=ag.compute_raw_state(observed_activity(history[:,0]),initial_age)
        for h in range(4):state=ag.step_state(state,observed_activity(history[:,h]),3600)
        seq=[]
        for _ in range(10):
            state=ag.step_state(state,observed_activity(history[:,-1]),3600)
            seq.append(ag.state_to_mechanisms(state))
        causal_extrap.append(np.stack(seq,axis=1))
    std=np.array(next(iter(next(iter(selected.values()))['runs'].values()))['train_target_std'])
    refs={}
    for name,values in [('ideal_monitor_persistence',persistence),('constant_current_stress_physics',np.concatenate(extrap)),
                        ('causal_history_constant_stress_physics',np.concatenate(causal_extrap))]:
        refs[name]=physical_metrics(values,truth,std)
        np.savez_compressed(out/'prediction'/f'{name}.npz',predictions=values,targets=truth,indices=indices)
    save(out/'prediction/reference_baselines.json',refs)
    # Only validation determines the runtime model (including its seed).
    best_family=min(selected,key=lambda f:min(selected[f]['validation_mse_by_lr'].values()))
    best_run=min(selected[best_family]['runs'].values(),key=lambda r:r['validation_mse'])
    save(out/'prediction/runtime_selection.json',{**best_run,'family':best_family})
    return final


def replay(cfg,ds,out):
    """Reload selected checkpoints and reproduce saved held-out arrays."""
    from models.scaled_temporal_gnn import ScaledTemporalMechanismGNN
    selected=json.loads((out/'prediction/selection_locked.json').read_text())
    evidence={}
    for family,choice in selected.items():
        evidence[family]={}
        for seed,run in choice['runs'].items():
            model=build_research_model(cfg,family,8)
            model.load_state_dict(torch.load(run['checkpoint'],map_location='cpu',weights_only=True))
            p=TrainingPipeline(cfg,model,ds,resume=False,split_seed=int(cfg.split_seed))
            pred,target=collect(p,'test')
            saved=np.load(out/'prediction'/f'{family}_seed_{seed}.npz')
            np.testing.assert_array_equal(target,saved['targets'])
            np.testing.assert_array_equal(p.test_loader.dataset.indices,saved['indices'])
            np.testing.assert_allclose(pred,saved['predictions'],rtol=1e-5,atol=1e-7)
            evidence[family][seed]=dict(max_prediction_difference=float(np.max(np.abs(pred-saved['predictions']))),
                identical_targets=True,identical_test_indices=True,checkpoint_sha256=fingerprint(run['checkpoint']))
    save(out/'integrated/replay_verification.json',evidence)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['audit','baseline','prediction','control','figures','replay','all'],default='all')
    ap.add_argument('--config',default='configs/final_research.yaml')
    ap.add_argument('--output-dir',default='outputs/final_research')
    args=ap.parse_args()
    cfg=OmegaConf.merge(load_config(),OmegaConf.load(args.config))
    if cfg.accelerator.physics!='mechanism':raise ValueError('Research requires explicit mechanism physics')
    torch.set_num_threads(4)
    out=ROOT/args.output_dir
    for name in ['baseline','dataset_audit','prediction','nsga2','reinforcement_learning','integrated','ablation','checkpoints','figures','tables','logs','configs']:(out/name).mkdir(parents=True,exist_ok=True)
    effective_path=out/'configs/effective.yaml'
    if effective_path.exists() and OmegaConf.to_container(OmegaConf.load(effective_path),resolve=True)!=OmegaConf.to_container(cfg,resolve=True):
        raise RuntimeError('Configuration changed within an existing experiment; use a new output directory')
    OmegaConf.save(cfg,effective_path)
    protected=[*sorted((ROOT/'checkpoints').glob('*best.pt')),*sorted((ROOT/'checkpoints').glob('*last.pt')),ROOT/'eval_results.json',ROOT/'paper/main.tex',ROOT/'paper/main.pdf']
    current_hashes={str(p.relative_to(ROOT)):fingerprint(p) for p in protected}
    hp=out/'baseline/protected_release_hashes.json'
    if hp.exists():
        if json.loads(hp.read_text())!=current_hashes:raise RuntimeError('Protected release file changed')
    else:save(hp,current_hashes)
    manifest_path=out/'experiment_manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        hardware=dict(platform=platform.platform(),python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                      cpu_count=os.cpu_count(),torch_threads=torch.get_num_threads(),
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                      gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None),physics='mechanism',
        config=str(out/'configs/effective.yaml'),status='running',legacy_protected=True)
    manifest.setdefault('commands',[]).append(dict(argv=sys.argv,started_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))
    save(manifest_path,manifest)
    start=time.perf_counter()
    try:
        ds=get_data(cfg,out)
        if args.stage in ['audit','all']:audit(cfg,ds,out)
        if args.stage in ['baseline','all']:baseline(cfg,ds,out)
        if args.stage in ['prediction','all']:prediction(cfg,ds,out)
        if args.stage in ['control','all']:
            from experiments.research_control import run_control
            run_control(cfg,ds,out)
        if args.stage in ['figures','all']:
            from visualization.research_backend_figures import generate
            generate(out)
        if args.stage in ['replay','all']:replay(cfg,ds,out)
        manifest['status']='completed_stage'
    except Exception as exc:
        manifest['status']='failed';manifest.setdefault('failures',[]).append(dict(stage=args.stage,error=repr(exc)))
        raise
    finally:
        manifest['commands'][-1].update(seconds=time.perf_counter()-start,status=manifest['status'])
        manifest['protected_release_unchanged']=all(fingerprint(ROOT/p)==h for p,h in current_hashes.items())
        save(manifest_path,manifest)

if __name__=='__main__':main()
