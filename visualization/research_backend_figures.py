"""Publication figures drawn only from saved mechanism experiment arrays/logs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.run_research_backend import save

DISPLAY={
    'static':'Static GNN', 'temporal':'Temporal GNN', 'scaled_temporal':'Scaled temporal GNN',
    'scaled_temporal_node_only':'Node-only GRU',
    'conventional_all_to_one':'All to one', 'round_robin':'Round robin',
    'random_search_physics':'Physics random search', 'static_aging_nsga2':'Static NSGA-II',
    'temporal_risk_nsga2':'Temporal risk NSGA-II', 'direct_physics_nsga2':'Physics NSGA-II',
    'hold':'Hold', 'random':'Random', 'round_robin_rotate':'Rotate',
    'greedy_current_aging':'Greedy aging', 'forecast_rebalance':'Forecast rebalance',
    'nsga2_without_rl':'NSGA-II only', 'ppo_without_temporal':'PPO, no forecast',
    'ppo_with_temporal':'PPO + forecast', 'integrated_nsga2_ppo':'NSGA-II + PPO',
}

def display(name):
    return DISPLAY.get(name,name.replace('_',' '))


def generate(out):
    out=Path(out)
    dest=out/'figures/mechanism';dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.figsize':(6.6,4.1),'savefig.bbox':'tight','pdf.fonttype':42})
    manifest=[]
    # Common age scales across NSGA-II and PPO views of the same initial chip.
    comparable=[]
    color_sources=[]
    for path in sorted((out/'nsga2').glob('scenario_0_*_h10.npz')):
        arrays=np.load(path)
        comparable.extend([arrays['initial'][:16],arrays['trajectory'][:16,-1]])
        color_sources.append(str(path))
    policy_path=out/'reinforcement_learning/policy_results.json'
    if policy_path.exists():
        policies=json.loads(policy_path.read_text())
        for family,seeds in policies.items():
            for run in seeds.values():
                for field in ['evaluation','integrated_nsga2_ppo']:
                    if run.get(field):
                        example=run[field][0]
                        comparable.extend([np.array(example['initial'])[:16],np.array(example['trajectory'])[:16,-1]])
        color_sources.append(str(policy_path))
    common_bounds=(min(a.min() for a in comparable),max(a.max() for a in comparable)) if comparable else None
    save(dest/'render_parameters.json',dict(common_aging_heatmap_bounds=common_bounds,sources=color_sources))
    def finish(name,fig,sources):
        for ext in ['png','pdf']:fig.savefig(dest/f'{name}.{ext}',dpi=300)
        plt.close(fig)
        manifest.append(dict(name=name,sources=[str(x) for x in sources],png=str(dest/f'{name}.png'),pdf=str(dest/f'{name}.pdf')))
    from omegaconf import OmegaConf
    from graph.accelerator_graph import AcceleratorGraph
    import networkx as nx
    cfg=OmegaConf.load(out/'configs/effective.yaml')
    graph=AcceleratorGraph(cfg.accelerator);graph.build()
    edges=pd.DataFrame(list(graph.graph.edges()),columns=['source','target'])
    edges.to_csv(out/'dataset_audit/graph_edges.csv',index=False)
    pos={i:(i%4,-(i//4)) for i in range(16)}
    pos.update({16+i:(i%4,-5-i//4) for i in range(8)})
    pos.update({24+i:(i,-8) for i in range(4)})
    fig,ax=plt.subplots(figsize=(6,7))
    nx.draw_networkx(graph.graph,pos=pos,ax=ax,node_size=180,font_size=6,
        node_color=['#5285b5']*16+['#d7a84a']*8+['#b85762']*4,arrowsize=5,width=.4)
    ax.set_title('Actual component graph: 16 MACs, 8 SRAMs, 4 routers\nSchematic positions; PE-array MAC order shown above')
    finish('00_component_topology',fig,[out/'dataset_audit/graph_edges.csv',out/'configs/effective.yaml'])
    dataset_path=out/'dataset_audit/numerical_data.npz'
    d=np.load(dataset_path);x=d['history'];y=d['targets'];temp=d['temperatures']
    labels=['NBTI','HCI','TDDB']
    fig,axs=plt.subplots(1,3,figsize=(9,2.7))
    for i,ax in enumerate(axs):ax.hist(y[...,i].ravel(),bins=60);ax.set(xlabel=f'{labels[i]} normalized score',ylabel='Node-horizons')
    finish('01_mechanism_distributions',fig,[dataset_path])
    fig,axs=plt.subplots(2,2,figsize=(8,6))
    for ax,values,label in zip(axs.ravel(),[y@np.array([.4,.35,.25]),temp,d['voltage'],x[...,0]],['Composite aging index','Temperature (K)','Voltage (V), constant','Switching activity']):
        ax.hist(values.ravel(),bins=50);ax.set(xlabel=label,ylabel='Count')
    finish('02_physical_distributions',fig,[dataset_path])
    # Only model-visible features at cutoff and separately identified future labels.
    feats=np.concatenate([x[:,:,-1,:].reshape(-1,8),y[:,:,-1,:].reshape(-1,3)],axis=1)
    names=['Activity','Compute util','Memory/latency','Duty duplicate','Temperature','Node type','Workload type','Log age','Future NBTI','Future HCI','Future TDDB']
    corr=pd.DataFrame(feats,columns=names).corr()
    corr.to_csv(out/'dataset_audit/correlations.csv')
    fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r')
    ax.set_xticks(range(11),names,rotation=65,ha='right');ax.set_yticks(range(11),names);fig.colorbar(im,ax=ax,label='Pearson correlation')
    finish('03_feature_target_correlations',fig,[out/'dataset_audit/correlations.csv'])
    fig,axs=plt.subplots(1,3,figsize=(9,2.7))
    for ax,j in zip(axs,[0,4,7]):
        ax.scatter(feats[:,j],feats[:,8],s=2,alpha=.2,rasterized=True);ax.set(xlabel=names[j],ylabel='Final NBTI score')
    finish('04_feature_target_relationships',fig,[dataset_path])
    fig,axs=plt.subplots(1,3,figsize=(9,2.8))
    for i,ax in enumerate(axs):
        for node in [0,8,16,24]:ax.plot(range(1,11),y[0,node,:,i],label=f'Node {node}')
        ax.set(xlabel='Forecast interval (1 h)',ylabel=labels[i]+' score')
    axs[0].legend(fontsize=7)
    finish('05_dataset_trajectories',fig,[dataset_path])
    result_path=out/'prediction/heldout_results.json'
    if result_path.exists():
        results=json.loads(result_path.read_text())
        selection=json.loads((out/'prediction/selection_locked.json').read_text())
        sources=[result_path,out/'prediction/selection_locked.json']
        # Export a numerical comparison table, including every training seed.
        rows=[]
        for family,seeds in results.items():
            for seed,r in seeds.items():
                for mechanism in ['nbti','hci','tddb']:
                    rows.append(dict(model=family,seed=seed,mechanism=mechanism,**{k:v for k,v in r['metrics']['physical'][mechanism].items() if isinstance(v,(float,int))}))
        pd.DataFrame(rows).to_csv(out/'tables/prediction_physical.csv',index=False)
        fig,axs=plt.subplots(1,3,figsize=(10,3))
        families=list(results)
        for ax,metric in zip(axs,['mae','rmse','r2']):
            vals=[[r['metrics']['composite'][metric] for r in results[f].values()] for f in families]
            ax.bar(range(len(vals)),[np.mean(v) for v in vals],yerr=[np.std(v,ddof=1) for v in vals],capsize=3)
            ax.set_xticks(range(len(vals)),[display(f) for f in families],rotation=25,ha='right');ax.set_ylabel('Composite '+metric.upper())
        finish('06_model_comparison',fig,sources)
        fig,axs=plt.subplots(1,len(families),figsize=(10,3))
        for family,ax in zip(families,axs):
            # Seed 42 is a prespecified display example, never a test-based selection.
            run=selection[family]['runs']['42']
            hist=run['training']['history']
            for key in ['train_loss','val_loss']:
                ax.plot([r['epoch'] for r in hist],[r[key] for r in hist],label=key)
            ax.set(xlabel='Epoch',ylabel='Train-SD-scaled MSE' if family.startswith('scaled_temporal') else 'Normalized-target MSE',title=display(family))
            ax.set_yscale('log');ax.legend(fontsize=7)
        finish('07_training_curves',fig,sources)
        for family in families:
            npz=out/'prediction'/f'{family}_seed_42.npz';data=np.load(npz)
            pred,truth=data['predictions'],data['targets']
            fig,axs=plt.subplots(1,3,figsize=(9,2.8))
            for i,ax in enumerate(axs):
                a,b=truth[:,:,i].ravel(),pred[:,:,i].ravel();idx=np.arange(0,len(a),max(1,len(a)//5000))
                ax.scatter(a[idx],b[idx],s=2,alpha=.3,rasterized=True)
                hi=max(a.max(),b.max());ax.plot([0,hi],[0,hi],c='black',lw=.7)
                ax.set(xlabel=f'Actual {labels[i]}',ylabel='Predicted')
            finish(f'08_scatter_{family}',fig,[npz])
            fig,axs=plt.subplots(1,3,figsize=(9,2.8))
            for i,ax in enumerate(axs):
                ax.hist((pred[:,:,i]-truth[:,:,i]).ravel(),bins=60);ax.set(xlabel=f'{labels[i]} residual',ylabel='Count')
            finish(f'09_residuals_{family}',fig,[npz])
        fig,axs=plt.subplots(1,3,figsize=(9,2.8))
        for family in families:
            vals=np.array([r['metrics']['normalized']['rmse_by_horizon_mechanism'] for r in results[family].values()])
            for i,ax in enumerate(axs):
                means=vals[:,:,i].mean(0);sd=vals[:,:,i].std(0,ddof=1)
                ax.plot(range(1,11),means,label=family);ax.fill_between(range(1,11),means-sd,means+sd,alpha=.15)
                ax.set(xlabel='Horizon (hours)',ylabel=labels[i]+' normalized RMSE')
        axs[0].legend(fontsize=6)
        finish('10_horizon_errors',fig,sources)
        for i,label in enumerate(labels):
            fig,axs=plt.subplots(1,3,figsize=(9,2.8))
            for ax,node in zip(axs,[0,16,24]):
                for family in families:
                    data=np.load(out/'prediction'/f'{family}_seed_42.npz')
                    ax.plot(range(1,11),data['predictions'][node,:,i],label=family)
                ax.plot(range(1,11),data['targets'][node,:,i],color='black',ls='--',label='Actual')
                ax.set(xlabel='Horizon (hours)',ylabel=label+' normalized score',title=f'Node {node}, first test graph')
            axs[0].legend(fontsize=6)
            finish(f'11_trajectory_{label.lower()}',fig,[out/'prediction'/f'{f}_seed_42.npz' for f in families])
        fig,ax=plt.subplots()
        values=[[r['metrics']['composite']['mae'] for r in results[f].values()] for f in families]
        ax.boxplot(values,tick_labels=families)
        for i,v in enumerate(values):ax.scatter(np.full(len(v),i+1),v,s=15)
        ax.set(ylabel='Held-out composite MAE');ax.tick_params(axis='x',labelrotation=20)
        finish('12_multiseed_distribution',fig,sources)
        fig,ax=plt.subplots()
        v=[[np.median(r['inference_ms']) for r in results[f].values()] for f in families]
        ax.bar(families,[np.mean(z) for z in v],yerr=[np.std(z,ddof=1) for z in v],capsize=3)
        ax.set(ylabel='Batch-one CUDA forward latency (ms)');ax.tick_params(axis='x',labelrotation=20)
        finish('13_inference_latency',fig,sources)
        history_path=out/'ablation/history_sensitivity.json'
        if history_path.exists():
            sensitivity=json.loads(history_path.read_text())
            fig,ax=plt.subplots()
            categories=['observed_history','repeated_cutoff','reversed_history']
            for family,runs in sensitivity.items():
                values=[]
                for category in categories:
                    values.append([results[family][seed]['metrics']['composite']['mae'] if category=='observed_history' else r[category]['composite']['mae'] for seed,r in runs.items()])
                ax.errorbar(range(3),[np.mean(v) for v in values],yerr=[np.std(v,ddof=1) for v in values],marker='o',capsize=3,label=family)
            ax.set_xticks(range(3),categories);ax.set(ylabel='Held-out composite MAE');ax.legend(fontsize=7)
            finish('25_history_ablation',fig,[history_path,result_path])
    nsga_path=out/'nsga2/physics_scored_results.json'
    if nsga_path.exists():
        nsga=json.loads(nsga_path.read_text());example=nsga[0]
        fig,axs=plt.subplots(1,3,figsize=(9,3))
        for name,s in example['searches'].items():
            F=np.array([[z['peak_aging'],z['latency'],z['energy']] for z in s['front']])
            axs[0].scatter(F[:,0],F[:,1],s=10,label=name)
            axs[1].plot(range(1,len(s['hypervolume'])+1),s['hypervolume'],label=name)
            axs[2].scatter(F[:,0],F[:,2],s=10)
        axs[0].set(xlabel='Objective (risk proxy or physics)',ylabel='Normalized latency');axs[1].set(xlabel='Generation',ylabel='Exact hypervolume');axs[2].set(xlabel='Objective',ylabel='Normalized energy')
        axs[0].legend(fontsize=5)
        finish('14_nsga2_front_and_convergence',fig,[nsga_path])
        names=list(example['outcomes'])
        rows=[]
        for scenario in nsga:
            for strategy,horizons in scenario['outcomes'].items():
                for horizon,values in horizons.items():rows.append(dict(scenario=scenario['scenario'],strategy=strategy,horizon=int(horizon),**values))
        frame=pd.DataFrame(rows);frame.to_csv(out/'tables/mapping_physics.csv',index=False)
        fig,axs=plt.subplots(1,2,figsize=(10,3.5))
        for horizon,ax in zip([10,50],axs):
            vals=[frame[(frame.strategy==name)&(frame.horizon==horizon)].mean_damage_increment.to_numpy() for name in names]
            ax.bar(range(len(names)),[z.mean() for z in vals],yerr=[z.std(ddof=1) for z in vals],capsize=2)
            ax.set_xticks(range(len(names)),[display(n) for n in names],rotation=50,ha='right');ax.set(ylabel='Mean damage increment',title=f'{horizon} hours')
        finish('15_mapping_strategy_comparison',fig,[out/'tables/mapping_physics.csv'])
        # Shared scales for true 4x4 PE arrays, one MAC cluster per PE in this config.
        selected=['conventional_all_to_one','round_robin','static_aging_nsga2','temporal_risk_nsga2','direct_physics_nsga2']
        arrays=[];temps=[];sources=[]
        initial=np.array(example['current'])[:16].reshape(4,4)
        arrays.append(initial)
        for name in selected:
            source=Path(example['outcomes'][name]['10']['artifact']);data=np.load(source)
            arrays.append(data['trajectory'][:16,-1].reshape(4,4));temps.append(data['temperature_k'][:16].reshape(4,4));sources.append(source)
        lo,hi=common_bounds if common_bounds is not None else (min(a.min() for a in arrays),max(a.max() for a in arrays))
        fig,axs=plt.subplots(2,3,figsize=(10,6))
        for ax,a,label in zip(axs.ravel(),arrays,['Initial']+selected):
            im=ax.imshow(a,vmin=lo,vmax=hi,cmap='magma');ax.set(title=display(label),xlabel='PE column',ylabel='PE row');ax.set_xticks(range(4));ax.set_yticks(range(4))
        fig.colorbar(im,ax=axs.ravel().tolist(),label='Composite aging index',shrink=.8)
        finish('16_initial_final_nsga2_pe_heatmaps',fig,sources+[dest/'render_parameters.json'])
        fig,axs=plt.subplots(1,5,figsize=(12,3))
        for ax,a,label in zip(axs,temps,selected):
            im=ax.imshow(a,vmin=min(z.min() for z in temps),vmax=max(z.max() for z in temps),cmap='inferno');ax.set(title=display(label),xlabel='PE column',ylabel='PE row')
        fig.colorbar(im,ax=axs.tolist(),label='Temperature (K)',shrink=.7)
        finish('17_mapping_temperature_heatmaps',fig,sources)
        fig,ax=plt.subplots()
        for name in names:
            source=Path(example['outcomes'][name]['50']['artifact']);data=np.load(source)
            ax.plot(range(1,51),data['trajectory'].mean(0)-data['initial'].mean(),label=name)
        ax.set(xlabel='Hours',ylabel='Mean cumulative damage increment');ax.legend(fontsize=6)
        finish('18_long_term_mapping_damage',fig,[example['outcomes'][n]['50']['artifact'] for n in names])
        fig,ax=plt.subplots()
        for name in names:
            vals=[]
            for scenario in nsga:
                ref=scenario['outcomes']['conventional_all_to_one']['10']['final_peak']
                vals.append(100*(ref-scenario['outcomes'][name]['10']['final_peak'])/ref if ref>0 else np.nan)
            ax.scatter(np.full(len(vals),names.index(name)),vals,s=18)
        ax.set_xticks(range(len(names)),[display(n) for n in names],rotation=45,ha='right');ax.set(ylabel='Final peak reduction vs all-to-one (%)')
        finish('19_peak_increment_reduction',fig,[nsga_path])
    ppo_path=out/'reinforcement_learning/policy_results.json'
    if ppo_path.exists():
        ppo=json.loads(ppo_path.read_text());bases=json.loads((out/'reinforcement_learning/baselines.json').read_text())
        fig,axs=plt.subplots(1,3,figsize=(10,3))
        for family,seeds in ppo.items():
            for seed,r in seeds.items():
                for ax,key in zip(axs,['reward','value_loss','entropy']):
                    ax.plot((np.arange(len(r['training'][key]))+1)*64,r['training'][key],alpha=.65,label=f'{family} s{seed}')
                    ax.set(xlabel='Environment steps',ylabel=key)
        axs[0].legend(fontsize=5)
        finish('20_ppo_learning_curves',fig,[ppo_path])
        rows=[]
        for name,vals in bases.items():
            for r in vals:rows.append(dict(strategy=name,seed='fixed',**{k:v for k,v in r.items() if isinstance(v,(float,int,str))}))
        for family,seeds in ppo.items():
            for seed,run in seeds.items():
                for r in run['evaluation']:rows.append(dict(strategy=family,seed=seed,**{k:v for k,v in r.items() if isinstance(v,(float,int,str))}))
                if run['integrated_nsga2_ppo']:
                    for r in run['integrated_nsga2_ppo']:rows.append(dict(strategy='integrated_nsga2_ppo',seed=seed,**{k:v for k,v in r.items() if isinstance(v,(float,int,str))}))
        frame=pd.DataFrame(rows);frame.to_csv(out/'tables/policy_physics.csv',index=False)
        strategies=list(frame.strategy.unique())
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,key in zip(axs,['mean_damage_increment','peak_damage_increment']):
            vals=[]
            for s in strategies:
                subset=frame[frame.strategy==s]
                vals.append(subset[key].to_numpy() if (subset.seed=='fixed').all() else subset.groupby('seed')[key].mean().to_numpy())
            ax.bar(range(len(vals)),[z.mean() for z in vals],yerr=[z.std(ddof=1) if len(z)>1 else 0 for z in vals],capsize=2)
            ax.set_xticks(range(len(vals)),[display(s) for s in strategies],rotation=55,ha='right');ax.set_ylabel(key.replace('_',' ').capitalize())
        fig.suptitle('Sample SD: fixed policies across scenarios; learned policies across seed means',fontsize=8)
        finish('21_policy_ablation_comparison',fig,[out/'tables/policy_physics.csv'])
        examples=[bases['hold'][0],bases['round_robin_rotate'][0],ppo['ppo_without_temporal']['42']['evaluation'][0],ppo['ppo_with_temporal']['42']['evaluation'][0],ppo['ppo_with_temporal']['42']['integrated_nsga2_ppo'][0]]
        arrays=[np.array(examples[0]['initial'])[:16].reshape(4,4)]+[np.array(r['trajectory'])[:16,-1].reshape(4,4) for r in examples]
        fig,axs=plt.subplots(2,3,figsize=(10,6))
        lo,hi=common_bounds if common_bounds is not None else (min(a.min() for a in arrays),max(a.max() for a in arrays))
        for ax,a,label in zip(axs.ravel(),arrays,['Initial','Hold','Rotate','PPO no temporal','PPO with temporal','NSGA-II + PPO']):
            im=ax.imshow(a,vmin=lo,vmax=hi,cmap='magma');ax.set(title=label,xlabel='PE column',ylabel='PE row')
        fig.colorbar(im,ax=axs.ravel().tolist(),label='Composite aging index',shrink=.8)
        finish('22_ppo_initial_final_pe_heatmaps',fig,[ppo_path,out/'reinforcement_learning/baselines.json',dest/'render_parameters.json'])
        fig,axs=plt.subplots(1,2,figsize=(9,3))
        for r,label in zip(examples,['Hold','Rotate','PPO no temporal','PPO with temporal','NSGA-II + PPO']):
            path=np.array(r['trajectory']);initial=np.array(r['initial'])
            axs[0].plot(range(1,path.shape[1]+1),path.mean(0)-initial.mean(),label=label)
            axs[1].plot(range(1,path.shape[1]+1),path.max(0)-initial.max(),label=label)
        axs[0].set(xlabel='Hours',ylabel='Mean cumulative damage');axs[1].set(xlabel='Hours',ylabel='Peak damage increment');axs[0].legend(fontsize=6)
        finish('23_policy_cumulative_damage',fig,[ppo_path,out/'reinforcement_learning/baselines.json'])
        fig,ax=plt.subplots()
        for family,seeds in ppo.items():
            paths=np.array([r['long_horizon_evaluation'][0]['trajectory'] for r in seeds.values()])
            initial=np.array(next(iter(seeds.values()))['long_horizon_evaluation'][0]['initial'])
            means=paths.mean(1).mean(0)-initial.mean()
            ax.plot(range(1,51),means,label=family)
        long_base=json.loads((out/'reinforcement_learning/long_horizon_baselines.json').read_text())
        for family in ['hold','round_robin_rotate']:
            r=long_base[family][0];path=np.array(r['trajectory'])
            ax.plot(range(1,51),path.mean(0)-np.array(r['initial']).mean(),label=family)
        ax.set(xlabel='Hours',ylabel='Mean cumulative damage, scenario 0');ax.legend(fontsize=7)
        finish('24_long_horizon_policy_damage',fig,[ppo_path,out/'reinforcement_learning/long_horizon_baselines.json'])
    save(dest/'figure_manifest.json',manifest)
    print(f'Generated {len(manifest)} measured figures (PNG 300 DPI + PDF)',flush=True)
