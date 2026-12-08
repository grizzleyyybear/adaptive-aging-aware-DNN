"""Causal history forecasting and explicit temporal risk mapping objective.

The history model predicts marginal future stress under the dataset's randomized
scheduler. It is NOT a counterfactual mapping model. We add candidate-specific
physics damage to its forecast as a risk score, and always score chosen mappings
independently with stateful physics. This distinction matters for interpretation.
"""
from __future__ import annotations
import numpy as np
import torch
from utils.runtime_eval import activity_dict_from_result


def forecast_history(model, graph, frames):
    history=torch.stack(list(frames),dim=1)
    if history.ndim!=3 or history.shape[1:]!=(4,8):
        raise ValueError('Expected four observed [nodes,8] history frames')
    device=next(model.parameters()).device
    data=graph.to_pyg(history[:,-1]).to(device)
    model.eval()
    with torch.inference_mode():
        if getattr(model,'uses_x_history',False):
            pred=model(history.to(device),data.edge_index,data.edge_attr)
        else:
            pred=model(data.x,data.edge_index,data.edge_attr)
    pred=pred.detach().cpu().numpy()
    if pred.shape!=(history.shape[0],10,3) or not np.isfinite(pred).all():
        raise ValueError('Invalid mechanism forecast')
    return pred @ np.array([.4,.35,.25])


def raw_state_from_normalized(mechanisms):
    values=np.asarray(mechanisms,dtype=np.float64)
    if values.shape[-1]!=3 or not np.isfinite(values).all() or (values<0).any() or (values>1).any():
        raise ValueError('Expected normalized finite mechanism scores in [0,1]')
    if (values[:,:2]>=1).any():
        raise ValueError('Clipped damage cannot be inverted into raw state')
    return np.stack([values[:,0]*.2,values[:,1]*.1,
                     -np.log1p(-np.minimum(values[:,2],1-1e-12))],axis=1)


class TemporalRiskEvaluator:
    """Existing NSGA-II callback: future background risk + candidate damage.

    The first objective is a risk proxy, not a calibrated forecast of the mapping.
    Current raw state is assumed available from ideal component health monitors.
    No future ground-truth samples are accessed here.
    """
    def __init__(self, simulator, aging_generator, layers, initial_state, forecast,
                 horizon=10, step_seconds=3600):
        if aging_generator.physics!='mechanism':raise ValueError('Requires mechanism physics')
        self.sim=simulator;self.ag=aging_generator;self.layers=layers
        self.initial_state=np.array(initial_state,copy=True)
        self.current=self.ag.combine_mechanisms(self.ag.state_to_mechanisms(self.initial_state))
        self.background=np.array(forecast,dtype=float,copy=True)
        if self.background.shape!=(len(self.current),horizon):raise ValueError('Forecast dimensions do not match horizon')
        self.horizon=horizon;self.dt=step_seconds
        self.calls=0
        self.evaluations=[]
    def __call__(self,mapping):
        mapping=np.asarray(mapping)
        if mapping.shape!=(len(self.layers),) or not np.issubdtype(mapping.dtype,np.integer):raise ValueError('Invalid integer mapping')
        if (mapping<0).any() or (mapping>=self.sim.num_mac_clusters).any():raise ValueError('Mapping out of range')
        result=self.sim.run_workload(self.layers,mapping)
        activity=activity_dict_from_result(result,self.sim.cfg)
        state=self.initial_state.copy()
        trajectory=[]
        for _ in range(self.horizon):
            state=self.ag.step_state(state,activity,self.dt)
            trajectory.append(self.ag.combine_mechanisms(self.ag.state_to_mechanisms(state)))
        physical=np.stack(trajectory,axis=1)
        # Forecasts are background node risk; add candidate's nonnegative damage.
        risk=self.background+physical-self.current[:,None]
        self.calls+=1
        self.evaluations.append(dict(mapping=mapping.tolist(),risk_peak=float(risk[:,-1].max()),
            physical_peak=float(physical[:,-1].max()),mean_increment=float((physical[:,-1]-self.current).mean())))
        return dict(peak_aging=float(risk[:,-1].max()),aging_variance=float(risk[:,-1].var()),
                    latency_norm=result.total_latency_cycles/1e8,energy_norm=result.total_energy_pj/1e9,
                    physical_trajectory=physical,raw_state=state,temperature_k=activity['temperature_k'],
                    latency_cycles=result.total_latency_cycles,energy_pj=result.total_energy_pj)
