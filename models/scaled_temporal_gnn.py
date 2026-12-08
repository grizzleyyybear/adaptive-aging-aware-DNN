"""Train-scaled nonnegative mechanism forecasting using the existing encoder.

The dataset is unchanged. All target and increment scales are fitted exclusively
on training trajectories and are checkpoint buffers. Cumulative constraints are
valid only for the opt-in mechanism model (which rejects NBTI recovery).
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from models.temporal_gnn import TemporalMechanismTrajectoryGNN
from experiments.static_temporal_comparison import _shared_model_kwargs


class ScaledTemporalMechanismGNN(TemporalMechanismTrajectoryGNN):
    checkpoint_prefix='scaled_mechanism_trajectory_'
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Retain the exact spatial/GRU encoders and hidden-head capacity.
        self.trajectory_head[-1]=nn.Identity()
        self.register_buffer('target_scale',torch.ones(3))
        self.register_buffer('loss_scale',torch.ones(3))
        self.register_buffer('increment_scale',torch.ones(3)*.001)
        final=self.trajectory_head[-2]
        nn.init.normal_(final.weight,std=.001)
        nn.init.constant_(final.bias,.5413248546)  # softplus^{-1}(1)
    @classmethod
    def from_config(cls,cfg,features):
        from aging_models.aging_label_generator import AgingLabelGenerator
        if AgingLabelGenerator(cfg=cfg).physics!='mechanism':
            raise ValueError('Cumulative constraints require mechanism physics without recovery')
        return cls(temporal_hidden_dim=int(cfg.model.temporal_hidden_dim),
            gru_layers=int(cfg.model.get('temporal_gru_layers',1)),
            components=cfg.model.get('components',None),**_shared_model_kwargs(cfg,features))
    @torch.no_grad()
    def fit_target_scale(self,mean,std,increment=None):
        for value in [mean,std]:
            if value.shape!=(3,) or not torch.isfinite(value).all() or (value<=0).any():
                raise ValueError('Target scales must be finite positive three-vectors')
        self.target_scale.copy_(mean)
        self.loss_scale.copy_(std)
        self.increment_scale.copy_((mean*.001 if increment is None else increment).clamp_min(1e-10))
    def forward(self,x_history,edge_index,edge_attr=None,batch=None):
        state=self.encode_history(x_history,edge_index,edge_attr,batch)
        raw=self.trajectory_head(state).reshape(-1,self.horizon,3)
        base=F.softplus(raw[:,:1])*self.target_scale
        increments=F.softplus(raw[:,1:])*self.increment_scale
        return torch.cat([base,base+torch.cumsum(increments,dim=1)],dim=1)
