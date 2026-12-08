"""Verify compatible pre-merge default-width temporal checkpoints on merged data."""
from __future__ import annotations
import argparse
import json
import sys
import shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from graph.graph_dataset import AgingDataset
from models.training_pipeline import TrainingPipeline
from experiments.final_temporal_validation import dataset_fingerprint
from scripts.compare_static_temporal import load_config
from scripts.run_research_backend import save,collect,physical_metrics,build_research_model,fingerprint


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',default='outputs/final_temporal_validation/final_validation.json')
    ap.add_argument('--output-dir',default='outputs/final_research')
    ap.add_argument('--tol',type=float,default=1e-5,help='Absolute metric tolerance across CPU/CUDA/software versions')
    args=ap.parse_args();out=ROOT/args.output_dir
    original=json.loads((ROOT/args.reference).read_text())
    cfg=OmegaConf.load(out/'configs/effective.yaml');cfg.runtime.device='cpu'
    torch.set_num_threads(2)
    ds=AgingDataset(root=str(ROOT/cfg.dataset.root),split='train',size=cfg.dataset.size,cfg=cfg,seed=cfg.dataset.seed)
    assert dataset_fingerprint(ds)==original['dataset']['dataset_fingerprint']
    results={}
    for family in ['static','temporal']:
        arm=original[family];runs=arm['lr_results'][arm['selected_lr']]['runs'];results[family]={}
        for seed,run in runs.items():
            config=OmegaConf.merge(cfg,{'model':run['experiment']['model']})
            model=build_research_model(config,family)
            source=Path(run['checkpoints']['best'])
            model.load_state_dict(torch.load(source,map_location='cpu',weights_only=True))
            p=TrainingPipeline(config,model,ds,resume=False,split_seed=int(original['dataset']['split_seed']))
            pred,truth=collect(p,'test')
            std=torch.cat([ds[i].y_mechanism_trajectory for i in p.train_loader.dataset.indices]).std((0,1),unbiased=False).numpy()
            metrics=physical_metrics(pred,truth,std)
            got=metrics['normalized']['aggregate'];reported=run['test_metrics']
            differences={key:abs(got[key]-reported[key]) for key in ['mae','rmse','r2']}
            assert max(differences.values())<args.tol,differences
            dest=out/'baseline/original_default_architecture'/family/f'seed_{seed}'
            dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/'predictions.npz',predictions=pred,targets=truth,indices=p.test_loader.dataset.indices)
            shutil.copy2(source,dest/source.name)
            results[family][seed]=dict(metrics=metrics,source_checkpoint=str(source),checkpoint=str(dest/source.name),
                sha256=fingerprint(source),configuration=run['experiment'],reported_metric_differences=differences,
                verification_tolerance=args.tol,
                provenance='Existing default-width checkpoint replayed under the merged backend; not newly trained.')
            save(out/'baseline/original_default_architecture_reproduced.json',results)
            print(f'Reproduced default {family} seed {seed}: composite MAE {metrics["composite"]["mae"]:.8f}',flush=True)
if __name__=='__main__':main()
