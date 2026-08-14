from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from .probabilistic_context import load, predict_components

def audit(model_path: Path, id_data: Path, ood_data: Path, output: Path):
    model=load(model_path); result={}
    scores={}
    for name,path in [('id',id_data),('ood',ood_data)]:
        d=np.load(path); means=[]; ale=[]; epi=[]; total=[]
        for x in d['features']:
            m,a,e,t=predict_components(model,x,calibrated=True); means.append(m); ale.append(a); epi.append(e); total.append(t)
        means=np.asarray(means); ale=np.asarray(ale); epi=np.asarray(epi); total=np.asarray(total)
        error=np.abs(d['labels']-means); score=np.mean(epi/(model['y_std']**2+1e-9),axis=1); scores[name]=score
        result[name]={
            'samples':len(score),'mean_aleatoric':float(np.mean(ale/(model['y_std']**2+1e-9))),
            'mean_epistemic':float(np.mean(epi/(model['y_std']**2+1e-9))),
            'rmse':np.sqrt(np.mean((d['labels']-means)**2,axis=0)).tolist(),
            'coverage_90':np.mean(error<=np.sqrt(total+1e-9),axis=0).tolist()
        }
    a,b=scores['id'],scores['ood']; result['ood_epistemic_ratio']=float(b.mean()/a.mean())
    result['ood_auroc']=float(np.mean([(x<y)+0.5*(x==y) for x in a for y in b]))
    output.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2)); return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--id',required=True); p.add_argument('--ood',required=True); p.add_argument('--output',required=True)
    a=p.parse_args(); audit(Path(a.model),Path(a.id),Path(a.ood),Path(a.output))
if __name__=='__main__': main()
