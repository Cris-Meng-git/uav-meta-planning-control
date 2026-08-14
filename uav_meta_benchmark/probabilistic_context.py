from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _forward(x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray):
    h = np.tanh(x @ w1 + b1)
    raw = h @ w2 + b2
    return raw[:, :4], np.clip(raw[:, 4:], -7.0, 5.0), h


def _split_episodes(episode_ids: np.ndarray, seed: int):
    episodes = np.unique(episode_ids).copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(episodes)
    n = len(episodes)
    n_train = max(1, int(round(0.70 * n)))
    n_validation = max(1, int(round(0.15 * n)))
    train = set(episodes[:n_train].tolist())
    validation = set(episodes[n_train:n_train + n_validation].tolist())
    calibration = set(episodes[n_train + n_validation:].tolist())
    return tuple(np.asarray([e in group for e in episode_ids]) for group in (train, validation, calibration))


def train_ensemble(dataset: Path, output: Path, members: int = 5, hidden: int = 48,
                   epochs: int = 220, seed: int = 2026) -> dict:
    data = np.load(dataset)
    x, y, episodes = data["features"].astype(float), data["labels"].astype(float), data["episode_ids"]
    train_mask, validation_mask, calibration_mask = _split_episodes(episodes, seed)
    x_mean, x_std = x[train_mask].mean(0), x[train_mask].std(0) + 1e-6
    y_mean, y_std = y[train_mask].mean(0), y[train_mask].std(0) + 1e-6
    xn, yn = np.clip((x - x_mean) / x_std, -8, 8), (y - y_mean) / y_std
    saved = []
    for member in range(members):
        rng = np.random.default_rng(seed + 1009 * member)
        w1 = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], hidden)); b1 = np.zeros(hidden)
        w2 = rng.normal(0, np.sqrt(1 / hidden), (hidden, 8)); b2 = np.zeros(8)
        params = [w1, b1, w2, b2]; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        indices = np.flatnonzero(train_mask); best = None; best_loss = np.inf; stale = 0; step = 0
        for epoch in range(epochs):
            rng.shuffle(indices)
            for start in range(0, len(indices), 256):
                idx = indices[start:start + 256]; xb, yb = xn[idx], yn[idx]
                mu, logvar, h = _forward(xb, w1, b1, w2, b2)
                invvar = np.exp(-logvar); n = max(len(idx), 1)
                g_mu = (mu - yb) * invvar / n
                g_lv = 0.5 * (1.0 - (yb - mu) ** 2 * invvar) / n
                g_raw = np.concatenate([g_mu, g_lv], axis=1)
                grads = [xb.T @ ((g_raw @ w2.T) * (1 - h**2)), ((g_raw @ w2.T) * (1 - h**2)).sum(0), h.T @ g_raw, g_raw.sum(0)]
                step += 1
                for q, (p, g) in enumerate(zip(params, grads)):
                    m[q] = .9*m[q] + .1*g; v[q] = .999*v[q] + .001*g*g
                    p -= 1e-3*(m[q]/(1-.9**step))/(np.sqrt(v[q]/(1-.999**step))+1e-8)
            mu, lv, _ = _forward(xn[validation_mask], w1, b1, w2, b2)
            loss = float(np.mean(.5*((yn[validation_mask]-mu)**2*np.exp(-lv)+lv)))
            if loss < best_loss - 1e-5: best_loss, best, stale = loss, [p.copy() for p in params], 0
            else:
                stale += 1
                if stale >= 30: break
        saved.append(best)
    arrays = {}
    for j, member_params in enumerate(saved):
        for name, value in zip(("w1", "b1", "w2", "b2"), member_params): arrays[f"{name}_{j}"] = value
    def ensemble(indices):
        mus, vars_ = [], []
        for w1,b1,w2,b2 in saved:
            mu, lv, _ = _forward(xn[indices], w1,b1,w2,b2)
            mus.append(mu*y_std+y_mean); vars_.append(np.exp(lv)*y_std**2)
        mus, vars_ = np.asarray(mus), np.asarray(vars_)
        mean = mus.mean(0); total = np.asarray(vars_).mean(0) + mus.var(0)
        return mean, total
    cal_mean, cal_var = ensemble(calibration_mask)
    standardized = np.abs(y[calibration_mask]-cal_mean)/np.sqrt(cal_var+1e-9)
    q90 = np.quantile(standardized, .90, axis=0)
    q95 = np.quantile(standardized, .95, axis=0)
    calibrated_reference = float(np.mean((cal_var * q90**2) / (y_std**2 + 1e-9)))
    arrays.update(x_mean=x_mean,x_std=x_std,y_mean=y_mean,y_std=y_std,q90=q90,q95=q95,
                  uncertainty_reference=np.asarray(calibrated_reference),members=np.asarray(members))
    output.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(output, **arrays)
    report = evaluate_arrays(saved, xn, y, y_mean, y_std, calibration_mask, q90, q95)
    report.update({"members":members,"hidden":hidden,"train_episodes":int(len(np.unique(episodes[train_mask]))),"validation_episodes":int(len(np.unique(episodes[validation_mask]))),"calibration_episodes":int(len(np.unique(episodes[calibration_mask])))})
    output.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); return report


def evaluate_arrays(saved, xn, y, y_mean, y_std, mask, q90, q95):
    mus=[]; vars_=[]
    for w1,b1,w2,b2 in saved:
        mu,lv,_=_forward(xn[mask],w1,b1,w2,b2); mus.append(mu*y_std+y_mean); vars_.append(np.exp(lv)*y_std**2)
    mus=np.asarray(mus); mean=mus.mean(0); var=np.asarray(vars_).mean(0)+mus.var(0); error=np.abs(y[mask]-mean)
    def corr(a,b):
        ar=np.argsort(np.argsort(a)); br=np.argsort(np.argsort(b)); return float(np.corrcoef(ar,br)[0,1])
    return {"rmse":np.sqrt(np.mean((y[mask]-mean)**2,0)).tolist(),"coverage_90":np.mean(error<=q90*np.sqrt(var+1e-9),0).tolist(),"coverage_95":np.mean(error<=q95*np.sqrt(var+1e-9),0).tolist(),"mean_interval_width_90":np.mean(2*q90*np.sqrt(var),0).tolist(),"uncertainty_error_spearman":[corr(var[:,k],error[:,k]) for k in range(4)]}


def load(path: str | Path):
    with np.load(path) as f: return {k:f[k].copy() for k in f.files}


def predict_components(model: dict, features: np.ndarray, calibrated: bool = True, single_member: bool = False):
    x=np.clip((features-model['x_mean'])/model['x_std'],-8,8)[None,:]; mus=[]; vars_=[]
    count = 1 if single_member else int(model['members'])
    for j in range(count):
        mu,lv,_=_forward(x,model[f'w1_{j}'],model[f'b1_{j}'],model[f'w2_{j}'],model[f'b2_{j}'])
        mus.append(mu[0]*model['y_std']+model['y_mean']); vars_.append(np.exp(lv[0])*model['y_std']**2)
    mus=np.asarray(mus); aleatoric=np.mean(vars_,0); epistemic=mus.var(0)
    total=aleatoric+epistemic
    if calibrated:
        total = total * model['q90'] ** 2
    return mus.mean(0), aleatoric, epistemic, total


def predict_loaded(model: dict, features: np.ndarray):
    mean, _, _, total = predict_components(model, features)
    return mean, total


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--output',required=True); p.add_argument('--members',type=int,default=5); p.add_argument('--epochs',type=int,default=220)
    a=p.parse_args(); train_ensemble(Path(a.dataset),Path(a.output),a.members,48,a.epochs)


if __name__=='__main__': main()
