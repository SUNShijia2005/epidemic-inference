"""Frozen existing VAEs on paired outbreaks: same latents, counts from the old 2-step Euler
simulator versus the accurate integrator. Evaluation only; no training or selection."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
import brownian_joint_attention as A
import brownian_joint_vae as J
import joint_rk4 as R
OUT = Path('results_brownian/old_solver_impact_20261224'); N, SEED = 2048, 1580001
MODELS = {'wake': 'results_brownian/joint_iwae_20261013/wake/model.pt', 'alpha_priority': 'results_brownian/alpha_priority_20261013/priority/model.pt'}


def summary(p, a, b, boot):
    ea = p['alpha_mean'] - a; eb = p['beta_mean'] - b; f = lambda x: np.quantile(x[boot].mean(1), [.025, .975]).round(6).tolist()
    ca = ((a >= p['alpha_lo90']) & (a <= p['alpha_hi90'])).astype(float); cb = ((b >= p['beta_lo90']) & (b <= p['beta_hi90'])).mean(1)
    return {'alpha': {'bias': float(ea.mean()), 'bias_ci95': f(ea), 'rmse': float(np.sqrt((ea ** 2).mean())), 'correlation': float(np.corrcoef(a, p['alpha_mean'])[0, 1]), 'coverage90': float(ca.mean()), 'coverage_ci95': f(ca)},
            'beta': {'bias': float(eb.mean()), 'bias_ci95': f(eb.mean(1)), 'rmse': float(np.sqrt((eb ** 2).mean())), 'coverage90': float(cb.mean()), 'coverage_ci95': f(cb),
                     'bias_by_30days': eb.reshape(len(a), 4, 30).mean((0, 2)).round(5).tolist()}}


def job(k):
    name, sim = k; torch.set_num_threads(1); d = {'old_euler2': J, 'accurate_rk4': R}[sim].simulate(N, SEED)
    m = A.Model(); m.load_state_dict(torch.load(MODELS[name], weights_only=False)['model']); m.eval()
    return k, {x: v.numpy() for x, v in A.predict(m, d['y']).items()}, d['alpha'].numpy(), d['beta'].numpy()


if __name__ == '__main__':
    boot = np.random.default_rng(SEED + 1).integers(0, N, (2000, N)); res = {'cases': N, 'seed': SEED}
    with Pool(2) as pool:
        for (name, sim), p, a, b in pool.imap(job, [(n, s) for n in MODELS for s in ('old_euler2', 'accurate_rk4')]):
            res.setdefault(name, {})[sim] = summary(p, a, b, boot)
    (OUT / 'results.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=1))
