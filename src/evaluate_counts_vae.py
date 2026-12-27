"""Score the two-stage VAE of the original model on the test data of 24 December, next to the earlier VAE and HMC. Protocol: results_brownian/two_stage_vae_20261226/PROTOCOL.md"""
import json
from pathlib import Path
import numpy as np
import torch
import counts_vae as C, joint_rk4 as R
from evaluate_rk4_vae import ROOT as OLD, SEEDS, boot_ci, score
OUT = R.ROOT / 'results_brownian/two_stage_vae_20261226'; NEW = [3101, 3102, 3103]; KEYS = ('alpha', 'beta', 'R')


@torch.no_grad()
def summarize(m, y, draws=4000, seed=77):
    """Same summaries as rk4_posterior.summarize: independent draws from the VAE posterior, no weighting."""
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32); torch.manual_seed(seed); out = []
    for b in y.split(16):
        z, _ = m.sample(b, torch.zeros(len(b), 0, C.V.M.J), draws, None, False); beta, alpha = R.path_and_alpha(z); r = beta / alpha[..., None]; o = {'alpha_var': alpha.var(0), 'beta_var': beta.var(0), 'log_alpha_mean': alpha.log().mean(0), 'log_alpha_sd': alpha.log().std(0)}
        for n, x in zip(KEYS, (alpha, beta, r)): s = x.sort(0).values; o |= {n + '_mean': x.mean(0), n + '_lo90': s[int(.05 * draws)].clone(), n + '_hi90': s[int(.95 * draws) - 1].clone()}
        out.append(o)
    return {k: torch.cat([o[k] for o in out]).numpy() for k in out[0]}


if __name__ == '__main__':
    torch.set_num_threads(2); q = np.load(OLD / 'test_truth.npz'); t = {k: q[k] for k in KEYS}; h = dict(np.load(OLD / 'hmc/hmc_predictions.npz')); y2 = np.load(OLD / 'hmc/observations.npy'); th = dict(np.load(OLD / 'hmc/truth_for_evaluation.npz')); th['R'] = th['beta'] / th['alpha'][:, None]; val = {f'new{s}': json.loads((OUT / f'seed{s}/complete.json').read_text())['best'] for s in NEW}; main = min(val, key=val.get); P, P2 = {}, {}
    for s in NEW: m = C.load(OUT / f'seed{s}/model.pt'); P[f'new{s}'], P2[f'new{s}'] = summarize(m, q['y']), summarize(m, y2)
    import rk4_posterior as OP
    for s in SEEDS: P[f'old{s}'] = dict(np.load(OLD / f'seed{s}_test_predictions.npz')); P2[f'old{s}'] = OP.summarize(OP.load(OLD / f'seed{s}/model.pt'), y2, 4000, 77)
    res = {'validation': val, 'main': main, 'test_4096': {k: score(p, t) for k, p in P.items()}, 'hmc_256': {}}; r = lambda a, b, k, T: (lambda ea, eb: [float(np.sqrt(ea.mean() / eb.mean())), *boot_ci(lambda i: float(np.sqrt(ea[i].mean() / eb[i].mean())), len(ea), B=2000)])(*(np.square(p[k + '_mean'] - T[k]).reshape(len(T['alpha']), -1).mean(1) for p in (a, b)))
    res['new_over_old_rmse'] = {k: r(P[main], P['old913'], k, t) for k in KEYS}
    for n, p in P2.items(): res['hmc_256'][n] = {k: {'rmse_over_hmc': r(p, h, k, th), 'mean_difference_in_sd': float(np.sqrt(np.square((p[k + '_mean'] - h[k + '_mean']) / np.sqrt(h[k + '_var'])).mean())), 'sd_ratio': float(np.mean(np.sqrt(p[k + '_var'] / h[k + '_var'])))} for k in ('alpha', 'beta')} | {'alpha_slope': float(np.polyfit(th['alpha'], p['alpha_mean'], 1)[0])}
    res['hmc_256']['hmc_alpha_slope'] = float(np.polyfit(th['alpha'], h['alpha_mean'], 1)[0]); (OUT / 'results.json').write_text(json.dumps(res, indent=1))
    for k in KEYS: print(k, 'RMSE on 4096:', {n: round(v[k]['rmse'], 5) for n, v in res['test_4096'].items()}, 'coverage', {n: round(v[k]['coverage90'], 3) for n, v in res['test_4096'].items()})
    print('new/old RMSE', res['new_over_old_rmse']); [print(n, v) for n, v in res['hmc_256'].items()]
