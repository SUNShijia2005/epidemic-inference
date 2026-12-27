"""Prints every number used in results_household/vae_20261226/REPORT.md from the saved scores, and writes them to results.json."""
import json
import numpy as np
import household as M, household_compare as K
O = K.OUT; I = K.I.OUT; q = np.load(I / 'data.npz'); h = np.load(I / 'posteriors.npz'); v = np.load(O / 'vae_scores.npz'); a = np.load(O / 'abc_scores.npz'); true = K.quantities(q['z']); PR = np.concatenate([[.2, .6, .4], np.sqrt(.25 ** 2 + .05 ** 2 * np.arange(120))]); names = ('alpha', 'sar', 'psi', 'beta_c'); rng = np.random.default_rng(1); pick = rng.integers(32, size=(2000, 32))
group = lambda e: [e[:, 0], e[:, 1], e[:, 2], e[:, 3:]]
hs = lambda arm, d: np.stack([np.concatenate([h[f'{arm}_{d}_{k}_{w}'].reshape(32, -1) for k in ('log_alpha', 'logit_sar', 'psi', 'log_beta')], 1) for w in ('mean', 'sd', 'lo', 'hi')], 1)
def rmse(s, i=slice(None)): return [float(np.sqrt((g[i] ** 2).mean())) for g in group((s[:, 0] - true) / PR)]
def cover(s): return [float(g.mean()) for g in group(((true >= s[:, 2]) & (true <= s[:, 3])).astype(float))]
def far(D): return {'mean_difference_rms': [float(np.sqrt((g ** 2).mean())) for g in group(D[:, 0])], 'mean_difference_max': [float(np.abs(g).max()) for g in group(D[:, 0])], 'sd_ratio': [float(g.mean()) for g in group(D[:, 1])], 'wasserstein': [float(g.mean()) for g in group(D[:, 2])]}
r = {'order': names, 'units': 'mean differences and Wasserstein distances in HMC posterior SDs; RMSE in prior SDs'}
for arm in K.I.ARMS:
    for d, s in K.MAIN.items():
        H = hs(arm, d); o = {'hmc': {'rmse': rmse(H), 'coverage90': cover(H)}}; S = v[f'{arm}_{d}_{s}_model_summary']; o['vae'] = far(v[f'{arm}_{d}_{s}_model_distance']) | {'rmse': rmse(S), 'coverage90': cover(S), 'rmse_over_hmc': [[float(x) for x in (np.sqrt((g ** 2).mean() / (k ** 2).mean()), *np.quantile([np.sqrt((g[i] ** 2).mean() / (k[i] ** 2).mean()) for i in pick], [.025, .975]))] for g, k in zip(group((S[:, 0] - true) / PR), group((H[:, 0] - true) / PR))]}
        if arm == 'model':
            S1 = v[f'{arm}_{d}_{s}_stage1_summary']; o['vae_first_stage'] = far(v[f'{arm}_{d}_{s}_stage1_distance']) | {'rmse': rmse(S1), 'coverage90': cover(S1)}; o['hmc_noise'] = [x / 2 for x in far(v[f'{arm}_{d}_hmc_halves_distance'])['mean_difference_rms']]; o['other_seeds'] = {str(x): far(v[f'{arm}_{d}_{x}_model_distance']) for x in K.MORE.get(d, ()) if f'{arm}_{d}_{x}_model_distance' in v}
            if d in 'AD': A = a[f'model_{d}_abc_summary']; e = np.minimum(a[f'model_{d}_abc_min_bulk_ess'], a[f'model_{d}_abc_min_tail_ess']); R = a[f'model_{d}_abc_max_rhat']; o['abc'] = far(a[f'model_{d}_abc_distance']) | {'rmse': rmse(A), 'coverage90': cover(A), 'passed_strict': int(((R < 1.01) & (e >= 400)).sum()), 'passed_loose': int(((R < 1.05) & (e >= 100)).sum())}
        r[f'{arm}_{d}'] = o
for arm in K.I.ARMS:
    for d in K.MAIN:
        for m, x in r[f'{arm}_{d}'].items():
            if isinstance(x, dict) and 'rmse' in x: print(arm, d, f'{m:16s}', 'rmse', np.round(x['rmse'], 3), 'cover', np.round(x['coverage90'], 2), *(('diff', np.round(x['mean_difference_rms'], 3), 'max', np.round(x['mean_difference_max'], 2), 'sd', np.round(x['sd_ratio'], 3), 'W1', np.round(x['wasserstein'], 3)) if 'sd_ratio' in x else ()))
if (O / 'extra.npz').exists():
    e = np.load(O / 'extra.npz'); r['extra'] = {}; pick = rng.integers(256, size=(2000, 256))
    for d in K.MAIN:
        t, S, R, k = e[f'{d}_true'], e[f'{d}_vae'], e[f'{d}_reference'], e[f'{d}_ess_kl']; ok = k[:, 0] >= 400; g = [np.sqrt(((S[ok, 0] - t[ok]) ** 2 / PR ** 2)), np.sqrt(((R[ok, 0] - t[ok]) ** 2 / PR ** 2))]
        ratio = [[float(np.sqrt((x ** 2).mean() / (y ** 2).mean())), *np.quantile([np.sqrt((x[i] ** 2).mean() / (y[i] ** 2).mean()) for i in rng.integers(ok.sum(), size=(1000, ok.sum()))], [.025, .975]).tolist()] for x, y in zip(group(g[0]), group(g[1]))]
        r['extra'][d] = {'outbreaks': 256, 'reference_ok': int(ok.sum()), 'kl_mean': float(k[ok, 1].mean()), 'kl_median': float(np.median(k[:, 1])), 'vae_rmse': [float(np.sqrt((x ** 2).mean())) for x in group((S[:, 0] - t) / PR)], 'vae_coverage90': [float(x.mean()) for x in group(((t >= S[:, 2]) & (t <= S[:, 3])).astype(float))], 'rmse_over_reference': ratio, 'mean_difference_rms': [float(np.sqrt((x ** 2).mean())) for x in group(((S[:, 0] - R[:, 0]) / R[:, 1])[ok])], 'sd_ratio': [float(x.mean()) for x in group((S[:, 1] / R[:, 1])[ok])]}; x = r['extra'][d]; print('extra', d, {n: np.round(y, 3).tolist() if not np.isscalar(y) else y for n, y in x.items()})
if (O / 'timing.json').exists(): r['timing'] = json.loads((O / 'timing.json').read_text()); print(json.dumps(r['timing'], indent=0))
(O / 'results.json').write_text(json.dumps(r, indent=1))
