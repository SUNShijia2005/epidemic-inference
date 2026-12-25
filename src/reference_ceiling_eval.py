"""Evaluation for reference_ceiling.py. Convergence is saved before truth is read."""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from reference_ceiling import OUT, WORK, MODELS, N, BOOT_SEED
from reference_summary import summarize


def _one(folder, i):
    return summarize(folder, i)[:2]


def decomposition(p_mean, h_mean, h_var, boot):
    """Per-case means first: outbreaks, not days, are the independent units."""
    D = np.square(p_mean - h_mean).reshape(N, -1).mean(1); V = h_var.reshape(N, -1).mean(1)
    f = lambda i: 1 - np.sqrt(V[i].mean(-1) / (V[i].mean(-1) + D[i].mean(-1)))
    return {'V': float(V.mean()), 'D': float(D.mean()), 'approximation_share_of_expected_mse': float(D.mean() / (V.mean() + D.mean())),
            'expected_rmse_exact': float(np.sqrt(V.mean())), 'expected_rmse_vae': float(np.sqrt(V.mean() + D.mean())),
            'achievable_rmse_reduction': float(f(np.arange(N))), 'ci95': np.quantile(f(boot), [.025, .975]).tolist()}


def scores(mean, lo, hi, t, boot, scalar):
    e = np.square(mean - t).reshape(N, -1).mean(1); c = ((t >= lo) & (t <= hi)).reshape(N, -1).mean(1)
    out = {'rmse': float(np.sqrt(e.mean())), 'rmse_ci95': np.quantile(np.sqrt(e[boot].mean(1)), [.025, .975]).tolist(),
           'coverage90': float(c.mean()), 'coverage90_ci95': np.quantile(c[boot].mean(1), [.025, .975]).tolist()}
    if scalar:
        out['correlation'] = float(np.corrcoef(mean, t)[0, 1]); out['slope'] = float(np.polyfit(t, mean, 1)[0])
        out['correlation_ci95'] = np.quantile([np.corrcoef(mean[i], t[i])[0, 1] for i in boot], [.025, .975]).tolist()
    return out, e


def evaluate():
    folder = WORK / 'out'
    with Pool() as pool:
        rows, outs = zip(*pool.starmap(_one, [(folder, i) for i in range(N)], chunksize=8))
    failed = [r['case'] for r in rows if not r['passed']]
    (OUT / 'convergence.json').write_text(json.dumps({'all_passed': not failed, 'failed': failed, 'max_rhat': max(r['max_rhat'] for r in rows),
        'min_bulk_ess': min(r['min_bulk_ess'] for r in rows), 'min_tail_ess': min(r['min_tail_ess'] for r in rows), 'cases': list(rows)}, indent=1))
    print('converged', N - len(failed), 'of', N, 'failed', failed, flush=True)
    H = {k: np.array([o[k] for o in outs]) for k in outs[0]}
    np.savez_compressed(OUT / 'hmc_predictions.npz', **{k: v.astype(np.float32) for k, v in H.items()})
    P = {k: dict(np.load(OUT / f'{k}_predictions.npz')) for k in MODELS}
    y = np.load(OUT / 'observations.npy'); T = np.load(OUT / 'truth_for_evaluation.npz')
    boot = np.random.default_rng(BOOT_SEED).integers(0, N, (5000, N))
    res = {'primary_alpha': {}, 'secondary_beta': {}, 'against_truth': {}, 'width_ratio_median': {}, 'strata_alpha': {}, 'failed_cases': failed}
    err = {}
    for name, p in {'hmc': H, **P}.items():
        res['against_truth'][name] = {}
        for par in ('alpha', 'beta'):
            s, e = scores(p[par + '_mean'], p[par + '_lo90'], p[par + '_hi90'], T[par], boot, par == 'alpha')
            res['against_truth'][name][par] = s; err[name, par] = e
    base = {'alpha': np.exp(np.log(.2) + .02) * np.ones(N)}
    res['prior_mean_alpha_rmse'] = float(np.sqrt(np.square(base['alpha'] - T['alpha']).mean()))
    total = y.sum(1); peak = y.argmax(1) + 1; q = np.quantile(total, [1 / 3, 2 / 3])
    strata = {'cases_low': total <= q[0], 'cases_mid': (total > q[0]) & (total <= q[1]), 'cases_high': total > q[1],
              'peak_1_40': peak <= 40, 'peak_41_80': (peak > 40) & (peak <= 80), 'peak_81_120': peak > 80}
    prior_var = (np.exp(.04) - 1) * np.exp(2 * np.log(.2) + .04)
    for name, p in P.items():
        res['primary_alpha'][name] = decomposition(p['alpha_mean'], H['alpha_mean'], H['alpha_var'], boot)
        res['secondary_beta'][name] = decomposition(p['beta_mean'], H['beta_mean'], H['beta_var'], boot)
        w = lambda d, a: d[a + '_hi90'] - d[a + '_lo90']
        res['width_ratio_median'][name] = {a: float(np.median(w(p, a) / w(H, a))) for a in ('alpha', 'beta')}
        res['strata_alpha'][name] = {k: {'n': int(m.sum()), 'exact_rmse_over_prior_sd': float(np.sqrt(H['alpha_var'][m].mean() / prior_var)),
            'achievable_rmse_reduction': float(1 - np.sqrt(H['alpha_var'][m].mean() / (H['alpha_var'][m].mean() + np.square(p['alpha_mean'] - H['alpha_mean'])[m].mean())))} for k, m in strata.items()}
        for a in ('alpha', 'beta'):
            d = np.sqrt(err[name, a][boot].mean(1)) - np.sqrt(err['hmc', a][boot].mean(1))
            res['against_truth'][name][a]['rmse_minus_hmc_ci95'] = np.quantile(d, [.025, .975]).tolist()
    lo, hi = res['primary_alpha']['wake']['ci95']
    res['decision_wake'] = 'mainly limited information' if hi < .10 else 'approximation matters' if lo > .10 else 'undecided'
    if failed:
        ok = ~np.isin(np.arange(N), failed)
        res['excluding_failed'] = {n: float(1 - np.sqrt(H['alpha_var'][ok].mean() / (H['alpha_var'][ok].mean() + np.square(p['alpha_mean'] - H['alpha_mean'])[ok].mean()))) for n, p in P.items()}
    (OUT / 'results.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
