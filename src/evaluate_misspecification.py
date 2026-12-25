"""How wrong do the counts-only VAEs become when one modelling assumption is false?
Stages: protocol (before any result) -> hmc inputs -> evaluate. Models are frozen; nothing is tuned here."""
import argparse, hashlib, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
import joint_rk4 as R
import brownian_joint_iwae as I
import brownian_joint_curved as J
from misspecification import SCENARIOS, simulate
from reference_ceiling import write_inputs
from reference_summary import summarize as hmc_summary
from rk4_posterior import load, summarize
OUT = Path('results_brownian/misspecification_20261224'); FIN = Path('results_brownian/rk4_vae_20261224'); WORK = Path('/tmp/misspec'); SEEDS = [911, 912, 913, 914, 915]
N, SEED, BOOT = 512, 1630001, 1630002
HMC_SCEN, HMC_N = ['baseline', 'reporting_20pct', 'delay_mean_7d', 'dispersion_3', 'I0_100', 'weekend_dip', 'SEIR_latent_2d', 'beta_drop'], 24
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def protocol():
    OUT.mkdir(parents=True, exist_ok=False); (WORK / 'out').mkdir(parents=True, exist_ok=True)
    p = {'written_before': 'any misspecified data were given to any model', 'models': 'the five frozen rk4 VAEs (seeds 911-915); main model as chosen in rk4_vae_20261224/selection.json',
         'scenarios': SCENARIOS, 'definition': 'src/misspecification.py; one assumption broken at a time; same latent draws in every scenario', 'n_per_scenario': N, 'seed': SEED,
         'cases': 'all kept, including stochastic outbreaks that die out', 'draws_per_posterior': 2000,
         'metrics': 'alpha bias, RMSE, 90% coverage; daily beta RMSE, coverage; daily R=beta/alpha RMSE, coverage; paired RMSE ratio to baseline with 95% bootstrap interval over outbreaks',
         'labels_main_model': {'usable': 'coverage of alpha, beta and R all >= 85%', 'unreliable': 'any of the three < 75%', 'affected': 'otherwise'},
         'can_we_notice_from_counts': {'method': 'posterior predictive check, main model, 500 draws, realised discrepancies on Pearson residuals r=(y-m)/sqrt(m+m^2/10)',
                                       'dispersion': 'sum r^2, flagged if p<.025 or p>.975', 'autocorrelation': 'sum r_t r_{t+1}, flagged if p<.025 or p>.975', 'weekly': 'between-weekday sum of squares of mean r, flagged if p<.05',
                                       'false_alarm_rate': 'flag rate in baseline'},
         'model_error_or_VAE_error': {'scenarios': HMC_SCEN, 'cases': f'first {HMC_N} of each', 'hmc': 'same (wrong) model, 4 chains, 1000+1500, step scale .25, seed 1630101, usual gate; failed cases rerun at 0.125 with 6000 draws',
                                      'quantity': 'root-mean-square of (VAE mean - HMC mean)/HMC SD versus (HMC mean - truth)/HMC SD for alpha and for daily beta'},
         'bootstrap': {'resamples': 5000, 'seed': BOOT}}
    (OUT / 'protocol.json').write_text(json.dumps(p, indent=2)); print(sha(OUT / 'protocol.json'))
    y = np.concatenate([simulate(s, N, SEED)['y'][:HMC_N] for s in HMC_SCEN]).astype(np.float32); np.save(WORK / 'y.npy', y)
    m = J.Model(); m.load_state_dict(torch.load('results_brownian/joint_alpha_curved/model.pt', weights_only=False)['model']); m.eval()
    with torch.no_grad(): mu, L, _ = m(torch.as_tensor(y))
    write_inputs(WORK / 'in.bin', y, mu.numpy(), L)


@torch.no_grad()
def flags(m, y, S=500, seed=5):
    """Posterior predictive flags, one row per outbreak."""
    torch.manual_seed(seed); g = np.random.default_rng(seed); out = []; wk = np.arange(120) % 7
    for b in np.array_split(y, max(1, len(y) // 32)):
        w, _ = I.draw(m(torch.as_tensor(b, dtype=torch.float32)), m.A, S); mu = R.observation_mean(w.reshape(-1, 121)).numpy().reshape(S, len(b), 120).astype(float)
        rep = g.poisson(g.gamma(10., mu / 10.)); sd = np.sqrt(mu + mu ** 2 / 10)
        def T(v):
            r = (v - mu) / sd; return np.stack([(r ** 2).sum(-1), (r[..., 1:] * r[..., :-1]).sum(-1), sum((wk == k).sum() * r[..., wk == k].mean(-1) ** 2 for k in range(7))], -1)
        a, c = T(rep), T(b[None]); p = ((a > c).mean(0) + .5 * (a == c).mean(0))
        out.append(np.stack([(p[:, 0] < .025) | (p[:, 0] > .975), (p[:, 1] < .025) | (p[:, 1] > .975), p[:, 2] < .05], 1))
    return np.concatenate(out)


def _run(k):
    seed, s, main = k; torch.set_num_threads(1); m = load(FIN / f'seed{seed}/model.pt'); y = simulate(s, N, SEED)['y']
    return seed, s, summarize(m, y, 2000, 78), flags(m, y) if seed == main else None


def _hmc(i): return hmc_summary(WORK / 'out', i)[:2]


def evaluate():
    main = int(json.loads((FIN / 'selection.json').read_text())['main_model'][4:]); truth = {}
    for s in SCENARIOS: d = simulate(s, N, SEED); d['R'] = d['beta'] / d['alpha'][:, None]; truth[s] = d
    with Pool(2) as pool:
        P = {}; F = {}
        for seed, s, p, f in pool.imap_unordered(_run, [(q, s, main) for q in SEEDS for s in SCENARIOS]): P[seed, s] = p; F.update({s: f} if f is not None else {}); print(seed, s, flush=True)
        rows, H = zip(*pool.map(_hmc, range(len(HMC_SCEN) * HMC_N)))
    ix = np.random.default_rng(BOOT).integers(0, N, (5000, N)); err = {}; res = {'main_model': main, 'scenarios': {}}
    for (seed, s), p in P.items():
        for k in ('alpha', 'beta', 'R'): err[seed, s, k] = np.square(p[k + '_mean'] - truth[s][k]).reshape(N, -1).mean(1)
    for s in SCENARIOS:
        t = truth[s]; o = {'median_total_reported': float(np.median(t['y'].sum(1))), 'fewer_than_20_reported': int((t['y'].sum(1) < 20).sum())}
        for k in ('alpha', 'beta', 'R'):
            cov = {q: float(((t[k] >= P[q, s][k + '_lo90']) & (t[k] <= P[q, s][k + '_hi90'])).mean()) for q in SEEDS}; e, b = err[main, s, k], err[main, 'baseline', k]; r = np.sqrt(e[ix].mean(1) / b[ix].mean(1))
            o[k] = {'bias': float((P[main, s][k + '_mean'] - t[k]).mean()), 'rmse': float(np.sqrt(e.mean())), 'rmse_ratio_to_baseline': float(np.sqrt(e.mean() / b.mean())), 'ratio_ci95': np.quantile(r, [.025, .975]).tolist(),
                    'coverage90': cov[main], 'coverage90_all_seeds': [min(cov.values()), max(cov.values())], 'rmse_all_seeds': [float(min(np.sqrt(err[q, s, k].mean()) for q in SEEDS)), float(max(np.sqrt(err[q, s, k].mean()) for q in SEEDS))]}
        o['alpha']['prior_mean_rmse'] = float(np.sqrt(np.square(.2 * np.exp(.02) - t['alpha']).mean())); o['alpha']['correlation'] = float(np.corrcoef(P[main, s]['alpha_mean'], t['alpha'])[0, 1])
        c = [o[k]['coverage90'] for k in ('alpha', 'beta', 'R')]; o['label'] = 'usable' if min(c) >= .85 else 'unreliable' if min(c) < .75 else 'affected'
        o['flag_rate'] = dict(zip(('dispersion', 'autocorrelation', 'weekly', 'any'), [*map(float, F[s].mean(0)), float(F[s].any(1).mean())])); res['scenarios'][s] = o
    res['hmc_failed'] = [r['case'] for r in rows if not r['passed']]; res['hmc_max_rhat'] = max(r['max_rhat'] for r in rows); ok = np.array([r['passed'] for r in rows]); H = {k: np.array([h[k] for h in H]) for k in H[0]}; res['model_error_or_VAE_error'] = {}
    for j, s in enumerate(HMC_SCEN):
        i = np.arange(j * HMC_N, (j + 1) * HMC_N)[ok[j * HMC_N:(j + 1) * HMC_N]]; c = i - j * HMC_N; q = {'cases': len(i)}
        for k in ('alpha', 'beta'):
            sd = np.sqrt(H[k + '_var'][i]); q[k] = {'vae_minus_hmc': float(np.sqrt(np.square((P[main, s][k + '_mean'][c] - H[k + '_mean'][i]) / sd).mean())), 'hmc_minus_truth': float(np.sqrt(np.square((H[k + '_mean'][i] - truth[s][k][c]) / sd).mean())),
                                                    'hmc_coverage90': float(((truth[s][k][c] >= H[k + '_lo90'][i]) & (truth[s][k][c] <= H[k + '_hi90'][i])).mean())}
        res['model_error_or_VAE_error'][s] = q
    np.savez_compressed(OUT / 'main_model_predictions.npz', **{f'{s}|{k}': v.astype(np.float32) for s in SCENARIOS for k, v in P[main, s].items() if k.startswith('alpha') or k.endswith('mean')})
    (OUT / 'results.json').write_text(json.dumps(res, indent=2))
    print(f"{'':16s} aBias aRMSE aCov | bRatio bCov | RRatio RCov | flag label")
    for s, o in res['scenarios'].items(): print(f"{s:16s} {o['alpha']['bias']:+.4f} {o['alpha']['rmse']:.4f} {o['alpha']['coverage90']:.2f} | {o['beta']['rmse_ratio_to_baseline']:.2f} {o['beta']['coverage90']:.2f} | {o['R']['rmse_ratio_to_baseline']:.2f} {o['R']['coverage90']:.2f} | {o['flag_rate']['any']:.2f} {o['label']}")


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('stage', choices=['protocol', 'evaluate']); {'protocol': protocol, 'evaluate': evaluate}[a.parse_args().stage]()
