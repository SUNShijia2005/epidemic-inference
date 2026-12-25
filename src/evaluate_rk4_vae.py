"""Protocol, HMC inputs and final evaluation for the five independent rk4 VAEs.
Stages: protocol -> (training, HMC) -> evaluate. Test data are generated only in 'evaluate',
after all five checkpoints exist and their hashes are written to selection.json."""
import argparse, hashlib, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
import joint_rk4 as R
import brownian_joint_curved as J
from reference_ceiling import write_inputs
from reference_summary import summarize as hmc_summary
ROOT = Path('results_brownian/rk4_vae_20261224'); WORK = Path('/tmp/rk4hmc'); SEEDS = [911, 912, 913, 914, 915]
OLD = Path('results_brownian/joint_iwae_20261013/wake/model.pt'); PRE = Path('results_brownian/joint_alpha_curved/model.pt')
TEST_N, TEST_SEED, HMC_N, HMC_SEED, BOOT = 4096, 1600001, 256, 1610001, 1600002
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def protocol():
    p = {'written_before': 'any final training, test data or HMC run', 'generative_model': 'joint_rk4.py: priors and observation model unchanged, accurate SIR integrator',
         'pilots': 'pilot_warm (seed 900) and pilot_scratch (seed 901) set the budget using validation only; they are not final models',
         'final_models': {'seeds': SEEDS, 'recipe': 'train_rk4_vae.py scratch --elbo-epochs 300 --wake-epochs 120', 'why_not_longer': 'pilot validation had flattened to within 0.02 nats'},
         'main_model': 'the seed with the lowest counts-only validation bound; all five are always reported',
         'test': {'n': TEST_N, 'seed': TEST_SEED, 'opened': 'once, after hashes are recorded'},
         'questions': {'Q1_stability': 'SD and range over seeds of alpha RMSE and beta RMSE; compared with the earlier single-seed 1.23% alpha-priority gain',
                       'Q2_vs_old': 'main model versus the old default wake checkpoint on the same accurate-integrator test cases, paired bootstrap. Non-inferior if the upper 95% bound of the RMSE ratio is < 1.01 for both alpha and beta',
                       'Q3_gap_to_exact': 'achievable RMSE reduction 1-sqrt(V/(V+D)) against HMC for every seed, as in reference_ceiling_20261224'},
         'secondary': ['90% coverage of alpha, daily beta, daily R=beta/alpha', 'equal-weight mixture of the five posteriors (exploratory)'],
         'hmc': {'n': HMC_N, 'data_seed': HMC_SEED, 'chains': 4, 'warmup': 1000, 'draws': 1500, 'step_scale': .25, 'chain_seed': 1610101, 'gate': 'Rhat<1.01, bulk/tail ESS>=400, no divergences',
                 'if_not_converged': 'rerun those cases with step scale 0.125 and 6000 draws; report with and without any that still fail', 'why_shorter': 'the 1500+3000 run had minimum ESS 2861, far above the gate'},
         'bootstrap': {'resamples': 5000, 'seed': BOOT, 'unit': 'outbreak'}}
    (ROOT / 'protocol.json').write_text(json.dumps(p, indent=2))
    d = R.simulate(HMC_N, HMC_SEED); h = ROOT / 'hmc'; h.mkdir(); np.save(h / 'observations.npy', d['y'].numpy()); np.savez_compressed(h / 'truth_for_evaluation.npz', alpha=d['alpha'].numpy(), beta=d['beta'].numpy())
    m = J.Model(); m.load_state_dict(torch.load(PRE, weights_only=False)['model']); m.eval()
    with torch.no_grad(): mu, L, _ = m(d['y'])
    (WORK / 'out').mkdir(parents=True, exist_ok=True); write_inputs(WORK / 'in.bin', d['y'].numpy(), mu.numpy(), L); print('protocol written', sha(ROOT / 'protocol.json'))


def _hmc(i): return hmc_summary(WORK / 'out', i)[:2]


def _predict(k):
    from rk4_posterior import load, summarize
    torch.set_num_threads(1); path, y, tag = k; return tag, summarize(load(path), y, 4000, 77)


def boot_ci(f, n, seed=BOOT, B=5000):
    ix = np.random.default_rng(seed).integers(0, n, (B, n)); return np.quantile([f(i) for i in ix], [.025, .975]).tolist()


def score(p, t):
    o = {}
    for k in ('alpha', 'beta', 'R'):
        e = np.square(p[k + '_mean'] - t[k]).reshape(len(t['alpha']), -1).mean(1); c = ((t[k] >= p[k + '_lo90']) & (t[k] <= p[k + '_hi90'])).reshape(len(e), -1).mean(1)
        o[k] = {'rmse': float(np.sqrt(e.mean())), 'coverage90': float(c.mean()), 'bias': float((p[k + '_mean'] - t[k]).mean())}
    o['alpha'].update(correlation=float(np.corrcoef(p['alpha_mean'], t['alpha'])[0, 1]), slope=float(np.polyfit(t['alpha'], p['alpha_mean'], 1)[0])); return o


def evaluate():
    paths = {f'seed{s}': ROOT / f'seed{s}' / 'model.pt' for s in SEEDS}
    val = {k: json.loads((p.parent / 'complete.json').read_text())['best'] for k, p in paths.items()}; main = min(val, key=val.get)
    (ROOT / 'selection.json').write_text(json.dumps({'validation': val, 'main_model': main, 'sha256': {k: sha(p) for k, p in paths.items()}, 'test_generated': False}, indent=2))
    with Pool(2) as pool:
        rows, H = zip(*pool.map(_hmc, range(HMC_N), chunksize=8)); fail = [r['case'] for r in rows if not r['passed']]
        (ROOT / 'hmc/convergence.json').write_text(json.dumps({'failed': fail, 'max_rhat': max(r['max_rhat'] for r in rows), 'min_bulk_ess': min(r['min_bulk_ess'] for r in rows), 'min_tail_ess': min(r['min_tail_ess'] for r in rows), 'cases': list(rows)}, indent=1))
        print('HMC failed cases', fail, flush=True)
        if fail: raise SystemExit('rerun the failed cases as the protocol says, then evaluate again')
        H = {k: np.array([h[k] for h in H]) for k in H[0]}; np.savez_compressed(ROOT / 'hmc/hmc_predictions.npz', **{k: v.astype(np.float32) for k, v in H.items()})
        d = R.simulate(TEST_N, TEST_SEED); y = d['y'].numpy(); t = {k: d[k].numpy() for k in ('alpha', 'beta')}; t['R'] = t['beta'] / t['alpha'][:, None]
        yh = np.load(ROOT / 'hmc/observations.npy'); allm = {**paths, 'old_wake': OLD}
        P = dict(pool.imap_unordered(_predict, [(p, y, k) for k, p in allm.items()] + [(p, yh, k + '|hmc') for k, p in allm.items()]))
    np.savez_compressed(ROOT / 'test_truth.npz', y=y, **t)
    for k in allm: np.savez_compressed(ROOT / f'{k}_test_predictions.npz', **{a: b.astype(np.float32) for a, b in P[k].items()})
    res = {'main_model': main, 'validation': val, 'test': {k: score(P[k], t) for k in allm}}
    res['test']['prior_mean_alpha_rmse'] = float(np.sqrt(np.square(.2 * np.exp(.02) - t['alpha']).mean()))
    for k, name in (('alpha', 'alpha'), ('beta', 'beta'), ('R', 'R')):
        v = np.array([res['test'][f'seed{s}'][k]['rmse'] for s in SEEDS]); c = np.array([res['test'][f'seed{s}'][k]['coverage90'] for s in SEEDS])
        res.setdefault('Q1_stability', {})[name] = {'rmse_mean': float(v.mean()), 'rmse_sd': float(v.std(ddof=1)), 'rmse_range_pct': float(100 * (v.max() - v.min()) / v.mean()), 'coverage_mean': float(c.mean()), 'coverage_range': [float(c.min()), float(c.max())]}
    res['Q2_vs_old'] = {}
    for k in ('alpha', 'beta'):
        e = {m: np.square(P[m][k + '_mean'] - t[k]).reshape(TEST_N, -1).mean(1) for m in (main, 'old_wake')}; r = lambda i: float(np.sqrt(e[main][i].mean() / e['old_wake'][i].mean()))
        ci = boot_ci(r, TEST_N, B=2000); res['Q2_vs_old'][k] = {'rmse_ratio_main_over_old': r(slice(None)), 'ci95': ci, 'non_inferior': ci[1] < 1.01}
    res['Q3_gap_to_exact'] = {}
    mix = lambda ps, k: {'mean': np.mean([p[k + '_mean'] for p in ps], 0)}
    P['ensemble|hmc'] = {f'{k}_mean': mix([P[f'seed{s}|hmc'] for s in SEEDS], k)['mean'] for k in ('alpha', 'beta')}; P['ensemble'] = {f'{k}_mean': mix([P[f'seed{s}'] for s in SEEDS], k)['mean'] for k in ('alpha', 'beta')}
    for m in [*allm, 'ensemble']:
        res['Q3_gap_to_exact'][m] = {}
        for k in ('alpha', 'beta'):
            D = np.square(P[m + '|hmc'][k + '_mean'] - H[k + '_mean']).reshape(HMC_N, -1).mean(1); V = H[k + '_var'].reshape(HMC_N, -1).mean(1); f = lambda i: float(1 - np.sqrt(V[i].mean() / (V[i].mean() + D[i].mean())))
            res['Q3_gap_to_exact'][m][k] = {'achievable_rmse_reduction': f(slice(None)), 'ci95': boot_ci(f, HMC_N)}
    th = np.load(ROOT / 'hmc/truth_for_evaluation.npz'); res['hmc_cases_against_truth'] = {'hmc_alpha_slope': float(np.polyfit(th['alpha'], H['alpha_mean'], 1)[0]), 'hmc_alpha_r': float(np.corrcoef(th['alpha'], H['alpha_mean'])[0, 1]),
        'hmc_alpha_rmse': float(np.sqrt(np.square(H['alpha_mean'] - th['alpha']).mean())), 'expected_alpha_rmse': float(np.sqrt(H['alpha_var'].mean())), **{f'{m}_alpha_slope': float(np.polyfit(th['alpha'], P[m + '|hmc']['alpha_mean'], 1)[0]) for m in [*allm, 'ensemble']}}
    res['ensemble_test_rmse'] = {k: float(np.sqrt(np.square(P['ensemble'][k + '_mean'] - t[k]).mean())) for k in ('alpha', 'beta')}
    np.savez_compressed(ROOT / 'hmc/vae_alpha_means.npz', **{m: P[m + '|hmc']['alpha_mean'] for m in [*allm, 'ensemble']})
    (ROOT / 'results.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('stage', choices=['protocol', 'evaluate']); {'protocol': protocol, 'evaluate': evaluate}[a.parse_args().stage]()
