"""Which parameters of the household model can be estimated, and from which data? Protocol: results_household/identifiability_20261226/PROTOCOL.md
usage: household_identifiability.py data | hmc | summary | scores | fisher"""
import json, sys, time
from pathlib import Path
import numpy as np
import household as M, household_posterior as H
from household_information import information, spread
OUT = M.ROOT / 'results_household/identifiability_20261226'; RAW = Path('/tmp/household_identifiability'); N = 32; ROUNDS = list(range(15, 121, 15))
DESIGNS = {'A': ([], [], []), 'B': ([120], [M.BLOOD], [2000]), 'C': (ROUNDS, [M.PCR] * 8, [250] * 8), 'D': (ROUNDS, [M.BOTH] * 8, [250] * 8)}
ARMS = {'model': 'data simulated from the equations used in the analysis', 'exact': 'data simulated person by person, 100,000 people'}


def data():
    rng = np.random.default_rng(1700200); z = rng.normal(size=(N, M.P)); o = {'z': z}
    for arm in ARMS:
        X, Y, _ = M.curve(z, ROUNDS) if arm == 'model' else M.simulate_exact(z, ROUNDS, 1700201); o[f'{arm}_infections'] = X; o[f'{arm}_y'] = M.report(X, rng)
        for d, (days, kinds, m) in DESIGNS.items():
            if days: o[f'{arm}_{d}'] = M.survey(Y[:, [ROUNDS.index(t) for t in days]], m, kinds, rng)
    OUT.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT / 'data.npz', **o)


def hmc():
    q = np.load(OUT / 'data.npz'); t = time.time()
    for arm in ARMS:
        for d, (days, kinds, _) in DESIGNS.items():
            f, o = RAW / f'{arm}_{d}.bin', RAW / f'{arm}_{d}'
            if not f.exists(): H.prepare(f.with_suffix('.tmp'), q[f'{arm}_y'], days, kinds, q[f'{arm}_{d}'] if days else None); f.with_suffix('.tmp').rename(f)
            H.run(f, o, N, seed=1700210); print(arm, d, f'{time.time() - t:.0f} s', flush=True)


def job(x):
    """Summary of one posterior; repeats the run with a smaller step or more draws until the criteria hold."""
    arm, d, a = x; goal, draws, seed, o, redo = .85, 1000, 1700210, RAW / f'{arm}_{d}', []
    while True:
        z, j = H.load(o, a); k = H.check(z)
        if k['max_rhat'] < 1.01 and min(k['min_bulk_ess'], k['min_tail_ess']) >= 400 and not j['divergences']: return H.summary(z), j | k, redo
        redo.append((arm, d, a, k['max_rhat'], j['divergences'])); goal, draws, seed = .95 if j['divergences'] else goal, 2 * draws, seed + 1; o = RAW / f'{arm}_{d}_{seed}'; assert seed < 1700215, x; one(RAW / f'{arm}_{d}.bin', o, a, draws, seed, goal)


def summary():
    from multiprocessing import get_context
    todo = [(arm, d, a) for arm in ARMS for d in DESIGNS for a in range(N)]
    with get_context('spawn').Pool(2) as pool: R = pool.map(job, todo, 4)
    rows = {}; redo = [r for x in R for r in x[2]]
    for arm in ARMS:
        for d in DESIGNS: S = [r for x, r in zip(todo, R) if x[:2] == (arm, d)]; rows |= {f'{arm}_{d}_{k}': np.array([s[0][k] for s in S]) for k in S[0][0]} | {f'{arm}_{d}_{k}': np.array([s[1][k] for s in S]) for k in S[0][1]}
    np.savez_compressed(OUT / 'posteriors.npz', **rows); (OUT / 'repeated_runs.json').write_text(json.dumps(redo, indent=1)); print(len(redo), 'runs repeated')


def one(f, o, a, draws, seed, goal):
    import subprocess; o.mkdir(parents=True, exist_ok=True)
    if not (o / f'{a:04d}.json').exists(): subprocess.run([str(H.EXE), str(f), str(o), str(a), str(N), str(a + 1), '800', str(draws), str(seed), str(goal)], check=True, stdout=subprocess.DEVNULL)


def scores():
    """Compare the posteriors with the true parameters (first use of the true values) and with the Fisher approximation at the same parameters."""
    q, s = np.load(OUT / 'data.npz'), np.load(OUT / 'posteriors.npz'); p = M.parameters(q['z']); true = {'log_alpha': np.log(p['alpha']), 'logit_sar': np.log(p['sar'] / (1 - p['sar'])), 'psi': p['psi'], 'log_beta': np.log(p['beta_c'])}
    prior = {'log_alpha': .2, 'logit_sar': .6, 'psi': .4, 'log_beta': np.sqrt(.25 ** 2 + .05 ** 2 * np.arange(120))}; rng = np.random.default_rng(1); pick = rng.integers(N, size=(2000, N)); o = {}

    def ci(f, *x): b = [f(*(v[i] for v in x)) for i in pick]; return [float(f(*x)), *(float(v) for v in np.quantile(b, [.025, .975]))]
    fish = {d: [] for d in DESIGNS}
    for z in q['z']:
        for d, (days, kinds, m) in DESIGNS.items(): F = information(z, days, kinds); fish[d].append(spread(F[0] + sum((k * v for k, v in zip(m, F[1:])), np.zeros((M.P, M.P)))))
    for arm in ARMS:
        o[arm] = {}
        for d in DESIGNS:
            g = lambda k, w: s[f'{arm}_{d}_{k}_{w}']; r = {'sd_ratio': [], 'rmse_ratio': [], 'coverage90': [], 'slope': []}
            for k, t in true.items():
                v = prior[k] ** 2 if np.ndim(prior[k]) else np.full(1, prior[k] ** 2); sq = lambda x: (x ** 2).reshape(N, -1); r['sd_ratio'].append(ci(lambda a: np.sqrt(a.mean() / v.mean()), sq(g(k, 'sd')))); r['rmse_ratio'].append(ci(lambda a: np.sqrt(a.mean() / v.mean()), sq(g(k, 'mean') - t)))
                r['coverage90'].append(ci(np.mean, ((t >= g(k, 'lo')) & (t <= g(k, 'hi'))).reshape(N, -1).astype(float))); u, w = (t - t.mean(0)).reshape(N, -1), g(k, 'mean').reshape(N, -1); r['slope'].append(ci(lambda a, b: ((a - a.mean(0)) * (b - b.mean(0))).sum() / ((a - a.mean(0)) ** 2).sum(), u, w))
            o[arm][d] = r | {'fisher_sd_ratio': np.sqrt(np.mean(fish[d], 0)).tolist(), 'divergences': int(s[f'{arm}_{d}_divergences'].sum()), 'max_rhat': float(s[f'{arm}_{d}_max_rhat'].max()), 'min_ess': float(min(s[f'{arm}_{d}_min_bulk_ess'].min(), s[f'{arm}_{d}_min_tail_ess'].min()))}
    (OUT / 'results.json').write_text(json.dumps({'order': list(true)} | o, indent=1))
    for arm in ARMS:
        for m in ('sd_ratio', 'rmse_ratio', 'coverage90', 'slope'): print(arm, m); [print('  ', d, '  '.join(f'{k} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]' for k, v in zip(true, o[arm][d][m]))) for d in DESIGNS]
    print('fisher', {d: np.round(o['model'][d]['fisher_sd_ratio'], 2).tolist() for d in DESIGNS})


def fisher():
    """Approximate posterior SDs for 256 outbreaks and many survey sizes; with the reporting rate known, and unknown (prior SD 0.5 on its logarithm)."""
    rng = np.random.default_rng(1700100); n, R = 256, len(ROUNDS); sizes = [50, 100, 200, 400, 800, 1600, 2000, 3200, 6400, 12800]; o = {k: [] for k in ('A', 'B', 'C', 'D', 'A_rate', 'B_rate', 'C_rate', 'D_rate')}
    for c in range(n):
        z = rng.normal(size=M.P); F = information(z, ROUNDS + ROUNDS + ROUNDS, [M.PCR] * R + [M.BLOOD] * R + [M.BOTH] * R, True); y, (p, b, w) = F[0], (F[1:1 + R], F[1 + R:1 + 2 * R], F[1 + 2 * R:])
        for tag, k in (('', slice(0, M.P)), ('_rate', slice(0, M.P + 1))):
            g = lambda F: spread(F[k, k]); o['A' + tag].append([g(y)]); o['B' + tag].append([g(y + m * b[-1]) for m in sizes]); o['C' + tag].append([g(y + m / R * sum(p)) for m in sizes]); o['D' + tag].append([g(y + m / R * sum(w)) for m in sizes])
    np.savez_compressed(OUT / 'fisher.npz', sizes=sizes, **{k: np.array(v) for k, v in o.items()})
    for k, v in o.items(): v = np.sqrt(np.mean(v, 0)); print(k, 'households', sizes if len(v) > 1 else '-', '\n', np.round(v.T, 2))


if __name__ == '__main__': globals()[sys.argv[1]]()
