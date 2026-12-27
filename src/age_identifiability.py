"""Which parameters of the two-age household model can be estimated, and from which data? Protocol: results_age/PROTOCOL.md
usage: age_identifiability.py data | hmc | summary | scores | fisher | noage"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
import age as A, age_posterior as H, household as M, household_posterior as HP
from age_information import information, spread
OUT = A.ROOT / 'results_age/identifiability_20261226'; RAW = Path('/tmp/age_identifiability'); N = 32; ROUNDS = list(range(15, 121, 15)); SEED = 1800210; GOAL = .95          # target acceptance; .85 gave divergences (PROTOCOL.md, changes)
DESIGNS = {'G': (True, [], [], []), 'GD': (True, ROUNDS, [A.BOTH] * 8, [250] * 8)}; ARMS = {'model': 'data simulated from the equations used in the analysis', 'exact': 'data simulated person by person, 100,000 people'}
KEYS = ('log_alpha', 'logit_sar', 'psi', 'log_q', 'logit_eps', 'log_beta'); PRIOR = {'log_alpha': .2, 'logit_sar': .6, 'psi': .4, 'log_q': .4, 'logit_eps': .6, 'log_beta': np.sqrt(.25 ** 2 + .05 ** 2 * np.arange(120))}


def data():
    rng = np.random.default_rng(1800200); z = rng.normal(size=(N, A.P)); o = {'z': z}
    for arm in ARMS: X, Y, _ = A.curve(z, ROUNDS) if arm == 'model' else A.simulate_exact(z, ROUNDS, 1800201); o |= {f'{arm}_infections': X, f'{arm}_y': A.report(X, rng), f'{arm}_GD': A.survey(Y, [250] * 8, [A.BOTH] * 8, rng)}
    OUT.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT / 'data.npz', **o)


def hmc():
    q = np.load(OUT / 'data.npz'); t = time.time()
    for arm in ARMS:
        for d, (ages, days, kinds, _) in DESIGNS.items():
            f, o = RAW / f'{arm}_{d}.bin', RAW / f'{arm}_{d}'
            if not f.exists(): H.prepare(f.with_suffix('.tmp'), q[f'{arm}_y'], ages, days, kinds, q[f'{arm}_{d}'] if days else None); f.with_suffix('.tmp').rename(f)
            print(arm, d, 'coordinates', f'{time.time() - t:.0f} s', flush=True); H.run(f, o, N, 400, 1000, SEED, goal=GOAL); print(arm, d, f'{time.time() - t:.0f} s', flush=True)


def one(f, o, a, draws, seed, goal):
    o.mkdir(parents=True, exist_ok=True)
    if not (o / f'{a:04d}.json').exists(): subprocess.run([str(H.EXE), str(f), str(o), str(a), str(N), str(a + 1), '800', str(draws), str(seed), str(goal)], check=True, stdout=subprocess.DEVNULL)


def job(x):
    """Summary of one posterior; repeats the run with a smaller step or more draws until the criteria hold."""
    arm, d, a = x; goal, draws, seed, o, redo = GOAL, 1000, SEED, RAW / f'{arm}_{d}', []
    while True:
        z, j = H.load(o, a); k = H.check(z)
        if k['max_rhat'] < 1.01 and min(k['min_bulk_ess'], k['min_tail_ess']) >= 400 and not j['divergences']: return H.summary(z), j | k | {'seed': seed}, redo
        redo.append((arm, d, a, k['max_rhat'], min(k['min_bulk_ess'], k['min_tail_ess']), j['divergences'])); goal, draws, seed = .98 if j['divergences'] else goal, 2 * draws, seed + 1; o = RAW / f'{arm}_{d}_{seed}'; assert seed < SEED + 5, x; one(RAW / f'{arm}_{d}.bin', o, a, draws, seed, goal)


def accepted(arm, d, a):
    """Draws of the accepted run of an outbreak."""
    for seed in range(SEED + 4, SEED, -1):
        if (RAW / f'{arm}_{d}_{seed}/{a:04d}.json').exists(): return H.load(RAW / f'{arm}_{d}_{seed}', a)[0]
    return H.load(RAW / f'{arm}_{d}', a)[0]


def summary():
    from multiprocessing import get_context
    todo = [(arm, d, a) for arm in ARMS for d in DESIGNS for a in range(N)]
    with get_context('spawn').Pool(2) as pool: R = pool.map(job, todo, 2)
    rows = {}; redo = [r for x in R for r in x[2]]
    for arm in ARMS:
        for d in DESIGNS: S = [r for x, r in zip(todo, R) if x[:2] == (arm, d)]; rows |= {f'{arm}_{d}_{k}': np.array([s[0][k] for s in S]) for k in S[0][0]} | {f'{arm}_{d}_{k}': np.array([s[1][k] for s in S]) for k in S[0][1]}
    np.savez_compressed(OUT / 'posteriors.npz', **rows); (OUT / 'repeated_runs.json').write_text(json.dumps(redo, indent=1)); print(len(redo), 'runs repeated')


def table(g, true, prior, pick):
    """g(parameter, statistic) -> outbreaks (x days). SD ratio, RMSE ratio, coverage and slope with bootstrap intervals over outbreaks."""
    def ci(f, *x): b = [f(*(v[i] for v in x)) for i in pick]; return [float(f(*x)), *(float(v) for v in np.quantile(b, [.025, .975]))]
    r = {}
    for k, t in true.items():
        n = len(t); v = np.atleast_1d(prior[k]) ** 2; sq = lambda x: (x ** 2).reshape(n, -1); w = g(k, 'mean').reshape(n, -1); u = t.reshape(n, -1)
        r[k] = {'sd_ratio': ci(lambda a: np.sqrt(a.mean() / v.mean()), sq(g(k, 'sd'))), 'rmse_ratio': ci(lambda a: np.sqrt(a.mean() / v.mean()), sq(g(k, 'mean') - t)), 'coverage90': ci(np.mean, ((t >= g(k, 'lo')) & (t <= g(k, 'hi'))).reshape(n, -1).astype(float)), 'bias': ci(np.mean, w - u), 'slope': ci(lambda a, b: ((a - a.mean(0)) * (b - b.mean(0))).sum() / ((a - a.mean(0)) ** 2).sum(), u, w)}
    return r


def scores():
    """Compare the posteriors with the true parameters (first use of the true values) and with the Fisher approximation at the same parameters."""
    q, s = np.load(OUT / 'data.npz'), np.load(OUT / 'posteriors.npz'); true = H.natural(q['z']); pick = np.random.default_rng(1).integers(N, size=(2000, N)); o = {}; fish = {d: [] for d in DESIGNS}
    for z in q['z']:
        for d, (ages, days, kinds, m) in DESIGNS.items(): F = information(z, days, kinds); fish[d].append(spread(F[0] + F[1] * ages + sum((k * v for k, v in zip(m, F[2:])), np.zeros((A.P, A.P)))))
    for arm in ARMS:
        o[arm] = {}
        for d in DESIGNS: g = lambda k, w: s[f'{arm}_{d}_{k}_{w}']; o[arm][d] = table(g, true, PRIOR, pick) | {'fisher_sd_ratio': np.sqrt(np.mean(fish[d], 0)).tolist(), 'divergences': int(s[f'{arm}_{d}_divergences'].sum()), 'max_rhat': float(s[f'{arm}_{d}_max_rhat'].max()), 'min_ess': float(min(s[f'{arm}_{d}_min_bulk_ess'].min(), s[f'{arm}_{d}_min_tail_ess'].min()))}
    (OUT / 'results.json').write_text(json.dumps(o, indent=1))
    for arm in ARMS:
        for m in ('sd_ratio', 'rmse_ratio', 'coverage90', 'slope'): print(arm, m); [print('  ', d.ljust(3), '  '.join(f'{k} {o[arm][d][k][m][0]:.2f} [{o[arm][d][k][m][1]:.2f}, {o[arm][d][k][m][2]:.2f}]' for k in KEYS)) for d in DESIGNS]
    print('fisher', {d: np.round(o['model'][d]['fisher_sd_ratio'], 2).tolist() for d in DESIGNS}); print({(a, d): (o[a][d]['divergences'], round(o[a][d]['max_rhat'], 4), round(o[a][d]['min_ess'])) for a in ARMS for d in DESIGNS})


def noage():
    """The same outbreaks (GD, both arms) analysed with the household model that ignores age: totals of the reports, households without the ages of their members."""
    q = np.load(OUT / 'data.npz'); t, s0, s1, i = A.states(); c, a, _ = A.types(); n, s = (c + a)[t], s0 + s1; ix = {k: j for j, k in enumerate(zip(*M.states()))}; to = np.array([ix[k] for k in zip(n, s, i)]); true = {k: v for k, v in H.natural(q['z']).items() if k in ('log_alpha', 'logit_sar', 'psi', 'log_beta')}; pick = np.random.default_rng(1).integers(N, size=(2000, N)); o, keep, redo = {}, {}, []
    for arm in ARMS:
        C = np.zeros((N, 8, M.J)); np.add.at(np.moveaxis(C, -1, 0), to, np.moveaxis(q[f'{arm}_GD'], -1, 0)); y = q[f'{arm}_y'][:, :120]; f = RAW / f'noage_{arm}.bin'
        if not f.exists(): HP.prepare(f.with_suffix('.tmp'), y, ROUNDS, [M.BOTH] * 8, C); f.with_suffix('.tmp').rename(f)
        HP.run(f, RAW / f'noage_{arm}', N, seed=SEED + 50); S = []
        for a_ in range(N):
            r, draws, seed, goal = RAW / f'noage_{arm}', 1000, SEED + 50, .85
            while True:
                z, j = HP.load(r, a_); k = HP.check(z)
                if k['max_rhat'] < 1.01 and min(k['min_bulk_ess'], k['min_tail_ess']) >= 400 and not j['divergences']: S.append(HP.summary(z)); break
                redo.append((arm, a_, k['max_rhat'], j['divergences'])); goal, draws, seed = .95 if j['divergences'] else goal, 2 * draws, seed + 1; r = RAW / f'noage_{arm}_{seed}'; r.mkdir(parents=True, exist_ok=True); assert seed < SEED + 55
                if not (r / f'{a_:04d}.json').exists(): subprocess.run([str(HP.EXE), str(f), str(r), str(a_), str(N), str(a_ + 1), '800', str(draws), str(seed), str(goal)], check=True, stdout=subprocess.DEVNULL)
        W = {k: np.array([s_[k] for s_ in S]) for k in S[0]}; keep |= {f'{arm}_{k}': v for k, v in W.items()}; o[arm] = table(lambda k, w: W[f'{k}_{w}'], true, PRIOR, pick)
        for m in ('sd_ratio', 'rmse_ratio', 'coverage90', 'bias'): print(arm, m, '  '.join(f'{k} {o[arm][k][m][0]:.2f} [{o[arm][k][m][1]:.2f}, {o[arm][k][m][2]:.2f}]' for k in true), flush=True)
    np.savez_compressed(OUT / 'posteriors_without_age.npz', **keep); (OUT / 'results_without_age.json').write_text(json.dumps(o | {'repeated': redo}, indent=1))


def fisher():
    """Approximate posterior SDs for 256 outbreaks: combinations of counts with and without ages and of household tests; and with an unknown ratio of the reporting rates of children and adults."""
    rng = np.random.default_rng(1800300); o = {}; R = len(ROUNDS)
    for c in range(256):
        z = rng.normal(size=A.P); F = information(z, ROUNDS * 3, [A.PCR] * R + [A.BLOOD] * R + [A.BOTH] * R, ('ratio',)); Y, G = F[0], F[1]; p, b, w = F[2:2 + R], F[2 + R:2 + 2 * R], F[2 + 2 * R:]
        for tag, k in (('', slice(0, A.P)), ('_ratio', slice(0, A.P + 1))):
            for name, S in (('T', Y), ('G', Y + G), ('TB', Y + 2000 * b[-1]), ('GB', Y + G + 2000 * b[-1]), ('TC', Y + 250 * sum(p)), ('GC', Y + G + 250 * sum(p)), ('TD', Y + 250 * sum(w)), ('GD', Y + G + 250 * sum(w))): o.setdefault(name + tag, []).append(spread(S[k, k]))
    np.savez_compressed(OUT / 'fisher.npz', **{k: np.array(v) for k, v in o.items()}); print('posterior SD / prior SD: alpha, SAR, psi, q, eps, path (, reporting ratio)'); [print(k.ljust(9), np.round(np.sqrt(np.mean(v, 0)), 2)) for k, v in o.items()]


if __name__ == '__main__': RAW.mkdir(parents=True, exist_ok=True); [globals()[k]() for k in sys.argv[1:]]
