"""Formal comparison of VAE, HMC and ABC-MCMC on the same 256 outbreaks.

  python src/abc_study.py protocol           settings, fixed before any ABC run on the 256 outbreaks
  python src/abc_study.py prepare            inputs from the observed counts only (no truth is read)
  python src/abc_run.py <jobs file>          the long runs (resumable)
  python src/abc_study.py collect <name>     posterior description and sampling record of one configuration
  python src/abc_study.py compare            all tables; the only stage that opens the true parameters
"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
from abc_tools import FINE, GRID, abc_case, check, describe, distance, hmc_case, paths, stack, write_input
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results_brownian/abc_mcmc_20261225'                      # everything that is kept
RAW = Path(os.environ.get('ABC_RAW', Path.home() / 'abc_raw'))   # raw draws, about 5 GB, not kept in the project
HMC_RAW = Path(os.environ.get('HMC_RAW', '/tmp/rk4hmc/out'))            # raw draws of the phase-2 HMC
OLD = ROOT / 'results_brownian/rk4_vae_20261224'                        # phase 2: data, HMC, five VAEs
N, PRIOR_VAR = 256, .04                                                 # outbreaks; prior variance of log alpha
SEEDS = (911, 912, 913, 914, 915); MAIN = 913


# ---------------------------------------------------------------- settings, fixed in advance
STANDARD = {'S_h1.5': dict(kernel=0, h=1.5, burn=60000, iters=300000), 'S_h1': dict(kernel=0, h=1., burn=100000, iters=600000), 'S_h2': dict(kernel=0, h=2., burn=60000, iters=100000), 'S_h3': dict(kernel=0, h=3., burn=60000, iters=100000)}
FACTORISED = {'F_h0.5': dict(kernel=1, h=.5, M=16, burn=10000, iters=100000), 'F_h1': dict(kernel=1, h=1., M=8, burn=10000, iters=40000), 'F_h0.25': dict(kernel=1, h=.25, M=32, burn=10000, iters=40000)}


def protocol():
    f = OUT / 'protocol.json'; assert not f.exists(), 'the protocol is already fixed'; sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    conf = {n: {**k, 'L': 10, 'proposal': 2, 'keep': 500, 'seed': 1650100 + i} for i, (n, k) in enumerate({**STANDARD, **FACTORISED}.items())}
    P = {'written_before': 'any ABC run on the 256 formal outbreaks',
         'question': 'accuracy, uncertainty, shrinkage of alpha towards its prior, distance from the exact posterior and cost of VAE, HMC and ABC-MCMC on the same outbreaks',
         'model': 'joint_rk4.py unchanged: alpha prior, Brownian log beta, one RK4 step per day, 10% reporting, negative binomial kappa=10',
         'data': {'outbreaks': N, 'seed': 1610001, 'file': 'rk4_vae_20261224/hmc/observations.npy', 'sha256': sha(OLD / 'hmc/observations.npy'), 'history': 'made and used in phase 2 for the VAE-HMC comparison; never used to choose any ABC setting'},
         'information': 'inference sees observed counts only; true parameters are opened in the compare stage only',
         'abc': {'summaries': 'twelve ten-day totals on the variance-stabilising scale of their own reporting noise', 'distance': 'Euclidean on that scale', 'tolerance': 'h in units of the reporting noise; ball radius h*sqrt(14) for the standard kernel, Gaussian SD h for the factorised kernel',
                 'standard': 'one simulated data set per proposal, accepted only inside the ball (Marjoram et al. 2003)', 'factorised': 'M simulated data sets per proposal, average Gaussian kernel per ten-day total, product over totals (pseudo-marginal)', 'adjusted': 'standard draws after linear regression adjustment (Beaumont et al. 2002)',
                 'proposal': 'gpCN in the at most 12 directions that move the summaries, pCN elsewhere; learned from simulations and counts in burn-in, then frozen', 'chains': 8},
         'pilot': {'data': '32 new outbreaks, seed 1640001', 'rule': 'main tolerance = smallest on the grid at which at least 90% of the pilot outbreaks pass the convergence gate that HMC has to pass; decided from counts, Rhat, ESS and time, truth never opened', 'results': 'pilot/README.md'},
         'configurations': conf, 'main': {'standard': 'S_h1.5', 'improved': 'F_h0.5'}, 'sensitivity': {'standard': ['S_h3', 'S_h2', 'S_h1.5', 'S_h1'], 'factorised': ['F_h1', 'F_h0.5', 'F_h0.25']},
         'hmc_totals': {'what': 'HMC on the ten-day totals only: the ABC posterior at tolerance zero', 'chains': 4, 'warmup': 1000, 'draws': 1500, 'step_scale': .25, 'seed': 1650201},
         'hmc_laplace': {'what': 'daily-count HMC repeated on outbreaks 0-63 with a preconditioner that owes nothing to a VAE', 'chains': 4, 'warmup': 1000, 'draws': 1500, 'step_scale': .25, 'seed': 1650202, 'outbreaks': 64},
         'gate': 'max Rhat<1.01 and min bulk/tail ESS>=400 over 121 latent coordinates, 120 log beta and 120 log R; relaxed level Rhat<1.05 and ESS>=100 also reported', 'budget': 'fixed; no reruns for ABC. Outbreaks that fail stay in every table and are counted; results on outbreaks where all methods passed are given as a check',
         'hmc_not_converged': 'rerun with step scale 0.125 and 6000 draws', 'vae': {'main_seed': MAIN, 'others': 'range over seeds 911-915', 'draws': 4000},
         'metrics': ['RMSE, MAE, bias, correlation, CRPS of alpha, beta(t), R(t)', 'coverage of central 50, 80, 90, 95% intervals, width of 90%', 'log alpha: slope of estimate on truth = r^2 / slope of truth on estimate; posterior/prior variance', 'mean shift in posterior SDs, SD ratio, 1-Wasserstein to daily HMC and to totals-only HMC', 'acceptance, Rhat, ESS, simulations, seconds, memory'],
         'bootstrap': {'resamples': 5000, 'seed': 1650001, 'unit': 'outbreak'}, 'examples': 'six outbreaks at evenly spaced ranks (22nd to 235th) of total reports', 'timed_configurations': ['S_h1.5', 'S_h1', 'F_h0.5'], 'timing': 'eight outbreaks at evenly spaced ranks, one core, nothing else running',
         'code_sha256': {n: sha(ROOT / 'src' / n) for n in ('abc_mcmc.cpp', 'abc_model.hpp', 'abc_simd.hpp', 'joint_core_rk4_totals.cpp', 'joint_hmc_rk4_totals.cpp')}}
    f.write_text(json.dumps(P, indent=2)); print('protocol sha256', sha(f))


def jobs():
    """Job list for abc_run.py, most important first."""
    from abc_tools import EXE
    P = json.loads((OUT / 'protocol.json').read_text()); J = {}
    for n, k in P['configurations'].items(): o = str(RAW / 'formal' / n); J[n] = {'name': n, 'out': o, 'n': N, 'command': [EXE, str(RAW / 'formal.bin'), o, '{first}', '{stride}', str(N), *[f'{a}={v}' for a, v in k.items()]]}
    for n, exe, inp, m in (('hmc_totals', '/tmp/hmc_totals10', 'formal_totals.bin', N), ('hmc_laplace', '/tmp/joint_hmc_rk4', 'formal_hmc.bin', 64)): q = P[n]; o = str(RAW / 'formal' / n); J[n] = {'name': n, 'out': o, 'n': m, 'command': [str(ROOT / 'src/hmc_part.sh'), exe, str(RAW / inp), o, '{first}', '{stride}', str(m), str(q['warmup']), str(q['draws']), str(q['seed']), str(q['step_scale'])]}
    (RAW / 'runs').mkdir(parents=True, exist_ok=True); (RAW / 'runs/formal.json').write_text(json.dumps([J[n] for n in ('S_h1.5', 'F_h0.5', 'hmc_totals', 'S_h1', 'hmc_laplace', 'S_h2', 'S_h3', 'F_h1', 'F_h0.25')], indent=1)); print('formal.json written')


# ---------------------------------------------------------------- inputs
def totals(y, L=10):
    """Totals over L days, stored on the first day of each block (input format of joint_hmc_rk4_totals)."""
    o = np.zeros_like(y, float); o[..., ::L] = np.add.reduceat(y, np.arange(0, 120, L), -1); return o


def prepare():
    from identifiability_noisy import laplace
    y = np.load(OLD / 'hmc/observations.npy').astype(float); assert y.shape == (N, 120); write_input(RAW / 'formal.bin', y)
    pre = []                                                            # HMC preconditioner: Laplace approximation from counts, no VAE involved
    with np.errstate(all='ignore'):
        for v in y: pre.append(laplace(v, .05))
    for name, data in (('formal_hmc.bin', y), ('formal_totals.bin', totals(y))):
        with open(RAW / name, 'wb') as f:
            np.int32(N).tofile(f)
            for v, (w, A) in zip(data, pre): v.tofile(f); w.tofile(f); np.ascontiguousarray(A).tofile(f)
    print('inputs written')


# ---------------------------------------------------------------- posterior descriptions
def vae_cases(seed, y, draws=4000):
    """Independent joint draws from q(z|y), described with exactly the same code as the MCMC draws."""
    import torch, brownian_joint_iwae as I
    from rk4_posterior import load
    torch.set_num_threads(1); m = load(OLD / f'seed{seed}/model.pt'); torch.manual_seed(1650000 + seed); rows = []
    with torch.no_grad():
        for v in torch.as_tensor(y, dtype=torch.float32): w, _ = I.draw(m(v[None]), m.A, draws); lb, la = paths(w[:, 0].numpy().astype(float)); rows.append(describe(la, lb))
    return stack(rows)


COMPACT = ('cases', 'alpha_fine', 'log_alpha_mean', 'log_alpha_var', 'corr_alpha_beta', *[f'{k}_{q}' for k in ('alpha', 'beta', 'R') for q in ('mean', 'var', 'lo90', 'hi90')])


def keep(name, A):
    """Full description (with daily quantile grids) stays with the raw draws; the compact one goes into the project."""
    for folder in (RAW / 'summaries', OUT / 'summaries'): folder.mkdir(exist_ok=True, parents=True)
    np.savez(RAW / 'summaries' / f'{name}.npz', **A); np.savez_compressed(OUT / 'summaries' / f'{name}.npz', **{k: A[k] for k in COMPACT if k in A})


def collect(name):
    (OUT / 'diagnostics').mkdir(exist_ok=True, parents=True); info = []
    if name.startswith('vae'): A = vae_cases(int(name[3:]), np.load(OLD / 'hmc/observations.npy'))
    else:
        folder = HMC_RAW if name == 'hmc' else RAW / 'formal' / name; ids = [i for i in range(N) if (folder / f'{i:04d}.json').exists() and (folder / f'{i:04d}.bin').exists()]; rows, adj = [], []
        for i in ids:
            again = name.startswith('hmc_') and (RAW / 'formal' / f'{name}_rerun' / f'{i:04d}.json').exists()      # protocol: HMC outbreaks that fail the gate are rerun once, longer
            r = hmc_case(RAW / 'formal' / f'{name}_rerun' if again else folder, i) if name.startswith('hmc') else abc_case(folder, i, adjusted=name.startswith('S')); r[1]['rerun'] = again; rows.append(r[0]); info.append({'case': i, **{k: v for k, v in r[1].items() if k != 'case'}})
            if len(r) == 3: adj.append(r[2])
        A = stack(rows); A['cases'] = np.array(ids)
        if adj: B = stack(adj); B['cases'] = A['cases']; keep(f'{name}_adjusted', B)
        (OUT / 'diagnostics' / f'{name}.json').write_text(json.dumps(info))
    keep(name, A); print(name, len(A['alpha_mean']), 'outbreaks', sum(r['passed'] for r in info) if info else '', flush=True)


def summary(name): d = np.load(RAW / 'summaries' / f'{name}.npz'); return {k: d[k] for k in d.files}
def diagnostics_of(name): return json.loads((OUT / 'diagnostics' / f'{name}.json').read_text())


# ---------------------------------------------------------------- accuracy, uncertainty, shrinkage: one row per outbreak
LEVELS = (.5, .8, .9, .95)


def crps(grid, p, t):
    """Continuous ranked probability score from posterior quantiles: twice the mean pinball loss."""
    p = p.reshape(-1, *[1] * (grid.ndim - 2)); return 2 * np.mean((np.where(t[:, None] < grid, 1., 0.) - p[None]) * (grid - t[:, None]), 1)


def per_outbreak(A, t):
    o = {}
    for k in ('alpha', 'beta', 'R'):
        flat = lambda v: v if v.ndim == 1 else v.mean(1)
        m, x = A[k + '_mean'].astype(float), t[k]; g = (A['alpha_fine'] if k == 'alpha' else A[k + '_grid']).astype(float); p = FINE if k == 'alpha' else GRID
        o |= {f'{k}_se': flat((m - x) ** 2), f'{k}_ae': flat(np.abs(m - x)), f'{k}_err': flat(m - x), f'{k}_width90': flat(A[k + '_hi90'].astype(float) - A[k + '_lo90']), f'{k}_crps': flat(crps(g, p, x)), f'{k}_var': flat(A[k + '_var'].astype(float))}
        for q in LEVELS: lo, hi = (np.stack([np.interp((1 + s * q) / 2, p, r) for r in g]) if k == 'alpha' else g[:, int(round((1 + s * q) / 2 * 40)) - 1] if q != .9 else A[k + ('_lo90' if s < 0 else '_hi90')] for s in (-1, 1)); o[f'{k}_cov{int(q * 100)}'] = flat(((x >= lo) & (x <= hi)).astype(float))
        # sums for pooled correlation and slope over outbreaks and days
        M, X = m.reshape(len(m), -1), x.reshape(len(m), -1); o |= {f'{k}_sm': M.mean(1), f'{k}_sx': X.mean(1), f'{k}_smm': (M * M).mean(1), f'{k}_sxx': (X * X).mean(1), f'{k}_smx': (M * X).mean(1)}
        if k != 'alpha': o[f'{k}_within'] = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(M, X)])
    la = np.log(t['alpha']); o |= {'la_true': la, 'la_mean': A['log_alpha_mean'].astype(float), 'la_var': A['log_alpha_var'].astype(float)}
    return o


def score(o, ix=slice(None)):
    """Every reported number from per-outbreak rows; ix = bootstrap resample."""
    s = {}
    for k in ('alpha', 'beta', 'R'):
        a = lambda n: o[f'{k}_{n}'][ix].mean(); s |= {f'{k}_rmse': np.sqrt(a('se')), f'{k}_mae': a('ae'), f'{k}_bias': a('err'), f'{k}_width90': a('width90'), f'{k}_crps': a('crps'), **{f'{k}_cov{int(q * 100)}': a(f'cov{int(q * 100)}') for q in LEVELS}}
        cov, vm, vx = a('smx') - a('sm') * a('sx'), a('smm') - a('sm') ** 2, a('sxx') - a('sx') ** 2; s |= {f'{k}_corr': cov / np.sqrt(vm * vx), f'{k}_slope': cov / vx, f'{k}_calib_slope': cov / vm}
        if k != 'alpha': s[f'{k}_corr_within'] = a('within')
    x, m, v = o['la_true'][ix], o['la_mean'][ix], o['la_var'][ix]; c = np.mean((x - x.mean()) * (m - m.mean()))
    s |= {'loga_slope': c / x.var(), 'loga_corr': c / np.sqrt(x.var() * m.var()), 'loga_r2': c * c / (x.var() * m.var()), 'loga_calib_slope': c / m.var(), 'loga_contraction': 1 - v.mean() / PRIOR_VAR, 'loga_sd_ratio': np.sqrt(v.mean() / PRIOR_VAR), 'loga_spread': m.std() / np.sqrt(PRIOR_VAR)}
    return {k: float(v) for k, v in s.items()}


def vs_reference(A, B, ix=slice(None)):
    """Distance of posterior A from posterior B on the same outbreaks."""
    d = distance(A, B); s = {}
    for k in ('alpha', 'beta', 'R'):
        D = np.square(A[k + '_mean'].astype(float) - B[k + '_mean']).reshape(len(A['alpha_mean']), -1).mean(1)[ix].mean(); V = B[k + '_var'].astype(float).reshape(len(A['alpha_mean']), -1).mean(1)[ix].mean()
        s |= {f'{k}_shift': np.sqrt(d[k + '_shift2'][ix].mean()), f'{k}_sd_ratio': np.median(d[k + '_sd_ratio'][ix]), f'{k}_w1': d[k + '_w1'][ix].mean(), f'{k}_removable': 1 - np.sqrt(V / (V + D)), f'{k}_mean_corr': np.corrcoef(A[k + '_mean'][ix].ravel(), B[k + '_mean'][ix].ravel())[0, 1]}
    s['corr_ab_diff'] = np.sqrt(np.mean((A['corr_alpha_beta'][ix] - B['corr_alpha_beta'][ix]) ** 2)); return {k: float(v) for k, v in s.items()}


def bootstrap(n, B=5000, seed=1650001): return np.random.default_rng(seed).integers(0, n, (B, n))
def interval(v): return [float(x) for x in np.quantile(v, [.025, .975], axis=0)]


def evaluate(posteriors, truth, reference='hmc', extra_reference=None, B=5000):
    """posteriors: name -> description arrays on the same outbreaks. Point values with 95% bootstrap intervals over outbreaks,
    paired differences from the reference, and distances between posteriors (these need no truth)."""
    n = len(truth['alpha']); ix = bootstrap(n, B); rows = {k: per_outbreak(A, truth) for k, A in posteriors.items()}; out = {'outbreaks': n, 'scores': {}, 'paired_ratio_to_reference': {}, 'vs_reference': {}}
    boot = {k: [score(o, i) for i in ix] for k, o in rows.items()}
    for k, o in rows.items():
        s = score(o); out['scores'][k] = {q: {'value': v, 'ci95': interval([b[q] for b in boot[k]])} for q, v in s.items()}
        if k != reference:
            r = score(rows[reference]); w = {}
            for q in ('alpha_rmse', 'beta_rmse', 'R_rmse', 'alpha_mae', 'beta_mae', 'R_mae', 'alpha_crps', 'beta_crps', 'R_crps', 'alpha_width90', 'beta_width90', 'R_width90'): w[q + '_ratio'] = {'value': s[q] / r[q], 'ci95': interval([a[q] / b[q] for a, b in zip(boot[k], boot[reference])])}
            for q in ('alpha_cov90', 'beta_cov90', 'R_cov90', 'loga_slope', 'loga_calib_slope', 'loga_r2', 'loga_contraction'): w[q + '_difference'] = {'value': s[q] - r[q], 'ci95': interval([a[q] - b[q] for a, b in zip(boot[k], boot[reference])])}
            out['paired_ratio_to_reference'][k] = w
    for tag, ref in (('vs_reference', reference), ('vs_' + str(extra_reference), extra_reference)):
        if ref is None: continue
        out[tag] = {}
        for k, A in posteriors.items():
            if k == ref: continue
            v = vs_reference(A, posteriors[ref]); d = [vs_reference(A, posteriors[ref], i) for i in ix[:1000]]; out[tag][k] = {q: {'value': x, 'ci95': interval([e[q] for e in d])} for q, x in v.items()}
    return out


# ---------------------------------------------------------------- example outbreaks, calibration curves, all tables
def example_ids(y): return np.argsort(y.sum(1), kind='stable')[np.linspace(21, 234, 6).round().astype(int)]   # rule fixed in the protocol: evenly spaced ranks of total reports


def examples(names, y):
    """alpha draws of the six example outbreaks, for the density figure."""
    import torch, brownian_joint_iwae as I
    from abc_tools import load
    from rk4_posterior import load as load_vae
    ids = example_ids(y); o = {'cases': ids, 'total_reports': y[ids].sum(1)}
    for n in names:
        if n.startswith('vae'):
            torch.manual_seed(1650000 + int(n[3:])); m = load_vae(OLD / f'seed{n[3:]}/model.pt')
            with torch.no_grad(): o[n + '_alpha'] = np.exp(paths(I.draw(m(torch.as_tensor(y[ids], dtype=torch.float32)), m.A, 4000)[0].numpy().astype(float))[1][..., 0].T).astype(np.float32)
        else:
            f = HMC_RAW if n == 'hmc' else RAW / 'formal' / n; z = [np.fromfile(f / f'{i:04d}.bin', np.float32).reshape(-1, 122)[:, 120] if n == 'hmc' else load(f, i)[0][..., 120].ravel() for i in ids]; o[n + '_alpha'] = np.stack([.2 * np.exp(.2 * v[np.linspace(0, len(v) - 1, 4000).astype(int)]) for v in z]).astype(np.float32)
    np.savez_compressed(OUT / 'summaries/examples.npz', **o)


def coverage_curves(A, t):
    """Actual coverage of central intervals at every level the stored quantile grid allows."""
    o = {}
    for k in ('alpha', 'beta', 'R'):
        g = A['alpha_fine'][:, 4::5] if k == 'alpha' else A[k + '_grid']; lev = 1 - 2 * GRID[:19]; o[k] = {'nominal': lev.tolist(), 'actual': [float(((t[k] >= g[:, j]) & (t[k] <= g[:, 38 - j])).mean()) for j in range(19)]}
    return o


def truth(): d = np.load(OLD / 'hmc/truth_for_evaluation.npz'); a, b = d['alpha'].astype(float), d['beta'].astype(float); return {'alpha': a, 'beta': b, 'R': b / a[:, None]}


def compare():
    """Opens the true parameters. Every configuration named in protocol.json is evaluated on all of its outbreaks."""
    P = json.loads((OUT / 'protocol.json').read_text()); T = truth(); B = P['bootstrap']['resamples']; std, imp = P['main']['standard'], P['main']['improved']; vaes = [f'vae{k}' for k in SEEDS]
    names = ['hmc', *vaes, std, std + '_adjusted', imp, 'hmc_totals', *[n for f in P['sensitivity'].values() for n in f if n not in (std, imp)]]; names += [n + '_adjusted' for n in names if n.startswith('S') and not n.endswith('adjusted') and n != std]
    A = {n: summary(n) for n in names}; assert all(len(v['alpha_mean']) == N for v in A.values()), 'a configuration is incomplete'
    np.savez_compressed(OUT / 'summaries/per_outbreak_scores.npz', **{f'{n}/{k}': v.astype(np.float32) for n in names for k, v in per_outbreak(A[n], T).items()})
    r = evaluate(A, T, 'hmc', 'hmc_totals', B)
    # direct paired comparison of the VAE with both ABC versions
    r['pairs'] = {f'{x} / {y}': evaluate({x: A[x], y: A[y]}, T, y, None, B)['paired_ratio_to_reference'][x] for x, y in ((f'vae{MAIN}', std), (f'vae{MAIN}', std + '_adjusted'), (f'vae{MAIN}', imp), (imp, std))}
    r['coverage_curves'] = {n: coverage_curves(A[n], T) for n in ('hmc', f'vae{MAIN}', std, std + '_adjusted', imp)}
    # sampling record: every outbreak counts, none is dropped
    r['sampling'] = {}
    for n in names:
        if n.startswith('vae') or n.endswith('adjusted'): continue
        J = diagnostics_of(n); g = lambda k: np.array([j[k] for j in J], float); w = np.minimum(g('min_bulk_ess'), g('min_tail_ess')); q = lambda v: {'median': float(np.median(v)), 'min': float(v.min()), 'max': float(v.max())}
        o = {'outbreaks': len(J), 'passed': int(g('passed').sum()), 'passed_relaxed': int(((g('max_rhat') < 1.05) & (w >= 100)).sum()), 'max_rhat': q(g('max_rhat')), 'worst_ess': q(w), 'alpha_ess': q(g('alpha_ess')), 'beta_ess_median': q(g('beta_ess_median')), 'acceptance': q(g('acceptance'))}
        if not n.startswith('hmc'): o |= {'simulations': q(g('simulations') + g('burn_simulations') + g('start_simulations')), 'seconds': q(g('burn_seconds') + g('run_seconds')), 'peak_memory_mb': float(g('peak_memory_mb').max()), 'inside_tolerance': bool(g('inside').all())}
        r['sampling'][n] = o
    # does the answer depend on outbreaks that failed the convergence gate?
    ok = np.ones(N, bool)
    for n in (std, imp, 'hmc'): ok &= np.array([j['passed'] for j in sorted(diagnostics_of(n), key=lambda j: j['case'])])
    r['only_outbreaks_where_all_passed'] = {'outbreaks': int(ok.sum()), 'scores': {n: score(per_outbreak({k: v[ok] for k, v in A[n].items() if k != 'cases'}, {k: v[ok] for k, v in T.items()})) for n in ('hmc', f'vae{MAIN}', std, std + '_adjusted', imp)}}
    # small, medium and large outbreaks
    size = np.argsort(np.argsort(np.load(OLD / 'hmc/observations.npy').sum(1), kind='stable')) * 3 // N; r['by_size'] = {str(k): {n: score(per_outbreak({q: v[size == k] for q, v in A[n].items() if q != 'cases'}, {q: v[size == k] for q, v in T.items()})) for n in ('hmc', f'vae{MAIN}', std, std + '_adjusted', imp)} for k in range(3)}
    (OUT / 'results.json').write_text(json.dumps(r, indent=1)); print('results.json written')


def cost():
    """Time, simulations and memory. Single-core times come from abc_timing.py (nothing else running)."""
    P = json.loads((OUT / 'protocol.json').read_text()); t = json.loads((OUT / 'timing.json').read_text()); r = json.loads((OUT / 'results.json').read_text())['sampling']; med = lambda v: float(np.median(v)); std, imp = P['main']['standard'], P['main']['improved']; M = {}
    train = {s: json.loads((OLD / f'seed{s}/complete.json').read_text())['seconds'] for s in SEEDS}; ph = json.loads((OLD / f'seed{MAIN}/protocol.json').read_text())['phases']; v = t['vae']
    M[f'vae{MAIN}'] = {'seconds_per_outbreak': med(v['one_outbreak']), 'seconds_range': [min(v['one_outbreak']), max(v['one_outbreak'])], 'encoder_only_seconds': med(v['encoder_only']), 'batch_256_seconds': v['batch_256_seconds'], 'start_seconds': v['start_seconds'], 'peak_mb': v['peak_mb_one_at_a_time'], 'peak_mb_batches_of_16': v['peak_mb_batches_of_16'], 'independent_draws': 4000,
                       'training_seconds': train[MAIN], 'training_seconds_five_seeds': sum(train.values()), 'training_simulated_outbreaks': 1024 * sum(q['epochs'] for q in ph), 'training_likelihood_evaluations': 1024 * sum(q['epochs'] * q['draws'] for q in ph)}
    for n in ('hmc', std, 'S_h1', imp):
        w = [x['wall'] for x in t[n]]; M[n] = {'seconds_per_outbreak': med(w), 'seconds_range': [min(w), max(w)], 'peak_mb': max(x['peak_mb'] for x in t[n]), 'alpha_ess_per_second': r[n]['alpha_ess']['median'] / med(w), 'worst_ess_per_second': r[n]['worst_ess']['median'] / med(w), 'seconds_for_worst_ess_400': 400 * med(w) / r[n]['worst_ess']['median']}
        if n != 'hmc': M[n]['simulated_outbreaks'] = r[n]['simulations']['median']
    M['hmc'] |= {'gradient_evaluations': 4 * (1000 * 20 + 1500 * 80), 'preconditioner_seconds': t['laplace_preconditioner_seconds']}
    for n in ('hmc', std, imp): M[n]['outbreaks_until_vae_is_cheaper'] = {'one_seed': train[MAIN] / (M[n]['seconds_per_outbreak'] - M[f'vae{MAIN}']['seconds_per_outbreak']), 'five_seeds': sum(train.values()) / (M[n]['seconds_per_outbreak'] - M[f'vae{MAIN}']['seconds_per_outbreak'])}
    (OUT / 'cost.json').write_text(json.dumps({'machine': t['cpu'], 'timed_outbreaks': t['total_reports'], 'methods': M}, indent=1)); print(json.dumps(M, indent=1))


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'protocol': protocol()
    elif stage == 'jobs': jobs()
    elif stage == 'prepare': prepare()
    elif stage == 'collect': [collect(n) for n in sys.argv[2:]]
    elif stage == 'examples': P = json.loads((OUT / 'protocol.json').read_text()); examples([f'vae{MAIN}', 'hmc', P['main']['standard'], P['main']['improved']], np.load(OLD / 'hmc/observations.npy'))
    elif stage == 'compare': compare()
    elif stage == 'cost': cost()
