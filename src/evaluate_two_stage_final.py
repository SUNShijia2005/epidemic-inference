"""Final evaluation of the two-stage VAE for the original model (alpha and beta(t) from daily counts), with the safeguard always on.
Protocol: results_brownian/two_stage_final_20261226/PROTOCOL.md. Run from the project root, in this order:

  select            hashes and validation bounds of the five networks (before the new test data exist); picks the main model
  test              4,096 new outbreaks (seed 1600005): five two-stage networks, five single-stage networks, earlier default
  reference         the 256 outbreaks with HMC and ABC-MCMC results; scoring functions of abc_study.py, unchanged
  misspecification  16 scenarios x 512 outbreaks; scenarios, labels, predictive check and HMC runs of misspecification_20261224, unchanged
  timing            eight outbreaks, one core, all methods on this machine (nothing else running)

No importance weighting anywhere: every VAE summary comes from independent draws of the network's own posterior."""
import hashlib, json, os, subprocess, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
import abc_study as S, counts_vae as C, joint_rk4 as R
from abc_tools import describe, paths, stack
from evaluate_rk4_vae import ROOT as OLD, OLD as DEFAULT, SEEDS as SINGLE, boot_ci
OUT = Path('results_brownian/two_stage_final_20261226'); NET = Path('results_brownian/two_stage_vae_20261226'); FULL = S.RAW / 'two_stage_final'; SEEDS = [3101, 3102, 3103, 3104, 3105]
TEST_N, TEST_SEED, DRAWS = 4096, 1600005, 4000
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
main_seed = lambda: json.loads((OUT / 'selection.json').read_text())['main']
none = lambda b: torch.zeros(len(b), 0, C.V.M.J)


# ---------------------------------------------------------------- draws from the VAEs
@torch.no_grad()
def two_stage(m, y, n, base, batch=8):
    """Yields index, joint draws (n x outbreaks x 121) of the final answer, the round that was kept, and draws of the answer the safeguard rejected."""
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    for i in range(0, len(y), batch):
        b = y[i:i + batch]; p, k = m.guarded(b, none(b), seed=base + i); torch.manual_seed(base + 500_000 + i); z = m.sample(b, none(b), n, p, False)[0]; bad = None; j = np.where(k.numpy() < m.rounds)[0]
        if len(j): torch.manual_seed(base + 700_000 + i); bad = (i + j, m.sample(b[j], none(b[j]), n, None, False)[0])
        yield i, z, k.numpy(), bad


@torch.no_grad()
def one_stage(m, y, n, base, batch=8):
    """The first stage alone (stage1.pt)."""
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    for i in range(0, len(y), batch): b = y[i:i + batch]; torch.manual_seed(base + 500_000 + i); yield i, m.sample(b, none(b), n, None, False)[0], None, None


@torch.no_grad()
def single(m, y, n, base, batch=8):
    """The earlier networks (one look at the data)."""
    import brownian_joint_iwae as I
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    for i in range(0, len(y), batch): torch.manual_seed(base + 500_000 + i); yield i, I.draw(m(y[i:i + batch]), m.A, n)[0], None, None


def network(tag):
    """tag -> (model, sampler). new3101 two-stage, first3101 its first stage only, old911 single-stage, default the model of October."""
    from rk4_posterior import load
    if tag.startswith('new'): return C.load(NET / f'seed{tag[3:]}/model.pt'), two_stage
    if tag.startswith('first'): return C.load(NET / f'seed{tag[5:]}/stage1.pt'), one_stage
    return load(DEFAULT if tag == 'default' else OLD / f'seed{tag[3:]}/model.pt'), single


def summaries(z):
    """Mean, variance and central 90% limits of alpha, beta(t) and R(t) = beta(t)/alpha from the same joint draws."""
    n = len(z); b, a = R.path_and_alpha(z); o = {}
    for k, x in (('alpha', a), ('beta', b), ('R', b / a[..., None])): s = x.sort(0).values; o |= {k + '_mean': x.mean(0).numpy(), k + '_var': x.var(0).numpy(), k + '_lo90': s[int(.05 * n)].numpy().copy(), k + '_hi90': s[int(.95 * n) - 1].numpy().copy()}
    return o


def per_outbreak(q, t):
    """One row per outbreak: squared error, coverage and width, averaged over days for the paths."""
    o = {}
    for k in ('alpha', 'beta', 'R'): f = lambda v: np.asarray(v, float).reshape(len(v), -1).mean(1); o |= {k + '_se': f(np.square(q[k + '_mean'].astype(float) - t[k])), k + '_cov90': f((t[k] >= q[k + '_lo90']) & (t[k] <= q[k + '_hi90'])), k + '_width90': f(q[k + '_hi90'] - q[k + '_lo90'])}
    return o | {'alpha_mean': q['alpha_mean'].astype(float)}


def table_row(o, alpha):
    r = {k: {'rmse': float(np.sqrt(o[k + '_se'].mean())), 'coverage90': float(o[k + '_cov90'].mean()), 'width90': float(o[k + '_width90'].mean())} for k in ('alpha', 'beta', 'R')}
    r['alpha'] |= {'correlation': float(np.corrcoef(o['alpha_mean'], alpha)[0, 1]), 'slope': float(np.polyfit(alpha, o['alpha_mean'], 1)[0]), 'bias': float((o['alpha_mean'] - alpha).mean())}; return r


# ---------------------------------------------------------------- stages
def select():
    v = {f'seed{s}': json.loads((NET / f'seed{s}/complete.json').read_text()) for s in SEEDS}; assert all(sha(NET / k / 'model.pt') == q['sha256']['model.pt'] for k, q in v.items()); best = min(v, key=lambda k: v[k]['best']); assert not (OUT / 'selection.json').exists()
    (OUT / 'selection.json').write_text(json.dumps({'written': time.strftime('%Y-%m-%d %H:%M:%S'), 'validation': {k: q['best'] for k, q in v.items()}, 'main': int(best[4:]), 'sha256': {k: q['sha256'] for k, q in v.items()}, 'test_data_generated': False}, indent=1)); print((OUT / 'selection.json').read_text())


def _test(tag):
    torch.set_num_threads(1); d = R.simulate(TEST_N, TEST_SEED); t = {'alpha': d['alpha'].numpy().astype(float), 'beta': d['beta'].numpy().astype(float)}; t['R'] = t['beta'] / t['alpha'][:, None]; m, f = network(tag); rows, acted, rejected = [], [], []
    for i, z, k, bad in f(m, d['y'].numpy(), DRAWS, 77_000_000 + (int(tag[3:]) if tag != 'default' else 0) * 1000):
        n = z.shape[1]; rows.append(per_outbreak(summaries(z), {q: v[i:i + n] for q, v in t.items()}))
        if bad: acted += bad[0].tolist(); rejected.append(per_outbreak(summaries(bad[1]), {q: v[bad[0]] for q, v in t.items()}))
    cat = lambda x: {k: np.concatenate([r[k] for r in x]) for k in x[0]}; print(tag, 'done', len(acted), flush=True); return tag, cat(rows), np.array(acted, int), cat(rejected) if rejected else None


def test():
    assert (OUT / 'selection.json').exists(), 'freeze the networks first'; tags = [f'new{s}' for s in SEEDS] + [f'old{s}' for s in SINGLE] + ['default']; alpha = R.simulate(TEST_N, TEST_SEED)['alpha'].numpy().astype(float); P, r = {}, {'n': TEST_N, 'seed': TEST_SEED, 'draws': DRAWS, 'scores': {}, 'without_safeguard': {}}
    with Pool(2) as pool:
        for tag, o, acted, bad in pool.imap_unordered(_test, tags):
            P[tag] = o; r['scores'][tag] = table_row(o, alpha)
            if tag.startswith('new'):
                u = {k: v.copy() for k, v in o.items()}
                if bad: [u[k].__setitem__(acted, bad[k]) for k in u]
                r['without_safeguard'][tag] = table_row(u, alpha) | {'outbreaks_where_it_acted': acted.tolist(), 'their_beta_rmse_before_after': [[float(np.sqrt(u['beta_se'][i])), float(np.sqrt(o['beta_se'][i]))] for i in acted]}
    np.savez_compressed(OUT / 'test_per_outbreak.npz', alpha_true=alpha.astype(np.float32), **{f'{t}/{k}': v.astype(np.float32) for t, o in P.items() for k, v in o.items()})
    main = f'new{main_seed()}'; ratio = lambda a, b, k: {'value': float(np.sqrt(P[a][k + '_se'].mean() / P[b][k + '_se'].mean())), 'ci95': boot_ci(lambda i: float(np.sqrt(P[a][k + '_se'][i].mean() / P[b][k + '_se'][i].mean())), TEST_N)}
    r |= {'main': main, 'prior_mean_alpha_rmse': float(np.sqrt(np.square(.2 * np.exp(.02) - alpha).mean())), 'main_over_single_stage_913': {k: ratio(main, 'old913', k) for k in ('alpha', 'beta', 'R')}, 'main_over_earlier_default': {k: ratio(main, 'default', k) for k in ('alpha', 'beta', 'R')}}
    for name, tags in (('two_stage', [f'new{s}' for s in SEEDS]), ('single_stage', [f'old{s}' for s in SINGLE])): r[name + '_range'] = {k: {q: [min(r['scores'][t][k][q] for t in tags), max(r['scores'][t][k][q] for t in tags)] for q in ('rmse', 'coverage90')} | {'rmse_range_pct': float(100 * np.ptp([r['scores'][t][k]['rmse'] for t in tags]) / np.mean([r['scores'][t][k]['rmse'] for t in tags]))} for k in ('alpha', 'beta', 'R')}
    (OUT / 'results_test.json').write_text(json.dumps(r, indent=1)); print(json.dumps({k: r[k] for k in ('main', 'main_over_single_stage_913', 'main_over_earlier_default', 'two_stage_range', 'single_stage_range')}, indent=1)); [print(k, {a: {q: round(x, 4) for q, x in b.items()} for a, b in v.items()}) for k, v in r['scores'].items()]


def _reference(tag):
    torch.set_num_threads(1); y = np.load(OLD / 'hmc/observations.npy'); m, f = network(tag); rows, rounds = [], []
    for i, z, k, _ in f(m, y, DRAWS, 78_000_000 + int(tag[-4:]) * 1000):
        z = z.numpy().astype(float); rounds += [] if k is None else k.tolist()
        for j in range(z.shape[1]): lb, la = paths(z[:, j]); rows.append(describe(la, lb))
    A = stack(rows); FULL.mkdir(parents=True, exist_ok=True); np.savez(FULL / f'{tag}.npz', **A); (OUT / 'summaries').mkdir(exist_ok=True); np.savez_compressed(OUT / 'summaries' / f'{tag}.npz', **{k: A[k] for k in S.COMPACT if k in A}); print(tag, 'done', flush=True); return tag, int((np.array(rounds) < 2).sum()) if rounds else 0


def reference():
    with Pool(2) as pool: acted = dict(pool.imap_unordered(_reference, [f'new{s}' for s in SEEDS] + [f'first{s}' for s in SEEDS]))
    get = lambda p: (lambda d: {k: d[k] for k in d.files})(np.load(p)); T = S.truth(); main = f'new{main_seed()}'; std, adj, fac = 'S_h1.5', 'S_h1.5_adjusted', 'F_h0.5'
    A = {n: S.summary(n) for n in ('hmc', std, adj, fac, 'hmc_totals', *[f'vae{s}' for s in SINGLE])} | {n: get(FULL / f'{n}.npz') for n in acted}; r = S.evaluate({k: v for k, v in A.items() if not k.startswith('first')}, T, 'hmc', None); r['safeguard_acted'] = acted; r['main'] = main
    r['pairs'] = {f'{main} / {b}': S.evaluate({main: A[main], b: A[b]}, T, b, None)['paired_ratio_to_reference'][main] for b in (std, adj, fac, 'vae913')}
    H, V = A['hmc'], {}; mix = lambda n: {k: np.mean([A[x][k] for x in n], 0) for k in ('alpha_mean', 'beta_mean')}; every = {n: A[n] for n in A if n[:3] in ('new', 'vae', 'fir')} | {'average_two_stage': mix([f'new{s}' for s in SEEDS]), 'average_single_stage': mix([f'vae{s}' for s in SINGLE])}
    for n, q in every.items():                                                                                     # same quantity and bootstrap as in rk4_vae_20261224
        V[n] = {}
        for k in ('alpha', 'beta'): D = np.square(q[k + '_mean'].astype(float) - H[k + '_mean']).reshape(S.N, -1).mean(1); v = H[k + '_var'].astype(float).reshape(S.N, -1).mean(1); f = lambda i: float(1 - np.sqrt(v[i].mean() / (v[i].mean() + D[i].mean()))); V[n][k] = {'achievable_rmse_reduction': f(slice(None)), 'ci95': boot_ci(f, S.N)}
        V[n]['alpha_slope'] = float(np.polyfit(T['alpha'], q['alpha_mean'], 1)[0]); V[n]['rmse_over_hmc'] = {k: float(np.sqrt(np.square(q[k + '_mean'].astype(float) - T[k]).mean() / np.square(H[k + '_mean'].astype(float) - T[k]).mean())) for k in ('alpha', 'beta')}
    r['gap_to_exact'] = V; r['hmc_alpha_slope'] = float(np.polyfit(T['alpha'], H['alpha_mean'], 1)[0]); ok = np.ones(S.N, bool)
    for n in (std, fac, 'hmc'): ok &= np.array([j['passed'] for j in sorted(S.diagnostics_of(n), key=lambda j: j['case'])])
    r['only_outbreaks_where_all_passed'] = {'outbreaks': int(ok.sum()), 'scores': {n: S.score(S.per_outbreak({k: v[ok] for k, v in A[n].items() if k != 'cases'}, {k: v[ok] for k, v in T.items()})) for n in ('hmc', main, std, adj, fac)}}
    (OUT / 'results_reference.json').write_text(json.dumps(r, indent=1)); print('acted', acted)
    for n in ('hmc', main, std, adj, fac): print(n, {q: round(r['scores'][n][q]['value'], 4) for q in ('alpha_rmse', 'beta_rmse', 'R_rmse', 'alpha_cov90', 'beta_cov90', 'R_cov90', 'loga_slope', 'loga_r2', 'loga_calib_slope', 'loga_sd_ratio')})
    for n, v in V.items(): print(n, 'removable', {k: [round(100 * x, 2) for x in (v[k]['achievable_rmse_reduction'], *v[k]['ci95'])] for k in ('alpha', 'beta')}, 'RMSE / HMC', {k: round(x, 3) for k, x in v['rmse_over_hmc'].items()}, 'slope', round(v['alpha_slope'], 3))


@torch.no_grad()
def _wrong(job):
    """One scenario, one network. The predictive check is that of evaluate_misspecification.py, with draws from the new posterior."""
    import evaluate_misspecification as E
    seed, s, main = job; torch.set_num_threads(1); m = C.load(NET / f'seed{seed}/model.pt'); y = E.simulate(s, E.N, E.SEED)['y']; o, acted = [], 0
    for _, z, k, _ in two_stage(m, y, 2000, 79_000_000 + seed * 1000): o.append(summaries(z)); acted += int((k < 2).sum())
    q = {k: np.concatenate([x[k] for x in o]) for k in o[0]}; fl = None
    if seed == main:
        fl, g, wk = [], np.random.default_rng(5), np.arange(120) % 7
        for i, z, _, _ in two_stage(m, y, 500, 80_000_000, 32):
            b = y[i:i + 32]; mu = R.observation_mean(z.reshape(-1, 121)).numpy().reshape(500, len(b), 120).astype(float); rep = g.poisson(g.gamma(10., mu / 10.)); sd = np.sqrt(mu + mu ** 2 / 10)
            def stat(v): r = (v - mu) / sd; return np.stack([(r ** 2).sum(-1), (r[..., 1:] * r[..., :-1]).sum(-1), sum((wk == k).sum() * r[..., wk == k].mean(-1) ** 2 for k in range(7))], -1)
            a, c = stat(rep), stat(b[None]); p = (a > c).mean(0) + .5 * (a == c).mean(0); fl.append(np.stack([(p[:, 0] < .025) | (p[:, 0] > .975), (p[:, 1] < .025) | (p[:, 1] > .975), p[:, 2] < .05], 1))
        fl = np.concatenate(fl)
    print(seed, s, acted, flush=True); return seed, s, q, fl, acted


def misspecification():
    import evaluate_misspecification as E
    main = main_seed(); K = ('alpha', 'beta', 'R'); truth = {}
    for s in E.SCENARIOS: d = E.simulate(s, E.N, E.SEED); d['R'] = d['beta'] / d['alpha'][:, None]; truth[s] = d
    with Pool(2) as pool:
        P, F, G = {}, {}, {}
        for seed, s, q, f, a in pool.imap_unordered(_wrong, [(q, s, main) for q in SEEDS for s in E.SCENARIOS]): P[seed, s] = q; G[f'{seed} {s}'] = a; F.update({s: f} if f is not None else {})
        rows, H = zip(*pool.map(E._hmc, range(len(E.HMC_SCEN) * E.HMC_N)))
    ix = np.random.default_rng(E.BOOT).integers(0, E.N, (5000, E.N)); err = {(q, s, k): np.square(p[k + '_mean'] - truth[s][k]).reshape(E.N, -1).mean(1) for (q, s), p in P.items() for k in K}; res = {'main': main, 'scenarios': {}, 'safeguard_acted': G}
    for s in E.SCENARIOS:
        t = truth[s]; o = {}
        for k in K:
            cov = {q: float(((t[k] >= P[q, s][k + '_lo90']) & (t[k] <= P[q, s][k + '_hi90'])).mean()) for q in SEEDS}; e, b = err[main, s, k], err[main, 'baseline', k]; r = np.sqrt(e[ix].mean(1) / b[ix].mean(1))
            o[k] = {'bias': float((P[main, s][k + '_mean'] - t[k]).mean()), 'rmse': float(np.sqrt(e.mean())), 'rmse_ratio_to_baseline': float(np.sqrt(e.mean() / b.mean())), 'ratio_ci95': np.quantile(r, [.025, .975]).tolist(), 'coverage90': cov[main], 'coverage90_all_seeds': [min(cov.values()), max(cov.values())], 'rmse_all_seeds': [float(min(np.sqrt(err[q, s, k].mean()) for q in SEEDS)), float(max(np.sqrt(err[q, s, k].mean()) for q in SEEDS))]}
        c = [o[k]['coverage90'] for k in K]; o['label'] = 'usable' if min(c) >= .85 else 'unreliable' if min(c) < .75 else 'affected'; o['flag_rate'] = dict(zip(('dispersion', 'autocorrelation', 'weekly', 'any'), [*map(float, F[s].mean(0)), float(F[s].any(1).mean())])); res['scenarios'][s] = o
    ok = np.array([r['passed'] for r in rows]); H = {k: np.array([h[k] for h in H]) for k in H[0]}; res |= {'hmc_failed': [r['case'] for r in rows if not r['passed']], 'hmc_max_rhat': max(r['max_rhat'] for r in rows), 'model_error_or_VAE_error': {}}
    for j, s in enumerate(E.HMC_SCEN):
        i = np.arange(j * E.HMC_N, (j + 1) * E.HMC_N)[ok[j * E.HMC_N:(j + 1) * E.HMC_N]]; c = i - j * E.HMC_N; q = {'cases': len(i)}
        for k in ('alpha', 'beta'):
            sd = np.sqrt(H[k + '_var'][i]); far = {v: float(np.sqrt(np.square((P[v, s][k + '_mean'][c] - H[k + '_mean'][i]) / sd).mean())) for v in SEEDS}
            q[k] = {'vae_minus_hmc': far[main], 'vae_minus_hmc_all_seeds': [min(far.values()), max(far.values())], 'hmc_minus_truth': float(np.sqrt(np.square((H[k + '_mean'][i] - truth[s][k][c]) / sd).mean())), 'hmc_coverage90': float(((truth[s][k][c] >= H[k + '_lo90'][i]) & (truth[s][k][c] <= H[k + '_hi90'][i])).mean())}
        res['model_error_or_VAE_error'][s] = q
    np.savez_compressed(OUT / 'misspecification_predictions.npz', **{f'{s}|{k}': v.astype(np.float32) for s in E.SCENARIOS for k, v in P[main, s].items() if k.startswith('alpha') or k.endswith('mean')}); np.savez_compressed(OUT / 'misspecification_hmc.npz', **{k: v.astype(np.float32) for k, v in H.items()})
    (OUT / 'results_misspecification.json').write_text(json.dumps(res, indent=1)); print(f"{'':16s} aBias aRMSE aCov | bRatio bCov | RRatio RCov | flag label | safeguard")
    for s, o in res['scenarios'].items(): print(f"{s:16s} {o['alpha']['bias']:+.4f} {o['alpha']['rmse']:.4f} {o['alpha']['coverage90']:.3f} | {o['beta']['rmse_ratio_to_baseline']:.2f} {o['beta']['coverage90']:.3f} | {o['R']['rmse_ratio_to_baseline']:.2f} {o['R']['coverage90']:.3f} {[round(x, 3) for x in o['R']['coverage90_all_seeds']]} | {o['flag_rate']['any']:.3f} {o['label']} | {G[f'{main} {s}']}")
    for s, q in res['model_error_or_VAE_error'].items(): print(s, {k: {a: np.round(b, 2).tolist() for a, b in q[k].items()} for k in ('alpha', 'beta')})


NEW_VAE = '''
import sys, time, json; t0 = time.perf_counter()
import numpy as np, torch; sys.path.insert(0, "src"); torch.set_num_threads(1)
import counts_vae as C, joint_rk4 as R
m = C.load(sys.argv[1]); y = torch.as_tensor(np.load(sys.argv[2]), dtype=torch.float32); ids = [int(i) for i in sys.argv[3].split(",")]; c = torch.zeros(1, 0, C.V.M.J); t1 = time.perf_counter(); one, net = [], []
def infer(v, n=4000):
    p, _ = m.guarded(v, c); z = m.sample(v, c, n, p, False)[0]; b, a = R.path_and_alpha(z); q = torch.tensor([.05, .5, .95]); return [(x.mean(0), torch.quantile(x, q, 0)) for x in (a, b, b / a[..., None])]
with torch.no_grad():
    infer(y[ids[:1]])                                                    # first call sets up torch and loads the library; not counted
    for i in ids: t = time.perf_counter(); infer(y[i:i+1]); one.append(time.perf_counter() - t)
    for i in ids: t = time.perf_counter(); m.guarded(y[i:i+1], c); net.append(time.perf_counter() - t)
print(json.dumps({"start_seconds": t1 - t0, "one_outbreak": one, "posterior_only": net}))
'''


def timing():
    from abc_timing import PYTHON, VAE, child
    from abc_tools import CC
    HMC, ABC, REJ = '/tmp/timing_hmc', '/tmp/timing_abc', '/tmp/timing_rejection'; [subprocess.run([*CC, *f, f'src/{s}.cpp', '-o', o], check=True) for s, o, f in (('joint_hmc_rk4', HMC, ['-fopenmp-simd']), ('abc_mcmc', ABC, []), ('abc_rejection', REJ, []))]      # built for this processor
    y = np.load(OLD / 'hmc/observations.npy'); ids = json.loads((S.OUT / 'timing.json').read_text())['outbreaks']; assert ids == np.argsort(y.sum(1), kind='stable')[np.linspace(16, 239, 8).round().astype(int)].tolist(); a = ','.join(map(str, ids)); main = main_seed()
    res = {'outbreaks': ids, 'total_reports': y[ids].sum(1).astype(int).tolist(), 'cpu': next(l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l), 'cores_used': 1}
    for name, code, f in (('two_stage', NEW_VAE, NET / f'seed{main}/model.pt'), ('single_stage', VAE, OLD / 'seed913/model.pt')): r, o = child([PYTHON, '-c', code, f, OLD / 'hmc/observations.npy', a]); res[name] = {**json.loads(o), **r}; print(name, res[name], flush=True)
    jobs = {j['name']: j['command'] for j in json.loads((S.RAW / 'runs/formal.json').read_text())}
    for i in ids:
        for name, cmd in (('hmc', [HMC, S.RAW / 'formal_hmc.bin', tempfile.mkdtemp(), i, i + 1, 1000, 1500, 1650101, .25]), *[(n, [ABC, S.RAW / 'formal.bin', tempfile.mkdtemp(), i, 1, i + 1, *jobs[n][6:]]) for n in ('S_h1.5', 'F_h0.5')]): r, _ = child(cmd); assert r['wall'] > 1, 'the program did nothing'; res.setdefault(name, []).append(r); print(i, name, {k: round(v, 2) for k, v in r.items()}, flush=True)
    r, _ = child([REJ, S.RAW / 'formal.bin', tempfile.mkdtemp() + '/out.bin', 4e6, 1.5, 1650999, 1, 400]); res['shared_rejection'] = {**r, 'simulations': 4_000_000, 'estimated_minutes_for_200_million': r['wall'] * 50 / 60}; print('rejection', res['shared_rejection'], flush=True)
    med = lambda v: float(np.median(v)); sec = {'two_stage': med(res['two_stage']['one_outbreak']), 'two_stage_posterior_only': med(res['two_stage']['posterior_only']), 'single_stage': med(res['single_stage']['one_outbreak']), **{n: med([x['wall'] for x in res[n]]) for n in ('hmc', 'S_h1.5', 'F_h0.5')}}
    train = {s: json.loads((NET / f'seed{s}/complete.json').read_text())['seconds'] for s in SEEDS}; res |= {'seconds_per_outbreak': sec, 'training_seconds': train, 'training_note': 'seeds 3101-3103: two threads, 2.6 GHz machine; 3104, 3105: one core each, this machine'}; one = med([train[3104], train[3105]]); res['training_seconds_one_core'] = one; res['outbreaks_until_vae_is_cheaper'] = {n: one / (sec[n] - sec['two_stage']) for n in ('hmc', 'S_h1.5', 'F_h0.5')}
    (OUT / 'results_timing.json').write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ('seconds_per_outbreak', 'training_seconds', 'training_seconds_one_core', 'outbreaks_until_vae_is_cheaper')}, indent=1))


if __name__ == '__main__': os.environ.setdefault('OMP_NUM_THREADS', '1'); {'select': select, 'test': test, 'reference': reference, 'misspecification': misspecification, 'timing': timing}[sys.argv[1]]()
