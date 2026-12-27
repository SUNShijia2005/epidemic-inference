"""Formal comparison of VAE, HMC and ABC-MCMC on the household model. Protocol: results_household/vae_20261226/PROTOCOL.md
usage: household_compare.py vae | abc | extra | timing | abc_small | guard        (HMC draws come from household_identifiability.py)"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.special import logsumexp
import household as M, household_posterior as H, household_identifiability as I, household_vae as V, household_vae2 as W, household_abc as A
OUT = M.ROOT / 'results_household/vae_20261226'; RAW = Path('/tmp/household_compare'); MAIN = {'A': 2101, 'B': 2201, 'C': 2301, 'D': 2401}; MORE = {'A': (2102, 2103), 'D': (2402, 2403)}; NAMES = ('log_alpha', 'logit_sar', 'psi', 'log_beta'); DRAWS = 4000


def quantities(z):
    """Draws x 123: log alpha, logit SAR, psi, log beta_c(t) for 120 days."""
    p = M.parameters(np.asarray(z, float).reshape(-1, M.P)); return np.concatenate([np.log(p['alpha'])[:, None], np.log(p['sar'] / (1 - p['sar']))[:, None], p['psi'][:, None], np.log(p['beta_c'])], 1)


def distance(a, b):
    """How far the draws a are from the reference draws b, in posterior SDs of b: mean difference, SD ratio, Wasserstein-1 distance; per quantity."""
    q = (np.arange(400) + .5) / 400; s = b.std(0); return (a.mean(0) - b.mean(0)) / s, a.std(0) / s, np.abs(np.quantile(a, q, axis=0) - np.quantile(b, q, axis=0)).mean(0) / s


def data(arm, d): q = np.load(I.OUT / 'data.npz'); return q[f'{arm}_y'], q[f'{arm}_{d}'] if d != 'A' else np.zeros((I.N, 0, M.J))


@torch.no_grad()
def draw(net, y, c, n=DRAWS, seed=1720100, weights=False):
    """Independent posterior draws for every outbreak (outbreaks x draws x 123). weights=True also returns log p(z, data) - log q(z)."""
    y, c = torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(c, dtype=torch.float32); torch.manual_seed(seed); o, w = [], []
    for ix in torch.arange(len(y)).split(8):
        z, lq = net.sample(y[ix], c[ix], n, None, False); o.append(z.permute(1, 0, 2).numpy().astype(np.float32))
        if weights: w.append((net.joint(z, y[ix], c[ix]) - lq).T.numpy())
    return (np.concatenate(o), np.concatenate(w)) if weights else np.concatenate(o)


def hmc_draws(arm, d, a):
    """The accepted HMC run of an outbreak (repeated runs replace the first one)."""
    for seed in range(1700214, 1700210, -1):
        if (I.RAW / f'{arm}_{d}_{seed}/{a:04d}.json').exists(): return H.load(I.RAW / f'{arm}_{d}_{seed}', a)[0]
    return H.load(I.RAW / f'{arm}_{d}', a)[0]


def score(draws, arm, d):
    """draws(a) -> draws of outbreak a. Distances to HMC and posterior summaries."""
    D, S = [], []
    for a in range(I.N): x = quantities(draws(a)); D.append(np.stack(distance(x, quantities(hmc_draws(arm, d, a))))); lo, hi = np.quantile(x, [.05, .95], axis=0); S.append(np.stack([x.mean(0), x.std(0), lo, hi]))
    return {'distance': np.array(D), 'summary': np.array(S)}


def vae():
    o = {}
    for d, main in MAIN.items():
        for seed in (main, *MORE.get(d, ())):
            if not (OUT / f'{d}_seed{seed}/complete.json').exists(): print('not trained yet:', d, seed); continue
            for stage in ('model', 'stage1') if seed == main else ('model',):
                net = W.load(OUT / f'{d}_seed{seed}/{stage}.pt')
                for arm in I.ARMS if seed == main and stage == 'model' else ('model',):
                    y, c = data(arm, d); z = draw(net, y, c); r = score(lambda a: z[a], arm, d); o |= {f'{arm}_{d}_{seed}_{stage}_{k}': v for k, v in r.items()}; m = r['distance']; print(arm, d, seed, stage, 'mean difference (RMS over outbreaks):', np.sqrt((m[:, 0] ** 2).mean(0))[:3].round(3), 'path', np.sqrt((m[:, 0, 3:] ** 2).mean()).round(3), 'SD ratio:', m[:, 1].mean(0)[:3].round(3), 'path', m[:, 1, 3:].mean().round(3), flush=True)
    for d in MAIN:                                                                                    # what sampling noise alone gives: one half of the HMC chains against the other half
        D = [np.stack(distance(*(quantities(h) for h in (z[:4], z[4:])))) for z in (hmc_draws('model', d, a) for a in range(I.N))]; o[f'model_{d}_hmc_halves_distance'] = np.array(D)
    np.savez_compressed(OUT / 'vae_scores.npz', **o)


def abc():
    o = {}
    for d in 'AD':
        y, c = data('model', d); net = None
        if d != 'A':
            f = OUT / f'abc_summary_{d}.pkl'
            if not f.exists(): t = time.time(); net = A.train_summary(d); net['seconds'] = time.time() - t; pickle.dump(net, open(f, 'wb'))
            net = pickle.load(open(f, 'rb')); print('learned statistics', d, 'R2', net['r2'].round(3), flush=True)
        t = time.time(); A.prepare(RAW / f'abc_{d}.bin', y, c, d, net); A.run(RAW / f'abc_{d}.bin', RAW / f'abc_{d}', I.N, kernel=1, h=.5, M=16, burn=10000 if d == 'A' else 5000, iters=40000 if d == 'A' else 20000, keep=500, seed=1720200); print('ABC', d, round(time.time() - t), 's', flush=True)
        r = score(lambda a: A.load(RAW / f'abc_{d}', a)[0], 'model', d); k = [H.check(A.load(RAW / f'abc_{d}', a)[0]) for a in range(I.N)]; o |= {f'model_{d}_abc_{n}': v for n, v in r.items()} | {f'model_{d}_abc_{n}': np.array([q[n] for q in k]) for n in k[0]}
        m = r['distance']; print('  mean difference (RMS):', np.sqrt((m[:, 0] ** 2).mean(0))[:3].round(3), 'path', np.sqrt((m[:, 0, 3:] ** 2).mean()).round(3), 'SD ratio:', m[:, 1].mean(0)[:3].round(3), 'path', m[:, 1, 3:].mean().round(3), 'passed', sum(q['max_rhat'] < 1.01 and min(q['min_bulk_ess'], q['min_tail_ess']) >= 400 for q in k), 'of', I.N, flush=True)
    np.savez_compressed(OUT / 'abc_scores.npz', **o)



def abc_small():
    """Not in the protocol, added after seeing the first ABC results: half the tolerance and twice the replicates, to see how much of the ABC error is the tolerance."""
    d = 'D'; y, c = data('model', d); net = pickle.load(open(OUT / f'abc_summary_{d}.pkl', 'rb')); t = time.time(); A.prepare(RAW / 'abc_small.bin', y, c, d, net); A.run(RAW / 'abc_small.bin', RAW / 'abc_small', I.N, kernel=1, h=.25, M=32, burn=5000, iters=20000, keep=500, seed=1720201); s = time.time() - t
    r = score(lambda a: A.load(RAW / 'abc_small', a)[0], 'model', d); k = [H.check(A.load(RAW / 'abc_small', a)[0]) for a in range(I.N)]; m = r['distance']; ok = sum(q['max_rhat'] < 1.01 and min(q['min_bulk_ess'], q['min_tail_ess']) >= 400 for q in k); loose = sum(q['max_rhat'] < 1.05 and min(q['min_bulk_ess'], q['min_tail_ess']) >= 100 for q in k)
    print('ABC D, h=0.25, M=32:', round(s / I.N, 1), 's per outbreak; mean difference (RMS):', np.sqrt((m[:, 0] ** 2).mean(0))[:3].round(3), 'path', np.sqrt((m[:, 0, 3:] ** 2).mean()).round(3), 'SD ratio:', m[:, 1].mean(0)[:3].round(3), 'path', m[:, 1, 3:].mean().round(3), 'passed', ok, 'loose', loose, flush=True)
    np.savez_compressed(OUT / 'abc_small_tolerance.npz', seconds=s, **r, **{n: np.array([q[n] for q in k]) for n in k[0]})

def extra():
    """256 new outbreaks: errors against the true values. The exact posterior mean comes from reweighting many VAE draws; it is a reference only."""
    o = {}
    for d, main in MAIN.items():
        s = V.simulate(256, 1720001, d); net = W.load(OUT / f'{d}_seed{main}/model.pt'); true = quantities(s['z']); S, R, E = [], [], []
        for ix in np.array_split(np.arange(256), 32):
            z, lw = draw(net, s['y'][ix], s['c'][ix], 8000, 1720300 + ix[0], True)
            for a in range(len(ix)): x = quantities(z[a]); w = np.exp(lw[a] - logsumexp(lw[a])); m = w @ x; lo, hi = np.quantile(x[:DRAWS], [.05, .95], axis=0); S.append(np.stack([x[:DRAWS].mean(0), x[:DRAWS].std(0), lo, hi])); R.append(np.stack([m, np.sqrt(w @ (x - m) ** 2)])); E.append([1 / (w ** 2).sum(), logsumexp(lw[a]) - np.log(len(w)) - lw[a].mean()])
        o |= {f'{d}_true': true, f'{d}_vae': np.array(S), f'{d}_reference': np.array(R), f'{d}_ess_kl': np.array(E)}; e = np.array(E); r = lambda m: np.sqrt(((m - true) ** 2).mean(0)); print(d, 'reference effective draws: min', e[:, 0].min().round(), 'median', np.median(e[:, 0]).round(), '; KL(VAE||exact) mean', e[:, 1].mean().round(2), '; RMSE VAE/reference', (r(np.array(S)[:, 0]) / r(np.array(R)[:, 0]))[:3].round(3), flush=True)
    np.savez_compressed(OUT / 'extra.npz', **o)




@torch.no_grad()
def guard():
    """Added after the protocol: the safeguard household_vae2.Model.guarded on 2,048 new outbreaks per kind of data (seed 1720002). Errors against the true values, in prior SDs."""
    o = {}; pr = np.concatenate([[.2, .6, .4], np.sqrt(.25 ** 2 + .05 ** 2 * np.arange(120))]); group = lambda e: [e[:, 0], e[:, 1], e[:, 2], e[:, 3:]]
    for d, main in MAIN.items():
        s = V.simulate(2048, 1720002, d); net = W.load(OUT / f'{d}_seed{main}/model.pt'); true = quantities(s['z']); R = {False: [], True: []}; acted = []
        for i, ix in enumerate(torch.arange(2048).split(32)):
            y, c = s['y'][ix], s['c'][ix]; p, k = net.guarded(y, c, seed=i); acted += ix[k < 2].tolist()
            for g, par in ((False, net(y, c)), (True, p)): torch.manual_seed(1720400 + i); z, _ = net.sample(y, c, 1000, par, False); R[g].append(np.stack([quantities(z[:, a].numpy()).mean(0) for a in range(len(ix))]))
        e = {g: (np.concatenate(v) - true) / pr for g, v in R.items()}; o[d] = {'acted': acted} | {('guarded' if g else 'plain'): {'rmse': [float(np.sqrt((x ** 2).mean())) for x in group(v)], 'worst': [float(np.sqrt((x.reshape(len(x), -1) ** 2).mean(1)).max()) for x in group(v)]} for g, v in e.items()}
        print(d, 'acted', len(acted), 'plain', np.round(o[d]['plain']['rmse'], 3), 'worst', np.round(o[d]['plain']['worst'], 1), 'guarded', np.round(o[d]['guarded']['rmse'], 3), 'worst', np.round(o[d]['guarded']['worst'], 1), flush=True)
    (OUT / 'safeguard.json').write_text(json.dumps(o, indent=1))

def timing():
    """Seconds per outbreak on two cores, nothing else running. HMC includes finding its coordinates; ABC times come from the formal run."""
    import shutil
    o = {}
    for d, main in MAIN.items():
        y, c = data('model', d); y, c = y[:8], c[:8]; net = W.load(OUT / f'{d}_seed{main}/model.pt'); draw(net, y[:2], c[:2], 100); t = time.time(); draw(net, y, c); v = (time.time() - t) / 8; t = time.time()
        with torch.no_grad(): net(torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(c, dtype=torch.float32)); e = (time.time() - t) / 8
        days, kinds, _ = V.DESIGNS[d]; f, tmp = RAW / 'timing.bin', RAW / 'timing'; shutil.rmtree(tmp, ignore_errors=True); t = time.time(); H.prepare(f, y, days, kinds, c if days else None); p = (time.time() - t) / 8; t = time.time(); H.run(f, tmp, 8, seed=1700210); h = (time.time() - t) / 8
        k = json.loads((OUT / f'{d}_seed{main}/complete.json').read_text())['seconds']; o[d] = {'vae_seconds': v, 'vae_posterior_only_seconds': e, 'vae_training_seconds': k, 'hmc_seconds': p + h, 'hmc_coordinates_seconds': p}; print(d, {a: round(b, 3) for a, b in o[d].items()}, flush=True)
    (OUT / 'timing.json').write_text(json.dumps(o, indent=1))

if __name__ == '__main__': RAW.mkdir(parents=True, exist_ok=True); torch.set_num_threads(2); [globals()[k]() for k in sys.argv[1:]]
