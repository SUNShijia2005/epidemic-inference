"""VAE against HMC on the two-age household model. Protocol: results_age/PROTOCOL.md
usage: age_compare.py vae | extra | timing        (HMC draws come from age_identifiability.py). The safeguard household_vae2.Model.guarded is always on."""
import json, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
import age as A, age_identifiability as I, age_posterior as H, age_vae as G
OUT = A.ROOT / 'results_age/vae_20261226'; RAW = Path('/tmp/age_compare'); MAIN = {'G': 4101, 'GD': 4201}; MORE = {'GD': (4202, 4203)}; DRAWS = 4000; J = A.library('age_core').ag_size(); CONST = I.KEYS[:5]
PSD = np.concatenate([[I.PRIOR[k] for k in CONST], I.PRIOR['log_beta']])


def quantities(z): q = H.natural(np.asarray(z, float).reshape(-1, A.P)); return np.concatenate([np.stack([q[k] for k in CONST], 1), q['log_beta']], 1)          # log alpha, logit SAR, psi, log q, logit eps, log beta_c(t)


def distance(a, b):
    """How far the draws a are from the reference draws b, in posterior SDs of b: mean difference, SD ratio, Wasserstein-1 distance; per quantity."""
    q = (np.arange(400) + .5) / 400; s = b.std(0); return (a.mean(0) - b.mean(0)) / s, a.std(0) / s, np.abs(np.quantile(a, q, axis=0) - np.quantile(b, q, axis=0)).mean(0) / s


def data(arm, d): q = np.load(I.OUT / 'data.npz'); return q[f'{arm}_y'], q[f'{arm}_GD'] if d == 'GD' else np.zeros((I.N, 0, J))


@torch.no_grad()
def draw(net, y, c, n=DRAWS, seed=1820100, batch=8):
    """Independent draws of the final answer for every outbreak (outbreaks x draws x 125), and the correction round used (stage 1 alone: None)."""
    y, c = torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(c, dtype=torch.float32); o, k = [], []
    for b, ix in enumerate(torch.arange(len(y)).split(batch)):
        p, r = net.guarded(y[ix], c[ix], seed=seed + b) if hasattr(net, 'guarded') else (None, None); torch.manual_seed(seed + 100_000 + b); z, _ = net.sample(y[ix], c[ix], n, p, False); o.append(z.permute(1, 0, 2).numpy().astype(np.float32)); k += [] if r is None else r.tolist()
    return np.concatenate(o), np.array(k)


def score(draws, arm, d):
    D, S = [], []
    for a in range(I.N): x = quantities(draws(a)); D.append(np.stack(distance(x, quantities(I.accepted(arm, d, a))))); lo, hi = np.quantile(x, [.05, .95], axis=0); S.append(np.stack([x.mean(0), x.std(0), lo, hi]))
    return {'distance': np.array(D), 'summary': np.array(S)}


def line(m): return 'mean difference (RMS) ' + ' '.join(f'{v:.3f}' for v in np.sqrt((m[:, 0, :5] ** 2).mean(0))) + f' path {np.sqrt((m[:, 0, 5:] ** 2).mean()):.3f}; SD ratio ' + ' '.join(f'{v:.3f}' for v in m[:, 1, :5].mean(0)) + f' path {m[:, 1, 5:].mean():.3f}'


def vae():
    done = OUT / 'vae_scores.npz'; o = (lambda q: {k: q[k] for k in q.files})(np.load(done)) if done.exists() else {}                                          # networks are frozen: results already saved are kept
    for d, main in MAIN.items():
        for seed in (main, *MORE.get(d, ())):
            if not (OUT / f'{d}_seed{seed}/complete.json').exists(): print('not trained yet:', d, seed); continue
            for stage in ('model', 'stage1') if seed == main else ('model',):
                net = G.load(OUT / f'{d}_seed{seed}/{stage}.pt')
                for arm in I.ARMS if stage == 'model' and seed == main else ('model',):
                    if f'{arm}_{d}_{seed}_{stage}_distance' in o: continue
                    y, c = data(arm, d); z, k = draw(net, y, c); r = score(lambda a: z[a], arm, d); o |= {f'{arm}_{d}_{seed}_{stage}_{n}': v for n, v in r.items()} | {f'{arm}_{d}_{seed}_{stage}_rounds': k}; print(arm, d, seed, stage, line(r['distance']), 'safeguard', int((k < 2).sum()), flush=True)
    for d in MAIN: o[f'model_{d}_hmc_halves_distance'] = np.array([np.stack(distance(quantities(z[:4]), quantities(z[4:]))) for z in (I.accepted('model', d, a) for a in range(I.N))])      # what sampling noise alone gives
    np.savez_compressed(OUT / 'vae_scores.npz', **o)


def extra():
    """1,024 new outbreaks (seed 1800400): errors against the true values and coverage, with and without the safeguard."""
    done = OUT / 'extra.npz'; o = (lambda q: {k: q[k] for k in q.files})(np.load(done)) if done.exists() else {}
    for d, main in MAIN.items():
        if f'{d}_true' in o or not (OUT / f'{d}_seed{main}/complete.json').exists(): continue
        s = G.simulate(1024, 1800400, d); net = G.load(OUT / f'{d}_seed{main}/model.pt'); true = quantities(s['z']); S, B, K = [], [], []
        for b, ix in enumerate(torch.arange(1024).split(64)):
            z, k = draw(net, s['y'][ix], s['c'][ix], 2000, 1820500 + 1000 * b); K += k.tolist()
            for a in range(len(ix)): x = quantities(z[a]); lo, hi = np.quantile(x, [.05, .95], axis=0); S.append(np.stack([x.mean(0), x.std(0), lo, hi]))
            with torch.no_grad(): torch.manual_seed(b); w, _ = net.sample(s['y'][ix], s['c'][ix], 1000, None, False); B += [quantities(w[:, a].numpy()).mean(0) for a in range(len(ix))]
        S, B, K = np.array(S), np.array(B), np.array(K); e = lambda m: (lambda v: [*np.sqrt((v[:, :5] ** 2).mean(0)), np.sqrt((v[:, 5:] ** 2).mean())])((m - true) / PSD); cov = ((true >= S[:, 2]) & (true <= S[:, 3])); o |= {f'{d}_true': true.astype(np.float32), f'{d}_summary': S.astype(np.float32), f'{d}_plain_mean': B.astype(np.float32), f'{d}_rounds': K}
        print(d, 'RMSE / prior SD', np.round(e(S[:, 0]), 3), 'without safeguard', np.round(e(B), 3), 'coverage', np.round([*cov[:, :5].mean(0), cov[:, 5:].mean()], 3), 'posterior SD / prior SD', np.round([*np.sqrt((S[:, 1, :5] ** 2).mean(0)) / PSD[:5], np.sqrt((S[:, 1, 5:] ** 2).mean() / (PSD[5:] ** 2).mean())], 3), 'safeguard acted', int((K < 2).sum()), flush=True)
    np.savez_compressed(OUT / 'extra.npz', **o)


def timing():
    """Seconds per outbreak on two cores, nothing else running. HMC includes finding its coordinates."""
    o = {}
    for d, main in MAIN.items():
        ages, days, kinds, _ = I.DESIGNS[d]; y, c = data('model', d); y, c = y[:8], c[:8]; net = G.load(OUT / f'{d}_seed{main}/model.pt'); draw(net, y[:2], c[:2], 100); t = time.time(); draw(net, y, c); v = (time.time() - t) / 8; f, tmp = RAW / 'timing.bin', RAW / 'timing'; shutil.rmtree(tmp, ignore_errors=True); t = time.time(); H.prepare(f, y, ages, days, kinds, c if days else None); p = (time.time() - t) / 8; t = time.time(); H.run(f, tmp, 8, 400, 1000, I.SEED, goal=I.GOAL); h = (time.time() - t) / 8
        k = json.loads((OUT / f'{d}_seed{main}/complete.json').read_text())['seconds']; o[d] = {'vae_seconds': v, 'vae_training_seconds': k, 'hmc_seconds': p + h, 'hmc_coordinates_seconds': p, 'outbreaks_until_vae_is_cheaper': k / (p + h - v)}; print(d, {a: round(b, 3) for a, b in o[d].items()}, flush=True)
    (OUT / 'timing.json').write_text(json.dumps(o, indent=1))


if __name__ == '__main__': RAW.mkdir(parents=True, exist_ok=True); torch.set_num_threads(2); [globals()[k]() for k in sys.argv[1:]]
