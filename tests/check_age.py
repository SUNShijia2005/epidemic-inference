"""Checks of the two-age household model (age_model.hpp, age.py, age_full.hpp, age_match.cpp, age_vae.py). Run from the project root. No trained networks, no test data.
1. with equal ages it is the household model   2. it agrees with the complete model that also stores who is infectious   3. likelihood against a separate Python
version, gradient against finite differences   4. the person-by-person simulation has the right mean   5. the same-infection-curve map and its derivatives
6. density and ELBO slope of the VAE"""
import sys; sys.path.insert(0, 'src')
import numpy as np, torch
from scipy.stats import nbinom, binom
import age as A, household as M, age_vae as G, household_vae as V, household_vae2 as W
rng = np.random.default_rng(1); z = rng.normal(size=(16, A.P)); c, a, h = A.types(); t, s0, s1, i = A.states()
fl = ('-DEQUAL_AGES', '-DCONTACT_RATIO=1.'); x, Y, _ = A.curve(z, [60, 120], flags=fl); x0, Y0, _ = M.curve(z[:, :123], [60, 120]); ix = {k: j for j, k in enumerate(zip(*M.states()))}; to = np.array([ix[k] for k in zip((c + a)[t], s0 + s1, i)]); U = np.zeros((16, 2, M.J)); np.add.at(np.moveaxis(U, -1, 0), to, np.moveaxis(Y, -1, 0)); e = np.abs(x.sum(1) - x0).max() / x0.max(), np.abs(U - Y0).max()
print(f'1. equal ages: infections {e[0]:.1e}, household states {e[1]:.1e}'); assert max(e) < 1e-9
x, Y, _ = A.curve(z, [60, 120], 16); xf, Yf = A.curve_full(z, [60, 120], 16); e = np.abs(x - xf).max() / xf.max(), np.abs(Y - Yf).max(), np.abs(Y.sum(-1) - h.sum()).max(); print(f'2. complete model: infections by age {e[0]:.1e}, states {e[1]:.1e}; households conserved {e[2]:.1e}'); assert max(e) < 1e-8
days, kinds = [30, 75, 120], [A.PCR, A.BLOOD, A.BOTH]; x, Y, _ = A.curve(z, days); y = A.report(x, rng); S = A.survey(Y, [250] * 3, kinds, rng); w = z + .2 * rng.normal(size=z.shape); lp, g = A.loglik(w, y, True, days, kinds, S, constants=True); xw, Yw, _ = A.curve(w, days); own = np.zeros(16)
for q in range(16):
    mu = np.maximum(.1 * xw[q].sum(0), 1e-6); p = xw[q, 0] / xw[q].sum(0); own[q] = nbinom.logpmf(y[q, :120], 10, 10 / (10 + mu)).sum() + binom.logpmf(y[q, 120:], y[q, :120], p).sum()
    for k, kind in enumerate(kinds):
        key = [(t[j], s0[j], s1[j]) if kind == A.BLOOD else (t[j], i[j]) if kind == A.PCR else j for j in range(len(t))]; n, m = {}, {}
        for j, u in enumerate(key): n[u] = n.get(u, 0) + S[q, k, j]; m[u] = m.get(u, 0) + Yw[q, k, j]
        own[q] += sum(v * np.log(m[u] / h[t[u] if kind == A.BOTH else u[0]]) for u, v in n.items() if v)
d = rng.normal(size=z.shape); f = lambda e: A.loglik(w + e * d, y, True, days, kinds, S)[0]; fd = (f(1e-5) - f(-1e-5)) / 2e-5; e = np.abs(own - lp).max(), np.abs(fd - (g * d).sum(1)).max() / np.abs(fd).mean(); fast = np.abs(A.loglik(w, y, True, days, kinds, S, flags=('-DSUB=2',))[0] - A.loglik(w, y, True, days, kinds, S)[0]).max()
print(f'3. log-likelihood against the Python version {e[0]:.1e}; gradient {e[1]:.1e}; two instead of four steps a day {fast:.1e}'); assert e[0] < 1e-6 and e[1] < 1e-5 and fast < .01
u = np.zeros((1, A.P)); u[0, 120:] = [0, .8, 0, 1., .5]; u[0, 0] = .6; x, Y, _ = A.curve(u, [60]); n = 40; X, E, _ = A.simulate_exact(np.repeat(u, n, 0), [60], 7, 10.); m, sd = X.mean(0) / 10, X.std(0) / 10 / np.sqrt(n - 1); tot, st = X.sum(2).mean(0) / 10, X.sum(2).std(0) / 10 / np.sqrt(n - 1); r = tot / x[0].sum(1) - 1
print(f'4. exact simulation with 1,000,000 people, {n} runs: total infections of children {r[0]:+.2%} (standard error {st[0] / x[0, 0].sum():.2%}), adults {r[1]:+.2%} ({st[1] / x[0, 1].sum():.2%})'); assert (np.abs(r) < 4 * st / x[0].sum(1) + .01).all()
L = A.library('age_match'); n = 32; z = rng.normal(size=(n, A.P))
def ref(z): z = np.ascontiguousarray(z); F = np.zeros((len(z), 240)); L.ag_reference(len(z), z.ctypes, F.ctypes); return F
def match(th, F): th, F = np.ascontiguousarray(th), np.ascontiguousarray(F); o = np.zeros((len(th), 120)); L.ag_match(len(th), th.ctypes, F.ctypes, o.ctypes); return o
F = ref(z); tot = F[:, :120] + F[:, 120:]; lb = np.log(A.parameters(z)['beta_c']); e0 = np.abs(match(z[:, 120:], tot) - lb)[lb > np.log(.15)].max(); th = z[:, 120:] + .7 * rng.normal(size=(n, 5)); o = match(th, tot); w = np.concatenate([(o[:, :1] - np.log(.35)) / .25, np.diff(o, axis=1) / .05, th], 1); p, q = A.curve(z)[0].sum(1), A.curve(w)[0].sum(1); e1 = (np.abs(p - q).sum(1) / p.sum(1)).max(); H = 1e-6
k = rng.normal(size=F.shape); g = np.zeros((n, A.P)); L.ag_reference_back(n, np.ascontiguousarray(z).ctypes, k.ctypes, g.ctypes); d = rng.normal(size=z.shape); fd = ((ref(z + H * d) - ref(z - H * d)) * k).sum(1) / (2 * H); r1 = np.abs(fd - (g * d).sum(1)).max() / np.abs(fd).mean()
k = rng.normal(size=(n, 120)); gt, gF = np.zeros((n, 5)), np.zeros((n, 120)); L.ag_match_back(n, np.ascontiguousarray(th).ctypes, np.ascontiguousarray(tot).ctypes, k.ctypes, gt.ctypes, gF.ctypes); d1, d2 = rng.normal(size=th.shape), rng.normal(size=tot.shape) * tot; fd = ((match(th + H * d1, tot + H * d2) - match(th - H * d1, tot - H * d2)) * k).sum(1) / (2 * H); r2 = np.abs(fd - (gt * d1).sum(1) - (gF * d2).sum(1)).max() / np.abs(fd).mean()
print(f'5. same constants return the path {e0:.1e}; other constants keep the infection curve within {e1:.2%}; derivatives {r1:.1e}, {r2:.1e}'); assert e0 < 2e-3 and e1 < .03 and max(r1, r2) < 1e-5
torch.set_num_threads(1)
for name in G.DESIGNS:
    torch.set_default_dtype(torch.float32); torch.manual_seed(1); s, q, m = G.simulate(8, 8, name), G.simulate(128, 6, name), G.Model(name); m.fit_scaler(q['y'], q['c'])
    for p in m.parameters(): p.data += .02 * torch.randn_like(p)
    torch.set_default_dtype(torch.float64); m = m.double(); y, k = s['y'].double(), s['c'].double(); par = m(y, k); x, lq = m.sample(y, k, 8, par); e1 = (m.density(x, par) - lq).abs().max().item(); torch.manual_seed(3); V.elbo(m, y, k, 8).backward(); g = [p.grad.clone() for p in m.parameters()]; dr = [torch.randn_like(p) * p.abs().mean() for p in m.parameters()]; v = []
    for sgn in (1, -1):
        for p, r in zip(m.parameters(), dr): p.data += sgn * 1e-6 * r
        torch.manual_seed(3); v.append(V.elbo(m, y, k, 8).item())
        for p, r in zip(m.parameters(), dr): p.data -= sgn * 1e-6 * r
    fd, an = (v[0] - v[1]) / 2e-6, sum((p * r).sum() for p, r in zip(g, dr)).item(); u = W.Model(m).double()
    for p in u.nets.parameters(): p.data += .03 * torch.randn_like(p)
    par = u(y, k); x, lq = u.sample(y, k, 8, par); e2 = (u.density(x, par) - lq).abs().max().item(); print(f'6. {name}: density two ways {e1:.1e} (first stage), {e2:.1e} (second stage); ELBO slope {an:.5f} against {fd:.5f}'); assert max(e1, e2) < 1e-9 and abs(fd - an) < 1e-3 * (1 + abs(fd))
print('PASS')
