"""Independent checks of the household model (src/household_model.hpp, household_sim.cpp). Run from the project root."""
import sys; sys.path.insert(0, 'src')
import numpy as np
from math import comb
from scipy.integrate import solve_ivp
from scipy.stats import nbinom, multinomial
import household as M
rng = np.random.default_rng(1700001); n, s, i = M.states(); H = M.sizes(); assert H @ np.arange(1, 7) == 1e5
z = rng.normal(size=(512, 123)); par = M.parameters(z)

# 1. without household transmission the totals must follow the SIR model used so far (joint_rk4.py's equations, solved by SciPy)
w = z[:12].copy(); w[:, 121] = -200; p0 = M.parameters(w); x = M.curve(w, sub=64)[0]; worst = 0
for c in range(len(w)):
    u, out = np.array([99980., 20.]), []
    for t in range(120):
        b, a = p0['beta_c'][c, t] / 1e5, p0['alpha'][c]; r = solve_ivp(lambda _, u: [-b * u[0] * u[1], b * u[0] * u[1] - a * u[1]], (0, 1), u, method='DOP853', rtol=1e-11, atol=1e-9).y[:, -1]; out.append(u[0] - r[0]); u = r
    worst = max(worst, np.abs(x[c] - out).sum() / np.sum(out))
print(f'1. beta_h = 0 against the SIR model solved by SciPy: worst curve error {worst:.1e}'); assert worst < 1e-6

# 2. the full equations against SciPy, written a second time from the transition rates (dense matrix, no shared code)
def equations(a, bh, psi, bc):
    idx = {k: j for j, k in enumerate(zip(n, s, i))}; A, C = np.zeros((83, 83)), np.zeros((83, 83))
    for (nn, ss, ii), j in idx.items():
        if ii: k = idx[(nn, ss, ii - 1)]; A[k, j] += a * ii; A[j, j] -= a * ii
        if ss: k = idx[(nn, ss - 1, ii + 1)]; C[k, j] += ss; C[j, j] -= ss
        if ss and ii: h = ss * bh * ii / (nn - 1) ** psi; A[k, j] += h; A[j, j] -= h
    return lambda _, y: A @ y + bc * (i @ y) / 1e5 * (C @ y)
worst = 0
for c in range(4):
    y = np.zeros(83)
    for k in range(6): q = 20 * (k + 1) * H[k] / 1e5; y[(n == k + 1) & (s == k + 1) & (i == 0)] = H[k] - q; y[(n == k + 1) & (s == k) & (i == 1)] = q
    out = []
    for t in range(120): f = equations(par['alpha'][c], par['beta_h'][c], par['psi'][c], par['beta_c'][c, t]); r = solve_ivp(f, (0, 1), y, method='DOP853', rtol=1e-10, atol=1e-8).y[:, -1]; out.append(s @ y - s @ r); y = r
    X, Y, _ = M.curve(z[c:c + 1], [120], sub=64); worst = max(worst, np.abs(X[0] - out).sum() / np.sum(out), np.abs(Y[0, 0] - y).sum() / H.sum())
print(f'2. household equations against an independent SciPy version: worst error {worst:.1e}'); assert worst < 1e-6

# 3. step size: 4 steps a day against 64
for scale in (1., 2.):
    v = rng.normal(size=(4096, 123)) * scale; a, b = M.curve(v, [120]), M.curve(v, [120], sub=64); e = np.abs(a[0] - b[0]).sum(1) / b[0].sum(1); y = M.report(b[0], rng); f = lambda x: nbinom.logpmf(y, 10, 10 / (10 + np.maximum(.1 * x, 1e-6))).sum(1); d = np.abs(f(a[0]) - f(b[0]))
    print(f'3. four RK4 steps a day (more on days with fast rates), latents x{scale:g}: curve error mean {e.mean():.1e}, max {e.max():.1e}; log-likelihood error median {np.median(d):.1e}, max {d.max():.1e}; household states max {np.abs(a[1] - b[1]).max():.1e} households; smallest daily count {a[0].min():.1e}')
    assert all(np.isfinite(k).all() for k in a) and e.max() < 1e-2 and (scale > 1 or (e.max() < 1e-4 and d.max() < 1e-2))

# 4. final outbreak sizes in households against the exact formula (Ball 1986; Addy, Longini & Haber 1991), after the epidemic has ended
v = np.zeros((1, 123)); v[0, 120] = 10; v[0, 0] = 7.6; v[0, 121] = 1; v[0, 122] = .5; q = {k: x[0] for k, x in M.parameters(v).items()}; Y = M.curve(v, [120], sub=64)[1][0, 0]; assert (i @ Y) < 1e-3
pi = Y[(n == 1) & (s == 1)][0] / (H[0] * (1 - 20 / 1e5)); worst = 0
def final(m, a0, b):                                                    # m susceptible and a0 infectious members, hazard b per pair: distribution of the number infected among the m
    phi = lambda th: q['alpha'] / (q['alpha'] + th); P = np.zeros(m + 1)
    for l in range(m + 1): P[l] = (comb(m, l) - sum(comb(m - j, l - j) * P[j] / (phi(b * (m - l)) ** (j + a0) * pi ** (m - l)) for j in range(l))) * phi(b * (m - l)) ** (l + a0) * pi ** (m - l)
    return P
for k in range(1, 7):
    b = q['beta_h'] / max(k - 1, 1) ** q['psi'] if k > 1 else 0.; e = 20 * k / 1e5; P = (1 - e) * final(k, 0, b); P[1:] += e * final(k - 1, 1, b); got = np.array([Y[(n == k) & (s == k - j)].sum() for j in range(k + 1)]) / H[k - 1]; worst = max(worst, np.abs(P - got).max())
print(f"4. final household outbreak sizes against the exact formula: largest difference {worst:.1e} (community escape {pi:.2f}, SAR {q['sar']:.2f})"); assert worst < 1e-4

# 5. likelihood and gradient, with all three kinds of survey
days, kinds = [30, 60, 90, 120], [M.PCR, M.BOTH, M.PCR, M.BLOOD]; v = z[:64]; x, Y, _ = M.curve(v, days); y = M.report(x, rng); c = M.survey(Y, [300] * 4, kinds, rng); lp, g = M.loglik(v, y, days, kinds, c, constants=True); ref = nbinom.logpmf(y, 10, 10 / (10 + np.maximum(.1 * x, 1e-6))).sum(1)
for k, kind in enumerate(kinds):
    cat = M.category(kind)
    for a in range(len(v)): Qk = np.bincount(cat, Y[a, k], 83); ref[a] += (c[a, k] * np.log(np.where(c[a, k] > 0, Qk, 1) / H[n - 1])).sum()
print(f'5. likelihood against SciPy: {np.abs(lp - ref).max():.1e}'); assert np.abs(lp - ref).max() < 1e-7
for scale in (1., 2.):
    u = v * scale; lp, g = M.loglik(u, y, days, kinds, c); err = 0; assert np.isfinite(lp).all() and np.isfinite(g).all()
    ok = M.curve(u)[0].min(1) > .01                                     # with fewer expected infections on some day, S(t)-S(t+1) keeps too few digits for finite differences
    for j in (0, 1, 30, 75, 118, 119, 120, 121, 122): p, m = u.copy(), u.copy(); p[:, j] += 1e-5; m[:, j] -= 1e-5; fd = (M.loglik(p, y, days, kinds, c, False) - M.loglik(m, y, days, kinds, c, False)) / 2e-5; err = max(err, (np.abs(fd - g[:, j]) / (1 + np.abs(fd)))[ok].max())
    print(f'   gradient against finite differences, latents x{scale:g}: {err:.1e} ({ok.sum()} outbreaks compared)'); assert err < 1e-3 and ok.sum() > 20

# 6. exact stochastic simulation against the equations, in a population 100 times larger so that chance matters little
v = z[(par['beta_c'].mean(1) > .3) & (par['beta_c'].mean(1) < .6)][:6]; x, Y, _ = M.curve(v, [40, 80, 120]); X, YY, ev = M.simulate_exact(v, [40, 80, 120], 5, 100.); r = np.abs(X / 100 - x).sum(1) / x.sum(1); h = np.abs(YY / 100 - Y).sum(2) / H.sum()
print(f'6. exact simulation with 10 million people: curve differs by {r.mean():.1%} on average (max {r.max():.1%}), household states by {h.mean():.2%} (max {h.max():.2%})'); assert r.max() < .1
print('PASS')
