"""Independent check of the household HMC: elliptical slice sampling (Murray et al. 2010; Nishihara et al. 2014). It needs no gradient, no step size
and no C++ sampler code, only the likelihood that check_household.py compares with SciPy. One simulated outbreak for each kind of data."""
import sys, time; sys.path.insert(0, 'src')
from pathlib import Path
import numpy as np
import household as M, household_posterior as H
from brownian_mcmc import ess
rng = np.random.default_rng(1700120); r8 = list(range(15, 121, 15)); chains, warm, keep = 64, 300, int(sys.argv[1]) if len(sys.argv) > 1 else 3000; out = Path('/tmp/check_household_hmc')
for name, days, kinds, m in (('counts only', [], [], []), ('counts + blood test', [120], [M.BLOOD], [2000]), ('counts + PCR', r8, [M.PCR] * 8, [250] * 8), ('counts + PCR and blood', r8, [M.BOTH] * 8, [250] * 8)):
    z = rng.normal(size=(1, 123)); x, Y, _ = M.curve(z, days); y = M.report(x, rng); c = M.survey(Y, m, kinds, rng); f = out / f"{name.replace(' ', '_')}.bin"; H.prepare(f, y, days, kinds, c); d = out / f.stem
    for old in d.glob('*'): old.unlink()
    H.run(f, d, 1, 500, 2000, 11, 1); a, info = H.load(d, 0); t = time.time()
    m0, S, U, w, l, A, _ = H.coordinates(y[0], days, kinds, c[0] if len(days) else None)

    def place(v): u = v[:, :3]; r = np.sqrt(((u[:, None] - U[None]) ** 2).sum(-1)); return np.concatenate([l[0] + u @ l[1:] + r ** 3 @ w + v[:, 3:] @ A.T, m0 + u @ S.T], 1)

    def extra(v): q = place(v); lp = M.loglik(q, np.tile(y, (len(v), 1)), days, kinds, np.tile(c, (len(v), 1, 1)) if len(days) else None, False); return np.where(np.isfinite(lp), lp, -np.inf) - .5 * (q ** 2).sum(1) + .5 * (v ** 2).sum(1)    # log posterior minus the standard normal that the slice sampler already covers
    v = rng.normal(size=(chains, 123)); L = extra(v); D = []
    for it in range(warm + keep):
        e = rng.normal(size=v.shape); level = L + np.log(rng.random(chains)); th = rng.random(chains) * 2 * np.pi; lo, hi = th - 2 * np.pi, th.copy(); todo = np.ones(chains, bool)
        while todo.any():
            k = np.where(todo)[0]; t2 = v[k] * np.cos(th[k])[:, None] + e[k] * np.sin(th[k])[:, None]; Lk = extra(t2); ok = Lk > level[k]; g = k[ok]; v[g], L[g] = t2[ok], Lk[ok]; todo[g] = False; b = k[~ok]; neg = th[b] < 0; lo[b[neg]] = th[b[neg]]; hi[b[~neg]] = th[b[~neg]]; th[b] = lo[b] + rng.random(len(b)) * (hi[b] - lo[b])
        if it >= warm: D.append(place(v))
    D = np.stack(D, 1); pick = lambda z: np.concatenate([z[..., 120:], np.log(M.parameters(z)['beta_c'])[..., [0, 20, 40, 60, 80, 100, 119]]], -1); p, q = pick(a), pick(D); ep, eq = ess(p), ess(q)
    sp, sq = p.std((0, 1)), q.std((0, 1)); zm = (p.mean((0, 1)) - q.mean((0, 1))) / np.sqrt(sp ** 2 / ep + sq ** 2 / eq); zs = np.log(sp / sq) / np.sqrt(.5 / ess((p - p.mean((0, 1))) ** 2) + .5 / ess((q - q.mean((0, 1))) ** 2))
    print(f"{name}: slice sampler {time.time() - t:.0f} s, effective draws HMC {ep.min():.0f}+, slice {eq.min():.0f}+; HMC divergences {info['divergences']}\n   means, in standard errors of the difference: {zm.round(1)}\n   SDs, in standard errors of the difference:   {zs.round(1)}\n   SD ratio HMC/slice: {(sp / sq).round(3)}", flush=True); assert np.abs(zm).max() < 4.5 and np.abs(zs).max() < 4.5 and ep.min() > 400 and eq.min() > 400
print('PASS: alpha, SAR, psi and log beta_c on 7 days agree between the two samplers')
