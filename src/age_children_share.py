"""Demonstration for the two-age model: which constants change the ages of the cases? One infection curve; q or eps changes, and beta_c(t) is adjusted so that the
total number of new infections per day stays the same. Saves results_age/identifiability_20261226/children_share.npz"""
import numpy as np
import age as A
OUT = A.ROOT / 'results_age/identifiability_20261226'


def match(th, target, it=60):
    """beta_c(t) that gives exactly the daily total `target` when the five constants are th (latent units)."""
    L = A.library('age_match'); f = target.copy()
    for _ in range(it):
        lb = np.zeros((1, 120)); a, b = np.ascontiguousarray(th[None]), np.ascontiguousarray(f[None]); L.ag_match(1, a.ctypes, b.ctypes, lb.ctypes); z = np.concatenate([[(lb[0, 0] - np.log(.35)) / .25], np.diff(lb[0]) / .05, th]); x = A.curve(z)[0][0]; f *= target / x.sum(0)
    return z, x, np.abs(x.sum(0) - target).max() / target.max()


if __name__ == '__main__':
    rng = np.random.default_rng(1800140); Z = rng.normal(size=(256, 125)); Z[:, 120:] = 0; X = A.curve(Z)[0].sum(1); k = np.where((X.sum(1) > 3e4) & (X.sum(1) < 4e4) & (X.argmax(1) > 40) & (X.argmax(1) < 90))[0][0]; ref = X[k]; o = {'daily_infections': ref}      # same rule as household_same_curve.py: the first outbreak that infects 30-40% and peaks between days 40 and 90
    eps = lambda v: (np.log(v / (1 - v)) - .2) / .6; sets = {'q_low': (.5, .55), 'q_mid': (1., .55), 'q_high': (2., .55), 'eps_low': (1., .3), 'eps_high': (1., .8)}
    for name, (q, e) in sets.items(): th = np.zeros(5); th[3], th[4] = np.log(q) / .4, eps(e); z, x, err = match(th, ref); o |= {f'{name}_share': x[0] / x.sum(0), f'{name}_total': x[0].sum() / x.sum()}; print(name, 'q', q, 'eps', e, 'largest difference of the total curve / peak', f'{err:.1e}', 'children among all infections', round(float(x[0].sum() / x.sum()), 3), 'range over days 10-120', (x[0] / x.sum(0))[10:].min().round(3), (x[0] / x.sum(0))[10:].max().round(3))
    np.savez_compressed(OUT / 'children_share.npz', **o)
