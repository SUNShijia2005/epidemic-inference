"""Demonstration: very different household transmission, identical expected case counts. Only beta_c(t) has to change. Saves same_curve.npz"""
import numpy as np
import household as M
OUT = M.ROOT / 'results_household/identifiability_20261226'


def match(th, target, it=60):
    """beta_c(t) that gives exactly the daily infections `target` when the constants are th (latent units). Counts alone cannot tell the result from the original."""
    L = M.library('household_match'); f = target.copy()
    for _ in range(it):
        lb = np.zeros((1, 120)); a, b = np.ascontiguousarray(th[None]), np.ascontiguousarray(f[None]); L.hh_match(1, a.ctypes, b.ctypes, lb.ctypes); z = np.concatenate([[(lb[0, 0] - np.log(.35)) / .25], np.diff(lb[0]) / .05, th]); x = M.curve(z)[0][0]; f *= target / x
    return z, np.abs(x - target).max() / target.max()


if __name__ == '__main__':
    rng = np.random.default_rng(1700140); Z = rng.normal(size=(256, 123)); Z[:, 120:] = 0; X = M.curve(Z)[0]; k = np.where((X.sum(1) > 3e4) & (X.sum(1) < 4e4) & (X.argmax(1) > 40) & (X.argmax(1) < 90))[0][0]; z, ref = Z[k], X[k]      # the first simulated outbreak that infects 30-40% of people and peaks between days 40 and 90
    o = {'daily_infections': ref}; sets = {'low': (.0, .08, .75), 'mid': (.0, .20, .75), 'high': (.0, .40, .75)}
    for name, (a, sar, psi) in sets.items():
        th = np.array([a, np.log(sar / (1 - sar) / .25) / .6, (psi - .75) / .4]); w, err = match(th, ref); q = M.parameters(w); x, Y, I = M.curve(w, [60, 120]); n, s, i = M.states(); D = np.array([[Y[0, 1][(n == k) & (n - s == j)].sum() / M.sizes()[k - 1] for j in range(7)] for k in range(1, 7)])
        o |= {f'{name}_beta_c': q['beta_c'], f'{name}_final': D, f'{name}_sar': sar, f'{name}_infectious': I[0]}; print(name, 'SAR', sar, 'largest difference in daily infections / peak', f'{err:.1e}', 'beta_c range', q['beta_c'].min().round(3), q['beta_c'].max().round(3), 'share of 4-person households with 0..4 infected', D[3, :5].round(3))
    print('total infected', ref.sum()); np.savez_compressed(OUT / 'same_curve.npz', **o)
