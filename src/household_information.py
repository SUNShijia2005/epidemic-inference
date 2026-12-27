"""How much does each kind of data say about each parameter? Local (Fisher information) approximation.
The posterior covariance is approximated by the inverse of I + (information in the data), at the true parameters; HMC checks the approximation."""
import numpy as np
import household as M


def jacobian(z, days, h=1e-3):
    """d(expected reports)/dz and d(expected share of households in each state)/dz by central differences."""
    e = np.eye(M.P) * h; v = np.concatenate([z + e, z - e]); x, Y, _ = M.curve(v, days); K = M.sizes().sum(); return (.1 * (x[:M.P] - x[M.P:]) / (2 * h)).T, np.moveaxis(Y[:M.P] - Y[M.P:], 0, -1) / (2 * h * K)


def information(z, days, kinds, rate=False):
    """Fisher information of the counts, and of ONE visited household for every survey round. rate=True adds a last coordinate: log reporting rate / 0.5."""
    u, back = np.unique(np.asarray(days, int), return_inverse=True); x, Y, _ = M.curve(z[None], u); mu = np.maximum(.1 * x[0], 1e-6); Jx, Jy = jacobian(z, u); Q = M.P + rate
    if rate: Jx, Jy = np.concatenate([Jx, .5 * mu[:, None]], 1), np.concatenate([Jy, np.zeros((*Jy.shape[:2], 1))], 2)
    W = 1 / (mu + mu ** 2 / 10); F = [Jx.T @ (W[:, None] * Jx)]; K = M.sizes().sum()
    for k, kind in zip(back, kinds): g = M.category(kind); p = np.bincount(g, Y[0, k] / K, M.J); d = np.zeros((M.J, Q)); np.add.at(d, g, Jy[k]); ok = p > 1e-12; F.append(d[ok].T @ (d[ok] / p[ok, None]))
    return F


def path(): L = np.zeros((120, M.P)); L[:, 0] = .25; L[:, 1:120] = .05 * np.tril(np.ones((120, 119)), -1); return L


def spread(F):
    """Posterior variance / prior variance: alpha, SAR, psi; the average over days of log beta_c(t); and the log reporting rate if it is unknown."""
    C = np.linalg.inv(np.eye(len(F)) + F); L = path(); return np.array([C[120, 120], C[121, 121], C[122, 122], np.einsum('ij,jk,ik->i', L, C[:M.P, :M.P], L).mean() / (L ** 2).sum(1).mean(), *([C[123, 123]] if len(F) > M.P else [])])
