"""How much does each kind of data say about each parameter of the two-age household model? Local (Fisher information) approximation:
posterior covariance = inverse of I + (information in the data), at the true parameters. HMC checks it (age_identifiability.py)."""
import numpy as np
import age as A
T, P, C = A.T, A.P, A.C


def jacobian(z, days, h=1e-3):
    """d(expected infections by age)/dz and d(expected share of households in each state)/dz by central differences."""
    e = np.eye(P) * h; v = np.concatenate([z + e, z - e]); x, Y, _ = A.curve(v, days, 2); K = A.types()[2].sum(); return np.moveaxis(x[:P] - x[P:], 0, -1) / (2 * h), np.moveaxis(Y[:P] - Y[P:], 0, -1) / (2 * h * K)


def information(z, days=(), kinds=(), extra=()):
    """Fisher information of the total counts, of the ages of the reported cases, and of ONE visited household for every survey round.
    extra: additional unknowns appended to z. 'rate': log reporting rate / 0.5; 'ratio': log(reporting of children / reporting of adults) / 0.3."""
    u, back = np.unique(np.asarray(days, int), return_inverse=True); x, Y, _ = A.curve(z[None], u, 2); x = np.maximum(x[0], 1e-9); Jx, Jy = jacobian(z, u); Q = P + len(extra); mu = np.maximum(.1 * x.sum(0), 1e-6); p = x[0] / x.sum(0)
    Jm = np.concatenate([.1 * Jx.sum(0), np.zeros((T, len(extra)))], 1); Jl = np.concatenate([Jx[0] / x[0, :, None] - Jx[1] / x[1, :, None], np.zeros((T, len(extra)))], 1)     # derivative of the expected total and of logit(share of children)
    for k, n in enumerate(extra):
        if n == 'rate': Jm[:, P + k] = .5 * mu
        if n == 'ratio': Jm[:, P + k] = .3 * .1 * x[0]; Jl[:, P + k] = .3
    F = [Jm.T @ (Jm / (mu + mu ** 2 / 10)[:, None]), Jl.T @ (Jl * (mu * p * (1 - p))[:, None])]; K = A.types()[2].sum(); J = Y.shape[-1]
    for k, kind in zip(back, kinds): g = A.category(kind); q = np.bincount(g, np.maximum(Y[0, k], 0) / K, J); d = np.zeros((J, Q)); np.add.at(d, g, np.concatenate([Jy[k], np.zeros((J, len(extra)))], 1)); ok = q > 1e-12; F.append(d[ok].T @ (d[ok] / q[ok, None]))
    return F


def path(): L = np.zeros((T, P)); L[:, 0] = .25; L[:, 1:T] = .05 * np.tril(np.ones((T, T - 1)), -1); return L


def spread(F):
    """Posterior variance / prior variance: the five constants, the average over days of log beta_c(t), and any additional unknown."""
    V = np.linalg.inv(np.eye(len(F)) + F); L = path(); return np.array([*np.diag(V)[T:P], np.einsum('ij,jk,ik->i', L, V[:P, :P], L).mean() / (L ** 2).sum(1).mean(), *np.diag(V)[P:]])
