"""Independent checks of src/joint_rk4.py and src/joint_core_rk4.cpp. Run from the project root."""
import sys, time; sys.path.insert(0, 'src')
import numpy as np, torch
from scipy.integrate import solve_ivp
from scipy.stats import nbinom
import joint_rk4 as R
import brownian_joint_vae as J
from compare_sir_solvers import params, log_state
rng = np.random.default_rng(1571001); w = rng.normal(size=(64, 121)); beta, a = params(w)
# 1. SciPy ODE solution, segment by segment
worst = 0
x = R.incidence(*[v.double() for v in R.path_and_alpha(torch.tensor(w))]).numpy()
for j in range(16):
    u, o = np.array([99980., 20.]), []
    for t in range(120):
        b = beta[j, t] / 1e5; r = solve_ivp(lambda _, u: [-b * u[0] * u[1], b * u[0] * u[1] - a[j] * u[1]], (0, 1), u, method='DOP853', rtol=1e-12, atol=1e-9).y[:, -1]; o.append(u[0] - r[0]); u = r
    worst = max(worst, np.abs(x[j] - o).sum() / np.sum(o))
print('incidence vs SciPy, worst L1 error', worst); assert worst < 1e-3
# 2. likelihood against scipy.stats on an independent mean
mu = np.maximum(.1 * log_state(beta, a, 1, 4), 1e-6); y = nbinom.rvs(10, 10 / (10 + mu), random_state=rng).astype(float)
lp, g = R.compiled(w, y); d = np.abs(lp - nbinom.logpmf(y, 10, 10 / (10 + mu)).sum(1)).max(); print('log-likelihood max abs diff', d); assert d < 1e-8
# 3. gradient: finite differences and torch autograd, also far from the prior
for scale in (1., 2.5):
    ww = w * scale; g = R.compiled(ww, y)[1]; e = 1e-5; err = 0
    for j in (0, 1, 30, 75, 119, 120):
        p, q = ww.copy(), ww.copy(); p[:, j] += e; q[:, j] -= e; fd = (R.compiled(p, y)[0] - R.compiled(q, y)[0]) / (2 * e); err = max(err, (np.abs(fd - g[:, j]) / (1 + np.abs(fd))).max())
    v = torch.tensor(ww, requires_grad=True); torch.distributions.NegativeBinomial(10., logits=R.observation_mean(v).log() - np.log(10)).log_prob(torch.tensor(y)).sum().backward()
    ad = (np.abs(v.grad.numpy() - g) / (1 + np.abs(g))).max(); print(f'latents x{scale}: finite-difference error {err:.1e}, autograd error {ad:.1e}'); assert err < 1e-4 and ad < 1e-8
# 4. same latents as the old simulator for a given seed; float32 vs float64 mean
o, n = J.simulate(256, 5), R.simulate(256, 5); torch.testing.assert_close(o['beta'], n['beta']); torch.testing.assert_close(o['alpha'], n['alpha'])
print('old vs new expected curves, mean L1 difference', float(((o['mean'] - n['mean']).abs().sum(1) / n['mean'].sum(1)).mean()))
for bad in [(w[:, :120], y), (w, -y - 1), (w * np.nan, y)]:
    try: R.compiled(*bad)
    except ValueError: continue
    raise AssertionError('invalid input accepted')
from brownian_joint_elbo import compiled as old
W, Y = np.tile(w, (256, 1)), np.tile(y, (256, 1)); R.compiled(W[:1], Y[:1])
for name, f in (('old', old), ('new', R.compiled)):
    try: t = time.time(); f(W, Y); print(f'time per evaluation, {name} solver: {1e6 * (time.time() - t) / len(W):.1f} us')
    except OSError: print(f'time per evaluation, {name} solver: skipped, its library in this repository is built for Mac')
print('PASS')
