"""Checks of the two-stage VAE (household_vae.py, household_vae2.py, counts_vae.py). Run from the project root. Nothing here uses trained networks or test data.
1. the map that keeps the infection curve: exact inverse, and derivatives against finite differences
2. the density of a posterior draw, computed forwards while drawing and backwards from the draw
3. the gradient of the ELBO against a finite difference (the second look uses the model run as an input, all derivatives are exact)"""
import sys; sys.path.insert(0, 'src')
import numpy as np, torch
import household as M, household_vae as V, household_vae2 as W, counts_vae as C
torch.set_num_threads(1); rng = np.random.default_rng(1); n = 64; z = rng.normal(size=(n, 123)); L = V._lib()
def ref(z): z = np.ascontiguousarray(z); F = np.zeros((len(z), 120)); L.hh_reference(len(z), z.ctypes, F.ctypes); return F
def match(th, F): th, F = np.ascontiguousarray(th), np.ascontiguousarray(F); o = np.zeros((len(th), 120)); L.hh_match(len(th), th.ctypes, F.ctypes, o.ctypes); return o
F = ref(z); lb = np.log(M.parameters(z)['beta_c']); e0 = np.abs(match(z[:, 120:], F) - lb)[lb > np.log(.15)].max(); th = z[:, 120:] + .7 * rng.normal(size=(n, 3)); o = match(th, F); w = V.latents(torch.as_tensor(o), torch.as_tensor(th)).numpy(); a, b = M.curve(z)[0], M.curve(w)[0]; e1 = (np.abs(a - b).sum(1) / a.sum(1)).max()
c1, c2 = rng.normal(size=(2, n, 120)); g = np.zeros((n, 123)); L.hh_reference_back(n, z.ctypes, c1.ctypes, g.ctypes); d = rng.normal(size=z.shape); h = 1e-6; fd = ((ref(z + h * d) - ref(z - h * d)) * c1).sum(1) / (2 * h); r1 = np.abs(fd - (g * d).sum(1)).max() / np.abs(fd).mean()
gt, gF = np.zeros((n, 3)), np.zeros((n, 120)); L.hh_match_back(n, np.ascontiguousarray(th).ctypes, F.ctypes, c2.ctypes, gt.ctypes, gF.ctypes); d1, d2 = rng.normal(size=th.shape), rng.normal(size=F.shape) * F; fd = ((match(th + h * d1, F + h * d2) - match(th - h * d1, F - h * d2)) * c2).sum(1) / (2 * h); r2 = np.abs(fd - (gt * d1).sum(1) - (gF * d2).sum(1)).max() / np.abs(fd).mean()
print(f'1. same constants return the path: {e0:.1e}; other constants keep the infection curve within {e1:.2%}; derivatives {r1:.1e}, {r2:.1e}'); assert e0 < 2e-3 and e1 < .02 and max(r1, r2) < 1e-5
for name, new, sim in (('household, counts only', lambda: V.Model('A'), lambda n, s: V.simulate(n, s, 'A')), ('household, counts and surveys', lambda: V.Model('D'), lambda n, s: V.simulate(n, s, 'D')), ('original model', C.Model, C.simulate)):
    torch.set_default_dtype(torch.float32); torch.manual_seed(1); s, q, m = sim(32, 5), sim(256, 6), new(); m.fit_scaler(q['y'], q['c'])
    for p in m.parameters(): p.data += .02 * torch.randn_like(p)
    torch.set_default_dtype(torch.float64); m = m.double(); y, c = s['y'].double(), s['c'].double(); par = m(y, c); x, lq = m.sample(y, c, 8, par); e1 = (m.density(x, par) - lq).abs().max().item()
    torch.manual_seed(3); l = V.elbo(m, y, c, 8); l.backward(); g = [p.grad.clone() for p in m.parameters()]; k = [torch.randn_like(p) * p.abs().mean() for p in m.parameters()]; h = 1e-5; v = []
    for sgn in (1, -1):
        for p, q in zip(m.parameters(), k): p.data += sgn * h * q
        torch.manual_seed(3); v.append(V.elbo(m, y, c, 8).item())
        for p, q in zip(m.parameters(), k): p.data -= sgn * h * q
    fd, an = (v[0] - v[1]) / (2 * h), sum((a * b).sum() for a, b in zip(g, k)).item(); u = W.Model(m).double()
    for p in u.nets.parameters(): p.data += .03 * torch.randn_like(p)
    par = u(y, c); x, lq = u.sample(y, c, 8, par); e2 = (u.density(x, par) - lq).abs().max().item(); print(f'2. {name}: density two ways {e1:.1e} (first stage), {e2:.1e} (second stage); 3. ELBO slope {an:.5f} against {fd:.5f}'); assert max(e1, e2) < 1e-9 and abs(fd - an) < 1e-3 * (1 + abs(fd))
print('PASS')
