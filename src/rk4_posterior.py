"""Posterior summaries for the counts-only VAE by direct sampling from q (no weighting).

Sampling gives alpha, beta(t) and R(t)=beta(t)/alpha from the same joint draws, so their
dependence is kept. Used for the rk4 models; the quadrature version in
brownian_joint_conditional.predict is the cross-check for alpha and beta."""
import numpy as np
import torch
import brownian_joint_attention as A
import brownian_joint_iwae as I
import joint_rk4 as R


def load(path):
    m = A.Model(); m.load_state_dict(torch.load(path, weights_only=False)['model']); m.eval(); return m


@torch.no_grad()
def summarize(m, y, draws=4000, seed=0):
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32); out = []
    g = torch.random.get_rng_state(); torch.manual_seed(seed)
    for b in y.split(16):
        w, _ = I.draw(m(b), m.A, draws)                       # (draws, batch, 121)
        beta, alpha = R.path_and_alpha(w); r = beta / alpha[..., None]
        q = torch.tensor([.05, .95]); o = {'alpha_mean': alpha.mean(0), 'alpha_var': alpha.var(0), 'beta_mean': beta.mean(0), 'beta_var': beta.var(0), 'R_mean': r.mean(0)}
        for n, x in (('alpha', alpha), ('beta', beta), ('R', r)):
            s = x.sort(0).values; o[n + '_lo90'], o[n + '_hi90'] = s[int(.05 * draws)].clone(), s[int(.95 * draws) - 1].clone()   # clone: a view would keep every sorted draw in memory
        out.append(o)
    torch.random.set_rng_state(g)
    return {k: torch.cat([o[k] for o in out]).numpy() for k in out[0]}
