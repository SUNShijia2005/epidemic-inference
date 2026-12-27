"""Added after the protocol: the safeguard of household_vae2.Model.guarded on the test data of the original model, and on 4,096 new outbreaks (seed 1600003) that nothing was chosen on."""
import json
import numpy as np
import torch
import counts_vae as C, joint_rk4 as R, rk4_posterior as OP
from evaluate_counts_vae import OUT, NEW, KEYS, summarize
from evaluate_rk4_vae import ROOT as OLD, boot_ci, score


@torch.no_grad()
def means(m, y, guard, n=1000):
    """Posterior means of alpha, beta(t), R(t) and 90% limits of alpha, from n draws; outbreaks where the safeguard acted."""
    y = torch.as_tensor(y, dtype=torch.float32); out, acted = [], []
    for i, b in enumerate(y.split(64)):
        c = torch.zeros(len(b), 0, C.V.M.J); p, k = m.guarded(b, c, seed=64 * i) if guard else (m(b, c), torch.full((len(b),), 2)); torch.manual_seed(1000 + i); z, _ = m.sample(b, c, n, p, False); beta, alpha = R.path_and_alpha(z); out.append([alpha.mean(0), beta.mean(0), (beta / alpha[..., None]).mean(0)]); acted += (64 * i + np.where(k.numpy() < 2)[0]).tolist()
    return {k + '_mean': torch.cat([o[j] for o in out]).numpy() for j, k in enumerate(KEYS)}, acted


if __name__ == '__main__':
    torch.set_num_threads(2); q = np.load(OLD / 'test_truth.npz'); t = {k: q[k] for k in KEYS}; d = R.simulate(4096, 1600003); y3 = d['y'].numpy(); t3 = {'alpha': d['alpha'].numpy(), 'beta': d['beta'].numpy()}; t3['R'] = t3['beta'] / t3['alpha'][:, None]; rm = lambda p, T, k: float(np.sqrt(np.square(p[k + '_mean'] - T[k]).mean())); res = {'same_test_data': {}, 'new_data': {}}
    for name, y, T in (('same_test_data', q['y'], t), ('new_data', y3, t3)):
        old = OP.summarize(OP.load(OLD / 'seed913/model.pt'), y, 1000, 77); res[name]['old913'] = {k: rm(old, T, k) for k in KEYS}
        for s in NEW:
            m = C.load(OUT / f'seed{s}/model.pt')
            for g in (False, True): p, k = means(m, y, g); w = np.square(p['beta_mean'] - T['beta']).mean(1); res[name][f'new{s}' + '_guarded' * g] = {j: rm(p, T, j) for j in KEYS} | {'acted': k, 'worst_beta_rmse': float(np.sqrt(w.max()))}
        for k, v in res[name].items(): print(name, k, {a: (round(b, 4) if isinstance(b, float) else len(b)) for a, b in v.items()}, flush=True)
    (OUT / 'results_safeguard.json').write_text(json.dumps(res, indent=1))
