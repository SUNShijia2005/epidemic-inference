"""How well does the 'same infection curve' map of the two-stage VAE keep the daily infections when alpha changes?
512 outbreaks from the prior (seed 1610001). alpha moves from 0.20 to the ends of its 95% prior range, 0.135 and 0.296. Run from the project root."""
import sys; sys.path.insert(0, 'src')
import numpy as np, torch
import counts_vae as C, household_vae as V, joint_rk4 as R
torch.set_num_threads(1); d = R.simulate(512, 1610001); lb = d['beta'].double().log(); z0 = V.latents(lb, torch.zeros(512, 1, dtype=torch.float64)).double(); F = C.Reference.apply(z0); m0 = R.observation_mean(z0).numpy()
same = C.Match.apply(torch.zeros(512, 1, dtype=torch.float64), F).numpy(); ok = lb.numpy() > np.log(.01); print('largest error in log beta when alpha stays at 0.20:', f'{np.abs(same - lb.numpy())[ok].max():.1e}')
for a in (.135, .296):
    th = torch.full((512, 1), np.log(a / .2) / .2, dtype=torch.float64); m = R.observation_mean(V.latents(C.Match.apply(th, F), th).double()).numpy(); r = np.abs(m / m0 - 1); print(f'alpha {a}: relative change of daily infections: median {100 * np.median(r):.2f}%, 99% of days below {100 * np.quantile(r, .99):.2f}%, largest change of the total {100 * np.abs(m.sum(1) / m0.sum(1) - 1).max():.2f}%')
