"""How much of the alpha error is limited information, how much is VAE approximation?

Same-model HMC posterior versus two frozen VAEs on 256 fresh simulated outbreaks.
Stages (run from project root):
  python src/reference_ceiling.py prepare   # protocol + data, before any inference
  <run src/joint_hmc.cpp>                   # counts and preconditioner only
  python src/reference_ceiling.py evaluate  # reads truth only after convergence checks
No training, no calibration, no model selection. HMC is an evaluation reference only.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
import brownian_joint_curved as J
import brownian_joint_attention as A
from reference_summary import summarize

OUT = Path('results_brownian/reference_ceiling_20261224')
WORK = Path('/tmp/ceiling')
PRE = Path('results_brownian/joint_alpha_curved/model.pt')
MODELS = {'wake': Path('results_brownian/joint_iwae_20261013/wake/model.pt'),
          'alpha_priority': Path('results_brownian/alpha_priority_20261013/priority/model.pt')}
N, SIM_SEED, HMC_SEED, BOOT_SEED = 256, 1560001, 1560101, 1560002
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_inputs(path, y, mu, L):
    I = torch.eye(121, dtype=torch.float64).expand(len(y), -1, -1)
    Am = torch.linalg.solve_triangular(L.double().transpose(-1, -2), I, upper=True).numpy()
    with open(path, 'wb') as f:
        np.int32(len(y)).tofile(f)
        for i in range(len(y)):
            for x in (y[i].astype(np.float64), mu[i].astype(np.float64), Am[i]):
                np.ascontiguousarray(x, dtype=np.float64).tofile(f)


def prepare():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=False)
    WORK.mkdir(parents=True, exist_ok=True)
    protocol = {
        'question': 'Of the VAE posterior-mean error in alpha, how much is removable by exact inference under the same model?',
        'written_before_data': True,
        'cases': N, 'simulation_seed': SIM_SEED, 'case_selection': 'all cases kept, none replaced',
        'frozen_models': {k: {'path': str(p), 'sha256': sha(p)} for k, p in MODELS.items()},
        'reference': {'target': 'unchanged prior x SIR negative-binomial likelihood, 121 latents', 'sampler': 'src/joint_hmc.cpp',
                      'chains': 4, 'warmup': 1500, 'draws': 3000, 'production_step_scale': 0.25, 'seed': HMC_SEED,
                      'preconditioner': str(PRE), 'preconditioner_sha256': sha(PRE), 'inputs': 'counts only, truth never read'},
        'convergence': 'same gate as 2026-10-12: rank/folded split Rhat<1.01, bulk and tail ESS>=400, zero divergences, all latents, log beta days, log(beta/alpha) days, log posterior',
        'if_not_converged': 'rerun only those cases with step scale 0.125 and 6000 draws; if still failing, report results with and without them',
        'primary': {'quantity': 'achievable RMSE reduction for alpha = 1 - sqrt(V/(V+D))',
                    'V': 'mean HMC posterior variance of alpha (error left under exact inference)',
                    'D': 'mean squared difference between VAE and HMC posterior means of alpha',
                    'interval': f'95% percentile bootstrap over outbreaks, 5000 resamples, seed {BOOT_SEED}',
                    'decision_wake': {'upper bound < 10%': 'mainly limited information: stop tuning the encoder for alpha',
                                      'lower bound > 10%': 'approximation matters: improve the encoder',
                                      'otherwise': 'undecided: report as such'}},
        'secondary': ['alpha RMSE, correlation, regression slope, 90% coverage for HMC and both VAEs on the same cases',
                      'same V/D decomposition for daily beta(t)', '90% interval width ratio VAE/HMC',
                      'primary quantity by tertile of total cases and by peak day (1-40, 41-80, 81-120), descriptive only'],
        'not_done': ['training', 'calibration', 'model replacement', 'use of HMC as teacher'],
        'limits': 'simulated data from the same model; 2-step Euler SIR shared by simulator, HMC and VAE'}
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    d = J.simulate(N, SIM_SEED)
    y = d['y'].numpy()
    np.save(OUT / 'observations.npy', y)
    np.savez_compressed(OUT / 'truth_for_evaluation.npz', alpha=d['alpha'].numpy(), beta=d['beta'].numpy())
    m = J.Model(); m.load_state_dict(torch.load(PRE, weights_only=False)['model']); m.eval()
    with torch.no_grad():
        mu, L, _ = m(d['y'])
    write_inputs(WORK / 'in.bin', y, mu.numpy(), L)
    for k, p in MODELS.items():
        v = A.Model(); v.load_state_dict(torch.load(p, weights_only=False)['model']); v.eval()
        np.savez_compressed(OUT / f'{k}_predictions.npz', **{a: b.numpy() for a, b in A.predict(v, d['y']).items()})
    print('prepared', N, 'cases')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['prepare', 'evaluate'])
    if ap.parse_args().stage == 'prepare':
        prepare()
    else:
        from reference_ceiling_eval import evaluate
        evaluate()
