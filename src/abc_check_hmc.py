"""Does the HMC reference depend on the VAE that prepared it? 64 outbreaks repeated from a Laplace approximation (no VAE), new seed."""
import json
import numpy as np
from abc_study import OUT, diagnostics_of, summary, vs_reference
if __name__ == '__main__':
    A, B = summary('hmc_laplace'), {k: v[:64] for k, v in summary('hmc').items()}; J = diagnostics_of('hmc_laplace'); r = {'outbreaks': 64, 'passed': sum(j['passed'] for j in J), 'max_rhat': max(j['max_rhat'] for j in J), 'min_ess': min(min(j['min_bulk_ess'], j['min_tail_ess']) for j in J), 'difference': vs_reference(A, B)}
    e = np.array([1 / j['alpha_ess'] for j in J]) + np.array([1 / j['alpha_ess'] for j in diagnostics_of('hmc')[:64]]); r['alpha_shift_expected_from_monte_carlo'] = float(np.sqrt(e.mean())); (OUT / 'checks/hmc_without_vae_start.json').write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
