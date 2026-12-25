"""What the ABC tolerance does to alpha, predicted before the formal runs by the linear-Gaussian approximation of abc_design.py.
S = J z + e, e ~ N(0,I); ABC with kernel variance h^2 behaves as if the noise variance were 1+h^2:
  estimate m_h = G S with G = e_a'J'(JJ'+(1+h^2)I)^-1, reported variance V_h = 1 - G J e_a.
  slope of m_h on the truth = G J e_a;  slope of the truth on m_h = G J e_a / G(JJ'+I)G' = 1 only when h = 0."""
import json
import numpy as np
from scipy.stats import norm
from abc_design import NC, OUT, SEED, bins, jac, vst

if __name__ == '__main__':
    Z = np.random.default_rng(SEED).standard_normal((NC, 121)); n = bins(np.zeros(120), 10)[1]; Js = [jac(Z[q], lambda m: vst(bins(m, 10)[0], n)) for q in range(NC)]; rows = []
    for h in (0., .25, .5, .7, 1., 1.5, 2., 3.):
        v = []
        for J in Js: G = np.linalg.solve(J @ J.T + (1 + h * h) * np.eye(12), J[:, 120]); c = G @ J[:, 120]; m = G @ (J @ J.T + np.eye(12)) @ G; V = 1 - c; v.append((c, m, V, 2 * norm.cdf(1.6449 * np.sqrt(V / (1 - 2 * c + m))) - 1))
        c, m, V, cov = np.mean(v, 0); rows.append({'h': h, 'slope': c, 'r2': c * c / m, 'truth_on_estimate_slope': c / m, 'posterior_sd_over_prior': np.sqrt(V), 'coverage90': cov, 'rmse_over_prior_sd': np.sqrt(1 - 2 * c + m)})
    b = rows[0]; print('h     slope  r2    truth-on-estimate  SD ratio to h=0  coverage90  RMSE ratio to h=0')
    for r in rows: print(f"{r['h']:<5g} {r['slope']:.3f}  {r['r2']:.3f}  {r['truth_on_estimate_slope']:.3f}              {r['posterior_sd_over_prior'] / b['posterior_sd_over_prior']:.3f}            {100 * r['coverage90']:.1f}        {r['rmse_over_prior_sd'] / b['rmse_over_prior_sd']:.3f}")
    (OUT / 'tolerance_theory.json').write_text(json.dumps(rows, indent=1))
