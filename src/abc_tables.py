"""Markdown tables of the comparison, written from results.json and cost.json so that no number is typed by hand.
usage: python src/abc_tables.py            writes tables.md"""
import json
from abc_study import OUT, MAIN, SEEDS
R = json.loads((OUT / 'results.json').read_text()); S, V, P, Q, B = R['scores'], R['vs_reference'], R['paired_ratio_to_reference'], R['sampling'], R['by_size']
C = json.loads((OUT / 'cost.json').read_text())['methods'] if (OUT / 'cost.json').exists() else {}
VAE, STD, ADJ, IMP = f'vae{MAIN}', 'S_h1.5', 'S_h1.5_adjusted', 'F_h0.5'
NAME = {'hmc': 'HMC (reference)', VAE: 'VAE', STD: 'Standard ABC-MCMC', ADJ: 'Standard ABC + regression correction', IMP: 'Improved ABC-MCMC', 'hmc_totals': 'HMC, ten-day totals only'}; MAIN5 = ['hmc', VAE, STD, ADJ, IMP]
f = lambda m, k, d=3: f"{S[m][k]['value']:.{d}f}"; pc = lambda m, k, d=1: f"{100 * S[m][k]['value']:.{d}f}%"
def ratio(m, k, d=1): x = P[m][k + '_ratio']; return f"{100 * (x['value'] - 1):+.{d}f}% ({100 * (x['ci95'][0] - 1):+.{d}f} to {100 * (x['ci95'][1] - 1):+.{d}f})"
def ci(x, d=2): return f"{x['value']:.{d}f} ({x['ci95'][0]:.{d}f}–{x['ci95'][1]:.{d}f})"
def table(head, rows): return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])
def five(k, d): v = [S[f'vae{s}'][k]['value'] for s in SEEDS]; return f'{min(v):.{d}f}–{max(v):.{d}f}'
def five_pc(k): v = [100 * S[f'vae{s}'][k]['value'] for s in SEEDS]; return f'{min(v):.1f}%–{max(v):.1f}%'


T = {}
T['accuracy'] = table(['Method', 'α RMSE', 'α MAE', 'α r', 'β(t) RMSE', 'β(t) MAE', 'β(t) r', 'R(t) RMSE', 'R(t) MAE', 'R(t) r'],
                      [[NAME[m], f(m, 'alpha_rmse', 4), f(m, 'alpha_mae', 4), f(m, 'alpha_corr'), f(m, 'beta_rmse'), f(m, 'beta_mae'), f(m, 'beta_corr'), f(m, 'R_rmse'), f(m, 'R_mae'), f(m, 'R_corr')] for m in MAIN5] + [['VAE, five seeds', five('alpha_rmse', 4), five('alpha_mae', 4), five('alpha_corr', 3), five('beta_rmse', 3), five('beta_mae', 3), five('beta_corr', 3), five('R_rmse', 3), five('R_mae', 3), five('R_corr', 3)]])
T['ratio'] = table(['RMSE relative to HMC', 'α', 'β(t)', 'R(t)'], [[NAME[m], ratio(m, 'alpha_rmse'), ratio(m, 'beta_rmse'), ratio(m, 'R_rmse')] for m in MAIN5[1:]])
T['pairs'] = table(['RMSE ratio', 'α', 'β(t)', 'R(t)'], [[k.replace(VAE, 'VAE').replace(ADJ, 'standard ABC + regression correction').replace(STD, 'standard ABC').replace(IMP, 'improved ABC')] + [ci(v[q + '_rmse_ratio'], 3) for q in ('alpha', 'beta', 'R')] for k, v in R['pairs'].items()])
T['uncertainty'] = table(['Method', 'α coverage', 'α interval width', 'β(t) coverage', 'β(t) interval width', 'R(t) coverage', 'R(t) interval width'], [[NAME[m], pc(m, 'alpha_cov90'), f(m, 'alpha_width90'), pc(m, 'beta_cov90'), f(m, 'beta_width90'), pc(m, 'R_cov90'), f(m, 'R_width90', 2)] for m in MAIN5] + [['VAE, five seeds', five_pc('alpha_cov90'), five('alpha_width90', 3), five_pc('beta_cov90'), five('beta_width90', 3), five_pc('R_cov90'), five('R_width90', 2)]])
T['levels'] = table(['Method', *[f'{n} {q}%' for n in ('α', 'β(t)', 'R(t)') for q in (50, 80, 95)]], [[NAME[m], *[pc(m, f'{k}_cov{q}') for k in ('alpha', 'beta', 'R') for q in (50, 80, 95)]] for m in MAIN5])
SHR = MAIN5 + ['hmc_totals', 'F_h0.25', 'F_h1', 'S_h1', 'S_h2', 'S_h3']; lab = lambda m: NAME['hmc_totals'] if m == 'hmc_totals' else ('Improved ABC, h = ' if m[0] == 'F' else 'Standard ABC, h = ') + m[3:].replace('_adjusted', ', regression correction') if m[0] in 'SF' else NAME[m]
T['shrinkage'] = table(['Method', 'Shrinkage slope', 'r²', 'Excess shrinkage (1 = none)', 'Posterior SD ÷ prior SD'], [[lab(m), ci(S[m]['loga_slope']), f(m, 'loga_r2', 2), ci(S[m]['loga_calib_slope']), f(m, 'loga_sd_ratio')] for m in SHR])
T['distance'] = table(['Difference from HMC', 'α mean difference (posterior SD)', 'α SD ratio', 'β(t) mean difference', 'β(t) SD ratio', 'R(t) mean difference', 'R(t) SD ratio'], [[lab(m), *[x for k in ('alpha', 'beta', 'R') for x in (f"{V[m][k + '_shift']['value']:.2f}", f"{V[m][k + '_sd_ratio']['value']:.3f}")]] for m in (VAE, STD, ADJ, IMP, 'hmc_totals')])
SENS = ['S_h3', 'S_h2', 'S_h1.5', 'S_h1', 'S_h3_adjusted', 'S_h2_adjusted', 'S_h1.5_adjusted', 'S_h1_adjusted', 'F_h1', 'F_h0.5', 'F_h0.25', 'hmc_totals']
def sens(m):
    q = Q.get(m.replace('_adjusted', '')); return [lab(m), f"{100 * q['acceptance']['median']:.2g}%" if m != 'hmc_totals' else '–', f"{q['passed']}/{q['outbreaks']}", f"{V[m]['alpha_shift']['value']:.2f}", f"{V[m]['alpha_sd_ratio']['value']:.3f}", f(m, 'alpha_rmse', 4), f(m, 'beta_rmse'), f(m, 'R_rmse'), f(m, 'loga_slope', 2), pc(m, 'R_cov90')]
T['tolerance'] = table(['Setting', 'Acceptance rate', 'Converged', 'α mean difference', 'α SD ÷ HMC', 'α RMSE', 'β RMSE', 'R RMSE', 'Shrinkage slope', 'R coverage'], [sens(m) for m in SENS])
g = lambda q, k, d=0: f"{q[k]['median']:,.{d}f} (lowest {q[k]['min']:,.{d}f})"
T['sampling'] = table(['Method', 'Passed', 'Passed, relaxed', 'Largest R̂ (median / worst)', 'ESS of the worst quantity', 'ESS of α', 'Acceptance rate (median)'], [[lab(m), f"{q['passed']}/{q['outbreaks']}", f"{q['passed_relaxed']}/{q['outbreaks']}", f"{q['max_rhat']['median']:.4f} / {q['max_rhat']['max']:.3f}", g(q, 'worst_ess'), g(q, 'alpha_ess'), f"{100 * q['acceptance']['median']:.2g}%"] for m, q in ((m, Q[m]) for m in ('hmc', STD, 'S_h1', IMP, 'F_h0.25'))])
if C:
    s = lambda v: f'{1000 * v:.0f} ms' if v < 1 else f'{v:.1f} s'; M = [VAE, 'hmc', STD, IMP]
    T['cost'] = table(['', 'VAE', 'HMC', 'Standard ABC-MCMC', 'Improved ABC-MCMC'], [['One inference (one core)', *[s(C[m]['seconds_per_outbreak']) for m in M]], ['Training', f"{C[VAE]['training_seconds'] / 60:.0f} minutes ({C[VAE]['training_seconds_five_seeds'] / 3600:.1f} hours for five seeds)", 'none', 'none', 'none'],
                       ['Simulations / evaluations', f"training: {round(C[VAE]['training_simulated_outbreaks'] / 1e4) * 10_000:,} simulations, {C[VAE]['training_likelihood_evaluations'] / 1e6:.2f} million likelihoods; inference: 0", f"{round(C['hmc']['gradient_evaluations'] / 1e4) * 10_000:,} gradients per outbreak", f"{C[STD]['simulated_outbreaks'] / 1e6:.2f} million simulations per outbreak", f"{C[IMP]['simulated_outbreaks'] / 1e6:.2f} million simulations per outbreak"],
                       ['Effective samples of α per second', f"{4000 / C[VAE]['seconds_per_outbreak']:,.0f} (independent draws)", *[f"{C[m]['alpha_ess_per_second']:,.0f}" for m in M[1:]]], ['Time to reach ESS 400 for the worst quantity', '–', *[s(C[m]['seconds_for_worst_ess_400']) for m in M[1:]]],
                       ['Peak memory', *[f"{C[m]['peak_mb']:.0f} MB" for m in M]], ['Outbreaks after which the VAE saves time', '–', *[f"{C[m]['outbreaks_until_vae_is_cheaper']['one_seed']:.0f} (with five seeds: {C[m]['outbreaks_until_vae_is_cheaper']['five_seeds']:,.0f})" for m in M[1:]]]])
T['size'] = table(['Size of the outbreak', *[NAME[m] for m in MAIN5]], [[('Small', 'Medium', 'Large')[int(k)] + ': α RMSE / R coverage', *[f"{B[k][m]['alpha_rmse']:.4f} / {100 * B[k][m]['R_cov90']:.0f}%" for m in MAIN5]] for k in ('0', '1', '2')])
TH = json.loads((OUT / 'tolerance_theory.json').read_text()); b0 = TH[0]
T['theory'] = table(['Tolerance h', 'Shrinkage slope', 'r²', 'Excess shrinkage', 'Posterior SD ÷ that at h=0', '90% interval coverage', 'RMSE ÷ that at h=0'], [[f"{r['h']:g}", f"{r['slope']:.2f}", f"{r['r2']:.2f}", f"{r['truth_on_estimate_slope']:.2f}", f"{r['posterior_sd_over_prior'] / b0['posterior_sd_over_prior']:.3f}", f"{100 * r['coverage90']:.1f}%", f"{r['rmse_over_prior_sd'] / b0['rmse_over_prior_sd']:.3f}"] for r in TH])


if __name__ == '__main__':
    (OUT / 'tables.md').write_text('\n\n'.join(f'## {k}\n\n{v}' for k, v in T.items()) + '\n'); print((OUT / 'tables.md').read_text())
