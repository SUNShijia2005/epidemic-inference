"""Markdown tables of the comparison, written from results.json and cost.json so that no number is typed by hand.
usage: python src/abc_tables.py            writes tables.md"""
import json
from abc_study import OUT, MAIN, SEEDS
R = json.loads((OUT / 'results.json').read_text()); S, V, P, Q, B = R['scores'], R['vs_reference'], R['paired_ratio_to_reference'], R['sampling'], R['by_size']
C = json.loads((OUT / 'cost.json').read_text())['methods'] if (OUT / 'cost.json').exists() else {}
VAE, STD, ADJ, IMP = f'vae{MAIN}', 'S_h1.5', 'S_h1.5_adjusted', 'F_h0.5'
NAME = {'hmc': 'HMC（参考）', VAE: 'VAE', STD: '标准 ABC-MCMC', ADJ: '标准 ABC + 回归校正', IMP: '改进 ABC-MCMC', 'hmc_totals': 'HMC，只看十天合计'}; MAIN5 = ['hmc', VAE, STD, ADJ, IMP]
f = lambda m, k, d=3: f"{S[m][k]['value']:.{d}f}"; pc = lambda m, k, d=1: f"{100 * S[m][k]['value']:.{d}f}%"
def ratio(m, k, d=1): x = P[m][k + '_ratio']; return f"{100 * (x['value'] - 1):+.{d}f}%（{100 * (x['ci95'][0] - 1):+.{d}f} 到 {100 * (x['ci95'][1] - 1):+.{d}f}）"
def ci(x, d=2): return f"{x['value']:.{d}f}（{x['ci95'][0]:.{d}f}–{x['ci95'][1]:.{d}f}）"
def table(head, rows): return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])
def five(k, d): v = [S[f'vae{s}'][k]['value'] for s in SEEDS]; return f'{min(v):.{d}f}–{max(v):.{d}f}'
def five_pc(k): v = [100 * S[f'vae{s}'][k]['value'] for s in SEEDS]; return f'{min(v):.1f}%–{max(v):.1f}%'


T = {}
T['accuracy'] = table(['方法', 'α RMSE', 'α MAE', 'α r', 'β(t) RMSE', 'β(t) MAE', 'β(t) r', 'R(t) RMSE', 'R(t) MAE', 'R(t) r'],
                      [[NAME[m], f(m, 'alpha_rmse', 4), f(m, 'alpha_mae', 4), f(m, 'alpha_corr'), f(m, 'beta_rmse'), f(m, 'beta_mae'), f(m, 'beta_corr'), f(m, 'R_rmse'), f(m, 'R_mae'), f(m, 'R_corr')] for m in MAIN5] + [['VAE 五个种子', five('alpha_rmse', 4), five('alpha_mae', 4), five('alpha_corr', 3), five('beta_rmse', 3), five('beta_mae', 3), five('beta_corr', 3), five('R_rmse', 3), five('R_mae', 3), five('R_corr', 3)]])
T['ratio'] = table(['相对 HMC 的 RMSE', 'α', 'β(t)', 'R(t)'], [[NAME[m], ratio(m, 'alpha_rmse'), ratio(m, 'beta_rmse'), ratio(m, 'R_rmse')] for m in MAIN5[1:]])
T['pairs'] = table(['RMSE 之比', 'α', 'β(t)', 'R(t)'], [[k.replace(VAE, 'VAE').replace(ADJ, '标准 ABC + 回归校正').replace(STD, '标准 ABC').replace(IMP, '改进 ABC')] + [ci(v[q + '_rmse_ratio'], 3) for q in ('alpha', 'beta', 'R')] for k, v in R['pairs'].items()])
T['uncertainty'] = table(['方法', 'α 覆盖率', 'α 区间宽度', 'β(t) 覆盖率', 'β(t) 区间宽度', 'R(t) 覆盖率', 'R(t) 区间宽度'], [[NAME[m], pc(m, 'alpha_cov90'), f(m, 'alpha_width90'), pc(m, 'beta_cov90'), f(m, 'beta_width90'), pc(m, 'R_cov90'), f(m, 'R_width90', 2)] for m in MAIN5] + [['VAE 五个种子', five_pc('alpha_cov90'), five('alpha_width90', 3), five_pc('beta_cov90'), five('beta_width90', 3), five_pc('R_cov90'), five('R_width90', 2)]])
T['levels'] = table(['方法', *[f'{n} {q}%' for n in ('α', 'β(t)', 'R(t)') for q in (50, 80, 95)]], [[NAME[m], *[pc(m, f'{k}_cov{q}') for k in ('alpha', 'beta', 'R') for q in (50, 80, 95)]] for m in MAIN5])
SHR = MAIN5 + ['hmc_totals', 'F_h0.25', 'F_h1', 'S_h1', 'S_h2', 'S_h3']; lab = lambda m: NAME['hmc_totals'] if m == 'hmc_totals' else ('改进 ABC，h = ' if m[0] == 'F' else '标准 ABC，h = ') + m[3:].replace('_adjusted', '，回归校正') if m[0] in 'SF' else NAME[m]
T['shrinkage'] = table(['方法', '收缩斜率', 'r²', '过度收缩（1 = 没有）', '后验 SD ÷ 先验 SD'], [[lab(m), ci(S[m]['loga_slope']), f(m, 'loga_r2', 2), ci(S[m]['loga_calib_slope']), f(m, 'loga_sd_ratio')] for m in SHR])
T['distance'] = table(['与 HMC 的差别', 'α 均值差（后验 SD）', 'α SD 之比', 'β(t) 均值差', 'β(t) SD 之比', 'R(t) 均值差', 'R(t) SD 之比'], [[lab(m), *[x for k in ('alpha', 'beta', 'R') for x in (f"{V[m][k + '_shift']['value']:.2f}", f"{V[m][k + '_sd_ratio']['value']:.3f}")]] for m in (VAE, STD, ADJ, IMP, 'hmc_totals')])
SENS = ['S_h3', 'S_h2', 'S_h1.5', 'S_h1', 'S_h3_adjusted', 'S_h2_adjusted', 'S_h1.5_adjusted', 'S_h1_adjusted', 'F_h1', 'F_h0.5', 'F_h0.25', 'hmc_totals']
def sens(m):
    q = Q.get(m.replace('_adjusted', '')); return [lab(m), f"{100 * q['acceptance']['median']:.2g}%" if m != 'hmc_totals' else '–', f"{q['passed']}/{q['outbreaks']}", f"{V[m]['alpha_shift']['value']:.2f}", f"{V[m]['alpha_sd_ratio']['value']:.3f}", f(m, 'alpha_rmse', 4), f(m, 'beta_rmse'), f(m, 'R_rmse'), f(m, 'loga_slope', 2), pc(m, 'R_cov90')]
T['tolerance'] = table(['设置', '接受率', '收敛', 'α 均值差', 'α SD ÷ HMC', 'α RMSE', 'β RMSE', 'R RMSE', '收缩斜率', 'R 覆盖率'], [sens(m) for m in SENS])
g = lambda q, k, d=0: f"{q[k]['median']:,.{d}f}（最低 {q[k]['min']:,.{d}f}）"
T['sampling'] = table(['方法', '通过收敛标准', '放宽标准', '最大 R̂（中位 / 最差）', '最差量的 ESS', 'α 的 ESS', '接受率（中位）'], [[lab(m), f"{q['passed']}/{q['outbreaks']}", f"{q['passed_relaxed']}/{q['outbreaks']}", f"{q['max_rhat']['median']:.4f} / {q['max_rhat']['max']:.3f}", g(q, 'worst_ess'), g(q, 'alpha_ess'), f"{100 * q['acceptance']['median']:.2g}%"] for m, q in ((m, Q[m]) for m in ('hmc', STD, 'S_h1', IMP, 'F_h0.25'))])
if C:
    s = lambda v: f'{1000 * v:.0f} 毫秒' if v < 1 else f'{v:.1f} 秒'; M = [VAE, 'hmc', STD, IMP]
    T['cost'] = table(['', 'VAE', 'HMC', '标准 ABC-MCMC', '改进 ABC-MCMC'], [['单次推断（单核）', *[s(C[m]['seconds_per_outbreak']) for m in M]], ['训练', f"{C[VAE]['training_seconds'] / 60:.0f} 分钟（五个种子共 {C[VAE]['training_seconds_five_seeds'] / 3600:.1f} 小时）", '无', '无', '无'],
                       ['模拟 / 计算次数', f"训练 {C[VAE]['training_simulated_outbreaks'] / 1e4:.0f} 万次疫情，{C[VAE]['training_likelihood_evaluations'] / 1e4:,.0f} 万次似然；推断 0", f"每例 {C['hmc']['gradient_evaluations'] / 1e4:.0f} 万次梯度", f"每例 {C[STD]['simulated_outbreaks'] / 1e4:.0f} 万次疫情", f"每例 {C[IMP]['simulated_outbreaks'] / 1e4:,.0f} 万次疫情"],
                       ['每秒得到的 α 有效样本', f"{4000 / C[VAE]['seconds_per_outbreak']:,.0f}（独立样本）", *[f"{C[m]['alpha_ess_per_second']:,.0f}" for m in M[1:]]], ['最差量达到 ESS 400 所需时间', '–', *[s(C[m]['seconds_for_worst_ess_400']) for m in M[1:]]],
                       ['内存峰值', *[f"{C[m]['peak_mb']:.0f} MB" for m in M]], ['多少例以后 VAE 更省时间', '–', *[f"{C[m]['outbreaks_until_vae_is_cheaper']['one_seed']:.0f}（算五个种子：{C[m]['outbreaks_until_vae_is_cheaper']['five_seeds']:,.0f}）" for m in M[1:]]]])
T['size'] = table(['疫情规模', *[NAME[m] for m in MAIN5]], [[('小', '中', '大')[int(k)] + '：α RMSE / R 覆盖率', *[f"{B[k][m]['alpha_rmse']:.4f} / {100 * B[k][m]['R_cov90']:.0f}%" for m in MAIN5]] for k in ('0', '1', '2')])
TH = json.loads((OUT / 'tolerance_theory.json').read_text()); b0 = TH[0]
T['theory'] = table(['容差 h', '收缩斜率', 'r²', '过度收缩', '后验 SD ÷ h=0 时', '90% 区间覆盖率', 'RMSE ÷ h=0 时'], [[f"{r['h']:g}", f"{r['slope']:.2f}", f"{r['r2']:.2f}", f"{r['truth_on_estimate_slope']:.2f}", f"{r['posterior_sd_over_prior'] / b0['posterior_sd_over_prior']:.3f}", f"{100 * r['coverage90']:.1f}%", f"{r['rmse_over_prior_sd'] / b0['rmse_over_prior_sd']:.3f}"] for r in TH])


if __name__ == '__main__':
    (OUT / 'tables.md').write_text('\n\n'.join(f'## {k}\n\n{v}' for k, v in T.items()) + '\n'); print((OUT / 'tables.md').read_text())
