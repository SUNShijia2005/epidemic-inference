"""How much of the prior uncertainty in alpha remains after seeing 120 days of counts."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D = Path('results_brownian/identifiability_20261224'); e = json.loads((D / 'results.json').read_text())['by_sigma']; n = {k: v for k, v in json.loads((D / 'results_noisy.json').read_text()).items() if not v['failed_cases']}   # only volatilities where every HMC case converged
INK, QUIET, GRID, BLUE, ORANGE = '#0b0b0b', '#52514e', '#e1e0d9', '#2a78d6', '#eb6834'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK, 'axes.labelcolor': QUIET, 'xtick.color': QUIET, 'ytick.color': QUIET})
fig, ax = plt.subplots(figsize=(7.6, 4.8), facecolor='white')
xe = [float(k) for k in e]; ye = [v['posterior_over_prior_sd_rms'] for v in e.values()]; xn = [float(k) for k in n]; yn = [v['noisy_posterior_over_prior_sd'] for v in n.values()]
ax.axhline(1, color=QUIET, lw=1.2, ls=(0, (4, 4))); ax.text(.0051, 1.015, 'prior (nothing learned)', fontsize=9.5, color=QUIET)
ax.axvline(.05, color='#c3c2b7', lw=1.2); ax.text(.052, .03, 'this model', fontsize=9.5, color=QUIET)
for x, y, c, name in ((xn, yn, ORANGE, 'reported counts'), (xe, ye, BLUE, 'every infection seen')):
    ax.plot(x, y, color=c, lw=2, marker='o', ms=8, mec='white', mew=1.5, label=name)
ax.vlines(xn, [v['noisy_ci95'][0] for v in n.values()], [v['noisy_ci95'][1] for v in n.values()], color=ORANGE, lw=1.5)
ax.set(xscale='log', ylim=(0, 1.1), xlabel='Daily volatility of log β(t)', ylabel='Remaining uncertainty in α\n(posterior SD / prior SD)', xticks=[.005, .01, .02, .05, .1, .2]); ax.set_xticklabels(['0.005', '0.01', '0.02', '0.05', '0.1', '0.2']); ax.minorticks_off()
ax.grid(color=GRID, lw=.8, axis='y'); ax.set_axisbelow(True); ax.tick_params(length=0); ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, .1))
for k in ('top', 'right'): ax.spines[k].set_visible(False)
for k in ('left', 'bottom'): ax.spines[k].set_color('#c3c2b7')
fig.tight_layout()
for x in ('png', 'pdf'): fig.savefig(D / f'alpha_information.{x}', dpi=200, facecolor='white')
