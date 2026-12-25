"""Figures for the comparison of VAE, HMC and ABC-MCMC. Reads only the saved summaries, never the raw draws."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
D = Path(__file__).resolve().parents[1] / 'results_brownian/abc_mcmc_20261225'
INK, QUIET, GRID, AXIS = '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7'
METHODS = {'vae913': ('VAE', '#257de0'), 'hmc': ('HMC', '#52514e'), 'S_h1.5': ('ABC-MCMC', '#f47230'), 'F_h0.5': ('improved ABC-MCMC', '#00a07f')}   # one colour per method in every figure
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK, 'axes.labelcolor': QUIET, 'xtick.color': QUIET, 'ytick.color': QUIET, 'axes.edgecolor': AXIS, 'axes.spines.top': False, 'axes.spines.right': False})


def clean(ax, axis='both'): ax.grid(color=GRID, lw=.8, axis=axis); ax.set_axisbelow(True); ax.tick_params(length=0)
def save(fig, name):
    for x in ('png', 'pdf'): fig.savefig(D / 'figures' / f'{name}.{x}', dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig); print(name)


def recovery(A, T, S):
    """Posterior mean against the true value. alpha: one point per outbreak; beta and R: every tenth day."""
    fig, axs = plt.subplots(3, 4, figsize=(12.6, 9.6), facecolor='white'); days = np.arange(4, 120, 10)
    for i, (k, name, lim) in enumerate((('alpha', 'α', (.085, .37)), ('beta', 'β(t)', (.08, 1.6)), ('R', 'R(t)', (.4, 9)))):
        for j, m in enumerate(METHODS):
            ax = axs[i, j]; x, y = T[k], A[m][k + '_mean']; ax.plot(lim, lim, color=QUIET, lw=1, ls=(0, (4, 4)), zorder=1)
            if k == 'alpha': ax.scatter(x, y, s=16, color=METHODS[m][1], alpha=.65, lw=0, zorder=2)
            else: ax.scatter(x[:, days], y[:, days], s=5, color=METHODS[m][1], alpha=.25, lw=0, zorder=2, rasterized=True); ax.set(xscale='log', yscale='log')
            ax.set(xlim=lim, ylim=lim); clean(ax); ax.set_aspect('equal')
            t = {'alpha': [.1, .2, .3], 'beta': [.1, .2, .4, .8, 1.6], 'R': [.5, 1, 2, 4, 8]}[k]; ax.set_xticks(t, [f'{v:g}' for v in t]); ax.set_yticks(t, [f'{v:g}' for v in t]); ax.minorticks_off()
            if i == 0: ax.set_title(METHODS[m][0], loc='left', fontsize=12.5, fontweight='bold')
            ax.text(.04, .95, f"RMSE {S[m][k + '_rmse']['value']:.3f}\nr = {S[m][k + '_corr']['value']:.2f}", transform=ax.transAxes, va='top', fontsize=10, color=INK)
            if j == 0: ax.set_ylabel(f'{name} estimate')
            if i == 2: ax.set_xlabel('true value')
    fig.tight_layout(); save(fig, 'recovery')


def density(x, g, lo=0.):                                              # Gaussian kernel density, Silverman bandwidth
    s = min(x.std(), np.subtract(*np.quantile(x, [.75, .25])) / 1.34); h = .9 * s * len(x) ** -.2; return np.exp(-.5 * ((g[:, None] - x[None]) / h) ** 2).sum(1) / (len(x) * h * np.sqrt(2 * np.pi))


def posteriors(E, T):
    """alpha posterior of the example outbreaks."""
    g = np.linspace(.08, .42, 400); fig, axs = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True, sharey=True, facecolor='white'); prior = np.exp(-.5 * ((np.log(g) - np.log(.2)) / .2) ** 2) / (g * .2 * np.sqrt(2 * np.pi))
    for ax, i in zip(axs.flat, range(6)):
        ax.fill_between(g, prior, color='#e9e8e2', lw=0, label='prior')
        for m, (name, c) in METHODS.items(): ax.plot(g, density(E[m + '_alpha'][i].astype(float), g), color=c, lw=2.4 if m == 'hmc' else 1.8, label=name, zorder=3 if m != 'hmc' else 2)
        ax.axvline(T['alpha'][E['cases'][i]], color=INK, lw=1.2, ls=(0, (3, 3)), label='true value'); ax.set_title(f"{int(E['total_reports'][i]):,} reported cases", loc='left', fontsize=11.5); clean(ax, 'x'); ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xlim(.08, .4)
    axs[0, 0].set_ylim(0, 1.04 * max(l.get_ydata().max() for ax in axs.flat for l in ax.lines if len(l.get_xdata()) > 2)); [ax.set_xlabel('α') for ax in axs[1]]; h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, ncol=6, loc='upper center', frameon=False, bbox_to_anchor=(.5, 1.05)); fig.tight_layout(); save(fig, 'alpha_posteriors')


def beta_paths(A, E, T, rows=(0, 2, 5)):
    fig, axs = plt.subplots(len(rows), 4, figsize=(13, 8.2), sharex=True, sharey='row', facecolor='white'); t = np.arange(1, 121)
    for i, r in enumerate(rows):
        c = E['cases'][r]
        for j, (m, (name, col)) in enumerate(METHODS.items()):
            ax = axs[i, j]; ax.fill_between(t, A[m]['beta_lo90'][c], A[m]['beta_hi90'][c], color=col, alpha=.22, lw=0, label='90% interval'); ax.plot(t, A[m]['beta_mean'][c], color=col, lw=2, label='posterior mean'); ax.plot(t, T['beta'][c], color=INK, lw=1.3, ls=(0, (4, 2)), label='truth'); clean(ax, 'y'); ax.set_ylim(0, 1.04 * max(max(A[q]['beta_hi90'][c].max() for q in METHODS), T['beta'][c].max())); ax.set_xlim(1, 120); ax.set_xticks([1, 30, 60, 90])
            if i == 0: ax.set_title(name, loc='left', fontsize=12.5, fontweight='bold')
            if j == 0: ax.set_ylabel(f"β(t)   ({int(E['total_reports'][r]):,} cases)")
            if i == len(rows) - 1: ax.set_xlabel('day')
    from matplotlib.lines import Line2D; from matplotlib.patches import Patch
    fig.legend([Line2D([], [], color=INK, lw=1.3, ls=(0, (4, 2))), Line2D([], [], color=QUIET, lw=2), Patch(color=QUIET, alpha=.22, lw=0)], ['truth', 'posterior mean', '90% interval'], ncol=3, loc='upper center', frameon=False, bbox_to_anchor=(.5, 1.04)); fig.tight_layout(); save(fig, 'beta_paths')


def efficiency(C):
    """Left: one outbreak, one core. Right: total time including VAE training."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.4), facecolor='white', gridspec_kw={'width_ratios': [1, 1.25]}); order = list(METHODS)
    for i, m in enumerate(order):
        s = C[m]['seconds_per_outbreak']; a.barh(i, s, left=0, height=.52, color=METHODS[m][1]); a.text(s * 1.25, i, f'{s:.3f} s' if s < 1 else f'{s:.0f} s', va='center', fontsize=11, color=INK)
    a.set_xscale('log'); a.set_xlim(.005, 400); a.set_xticks([.01, .1, 1, 10, 100], ['0.01', '0.1', '1', '10', '100']); a.minorticks_off(); a.set_yticks(range(4), [METHODS[m][0] for m in order]); a.tick_params(axis='y', labelcolor=INK); a.invert_yaxis(); a.set_xlabel('seconds per outbreak, one core'); a.set_title('One outbreak', loc='left', fontsize=12.5, fontweight='bold'); clean(a, 'x'); a.spines['left'].set_visible(False)
    n = np.logspace(0, 4.3, 200)
    for m in order: f = C[m].get('training_seconds', 0) + n * C[m]['seconds_per_outbreak']; b.plot(n, f / 3600, color=METHODS[m][1], lw=2.2); y = f[-1] / 3600
    lab = sorted(((C[m].get('training_seconds', 0) + n[-1] * C[m]['seconds_per_outbreak']) / 3600, m) for m in order); last = 0
    for y, m in lab: p = max(y, last * 1.75); b.text(n[-1] * 1.15, p, METHODS[m][0], color=INK, va='center', fontsize=10.5); b.plot([n[-1] * 1.04], [y], 'o', ms=6, color=METHODS[m][1], clip_on=False); last = p
    b.set(xscale='log', yscale='log', xlabel='number of outbreaks', ylabel='total hours, one core'); b.set_xlim(1, n[-1]); b.set_xticks([1, 10, 100, 1000, 10000], ['1', '10', '100', '1,000', '10,000']); b.set_yticks([.01, .1, 1, 10, 100], ['0.01', '0.1', '1', '10', '100']); b.minorticks_off(); b.set_title('Total cost, VAE training included', loc='left', fontsize=12.5, fontweight='bold'); clean(b); fig.tight_layout(); save(fig, 'efficiency')


def tolerance(rows, theory, hmc_slope):
    """What a smaller tolerance buys and what it costs. rows: list of dicts per configuration; theory: prediction made before the runs."""
    fig, axs = plt.subplots(1, 4, figsize=(14.4, 3.9), facecolor='white'); o, g = METHODS['S_h1.5'][1], METHODS['F_h0.5'][1]
    style = {'S': ('ABC-MCMC', dict(color=o, ls='-', marker='o', mec='white')), 'A': ('ABC-MCMC, regression adjusted', dict(color=o, ls=(0, (3, 2)), marker='o', mfc='white', mec=o)), 'F': ('improved ABC-MCMC', dict(color=g, ls='-', marker='o', mec='white'))}
    for ax, (q, t, ref) in zip(axs, (('loga_slope', 'α: slope of estimate on truth', hmc_slope), ('alpha_sd_ratio', 'α posterior SD ÷ HMC', 1.), ('passed', 'converged outbreaks (%)', None), ('ess_per_second', 'effective α draws per second', None))):
        for f, (name, k) in style.items():
            r = sorted((x for x in rows if x['family'] == f and q in x), key=lambda x: x['h'])
            if r: ax.plot([v['h'] for v in r], [v[q] for v in r], lw=2, ms=7, mew=1.3, label=name, **k)
        if q == 'loga_slope': ax.plot([v['h'] for v in theory if v['h'] > 0], [v['slope'] for v in theory if v['h'] > 0], color=INK, lw=1.4, ls=(0, (1, 1.5)), label='theory, before the runs'); ax.set_ylim(0, .5)
        if ref: ax.axhline(ref, color=QUIET, lw=1.2, ls=(0, (4, 4)), label='HMC')
        ax.set(xscale='log', xlabel='tolerance h'); ax.set_xticks([.25, .5, 1, 2, 3], ['0.25', '0.5', '1', '2', '3']); ax.minorticks_off(); ax.set_title(t, loc='left', fontsize=11.5, fontweight='bold'); clean(ax)
        if q == 'ess_per_second': ax.set_yscale('log'); ax.set_yticks([30, 100, 300, 1000], ['30', '100', '300', '1,000']); ax.minorticks_off()
        if q == 'alpha_sd_ratio': ax.set_ylim(bottom=.98)
        if q == 'passed': ax.set_ylim(0, 104)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, loc='upper center', frameon=False, bbox_to_anchor=(.5, 1.09)); fig.tight_layout(); save(fig, 'tolerance')


def calibration(curves):
    """Actual against nominal coverage, minus nominal: zero line = calibrated."""
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 3.9), sharey=True, facecolor='white')
    for ax, (k, t) in zip(axs, (('alpha', 'α'), ('beta', 'β(t)'), ('R', 'R(t)'))):
        ax.axhline(0, color=QUIET, lw=1.2, ls=(0, (4, 4)))
        for m, (name, c) in METHODS.items(): v = curves[m][k]; ax.plot(100 * np.array(v['nominal']), 100 * (np.array(v['actual']) - v['nominal']), color=c, lw=2, label=name)
        ax.set_title(t, loc='left', fontsize=12.5, fontweight='bold'); ax.set_xlabel('nominal coverage (%)'); clean(ax); ax.set_xticks([10, 30, 50, 70, 90])
    axs[0].set_ylabel('actual − nominal (points)'); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, loc='upper center', frameon=False, bbox_to_anchor=(.5, 1.09)); fig.tight_layout(); save(fig, 'calibration')


def shrinkage(S, names):
    """alpha: slope of the estimate on the truth = r^2 / (slope of truth on estimate). A calibrated method has slope = r^2."""
    fig, ax = plt.subplots(figsize=(8.6, .62 * len(names) + 1.5), facecolor='white')
    for i, (m, name, c) in enumerate(names):
        v, r = S[m]['loga_slope'], S[m]['loga_r2']; ax.plot(v['ci95'], [i, i], color=c, lw=3, alpha=.35, solid_capstyle='round'); ax.plot(v['value'], i, 'o', ms=10, color=c, mec='white', mew=1.4, zorder=3); ax.plot([r['value']] * 2, [i - .27, i + .27], color=INK, lw=2, zorder=4)
    ax.set_yticks(range(len(names)), [n for _, n, _ in names]); ax.tick_params(axis='y', labelcolor=INK); ax.invert_yaxis(); ax.set_xlim(0, 1.02); ax.axvline(1, color=QUIET, lw=1.2, ls=(0, (4, 4))); clean(ax, 'x'); ax.spines['left'].set_visible(False); ax.set_xlabel('slope of estimated log α on true log α   (1 = no shrinkage)')
    from matplotlib.lines import Line2D; ax.legend([Line2D([], [], marker='o', ls='', ms=9, color=QUIET), Line2D([], [], color=INK, marker='|', ms=15, mew=2, ls='')], ['slope', 'r² (slope if calibrated)'], loc='lower right', frameon=False); fig.tight_layout(); save(fig, 'alpha_shrinkage')


def load(name): d = np.load(D / 'summaries' / f'{name}.npz'); return {k: d[k] for k in d.files}


def main():
    (D / 'figures').mkdir(exist_ok=True); r = json.loads((D / 'results.json').read_text()); c = json.loads((D / 'cost.json').read_text()); t = np.load(D.parent / 'rk4_vae_20261224/hmc/truth_for_evaluation.npz'); T = {'alpha': t['alpha'].astype(float), 'beta': t['beta'].astype(float)}; T['R'] = T['beta'] / T['alpha'][:, None]
    A = {m: load(m) for m in METHODS}; E = load('examples'); S = r['scores']; recovery(A, T, S); posteriors(E, T); beta_paths(A, E, T); efficiency(c['methods']); calibration(r['coverage_curves']); rows = []
    for f, names in (('S', ('S_h3', 'S_h2', 'S_h1.5', 'S_h1')), ('F', ('F_h1', 'F_h0.5', 'F_h0.25'))):
        for n in names:
            g = r['sampling'][n]; h = float(n[3:]); q = lambda m: {'alpha_sd_ratio': r['vs_reference'][m]['alpha_sd_ratio']['value'], 'loga_slope': S[m]['loga_slope']['value']}
            rows.append({'family': f, 'h': h, 'passed': 100 * g['passed'] / g['outbreaks'], 'ess_per_second': g['alpha_ess']['median'] / g['seconds']['median'], **q(n)})
            if f == 'S': rows.append({'family': 'A', 'h': h, **q(n + '_adjusted')})
    tolerance(rows, json.loads((D / 'tolerance_theory.json').read_text()), S['hmc']['loga_slope']['value']); shrinkage(S, [('hmc', 'HMC', METHODS['hmc'][1]), ('vae913', 'VAE', METHODS['vae913'][1]), ('F_h0.5', 'improved ABC, h = 0.5', METHODS['F_h0.5'][1]), ('S_h1.5_adjusted', 'ABC h = 1.5, regression adjusted', METHODS['S_h1.5'][1]), ('S_h1', 'ABC, h = 1', METHODS['S_h1.5'][1]), ('S_h1.5', 'ABC, h = 1.5', METHODS['S_h1.5'][1]), ('S_h2', 'ABC, h = 2', METHODS['S_h1.5'][1]), ('S_h3', 'ABC, h = 3', METHODS['S_h1.5'][1])])


if __name__ == '__main__': main()
