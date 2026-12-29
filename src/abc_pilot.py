"""Pilot study on 32 new outbreaks (seed 1640001). Chooses the ABC settings from counts, convergence and time only.
The distance to HMC is a correctness check: a smaller tolerance must approach HMC on the same ten-day totals.
The true parameters of the pilot outbreaks are not opened.
  python src/abc_pilot.py setup | jobs | table"""
import json, sys, warnings
from pathlib import Path
import numpy as np
from abc_study import OUT, RAW, totals
from abc_tools import EXE, abc_case, distance, hmc_case, stack, write_input
D, N = OUT / 'pilot', 32
RUNS = {  # name: options. Order = order of running; seeds as run on 25 December 2026
    'F_h0.25': dict(kernel=1, h=.25, M=32, burn=10000, iters=40000, seed=1640201), 'F_h0.5': dict(kernel=1, h=.5, M=16, burn=10000, iters=40000, seed=1640202), 'F_h1': dict(kernel=1, h=1., M=8, burn=10000, iters=40000, seed=1640203),
    'S_h1.5': dict(kernel=0, h=1.5, burn=60000, iters=200000, seed=1640204), 'S_h1': dict(kernel=0, h=1., burn=100000, iters=600000, seed=1640205), 'S_h0.7': dict(kernel=0, h=.7, burn=100000, iters=600000, seed=1640206),
    'S_L20_h1.5': dict(kernel=0, L=20, h=1.5, burn=60000, iters=200000, seed=1640211), 'S_L5_h1.5': dict(kernel=0, L=5, h=1.5, burn=60000, iters=200000, seed=1640212), 'S_L1_h1.5': dict(kernel=0, L=1, h=1.5, burn=60000, iters=200000, seed=1640213),
    'F_h0.5_long': dict(kernel=1, h=.5, M=16, burn=10000, iters=100000, seed=1640221),
    'N_rw_h1.5': dict(kernel=0, proposal=0, h=1.5, burn=60000, iters=300000, seed=1640231), 'N_pcn_h1.5': dict(kernel=0, proposal=1, h=1.5, burn=60000, iters=300000, seed=1640232)}
LABEL = {'N_rw_h1.5': 'Naive: random walk, h=1.5', 'N_pcn_h1.5': 'Naive: pCN, h=1.5', 'S_h1.5': 'Standard, h=1.5', 'S_h1': 'Standard, h=1', 'S_h0.7': 'Standard, h=0.7', 'S_L20_h1.5': 'Standard, h=1.5, 20-day totals', 'S_L5_h1.5': 'Standard, h=1.5, 5-day totals', 'S_L1_h1.5': 'Standard, h=1.5, daily comparison', 'F_h1': 'Improved, h=1', 'F_h0.5': 'Improved, h=0.5, short', 'F_h0.5_long': 'Improved, h=0.5, long', 'F_h0.25': 'Improved, h=0.25'}


def setup():
    import joint_rk4 as R
    from identifiability_noisy import laplace
    D.mkdir(parents=True, exist_ok=True); d = R.simulate(N, 1640001); y = d['y'].numpy().astype(float); np.save(D / 'observations.npy', y.astype(np.float32)); np.savez(D / 'truth_not_used_for_tuning.npz', **{k: np.asarray(v) for k, v in d.items() if k != 'y'}); write_input('/tmp/abc_pilot.bin', y)
    with np.errstate(all='ignore'): pre = [laplace(v, .05) for v in y]
    for name, data in (('/tmp/abc_pilot_hmc.bin', y), ('/tmp/abc_pilot_totals.bin', totals(y))):
        with open(name, 'wb') as f:
            np.int32(N).tofile(f)
            for v, (w, A) in zip(data, pre): v.tofile(f); w.tofile(f); np.ascontiguousarray(A).tofile(f)


def jobs(names):
    J = [{'name': n, 'out': str(RAW / 'pilot' / n), 'n': N, 'command': [EXE, '/tmp/abc_pilot.bin', str(RAW / 'pilot' / n), '{first}', '{stride}', str(N), *[f'{k}={v}' for k, v in RUNS[n].items()]]} for n in names]; (RAW / 'runs').mkdir(parents=True, exist_ok=True); return J


def table():
    warnings.filterwarnings('ignore'); hmc = [hmc_case(RAW / 'pilot_hmc', i) for i in range(N)]; tot = [hmc_case(RAW / 'pilot/hmc_totals', i) for i in range(N)]; H, T = stack([r[0] for r in hmc]), stack([r[0] for r in tot]); res = {'hmc_passed': sum(r[1]['passed'] for r in hmc), 'hmc_totals_passed': sum(r[1]['passed'] for r in tot)}
    f = lambda A, B: (lambda d: {'alpha_shift': float(np.sqrt(d['alpha_shift2'].mean())), 'alpha_sd_ratio': float(np.median(d['alpha_sd_ratio'])), 'beta_shift': float(np.sqrt(d['beta_shift2'].mean())), 'beta_sd_ratio': float(np.median(d['beta_sd_ratio'])), 'R_sd_ratio': float(np.median(d['R_sd_ratio']))})(distance(A, B)); res['totals_vs_daily'] = f(T, H)
    for n in RUNS:
        if len(list((RAW / 'pilot' / n).glob('*.json'))) < N: continue
        r = [abc_case(RAW / 'pilot' / n, i, n[0] == 'S') for i in range(N)]; J = [x[1] for x in r]; g = lambda k: np.array([j[k] for j in J], float); w = np.minimum(g('min_bulk_ess'), g('min_tail_ess')); A = stack([x[0] for x in r]); res[n] = {'options': RUNS[n], 'passed': int(g('passed').sum()), 'passed_relaxed': int(((g('max_rhat') < 1.05) & (w >= 100)).sum()), 'max_rhat_median': float(np.median(g('max_rhat'))), 'max_rhat_worst': float(g('max_rhat').max()), 'worst_ess_median': float(np.median(w)), 'worst_ess_min': float(w.min()), 'alpha_ess_median': float(np.median(g('alpha_ess'))),
            'acceptance_median': float(np.median(g('acceptance'))), 'acceptance_min': float(g('acceptance').min()), 'million_simulations': float(np.median(g('simulations') + g('burn_simulations')) / 1e6), 'inside': bool(g('inside').all()), 'vs_daily': f(A, H), 'vs_totals': f(A, T)}
        if len(r[0]) == 3: res[n]['adjusted_vs_daily'] = f(stack([x[2] for x in r]), H); res[n]['adjusted_vs_totals'] = f(stack([x[2] for x in r]), T)
    (D / 'results.json').write_text(json.dumps(res, indent=1)); out = ['| Setting | Acceptance rate (median) | Passed | Passed, relaxed | Worst R̂ | α posterior SD ÷ HMC | α mean difference (SD) |', '|---|---|---|---|---|---|---|']
    for n, l in LABEL.items():
        if n in res: r = res[n]; out.append(f"| {l} | {100 * r['acceptance_median']:.2g}% | {r['passed']}/32 | {r['passed_relaxed']}/32 | {r['max_rhat_worst']:.2f} | {r['vs_daily']['alpha_sd_ratio']:.3f} | {r['vs_daily']['alpha_shift']:.2f} |")
    (D / 'table.md').write_text('\n'.join(out) + '\n'); print('\n'.join(out)); print(res['totals_vs_daily'])


if __name__ == '__main__':
    if sys.argv[1] == 'setup': setup()
    elif sys.argv[1] == 'jobs': (RAW / 'runs' / f'{sys.argv[2]}.json').write_text(json.dumps(jobs(sys.argv[3:]), indent=1))
    else: table()
