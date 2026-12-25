"""Supplement, NOT part of the locked protocol: rejection ABC with one bank of prior simulations shared by all 256 outbreaks,
same summaries, distance and tolerance as the standard ABC-MCMC (h=1.5), with and without regression adjustment.
Added after the pilot showed that the tolerance which ABC-MCMC can reach is loose enough for plain rejection.
usage: python src/abc_shared_rejection.py <rejection file prefix> <parts>"""
import json, sys
from pathlib import Path
import numpy as np
from abc_rejection_check import REC
from abc_study import MAIN, N, OUT, evaluate, keep, summary, truth
from abc_tools import adjust, describe, paths, stack

if __name__ == '__main__':
    prefix, parts = sys.argv[1], int(sys.argv[2]); info = [json.loads(Path(f'{prefix}_{k}.json').read_text()) for k in range(1, parts + 1)]; hits = np.sum([i['accepted'] for i in info], 0); eps = info[0]['h'] * 14 ** .5
    x = np.concatenate([np.fromfile(f'{prefix}_{k}.bin', REC) for k in range(1, parts + 1)]); x = x[np.argsort(x['case'], kind='stable')]; edge = np.searchsorted(x['case'], np.arange(N + 1)); raw, adj, n = [], [], []
    for i in range(N): r = x[edge[i]:edge[i + 1]]; n.append(len(r)); lb, la = paths(r['z'].astype(float)); raw.append(describe(la, lb)); a, b, w = adjust(la, lb, r['d'].astype(float), r['s'].astype(float), eps); adj.append(describe(a, b, w))
    A, B = stack(raw), stack(adj); keep('rejection', A); keep('rejection_adjusted', B); P = {'hmc': summary('hmc'), f'vae{MAIN}': summary(f'vae{MAIN}'), 'S_h1.5': summary('S_h1.5'), 'S_h1.5_adjusted': summary('S_h1.5_adjusted'), 'rejection': A, 'rejection_adjusted': B}
    r = evaluate(P, truth(), 'hmc', 'S_h1.5'); r |= {'simulations': sum(i['simulations'] for i in info), 'h': info[0]['h'], 'accepted': hits.tolist(), 'draws_used': n, 'outbreaks_below_200_draws': int((np.array(n) < 200).sum())}
    (OUT / 'results_shared_rejection.json').write_text(json.dumps(r, indent=1)); print({k: r[k] for k in ('simulations', 'outbreaks_below_200_draws')}, 'min and median accepted', hits.min(), np.median(hits))
    for m in P: print(m, {k: round(r['scores'][m][k]['value'], 4) for k in ('alpha_rmse', 'beta_rmse', 'R_rmse', 'alpha_cov90', 'beta_cov90', 'R_cov90', 'loga_slope', 'loga_calib_slope')})
