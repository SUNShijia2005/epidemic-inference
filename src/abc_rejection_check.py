"""Does the MCMC sample the right ABC posterior? Compares it with rejection sampling (no Markov chain) at the same tolerance.
usage: python src/abc_rejection_check.py <mcmc folder> <output name> <rejection file prefix> <parts>"""
import json, sys
from pathlib import Path
import numpy as np
from abc_study import OUT
from abc_tools import load, paths
from brownian_mcmc import diagnostics
REC = np.dtype([('case', '<i4'), ('d', '<f4'), ('s', '<f4', 12), ('z', '<f4', 121)]); NAMES = ['log alpha', 'log beta day 1', 'log beta day 40', 'log beta day 80', 'log beta day 120', 'log R day 40']


def quantities(z): lb, la = paths(z.astype(float)); return np.concatenate([la, lb[..., [0, 39, 79, 119]], lb[..., [39]] - la], -1)


if __name__ == '__main__':
    folder, name, prefix, parts = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); info = [json.loads(Path(f'{prefix}_{k}.json').read_text()) for k in range(1, parts + 1)]; x = np.concatenate([np.fromfile(f'{prefix}_{k}.bin', REC) for k in range(1, parts + 1)]); hits = np.sum([i['accepted'] for i in info], 0); rows = []
    for c in range(len(hits)):
        r = x['z'][x['case'] == c]
        if len(r) < 200: continue
        a = quantities(load(folder, c)[0][..., :121]); b = quantities(r); R, bulk, tail = diagnostics(a); n = np.minimum(bulk, tail); A = a.reshape(-1, a.shape[-1])
        rows.append({'case': c, 'rejection_draws': len(r), 'z_mean': ((A.mean(0) - b.mean(0)) / np.sqrt(A.var(0) / n + b.var(0) / len(b))).tolist(), 'z_sd': (np.log(A.std(0) / b.std(0)) / np.sqrt(.5 / n + .5 / len(b))).tolist(), 'shift': ((A.mean(0) - b.mean(0)) / b.std(0)).tolist(), 'sd_ratio': (A.std(0) / b.std(0)).tolist()})
    zm, zs, sh, sr = (np.array([r[k] for r in rows]) for k in ('z_mean', 'z_sd', 'shift', 'sd_ratio')); out = {'simulations': sum(i['simulations'] for i in info), 'seconds_all_parts': sum(i['seconds'] for i in info), 'h': info[0]['h'], 'outbreaks': len(hits), 'compared': len(rows), 'accepted': hits.tolist(), 'outbreaks_with_4000_draws': int((hits >= 4000).sum()), 'outbreaks_with_400_draws': int((hits >= 400).sum()), 'quantities': NAMES,
           'z_mean_sd': zm.std(0).tolist(), 'z_mean_beyond_3': int((np.abs(zm) > 3).sum()), 'z_sd_sd': zs.std(0).tolist(), 'z_sd_beyond_3': int((np.abs(zs) > 3).sum()), 'comparisons': int(zm.size), 'rms_shift': np.sqrt((sh ** 2).mean(0)).tolist(), 'median_sd_ratio': np.median(sr, 0).tolist(), 'rows': rows}
    (OUT / 'checks' / f'{name}.json').write_text(json.dumps(out)); print({k: v for k, v in out.items() if k not in ('rows', 'accepted')}); print('accepted: min %d, median %d' % (hits.min(), np.median(hits)))
