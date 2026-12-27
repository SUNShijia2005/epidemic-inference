"""Extra look at the scenarios in which the two-stage VAE failed (20% reporting, population 200k): how many outbreaks have more reports than the model can produce,
and does the failure start in the first or in the second stage? Descriptive only; nothing is changed because of it. Run from the project root after `misspecification`."""
import json, sys; sys.path.insert(0, 'src')
from multiprocessing import Pool
import numpy as np, torch
import counts_vae as C, evaluate_misspecification as E, evaluate_two_stage_final as F


def job(a):
    s, tag = a; torch.set_num_threads(1); d = E.simulate(s, E.N, E.SEED); y = np.asarray(d['y']); m, f = F.network(tag); q = []
    for _, z, _, _ in f(m, y, 1000, 81_000_000): q.append(F.summaries(z))
    b = np.concatenate([x['beta_mean'] for x in q]); al = np.concatenate([x['alpha_mean'] for x in q]); e = np.square(b - np.asarray(d['beta'])).mean(1); over = y.sum(1) > .1 * (100_000 - 20)
    return s, tag, {'beta_rmse': float(np.sqrt(e.mean())), 'median_outbreak': float(np.sqrt(np.median(e))), 'beta_rmse_possible_totals': float(np.sqrt(e[~over].mean())), 'beta_rmse_impossible_totals': float(np.sqrt(e[over].mean())) if over.any() else None, 'alpha_rmse': float(np.sqrt(np.square(al - np.asarray(d['alpha'])).mean())), 'share_of_squared_error_in_worst_10pct': float(np.sort(e)[-len(e) // 10:].sum() / e.sum())}


if __name__ == '__main__':
    o = {}
    for s in E.SCENARIOS: y = np.asarray(E.simulate(s, E.N, E.SEED)['y']); o[s] = float((y.sum(1) > .1 * (100_000 - 20)).mean())
    r = {'share_of_outbreaks_with_more_reports_than_10pct_of_all_susceptibles': o, 'errors': {}}
    with Pool(2) as p:
        for s, t, v in p.imap(job, [(s, t) for s in ('baseline', 'reporting_20pct', 'population_200k') for t in ('first3103', 'new3103', 'old913')]): r['errors'][f'{s} {t}'] = v; print(s, t, {k: None if x is None else round(x, 3) for k, x in v.items()}, flush=True)
    (F.OUT / 'out_of_range.json').write_text(json.dumps(r, indent=1)); print({k: round(v, 3) for k, v in o.items()})
