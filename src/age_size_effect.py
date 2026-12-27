"""Why does ignoring age distort the household-size effect psi? Correlation over outbreaks between the error of psi and the true log q, with and without age groups.
Reads saved results only (after age_identifiability.py summary and noage). Writes results_age/identifiability_20261226/size_effect.json"""
import json
import numpy as np
import age as A, age_identifiability as I, age_posterior as H
q, s, w = np.load(I.OUT / 'data.npz'), np.load(I.OUT / 'posteriors.npz'), np.load(I.OUT / 'posteriors_without_age.npz'); t = H.natural(q['z']); o = {}
for arm in I.ARMS: a, b = w[f'{arm}_psi_mean'] - t['psi'], s[f'{arm}_GD_psi_mean'] - t['psi']; o[arm] = {'correlation_without_age': float(np.corrcoef(a, t['log_q'])[0, 1]), 'correlation_with_age': float(np.corrcoef(b, t['log_q'])[0, 1]), 'slope_without_age': float(np.polyfit(t['log_q'], a, 1)[0])}
c, d, h = A.types(); n = c + d; big = n >= 4; o['share_of_children_in_households_of_4_or_more'] = float((c * h)[big].sum() / (c * h).sum()); o['share_of_adults_in_households_of_4_or_more'] = float((d * h)[big].sum() / (d * h).sum())
(I.OUT / 'size_effect.json').write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
