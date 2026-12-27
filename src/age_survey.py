"""Where the age model gets its population from: the UK participants of the POLYMOD survey (Mossong et al. 2008), as distributed with the R package socialmixr.
  - children and adults per household, given its size (weights correct for the over-sampling of children)
  - contacts outside the home between children (0-17) and adults: contact ratio child/adult and assortativity eps of the preferred-mixing form used in age_model.hpp
Data: https://github.com/epiforecasts/socialmixr, file data/polymod.rda (needs: pip install rdata pandas).
usage: python src/age_survey.py polymod.rda        writes results_age/population/survey.json"""
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import rdata
warnings.simplefilter('ignore'); OUT = Path(__file__).resolve().parents[1] / 'results_age/population'; SIZES = np.array([11474., 13934., 6557., 5328., 2459., 1230.]); COUNTRY = 'United Kingdom'
TYPES = [(0, 1), (0, 2), (1, 1), (0, 3), (1, 2), (2, 1), (0, 4), (1, 3), (2, 2), (2, 3), (3, 2), (4, 2)]                                  # (children, adults) kept in the model


def read(path):
    p = rdata.conversion.convert(rdata.parser.parse_file(path))['polymod']; a, b = p['participants'], p['contacts']; a.columns, b.columns = [str(c) for c in a.columns], [str(c) for c in b.columns]; num = lambda x: pd.to_numeric(x, errors='coerce').astype(float); H = [f'hh_age_{k}' for k in range(1, 21)]
    for c in H + ['hh_size', 'part_age_exact', 'dayofweek', 'part_id']: a[c] = num(a[c])
    for c in ('cnt_age_exact', 'cnt_age_est_min', 'cnt_age_est_max', 'cnt_home', 'part_id'): b[c] = num(b[c])
    a = a[(a.country.astype(str) == COUNTRY) & a.part_age_exact.notna()].copy(); b['age'] = b.cnt_age_exact.fillna((b.cnt_age_est_min + b.cnt_age_est_max) / 2); return a, b, H


def composition(a, H):
    """Households of each type from participants: N[g, type] ~ Poisson(sampling rate of age group g x members of g in the type x households of the type)."""
    m = [[v for v in r if np.isfinite(v)] or [age] for r, age in zip(a[H].values, a.part_age_exact)]; ok = np.array([len(x) == s for x, s in zip(m, a.hh_size)]); kids, ads = np.array([sum(v < 18 for v in x) for x in m]), np.array([sum(v >= 18 for v in x) for x in m]); child = a.part_age_exact.values < 18
    T = sorted({(c, d) for c, d in zip(kids[ok], ads[ok])}); n = np.array(T, float); N = np.array([[np.sum(ok & (kids == c) & (ads == d) & (child == g)) for g in (True, False)] for c, d in T], float); s = np.ones(2)
    for _ in range(5000): h = N.sum(1) / (n @ s); s = N.sum(0) / (n * h[:, None]).sum(0); s /= s[1]
    return T, h, int(ok.sum()), float(s[0])


def contacts(a, b, share):
    """Mean contacts per day outside the home of one child / one adult with children / adults (weekdays : weekend = 5 : 2), made reciprocal for a population with the given share of children."""
    y = b[b.age.notna() & (b.cnt_home != 1)]; n = y.assign(kid=y.age < 18).groupby(['part_id', 'kid']).size().unstack(fill_value=0); c = np.stack([a.part_id.map(n[True]).fillna(0).values, a.part_id.map(n[False]).fillna(0).values], 1); we = a.dayofweek.isin([0, 6]).values; kid = a.part_age_exact.values < 18
    m = np.array([(5 * c[g & ~we].mean(0) + 2 * c[g & we].mean(0)) / 7 for g in (kid, ~kid)]); p = np.array([share, 1 - share]); off = (p[0] * m[0, 1] + p[1] * m[1, 0]) / 2; M = m.copy(); M[0, 1], M[1, 0] = off / p[0], off / p[1]; k = M.sum(1); q = k[0] * p[0] / (k @ p); return m, M, k[0] / k[1], (M[0, 0] / k[0] - q) / (1 - q)


if __name__ == '__main__':
    a, b, H = read(sys.argv[1]); T, h, used, over = composition(a, H); size = np.array([sum(t) for t in T]); given = {}
    for n in range(1, 7): i = size == n; given[n] = {f'{c}+{d}': round(float(v), 3) for (c, d), v in zip([t for t, j in zip(T, i) if j], h[i] / h[i].sum())}
    merged = {(0, 1): 1., (0, 2): .84, (1, 1): .16, (0, 3): .34, (1, 2): .56, (2, 1): .10, (0, 4): .16, (1, 3): .15, (2, 2): .69, (2, 3): .38, (3, 2): .62, (4, 2): 1.}; H_ = np.array([SIZES[sum(t) - 1] * merged[t] for t in TYPES]); share = float((H_ * [t[0] for t in TYPES]).sum() / 1e5)
    m, M, ratio, eps = contacts(a[a.dayofweek.notna()], b, share); g = np.random.default_rng(1); B = np.array([contacts(a[a.dayofweek.notna()].sample(len(a[a.dayofweek.notna()]), replace=True, random_state=int(g.integers(1e9))), b, share)[2:] for _ in range(1000)])
    r = {'country': COUNTRY, 'participants_with_complete_household': used, 'children_sampled_times_as_often': round(over, 2), 'types_given_size_children+adults': given, 'types_used_in_the_model': {f'{c}+{d}': merged[(c, d)] for c, d in TYPES}, 'share_of_children_in_the_model': round(share, 4), 'participants_with_contacts': int(a.dayofweek.notna().sum()),
         'contacts_outside_home_raw': m.round(3).tolist(), 'contacts_outside_home_reciprocal': M.round(3).tolist(), 'contact_ratio_child_adult': [round(float(ratio), 3), *np.quantile(B[:, 0], [.025, .975]).round(3).tolist()], 'assortativity_eps': [round(float(eps), 3), *np.quantile(B[:, 1], [.025, .975]).round(3).tolist()]}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / 'survey.json').write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
