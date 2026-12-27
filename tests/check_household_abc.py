"""Checks of the ABC simulator for the household model (src/household_abc.cpp) against independent Python code. Run from the project root.
1. summary of an observed data set: C++ against Python (ten-day totals and the learned statistics)
2. simulated summaries for fixed parameters: mean, SD and correlations over many replicates, C++ against Python"""
import ctypes, pickle, subprocess, sys; sys.path.insert(0, 'src')
from pathlib import Path
import numpy as np, torch
import household as M, household_vae as V, household_abc as A
torch.set_num_threads(1); tmp = Path('/tmp/check_household_abc'); tmp.mkdir(exist_ok=True)
(tmp / 'harness.cpp').write_text('#define main abc_main\n#include "household_abc.cpp"\n#undef main\n' + '''
extern "C" void setup(int K,int visits,int H,int F,const int*day,const double*stat,const double*mean,const double*sd,const double*W1,const double*b1,const double*W2,const double*b2,const double*W3,const double*b3){
  DS.K=K;DS.visits=visits;DS.H=H;DS.F=F;DS.day.assign(day,day+K);DS.stat.assign(stat,stat+25*J);DS.mean.assign(mean,mean+F);DS.sd.assign(sd,sd+F);DS.W1.assign(W1,W1+H*F);DS.b1.assign(b1,b1+H);DS.W2.assign(W2,W2+H*H);DS.b2.assign(b2,b2+H);DS.W3.assign(W3,W3+3*H);DS.b3.assign(b3,b3+3);}
extern "C" void observe(const double*record,double*s){Summary S(10);S.observe(record,s);}
extern "C" void simulate(const double*z,const double*context,int n,long seed,double*out){Summary S(10);Rng r(seed,1);v8 x[P];for(int j=0;j<P;j++)x[j]=set1(z[j]);
  for(int k=0;k<n;k+=W){Epidemic e(x);v8 q[32];for(int b=0;b<S.m;b++){v8 s=set1(0.);for(int t=S.t0[b];t<S.t1[b];t++)s+=Geo(e.day(x,t)).draw(r);q[b]=S.scale(b,s);}S.survey(e,context,r,q+S.m);for(int l=0;l<W;l++)for(int b=0;b<S.n;b++)out[(size_t)(k+l)*S.n+b]=q[b][l];}}
''')
subprocess.run(['c++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-Wno-psabi', '-shared', '-fPIC', '-I', str(M.ROOT / 'src'), str(tmp / 'harness.cpp'), '-o', str(tmp / 'harness.so')], check=True); L = ctypes.CDLL(str(tmp / 'harness.so'))
net = pickle.load(open(M.ROOT / 'results_household/vae_20261226/abc_summary_D.pkl', 'rb')); days, kinds, m = V.DESIGNS['D']; K = len(days); f8 = lambda a: np.ascontiguousarray(a, np.float64); keep = [f8(a) for a in (V.Model('D').stat.numpy(), *(net[k] for k in ('mean', 'sd', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3')))]; L.setup(K, m[0], A.H, len(net['mean']), np.asarray(days, np.int32).ctypes, *(a.ctypes for a in keep))


def totals(y): t = y.reshape(-1, 12, 10).sum(2); k = 100.; return 2 * np.sqrt(k - .5) * np.arcsinh(np.sqrt((t + .375) / (k - .75)))
def learned(c, y):
    """The learned statistics: survey c next to the observed counts y (one outbreak, many surveys)."""
    x = A.statistics('D', np.tile(y, (len(c), 1)), c); x = (x - net['mean']) / net['sd']; s = lambda u: u / (1 + np.exp(-u)); h = s(x @ net['W1'].T + net['b1']); return s(h @ net['W2'].T + net['b2']) @ net['W3'].T + net['b3']
s = V.simulate(6, 1730777, 'D'); y, c = s['y'].numpy().astype(float), s['c'].numpy().astype(float); ctx = A.statistics('D', y, c)[:, 5 * K + 20:].astype(float); worst = 0
for a in range(6): o = np.zeros(15); L.observe(f8(np.concatenate([y[a], c[a].ravel(), ctx[a]])).ctypes, o.ctypes); worst = max(worst, np.abs(o - np.concatenate([totals(y[a])[0], learned(c[a:a + 1], y[a])[0]])).max())
print(f'1. summary of observed data, C++ against Python: largest difference {worst:.1e}'); assert worst < 1e-4
rng = np.random.default_rng(5); n = 40000; w_mean = w_sd = w_cor = 0
for a in range(6):
    z = s['z'][a]; o = np.zeros((n, 15)); L.simulate(f8(z).ctypes, f8(ctx[a]).ctypes, n, ctypes.c_long(7 + a), o.ctypes); X, Y, _ = M.curve(z[None], days); mu = np.maximum(.1 * X[0], 1e-6); yy = rng.negative_binomial(10, 10 / (10 + mu), (n, 120)).astype(float); cc = np.stack([rng.multinomial(m[k], Y[0, k] / Y[0, k].sum(), n) for k in range(K)], 1).astype(float); p = np.concatenate([totals(yy), learned(cc, y[a])], 1)
    w_mean = max(w_mean, np.abs((o.mean(0) - p.mean(0)) / np.sqrt((o.var(0) + p.var(0)) / n)).max()); w_sd = max(w_sd, (np.abs(o.std(0) - p.std(0)) / np.maximum(p.std(0), .3)).max()); w_cor = max(w_cor, np.abs(np.corrcoef(o.T) - np.corrcoef(p.T)).max())
print(f'2. {n} simulated summaries for each of 6 outbreaks: means differ by at most {w_mean:.1f} standard errors (90 comparisons), SDs by {w_sd:.1%} (relative to at least 0.3: ten-day totals with almost no cases have an SD near 0), correlations by {w_cor:.3f}'); assert w_mean < 4.5 and w_sd < .05 and w_cor < .04; print('PASS')
