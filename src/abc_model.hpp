// The generative model of joint_rk4.py, 8 outbreaks at a time. Nothing is simplified:
// same priors, same Brownian log beta, same one-RK4-step-per-day SIR, same negative binomial (kappa=10).
#pragma once
#include "abc_simd.hpp"
namespace model{
const int T=120,P=121;
const double N=100000.,S0=99980.,I0=20.,RHO=.1,KAPPA=10.;

struct Sir{                                                          // advances the epidemic one day at a time
  v8 a,lb,s,i;
  explicit Sir(const v8*z):a(.2*vexp(.2*z[120])),lb(std::log(.35)+.25*z[0]),s(set1(0.)),i(set1(std::log(I0))){}
  inline v8 day(const v8*z,int t){                                   // expected reports on day t; call with t=0,1,...,119
    if(t)lb+=.05*z[t];
    const v8 b=vexp(lb)/N;v8 k1s,k1i,k2s,k2i,k3s,k3i,k4s,k4i;
    auto f=[&](v8 ss,v8 ii,v8&ds,v8&di){ds=-b*vexp(ii);di=b*S0*vexp(ss)-a;};
    f(s,i,k1s,k1i);f(s+.5*k1s,i+.5*k1i,k2s,k2i);f(s+.5*k2s,i+.5*k2i,k3s,k3i);f(s+k3s,i+k3i,k4s,k4i);
    const v8 ds=(k1s+2.*k2s+2.*k3s+k4s)/6.,mu=vmax(-RHO*S0*vexp(s)*vexpm1(ds),set1(1e-6));
    s+=ds;i+=(k1i+2.*k2i+2.*k3i+k4i)/6.;return mu;
  }
};
inline void curve(const v8*z,v8*mu){Sir e(z);for(int t=0;t<T;t++)mu[t]=e.day(z,t);}   // z[121] standard normal -> mu[120]
// Negative binomial with integer kappa=10 is the sum of 10 geometric waiting times: exact, no likelihood evaluated.
struct Geo{v8 c;Geo(v8 mu){c=1./vlog(mu/(mu+KAPPA));}
  inline v8 draw(Rng&r)const{v8 y=set1(0.);for(int k=0;k<10;k++){v8 g=vlog(r.uniform())*c;y+=__builtin_convertvector(__builtin_convertvector(g,i8),v8);}return y;}};
}
