// Python interface to household_model.hpp. Build: see household.py
#include "household_model.hpp"
#include <algorithm>
using namespace hh;
template<class F> static void lanes(int n,F f){
  #pragma omp parallel for schedule(dynamic,1)
  for(int a=0;a<n;a+=W)f(a,std::min(W,n-a));
}
static void load(const double*x,int a,int m,int d,v8*o){for(int j=0;j<d;j++)for(int l=0;l<W;l++)o[j][l]=x[(size_t)(a+std::min(l,m-1))*d+j];}
extern "C"{
int hh_states(int*n,int*s,int*i){for(int j=0;j<J;j++){n[j]=G.n[j];s[j]=G.s[j];i[j]=G.i[j];}return J;}
void hh_sizes(double*h){for(int k=0;k<NMAX;k++)h[k]=HN[k];}
// daily new infections x[n,120]; states at the end of the listed days Y[n,K,83]; totals I[n,120] at the end of each day
void hh_curve(int n,const double*z,int K,const int*day,double*x,double*Y,double*I,int sub){
  lanes(n,[&](int a,int m){v8 u[P],y[J];load(z,a,m,P,u);Theta q;params(u,q);initial(y);v8 S0=total_s(y),I1=total_i(y);const v8 fast=fastest(q);
    for(int t=0;t<T;t++){const int ms=substeps(fast,q.bc[t],I1,sub);for(int k=0;k<ms;k++)step(y,q.bc[t],q,1./ms);v8 S1=total_s(y),d=S0-S1;I1=total_i(y);S0=S1;
      for(int l=0;l<m;l++){x[(size_t)(a+l)*T+t]=d[l];I[(size_t)(a+l)*T+t]=I1[l];for(int k=0;k<K;k++)if(day[k]==t+1)for(int j=0;j<J;j++)Y[((size_t)(a+l)*K+k)*J+j]=y[j][l];}}});
}
// log-likelihood (no constants) and gradient with respect to z
void hh_loglik(int n,const double*z,const double*y,int K,const int*day,const int*type,const double*c,double*lp,double*g){
  Survey V;V.K=K;V.day=day;V.type=type;
  lanes(n,[&](int a,int m){thread_local std::vector<v8> Y;std::vector<v8> cc((size_t)std::max(1,K)*J);v8 u[P],o[T],gr[P];load(z,a,m,P,u);load(y,a,m,T,o);if(K)load(c,a,m,K*J,cc.data());
    v8 r=loglik(u,o,V,cc.data(),g?gr:nullptr,Y);for(int l=0;l<m;l++){lp[a+l]=r[l];if(g)for(int j=0;j<P;j++)g[(size_t)(a+l)*P+j]=gr[j][l];}});
}
}
