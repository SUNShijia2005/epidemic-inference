// Python interface to age_model.hpp. Build: see age.py
#include "age_model.hpp"
#include <algorithm>
using namespace ag;
template<class F> static void lanes(int n,F f){
  #pragma omp parallel for schedule(dynamic,1)
  for(int a=0;a<n;a+=W)f(a,std::min(W,n-a));
}
static void load(const double*x,int a,int m,int d,v8*o){for(int j=0;j<d;j++)for(int l=0;l<W;l++)o[j][l]=x[(size_t)(a+std::min(l,m-1))*d+j];}
extern "C"{
int ag_size(){return G.J;}
void ag_states(int*type,int*s0,int*s1,int*i){for(int j=0;j<G.J;j++){type[j]=G.type[j];s0[j]=G.s0[j];s1[j]=G.s1[j];i[j]=G.i[j];}}
void ag_types(int*c,int*a,double*h){for(int t=0;t<NT;t++){c[t]=TC[t];a[t]=TA[t];h[t]=G.H[t];}}
// q, eps and the scaled contact matrix q_g M_gh for given constants (prior units)
void ag_mixing(int n,const double*th,double*o){for(int a=0;a<n;a+=W){const int m=std::min(W,n-a);v8 u[C];load(th,a,m,C,u);Theta q;constants(u,q);for(int l=0;l<m;l++){double*r=o+(size_t)(a+l)*6;r[0]=q.q[l];r[1]=q.eps[l];for(int g=0;g<4;g++)r[2+g]=q.B[g/2][g%2][l]*G.NG[g%2];}}}
// daily infections of children and adults x[n,2,120]; states at the end of the listed days Y[n,K,J]; infectious children and adults I[n,2,120] at the end of each day
void ag_curve(int n,const double*z,int K,const int*day,double*x,double*Y,double*I,int sub){
  const int J=G.J;lanes(n,[&](int a,int m){v8 u[P],y[D],s0[2],s1[2];load(z,a,m,P,u);Theta q;params(u,q);initial(y);susceptible(y,s0);const v8 fast=fastest(q);
    for(int t=0;t<T;t++){const int ms=substeps(fast,q.bc[t],q,y,sub);for(int k=0;k<ms;k++)step(y,q.bc[t],q,1./ms);susceptible(y,s1);
      for(int l=0;l<m;l++){for(int g=0;g<2;g++){x[((size_t)(a+l)*2+g)*T+t]=s0[g][l]-s1[g][l];I[((size_t)(a+l)*2+g)*T+t]=y[J+g][l];}for(int k=0;k<K;k++)if(day[k]==t+1)for(int j=0;j<J;j++)Y[((size_t)(a+l)*K+k)*J+j]=y[j][l];}s0[0]=s1[0];s0[1]=s1[1];}});
}
// log-likelihood (no constants) and gradient with respect to z. y[n,240]: reports of all ages, then reports in children
void ag_loglik(int n,const double*z,const double*y,int ages,int K,const int*day,const int*type,const double*c,double*lp,double*g){
  Survey V;V.K=K;V.day=day;V.type=type;const int J=G.J;
  lanes(n,[&](int a,int m){thread_local std::vector<v8> Y;std::vector<v8> cc((size_t)std::max(1,K)*J);v8 u[P],o[2*T],gr[P];load(z,a,m,P,u);load(y,a,m,2*T,o);if(K)load(c,a,m,K*J,cc.data());
    v8 r=loglik(u,o,ages!=0,V,cc.data(),g?gr:nullptr,Y);for(int l=0;l<m;l++){lp[a+l]=r[l];if(g)for(int j=0;j<P;j++)g[(size_t)(a+l)*P+j]=gr[j][l];}});
}
}
