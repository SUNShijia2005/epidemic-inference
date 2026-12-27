// The original model (no households), eight outbreaks at a time: likelihood, and the map "same infection curve, other alpha" with exact derivatives.
// Same equations as joint_core_rk4.cpp: one RK4 step a day on s = log(S/S0), i = log I. Latents z[121]: path of log beta (0..119), alpha (120).
#include "abc_simd.hpp"
#include <algorithm>
#include <cmath>
static const int T=120,P=121;static const double N=100000.,S0=99980.,I0=20.,RHO=.1,K=10.;
template<class F> static void lanes(int n,F f){
  #pragma omp parallel for schedule(static)
  for(int a=0;a<n;a+=W)f(a,std::min(W,n-a));
}
static void load(const double*x,int a,int m,int d,v8*o){for(int j=0;j<d;j++)for(int l=0;l<W;l++)o[j][l]=x[(size_t)(a+std::min(l,m-1))*d+j];}
static void save(const v8*x,int a,int m,int d,double*o){for(int j=0;j<d;j++)for(int l=0;l<m;l++)o[(size_t)(a+l)*d+j]=x[j][l];}
struct Stage{v8 es,ei;};
static inline void rhs(v8 s,v8 i,v8 b,v8 a,Stage&c,v8&fs,v8&fi){c.es=S0*vexp(s);c.ei=vexp(i);fs=-b*c.ei;fi=b*c.es-a;}
static inline void back(const Stage&c,v8 b,v8 ks,v8 ki,v8&us,v8&ui,v8&gb,v8&ga){us=b*c.es*ki;ui=-b*c.ei*ks;gb+=(c.es*ki-c.ei*ks)*(1/N);ga-=ki;}
struct Day{Stage c[4];};
static inline void step(v8&s,v8&i,v8 b,v8 a,Day&d,v8&ds){v8 ks[4],ki[4];rhs(s,i,b,a,d.c[0],ks[0],ki[0]);rhs(s+.5*ks[0],i+.5*ki[0],b,a,d.c[1],ks[1],ki[1]);rhs(s+.5*ks[1],i+.5*ki[1],b,a,d.c[2],ks[2],ki[2]);rhs(s+ks[2],i+ki[2],b,a,d.c[3],ks[3],ki[3]);
  ds=(ks[0]+2.*ks[1]+2.*ks[2]+ks[3])/6.;s+=ds;i+=(ki[0]+2.*ki[1]+2.*ki[2]+ki[3])/6.;}
static inline void step_back(const Day&d,v8 b,v8&as,v8&ai,v8&db,v8&ga){v8 us[4],ui[4],ks=as/6.,ki=ai/6.;back(d.c[3],b,ks,ki,us[3],ui[3],db,ga);ks=as/3.+us[3];ki=ai/3.+ui[3];back(d.c[2],b,ks,ki,us[2],ui[2],db,ga);
  ks=as/3.+.5*us[2];ki=ai/3.+.5*ui[2];back(d.c[1],b,ks,ki,us[1],ui[1],db,ga);ks=as/6.+.5*us[1];ki=ai/6.+.5*ui[1];back(d.c[0],b,ks,ki,us[0],ui[0],db,ga);as+=us[0]+us[1]+us[2]+us[3];ai+=ui[0]+ui[1]+ui[2]+ui[3];}
static inline void path(const v8*z,v8*lb){lb[0]=std::log(.35)+.25*z[0];for(int t=1;t<T;t++)lb[t]=lb[t-1]+.05*z[t];}
static inline v8 rate(v8 z){return .2*vexp(.2*z);}
extern "C"{
void cm_loglik(int n,const double*z,const double*y,double*lp,double*g,double*mu){lanes(n,[&](int a0,int m){                  // g, mu may be null
  v8 u[P],o[T],lb[T],m_[T],og[T],be[T],ss[T+1];Day D[T];load(z,a0,m,P,u);load(y,a0,m,T,o);path(u,lb);const v8 a=rate(u[120]);v8 s=set1(0.),i=set1(std::log(I0)),l=set1(0.);ss[0]=s;
  for(int t=0;t<T;t++){be[t]=vexp(lb[t]);v8 ds,s0=s;step(s,i,be[t]*(1/N),a,D[t],ds);const v8 raw=-RHO*S0*vexp(s0)*vexpm1(ds);const i8 ok=raw>1e-6;m_[t]=sel(ok,raw,set1(1e-6));ss[t+1]=s;
    l+=o[t]*vlog(m_[t])-(o[t]+K)*vlog(m_[t]+K);og[t]=sel(ok,RHO*(o[t]/m_[t]-(o[t]+K)/(m_[t]+K)),set1(0.));}
  for(int q=0;q<m;q++)lp[a0+q]=l[q];if(mu)save(m_,a0,m,T,mu);if(!g)return;
  v8 as=set1(0.),ai=set1(0.),ga=set1(0.),gr[P],cum=set1(0.);
  for(int t=T-1;t>=0;t--){v8 db=set1(0.);as-=og[t]*S0*vexp(ss[t+1]);step_back(D[t],be[t]*(1/N),as,ai,db,ga);as+=og[t]*S0*vexp(ss[t]);cum+=db*be[t];gr[t]=(t?.05:.25)*cum;}
  gr[120]=.2*a*ga;save(gr,a0,m,P,g);});}
// log infection rate at the start of every day, log F = log(beta S I / N)
void cm_reference(int n,const double*z,double*f){lanes(n,[&](int a0,int m){v8 u[P],lb[T],o[T];Day D;load(z,a0,m,P,u);path(u,lb);const v8 a=rate(u[120]);v8 s=set1(0.),i=set1(std::log(I0)),ds;
  for(int t=0;t<T;t++){o[t]=lb[t]+s+i+std::log(S0/N);step(s,i,vexp(lb[t])*(1/N),a,D,ds);}save(o,a0,m,T,f);});}
void cm_reference_back(int n,const double*z,const double*c,double*g){lanes(n,[&](int a0,int m){v8 u[P],lb[T],be[T],cc[T],gr[P];Day D[T];load(z,a0,m,P,u);load(c,a0,m,T,cc);path(u,lb);const v8 a=rate(u[120]);v8 s=set1(0.),i=set1(std::log(I0)),ds;
  for(int t=0;t<T;t++){be[t]=vexp(lb[t]);step(s,i,be[t]*(1/N),a,D[t],ds);}
  v8 as=set1(0.),ai=set1(0.),ga=set1(0.),cum=set1(0.);for(int t=T-1;t>=0;t--){v8 db=set1(0.);step_back(D[t],be[t]*(1/N),as,ai,db,ga);as+=cc[t];ai+=cc[t];cum+=db*be[t]+cc[t];gr[t]=(t?.05:.25)*cum;}
  gr[120]=.2*a*ga;save(gr,a0,m,P,g);});}
// for another alpha (th[n], latent units): log beta(t) that keeps F. Values above CAP (beta = 4.5 a day, far outside the prior) are bent back
// smoothly, because one RK4 step a day is not stable for faster epidemics.
static const double CAP=1.5,BEND=.1;
static inline v8 capped(v8 x,v8&slope){const v8 u=(CAP-x)/BEND,e=vexp(-sel(u>0.,u,-u)),l=sel(u>0.,u,set1(0.))+vlog(1.+e);slope=sel(u>0.,1./(1.+e),e/(1.+e));return CAP-BEND*l;}
void cm_match(int n,const double*th,const double*f,double*lb){lanes(n,[&](int a0,int m){v8 h[1],F[T],o[T];Day D;load(th,a0,m,1,h);load(f,a0,m,T,F);const v8 a=rate(h[0]);v8 s=set1(0.),i=set1(std::log(I0)),ds;
  for(int t=0;t<T;t++){v8 q;o[t]=capped(F[t]-s-i-std::log(S0/N),q);step(s,i,vexp(o[t])*(1/N),a,D,ds);}save(o,a0,m,T,lb);});}
void cm_match_back(int n,const double*th,const double*f,const double*c,double*gt,double*gf){lanes(n,[&](int a0,int m){v8 h[1],F[T],o[T],be[T],cc[T],gF[T],sl[T];Day D[T];load(th,a0,m,1,h);load(f,a0,m,T,F);load(c,a0,m,T,cc);const v8 a=rate(h[0]);v8 s=set1(0.),i=set1(std::log(I0)),ds;
  for(int t=0;t<T;t++){o[t]=capped(F[t]-s-i-std::log(S0/N),sl[t]);be[t]=vexp(o[t]);step(s,i,be[t]*(1/N),a,D[t],ds);}
  v8 as=set1(0.),ai=set1(0.),ga=set1(0.);for(int t=T-1;t>=0;t--){v8 db=set1(0.);step_back(D[t],be[t]*(1/N),as,ai,db,ga);const v8 q=(db*be[t]+cc[t])*sl[t];gF[t]=q;as-=q;ai-=q;}
  ga=.2*a*ga;save(&ga,a0,m,1,gt);save(gF,a0,m,T,gf);});}
}
