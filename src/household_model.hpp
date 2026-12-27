// Household SIR in the large-population limit, 8 outbreaks at a time (one per lane).
//
// A household of size n is in state (s,i): s susceptible and i infectious members, the rest recovered.
//   infection  (s,i) -> (s-1,i+1)  at rate  s * [ beta_c(t) I(t)/N  +  beta_h i/(n-1)^psi ]
//   recovery   (s,i) -> (s,i-1)    at rate  alpha * i
// y[j] is the expected number of households in state j. The equations are the master equation of one household, coupled
// to all others only through the total number infectious I(t) (House & Keeling 2008; Ross, House & Keeling 2010).
// With beta_h = 0 the totals follow exactly the SIR model of joint_rk4.py.
#pragma once
#include "abc_simd.hpp"
#include <vector>
namespace hh{
const int T=120,P=123,NMAX=6,J=83,NT=56;                              // days, latent coordinates, largest household, states, transitions of each kind
const double N=100000.,I0=20.,RHO=.1,KAPPA=10.;
const double HN[NMAX]={11474.,13934.,6557.,5328.,2459.,1230.};        // households of size 1..6; sum n*HN = 100000
#ifndef SUB
#define SUB 4                                                         // RK4 steps per day; more on days with a rate above SUB per day (rare, see substeps)
#endif

struct Layout{                                                        // states and the two kinds of transitions
  int n[J],s[J],i[J];int fi[NT],ti[NT],fr[NT],tr[NT];double si[NT],ii[NT],ir[NT];int ni[NT];int id[NMAX+1][NMAX+1][NMAX+1];
  Layout(){int j=0;for(int a=1;a<=NMAX;a++)for(int b=0;b<=a;b++)for(int c=0;c+b<=a;c++){n[j]=a;s[j]=b;i[j]=c;id[a][b][c]=j;j++;}
    int p=0,q=0;for(j=0;j<J;j++){if(s[j]){fi[p]=j;ti[p]=id[n[j]][s[j]-1][i[j]+1];si[p]=s[j];ii[p]=i[j];ni[p]=n[j];p++;}if(i[j]){fr[q]=j;tr[q]=id[n[j]][s[j]][i[j]-1];ir[q]=i[j];q++;}}}
};
static const Layout G;

struct Theta{v8 a,odds,bh,psi,bc[T],b[NT];};                          // b[p]: household hazard per susceptible in the source state of infection p
inline void params(const v8*z,Theta&q){
  v8 lb=std::log(.35)+.25*z[0];q.bc[0]=vexp(lb);for(int t=1;t<T;t++){lb+=.05*z[t];q.bc[t]=vexp(lb);}   // same prior as before
  q.a=.2*vexp(.2*z[120]);                                             // same prior as before
  q.odds=.25*vexp(.6*z[121]);q.bh=q.a*q.odds;                         // odds of infecting the other member of a 2-person household: SAR = odds/(1+odds), median 0.20
  q.psi=.75+.4*z[122];
  v8 w[NMAX+1];for(int n=2;n<=NMAX;n++)w[n]=vexp(-q.psi*std::log(n-1.));w[1]=set1(0.);
  for(int p=0;p<NT;p++)q.b[p]=q.bh*G.ii[p]*w[G.ni[p]];
}
inline void initial(v8*y){for(int j=0;j<J;j++)y[j]=set1(0.);for(int n=1;n<=NMAX;n++){double c=I0*n*HN[n-1]/N;y[G.id[n][n][0]]=set1(HN[n-1]-c);y[G.id[n][n-1][1]]=set1(c);}}

inline void rhs(const v8*__restrict y,const v8 bc,const Theta&q,v8*__restrict d){
  v8 I=set1(0.);for(int r=0;r<NT;r++)I+=G.ir[r]*y[G.fr[r]];
  const v8 lam=bc*I*(1./N);for(int j=0;j<J;j++)d[j]=set1(0.);
  for(int p=0;p<NT;p++){const v8 f=G.si[p]*(lam+q.b[p])*y[G.fi[p]];d[G.fi[p]]-=f;d[G.ti[p]]+=f;}
  for(int r=0;r<NT;r++){const v8 f=q.a*G.ir[r]*y[G.fr[r]];d[G.fr[r]]-=f;d[G.tr[r]]+=f;}
}
inline void step(v8*__restrict y,const v8 bc,const Theta&q,const double h){
  v8 k[J],u[J],s[J];rhs(y,bc,q,k);for(int j=0;j<J;j++){s[j]=k[j];u[j]=y[j]+.5*h*k[j];}
  rhs(u,bc,q,k);for(int j=0;j<J;j++){s[j]+=2.*k[j];u[j]=y[j]+.5*h*k[j];}
  rhs(u,bc,q,k);for(int j=0;j<J;j++){s[j]+=2.*k[j];u[j]=y[j]+h*k[j];}
  rhs(u,bc,q,k);for(int j=0;j<J;j++)y[j]+=h/6.*(s[j]+k[j]);
}
inline v8 fastest(const Theta&q){v8 m=6.*q.a;for(int p=0;p<NT;p++)m=vmax(m,G.si[p]*q.b[p]+q.a*G.ii[p]);return m;}   // largest rate of leaving any household state, community infection excluded
inline int substeps(const v8 fast,const v8 bc,const v8 I,const int least){        // steps for one day: every rate times the step length is at most 1 (up to 400 steps)
  const v8 m=vmax(fast+(9./N)*bc*I,bc);double r=0;for(int l=0;l<W;l++)if(m[l]>r)r=m[l];return r<=least?least:r<400?(int)std::ceil(r):400;}
inline v8 total_s(const v8*y){v8 S=set1(0.);for(int p=0;p<NT;p++)S+=G.si[p]*y[G.fi[p]];return S;}
inline v8 total_i(const v8*y){v8 S=set1(0.);for(int r=0;r<NT;r++)S+=G.ir[r]*y[G.fr[r]];return S;}

struct Bar{v8 a,bc,b[NT];};                                           // adjoints of alpha, beta_c of the current day, household hazards
inline void adjoint(const v8*__restrict y,const v8 bc,const Theta&q,const v8*__restrict v,v8*__restrict o,Bar&g){   // o = J(y)' v, adds parameter adjoints
  v8 I=set1(0.);for(int r=0;r<NT;r++)I+=G.ir[r]*y[G.fr[r]];
  const v8 iN=I*(1./N),lam=bc*iN;v8 tot=set1(0.);for(int j=0;j<J;j++)o[j]=set1(0.);
  for(int p=0;p<NT;p++){const v8 e=G.si[p]*(v[G.ti[p]]-v[G.fi[p]]),f=e*y[G.fi[p]];o[G.fi[p]]+=(lam+q.b[p])*e;tot+=f;g.b[p]+=f;}
  g.bc+=iN*tot;const v8 c=bc*(1./N)*tot;v8 ga=set1(0.);
  for(int r=0;r<NT;r++){const v8 e=G.ir[r]*(v[G.tr[r]]-v[G.fr[r]]);o[G.fr[r]]+=q.a*e+c*G.ir[r];ga+=e*y[G.fr[r]];}
  g.a+=ga;
}
inline void step_back(const v8*__restrict y,const v8 bc,const Theta&q,const double h,v8*__restrict w,Bar&g){          // w: adjoint after the step -> before the step
  v8 k1[J],k2[J],k3[J],u2[J],u3[J],u4[J],v[J],o[J],acc[J];
  rhs(y,bc,q,k1);for(int j=0;j<J;j++)u2[j]=y[j]+.5*h*k1[j];rhs(u2,bc,q,k2);for(int j=0;j<J;j++)u3[j]=y[j]+.5*h*k2[j];rhs(u3,bc,q,k3);for(int j=0;j<J;j++)u4[j]=y[j]+h*k3[j];
  for(int j=0;j<J;j++)v[j]=h/6.*w[j];adjoint(u4,bc,q,v,o,g);for(int j=0;j<J;j++){acc[j]=o[j];v[j]=h/3.*w[j]+h*o[j];}
  adjoint(u3,bc,q,v,o,g);for(int j=0;j<J;j++){acc[j]+=o[j];v[j]=h/3.*w[j]+.5*h*o[j];}
  adjoint(u2,bc,q,v,o,g);for(int j=0;j<J;j++){acc[j]+=o[j];v[j]=h/6.*w[j]+.5*h*o[j];}
  adjoint(y,bc,q,v,o,g);for(int j=0;j<J;j++)w[j]+=acc[j]+o[j];
}

// Household surveys. type 0: how many members were ever infected (blood test); 1: how many are infectious now (PCR); 2: both.
struct Survey{int K=0;const int*day=nullptr;const int*type=nullptr;};
inline int category(int type,int j){return type==0?G.id[G.n[j]][G.s[j]][0]:type==1?G.id[G.n[j]][0][G.i[j]]:j;}

// log-likelihood without constants. z[P], y[T], c[K*J] (household counts at category(type,j)); grad may be null
inline v8 loglik(const v8*z,const v8*y,const Survey&V,const v8*c,v8*grad,std::vector<v8>&Y){
  Theta q;params(z,q);const v8 fast=fastest(q);int at[T+1];at[0]=0;Y.resize((size_t)(T*SUB+1)*J);initial(Y.data());v8 S0=total_s(Y.data()),lp=set1(0.),dx[T];   // at[t]: index of the state at the start of day t
  for(int t=0;t<T;t++){
    const int m=substeps(fast,q.bc[t],total_i(&Y[(size_t)at[t]*J]),SUB);at[t+1]=at[t]+m;if(Y.size()<(size_t)(at[t+1]+1)*J)Y.resize((size_t)(at[t+1]+1)*J);
    for(int k=0;k<m;k++){v8*a=&Y[(size_t)(at[t]+k)*J],*b=a+J;for(int j=0;j<J;j++)b[j]=a[j];step(b,q.bc[t],q,1./m);}
    v8 S1=total_s(&Y[(size_t)at[t+1]*J]);const v8 raw=RHO*(S0-S1);const i8 ok=raw>1e-6;const v8 mu=sel(ok,raw,set1(1e-6));S0=S1;
    lp+=y[t]*vlog(mu)-(y[t]+KAPPA)*vlog(mu+KAPPA);dx[t]=sel(ok,RHO*(y[t]/mu-(y[t]+KAPPA)/(mu+KAPPA)),set1(0.));
  }
  std::vector<v8> bar;if(grad)bar.assign((size_t)V.K*J,set1(0.));
  for(int k=0;k<V.K;k++){const v8*x=&Y[(size_t)at[V.day[k]]*J];v8 Q[J];for(int j=0;j<J;j++)Q[j]=set1(0.);
    for(int j=0;j<J;j++)Q[category(V.type[k],j)]+=x[j];
    for(int j=0;j<J;j++)if(category(V.type[k],j)==j){const v8 u=vmax(Q[j],set1(1e-12)),n=c[k*J+j];lp+=n*vlog(u/HN[G.n[j]-1]);Q[j]=n/u;}
    if(grad)for(int j=0;j<J;j++)bar[k*J+j]=Q[category(V.type[k],j)];}
  if(!grad)return lp;
  v8 w[J];for(int j=0;j<J;j++)w[j]=set1(0.);Bar g;g.a=set1(0.);for(int p=0;p<NT;p++)g.b[p]=set1(0.);v8 gb[T];
  for(int t=T-1;t>=0;t--){
    for(int k=0;k<V.K;k++)if(V.day[k]==t+1)for(int j=0;j<J;j++)w[j]+=bar[k*J+j];
    for(int j=0;j<J;j++)w[j]-=dx[t]*(double)G.s[j];                     // incidence of day t = S(t) - S(t+1)
    const int m=at[t+1]-at[t];g.bc=set1(0.);for(int k=m-1;k>=0;k--)step_back(&Y[(size_t)(at[t]+k)*J],q.bc[t],q,1./m,w,g);gb[t]=g.bc;
    for(int j=0;j<J;j++)w[j]+=dx[t]*(double)G.s[j];
  }
  v8 sum=set1(0.);for(int t=T-1;t>=1;t--){sum+=gb[t]*q.bc[t];grad[t]=.05*sum;}grad[0]=.25*(sum+gb[0]*q.bc[0]);
  v8 gh=set1(0.),gp=set1(0.);for(int p=0;p<NT;p++){const v8 e=g.b[p]*q.b[p];gh+=e;if(G.ni[p]>1)gp-=e*std::log(G.ni[p]-1.);}   // d/d log beta_h and d/d psi
  grad[120]=.2*(g.a*q.a+gh);grad[121]=.6*gh;grad[122]=.4*gp;return lp;
}
}
