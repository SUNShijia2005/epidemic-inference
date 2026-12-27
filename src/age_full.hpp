// Household SIR with two age groups (0 children, 1 adults), complete state of every household. Used for the exact simulation and as a check of age_model.hpp,
// which follows the same epidemic with fewer states. Large-population limit, 8 outbreaks at a time (one per lane).
// A household of type (c children, a adults) is in state (s0,i0,s1,i1): susceptible and infectious members of each age.
//   infection of a member of age g   at rate  beta_c(t) q_g sum_h M_gh I_h(t)/N_h  +  beta_h (i0+i1)/(n-1)^psi       n = c+a
//   recovery of an infectious member at rate  alpha
// q_1 = 1 (adults are the reference), q_0 = q: relative susceptibility of children to community infection.
// M: contacts of a person of age g with people of age h outside the home, M_gh = k_g [ (1-eps) k_h N_h / sum k N + eps delta_gh ],
// divided by its largest eigenvalue, so beta_c(t)/alpha is the community reproduction ratio when q = 1. eps: share of contacts kept for one's own age.
// y[j] is the expected number of households in state j (master equation of one household, coupled to all others only through I_0(t), I_1(t)).
// With q = 1, eps = 0, k_0 = k_1 the totals follow household_model.hpp exactly.
#pragma once
#include "abc_simd.hpp"
#include <vector>
namespace af{
const int T=120,C=5,P=T+C,NT=12,NMAX=6;                               // days, constants, latent coordinates, household types, largest household
const double N=100000.,I0=20.,RHO=.1,KAPPA=10.;
const int TC[NT]={0,0,1,0,1,2,0,1,2,2,3,4},TA[NT]={1,2,1,3,2,1,4,3,2,3,2,2};      // children and adults per household type
const double HS[NMAX]={11474.,13934.,6557.,5328.,2459.,1230.};        // households of size 1..6, as in household_model.hpp
const double SHARE[NT]={1.,.84,.16,.34,.56,.10,.16,.15,.69,.38,.62,1.}; // composition given size: UK participants of POLYMOD (src/age_survey.py)
#ifndef CONTACT_RATIO
#define CONTACT_RATIO 1.2                                             // contacts outside the home, child / adult: same survey
#endif
#ifndef EQUAL_AGES
const double LQ=0.,SQ=.4,LE=.2,SE=.6;                                 // priors: log q ~ N(LQ,SQ^2); logit eps ~ N(LE,SE^2)
#else
const double LQ=0.,SQ=0.,LE=-60.,SE=0.;                               // tests only: q = 1, eps = 0
#endif
#ifndef SUB
#define SUB 4                                                         // RK4 steps per day; more on days with fast rates
#endif
const int JMAX=400,EMAX=700,KMAX=40;

struct Layout{
  int J=0,NI=0,NR=0,NK=0;int type[JMAX],s0[JMAX],i0[JMAX],s1[JMAX],i1[JMAX];double H[NT],NG[2];   // states; households of each type; people of each age
  int fi[EMAX],ti[EMAX],gi[EMAX],ki[EMAX];double si[EMAX];            // infections: from, to, age, class of the household hazard, susceptibles of that age
  int fr[EMAX],tr[EMAX];double ir[EMAX];                              // recoveries: from, to, infectious members of that age
  double ci[KMAX];int cn[KMAX];                                       // classes: infectious members, household size
  std::vector<int> id[NT];
  int at(int t,int a,int b,int c,int d)const{const int m=TC[t]+1,k=TA[t]+1;return id[t][((a*m+b)*k+c)*k+d];}
  Layout(){
    NG[0]=NG[1]=0;
    for(int t=0;t<NT;t++){const int c=TC[t],a=TA[t],m=c+1,k=a+1;H[t]=HS[c+a-1]*SHARE[t];NG[0]+=c*H[t];NG[1]+=a*H[t];id[t].assign((size_t)m*m*k*k,-1);
      for(int x=0;x<=c;x++)for(int y=0;x+y<=c;y++)for(int u=0;u<=a;u++)for(int v=0;u+v<=a;v++){type[J]=t;s0[J]=x;i0[J]=y;s1[J]=u;i1[J]=v;id[t][((x*m+y)*k+u)*k+v]=J;J++;}}
    int cl[NMAX+1][NMAX+1];for(auto&r:cl)for(int&x:r)x=-1;
    for(int g=0;g<2;g++)for(int j=0;j<J;j++){const int s=g?s1[j]:s0[j],i=g?i1[j]:i0[j],t=type[j],n=TC[t]+TA[t],all=i0[j]+i1[j];
      if(s){fi[NI]=j;ti[NI]=g?at(t,s0[j],i0[j],s1[j]-1,i1[j]+1):at(t,s0[j]-1,i0[j]+1,s1[j],i1[j]);gi[NI]=g;si[NI]=s;if(cl[n][all]<0){cl[n][all]=NK;ci[NK]=all;cn[NK]=n;NK++;}ki[NI]=cl[n][all];NI++;if(!g)NI0=NI;}
      if(i){fr[NR]=j;tr[NR]=g?at(t,s0[j],i0[j],s1[j],i1[j]-1):at(t,s0[j],i0[j]-1,s1[j],i1[j]);ir[NR]=i;NR++;if(!g)NR0=NR;}}
  }
  int NI0=0,NR0=0;                                                    // the first NI0 infections and NR0 recoveries are those of children
};
static const Layout G;
#define J_ JMAX

struct Theta{v8 a,odds,bh,psi,q,eps,B[2][2],bc[T],b[KMAX];};          // B_gh = q_g M_gh / N_h; b: household hazard per susceptible, by class
struct Mix{v8 m[2][2],dm[2][2],rho,drho;};                            // contact matrix before scaling, its largest eigenvalue, derivatives with respect to eps
inline Mix mixing(const v8 e){
  Mix x;const double k[2]={CONTACT_RATIO,1.},K=k[0]*G.NG[0]+k[1]*G.NG[1];
  for(int g=0;g<2;g++)for(int h=0;h<2;h++){const double r=k[h]*G.NG[h]/K;x.m[g][h]=k[g]*((1.-e)*r+(g==h?e:set1(0.)));x.dm[g][h]=set1(k[g]*((g==h?1.:0.)-r));}
  const v8 tr=x.m[0][0]+x.m[1][1],dt=x.dm[0][0]+x.dm[1][1],det=x.m[0][0]*x.m[1][1]-x.m[0][1]*x.m[1][0],dd=x.dm[0][0]*x.m[1][1]+x.m[0][0]*x.dm[1][1]-x.dm[0][1]*x.m[1][0]-x.m[0][1]*x.dm[1][0],r=vsqrt(tr*tr-4.*det);
  x.rho=.5*(tr+r);x.drho=.5*(dt+(tr*dt-2.*dd)/r);return x;
}
inline void constants(const v8*z,Theta&q){                            // z: the five constants in prior units
  q.a=.2*vexp(.2*z[0]);q.odds=.25*vexp(.6*z[1]);q.bh=q.a*q.odds;q.psi=.75+.4*z[2];q.q=vexp(LQ+SQ*z[3]);q.eps=1./(1.+vexp(-(LE+SE*z[4])));   // first three: priors of household_model.hpp
  const Mix x=mixing(q.eps);for(int g=0;g<2;g++)for(int h=0;h<2;h++)q.B[g][h]=x.m[g][h]/x.rho*(1./G.NG[h])*(g?set1(1.):q.q);
  v8 w[NMAX+1];for(int n=2;n<=NMAX;n++)w[n]=vexp(-q.psi*std::log(n-1.));w[1]=set1(0.);for(int k=0;k<G.NK;k++)q.b[k]=q.bh*G.ci[k]*w[G.cn[k]];
}
inline void params(const v8*z,Theta&q){v8 lb=std::log(.35)+.25*z[0];q.bc[0]=vexp(lb);for(int t=1;t<T;t++){lb+=.05*z[t];q.bc[t]=vexp(lb);}constants(z+T,q);}
inline void initial(v8*y){for(int j=0;j<G.J;j++)y[j]=set1(0.);const double r=I0/N;                            // I0 infected people chosen at random, at most one per household
  for(int t=0;t<NT;t++){const int c=TC[t],a=TA[t];const double h=G.H[t];y[G.at(t,c,0,a,0)]=set1(h*(1-r*(c+a)));if(c)y[G.at(t,c-1,1,a,0)]=set1(h*r*c);y[G.at(t,c,0,a-1,1)]=set1(h*r*a);}}

struct Tot{v8 S[2],I[2];};
inline void infectious(const v8*__restrict y,v8*I){I[0]=I[1]=set1(0.);for(int r=0;r<G.NR0;r++)I[0]+=G.ir[r]*y[G.fr[r]];for(int r=G.NR0;r<G.NR;r++)I[1]+=G.ir[r]*y[G.fr[r]];}
inline void susceptible(const v8*__restrict y,v8*S){S[0]=S[1]=set1(0.);for(int p=0;p<G.NI0;p++)S[0]+=G.si[p]*y[G.fi[p]];for(int p=G.NI0;p<G.NI;p++)S[1]+=G.si[p]*y[G.fi[p]];}
inline Tot totals(const v8*y){Tot t;susceptible(y,t.S);infectious(y,t.I);return t;}

inline void rhs(const v8*__restrict y,const v8 bc,const Theta&q,v8*__restrict d){
  v8 I[2];infectious(y,I);const v8 l[2]={bc*(q.B[0][0]*I[0]+q.B[0][1]*I[1]),bc*(q.B[1][0]*I[0]+q.B[1][1]*I[1])};for(int j=0;j<G.J;j++)d[j]=set1(0.);
  v8 h[2][KMAX];for(int g=0;g<2;g++)for(int k=0;k<G.NK;k++)h[g][k]=l[g]+q.b[k];
  for(int p=0;p<G.NI;p++){const v8 f=G.si[p]*h[p>=G.NI0][G.ki[p]]*y[G.fi[p]];d[G.fi[p]]-=f;d[G.ti[p]]+=f;}
  for(int r=0;r<G.NR;r++){const v8 f=q.a*G.ir[r]*y[G.fr[r]];d[G.fr[r]]-=f;d[G.tr[r]]+=f;}
}
inline void step(v8*__restrict y,const v8 bc,const Theta&q,const double h){
  const int J=G.J;v8 k[J_],u[J_],s[J_];rhs(y,bc,q,k);for(int j=0;j<J;j++){s[j]=k[j];u[j]=y[j]+.5*h*k[j];}
  rhs(u,bc,q,k);for(int j=0;j<J;j++){s[j]+=2.*k[j];u[j]=y[j]+.5*h*k[j];}
  rhs(u,bc,q,k);for(int j=0;j<J;j++){s[j]+=2.*k[j];u[j]=y[j]+h*k[j];}
  rhs(u,bc,q,k);for(int j=0;j<J;j++)y[j]+=h/6.*(s[j]+k[j]);
}
inline v8 fastest(const Theta&q){v8 m=set1(0.);for(int j=0;j<G.J;j++){const int n=TC[G.type[j]]+TA[G.type[j]],i=G.i0[j]+G.i1[j],s=G.s0[j]+G.s1[j];v8 r=q.a*(double)i;if(s&&i&&n>1){int k=0;while(!(G.cn[k]==n&&G.ci[k]==i))k++;r+=(double)s*q.b[k];}m=vmax(m,r);}return m;}   // largest rate of leaving any household state, community infection excluded
inline int substeps(const v8 fast,const v8 bc,const Theta&q,const v8*I,const int least){
  const v8 l=vmax(q.B[0][0]*I[0]+q.B[0][1]*I[1],q.B[1][0]*I[0]+q.B[1][1]*I[1]),m=vmax(fast+9.*bc*l,bc);double r=0;for(int k=0;k<W;k++)if(m[k]>r)r=m[k];return r<=least?least:r<400?(int)std::ceil(r):400;}

struct Bar{v8 a,bc,B[2][2],b[KMAX];void clear(){a=bc=set1(0.);for(auto&r:B)r[0]=r[1]=set1(0.);for(v8&x:b)x=set1(0.);}};   // adjoints
inline void adjoint(const v8*__restrict y,const v8 bc,const Theta&q,const v8*__restrict v,v8*__restrict o,Bar&g){   // o = Jacobian' v, adds parameter adjoints
  v8 I[2];infectious(y,I);const v8 l[2]={bc*(q.B[0][0]*I[0]+q.B[0][1]*I[1]),bc*(q.B[1][0]*I[0]+q.B[1][1]*I[1])};v8 h[2][KMAX],tot[2]={set1(0.),set1(0.)};for(int a=0;a<2;a++)for(int k=0;k<G.NK;k++)h[a][k]=l[a]+q.b[k];for(int j=0;j<G.J;j++)o[j]=set1(0.);
  for(int p=0;p<G.NI;p++){const int a=p>=G.NI0,k=G.ki[p];const v8 e=G.si[p]*(v[G.ti[p]]-v[G.fi[p]]),f=e*y[G.fi[p]];o[G.fi[p]]+=h[a][k]*e;tot[a]+=f;g.b[k]+=f;}
  v8 c[2];for(int b=0;b<2;b++){c[b]=bc*(tot[0]*q.B[0][b]+tot[1]*q.B[1][b]);for(int a=0;a<2;a++){const v8 x=tot[a]*I[b];g.B[a][b]+=x*bc;g.bc+=x*q.B[a][b];}}
  v8 ga=set1(0.);for(int r=0;r<G.NR;r++){const v8 e=G.ir[r]*(v[G.tr[r]]-v[G.fr[r]]);o[G.fr[r]]+=q.a*e+c[r>=G.NR0]*G.ir[r];ga+=e*y[G.fr[r]];}
  g.a+=ga;
}
inline void step_back(const v8*__restrict y,const v8 bc,const Theta&q,const double h,v8*__restrict w,Bar&g){          // w: adjoint after the step -> before the step
  const int J=G.J;v8 k1[J_],k2[J_],k3[J_],u2[J_],u3[J_],u4[J_],v[J_],o[J_],acc[J_];
  rhs(y,bc,q,k1);for(int j=0;j<J;j++)u2[j]=y[j]+.5*h*k1[j];rhs(u2,bc,q,k2);for(int j=0;j<J;j++)u3[j]=y[j]+.5*h*k2[j];rhs(u3,bc,q,k3);for(int j=0;j<J;j++)u4[j]=y[j]+h*k3[j];
  for(int j=0;j<J;j++)v[j]=h/6.*w[j];adjoint(u4,bc,q,v,o,g);for(int j=0;j<J;j++){acc[j]=o[j];v[j]=h/3.*w[j]+h*o[j];}
  adjoint(u3,bc,q,v,o,g);for(int j=0;j<J;j++){acc[j]+=o[j];v[j]=h/3.*w[j]+.5*h*o[j];}
  adjoint(u2,bc,q,v,o,g);for(int j=0;j<J;j++){acc[j]+=o[j];v[j]=h/6.*w[j]+.5*h*o[j];}
  adjoint(y,bc,q,v,o,g);for(int j=0;j<J;j++)w[j]+=acc[j]+o[j];
}
inline void constants_back(const Theta&q,const Bar&g,v8*o){           // adjoints -> gradient with respect to the five constants in prior units
  v8 gh=set1(0.),gp=set1(0.);for(int k=0;k<G.NK;k++){const v8 e=g.b[k]*q.b[k];gh+=e;if(G.cn[k]>1)gp-=e*std::log(G.cn[k]-1.);}
  o[0]=.2*(g.a*q.a+gh);o[1]=.6*gh;o[2]=.4*gp;o[3]=SQ*(g.B[0][0]*q.B[0][0]+g.B[0][1]*q.B[0][1]);
  const Mix x=mixing(q.eps);v8 ge=set1(0.);for(int a=0;a<2;a++)for(int b=0;b<2;b++)ge+=g.B[a][b]*(a?set1(1.):q.q)*(1./G.NG[b])*(x.dm[a][b]-x.m[a][b]*x.drho/x.rho)/x.rho;o[4]=SE*q.eps*(1.-q.eps)*ge;
}

// Household surveys. type 0: how many children and adults were ever infected (blood test); 1: how many are infectious now (PCR); 2: both.
struct Survey{int K=0;const int*day=nullptr;const int*type=nullptr;};
inline int category(int kind,int j){const int t=G.type[j];return kind==0?G.at(t,G.s0[j],0,G.s1[j],0):kind==1?G.at(t,0,G.i0[j],0,G.i1[j]):j;}

// log-likelihood without constants. y[0..119]: reports of all ages; y[120..239]: reports in children (used when ages is true, given the total).
inline v8 loglik(const v8*z,const v8*y,const bool ages,const Survey&V,const v8*c,v8*grad,std::vector<v8>&Y){
  const int J=G.J;Theta q;params(z,q);const v8 fast=fastest(q);int at[T+1];at[0]=0;Y.resize((size_t)(T*SUB+1)*J);initial(Y.data());v8 S0[2],lp=set1(0.),dx[T][2],I[2];susceptible(Y.data(),S0);
  for(int t=0;t<T;t++){
    const v8*y0=&Y[(size_t)at[t]*J];infectious(y0,I);const int m=substeps(fast,q.bc[t],q,I,SUB);at[t+1]=at[t]+m;if(Y.size()<(size_t)(at[t+1]+1)*J)Y.resize((size_t)(at[t+1]+1)*J);
    for(int k=0;k<m;k++){v8*a=&Y[(size_t)(at[t]+k)*J],*b=a+J;for(int j=0;j<J;j++)b[j]=a[j];step(b,q.bc[t],q,1./m);}
    v8 S1[2];susceptible(&Y[(size_t)at[t+1]*J],S1);const v8 x0=S0[0]-S1[0],x1=S0[1]-S1[1],raw=RHO*(x0+x1);S0[0]=S1[0];S0[1]=S1[1];const i8 ok=raw>1e-6;const v8 mu=sel(ok,raw,set1(1e-6));
    lp+=y[t]*vlog(mu)-(y[t]+KAPPA)*vlog(mu+KAPPA);dx[t][0]=dx[t][1]=sel(ok,RHO*(y[t]/mu-(y[t]+KAPPA)/(mu+KAPPA)),set1(0.));
    if(ages){const v8 u0=vmax(x0,set1(1e-9)),u1=vmax(x1,set1(1e-9)),k=y[T+t],r=y[t]-k,s=u0+u1;lp+=k*vlog(u0)+r*vlog(u1)-y[t]*vlog(s);dx[t][0]+=sel(x0>1e-9,k/u0-y[t]/s,set1(0.));dx[t][1]+=sel(x1>1e-9,r/u1-y[t]/s,set1(0.));}
  }
  std::vector<v8> bar;if(grad)bar.assign((size_t)V.K*J,set1(0.));
  for(int k=0;k<V.K;k++){const v8*x=&Y[(size_t)at[V.day[k]]*J];v8 Q[J_];for(int j=0;j<J;j++)Q[j]=set1(0.);for(int j=0;j<J;j++)Q[category(V.type[k],j)]+=x[j];
    for(int j=0;j<J;j++)if(category(V.type[k],j)==j){const v8 u=vmax(Q[j],set1(1e-12)),n=c[k*J+j];lp+=n*vlog(u/G.H[G.type[j]]);Q[j]=n/u;}
    if(grad)for(int j=0;j<J;j++)bar[k*J+j]=Q[category(V.type[k],j)];}
  if(!grad)return lp;
  v8 w[J_];for(int j=0;j<J;j++)w[j]=set1(0.);Bar g;g.clear();v8 gb[T];
  for(int t=T-1;t>=0;t--){
    for(int k=0;k<V.K;k++)if(V.day[k]==t+1)for(int j=0;j<J;j++)w[j]+=bar[k*J+j];
    for(int j=0;j<J;j++)w[j]-=dx[t][0]*(double)G.s0[j]+dx[t][1]*(double)G.s1[j];                     // infections of day t = S(t) - S(t+1)
    const int m=at[t+1]-at[t];g.bc=set1(0.);for(int k=m-1;k>=0;k--)step_back(&Y[(size_t)(at[t]+k)*J],q.bc[t],q,1./m,w,g);gb[t]=g.bc;
    for(int j=0;j<J;j++)w[j]+=dx[t][0]*(double)G.s0[j]+dx[t][1]*(double)G.s1[j];
  }
  v8 sum=set1(0.);for(int t=T-1;t>=1;t--){sum+=gb[t]*q.bc[t];grad[t]=.05*sum;}grad[0]=.25*(sum+gb[0]*q.bc[0]);constants_back(q,g,grad+T);return lp;
}
}
