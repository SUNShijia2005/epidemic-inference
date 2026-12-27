// Household SIR with two age groups (0 children, 1 adults) in the large-population limit, 8 outbreaks at a time (one per lane).
//
//   infection of a member of age g   at rate  beta_c(t) q_g sum_h M_gh I_h(t)/N_h  +  beta_h i/(n-1)^psi       n: household size, i: infectious members
//   recovery of an infectious member at rate  alpha
// q_1 = 1 (adults are the reference), q_0 = q: relative susceptibility of children to community infection.
// M: contacts of a person of age g with people of age h outside the home, M_gh = k_g [ (1-eps) k_h N_h / sum k N + eps delta_gh ],
// divided by its largest eigenvalue, so beta_c(t)/alpha is the community reproduction ratio when q = 1. eps: share of contacts kept for one's own age.
//
// A household of a given type (children, adults) is in state (s0,s1,i): susceptible children, susceptible adults, infectious members of any age.
// Children and adults are equally infectious at home and recover at the same rate, so this state is enough; the numbers of infectious children and adults
// in the population obey dI_g/dt = infections_g - alpha I_g and are carried along (y[J], y[J+1]). y[j]: expected number of households in state j.
// The totals are exactly those of the complete model age_full.hpp; with q = 1, eps = 0, k_0 = k_1 they are those of household_model.hpp (tests/check_age.py).
#pragma once
#include "abc_simd.hpp"
#include <vector>
namespace ag{
const int T=120,C=5,P=T+C,NT=12,NMAX=6;                               // days, constants, latent coordinates, household types, largest household
const double N=100000.,I0=20.,RHO=.1,KAPPA=10.;
const int TC[NT]={0,0,1,0,1,2,0,1,2,2,3,4},TA[NT]={1,2,1,3,2,1,4,3,2,3,2,2};      // children and adults per household type
const double HS[NMAX]={11474.,13934.,6557.,5328.,2459.,1230.};        // households of size 1..6, as in household_model.hpp
const double SHARE[NT]={1.,.84,.16,.34,.56,.10,.16,.15,.69,.38,.62,1.}; // composition given size: UK participants of POLYMOD (age_survey.py)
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
const int JMAX=280,KMAX=32;

struct Layout{
  int J=0,NK=0;int type[JMAX],s0[JMAX],s1[JMAX],i[JMAX];double H[NT],NG[2];          // states; households of each type; people of each age
  int t0[JMAX],t1[JMAX],tr[JMAX],k[JMAX];double d0[JMAX],d1[JMAX],di[JMAX];           // state after an infection of a child, of an adult, after a recovery; class of the household hazard; members as doubles
  double ci[KMAX];int cn[KMAX];std::vector<int> id[NT];               // classes: infectious members, household size
  int at(int t,int a,int b,int c)const{return id[t][(a*(TA[t]+1)+b)*(TC[t]+TA[t]+1)+c];}
  Layout(){
    NG[0]=NG[1]=0;int cl[NMAX+1][NMAX+1];for(auto&r:cl)for(int&x:r)x=-1;
    for(int t=0;t<NT;t++){const int c=TC[t],a=TA[t],n=c+a;H[t]=HS[n-1]*SHARE[t];NG[0]+=c*H[t];NG[1]+=a*H[t];id[t].assign((size_t)(c+1)*(a+1)*(n+1),-1);
      for(int x=0;x<=c;x++)for(int y=0;y<=a;y++)for(int q=0;x+y+q<=n;q++){type[J]=t;s0[J]=x;s1[J]=y;i[J]=q;id[t][(x*(a+1)+y)*(n+1)+q]=J;if(cl[n][q]<0){cl[n][q]=NK;ci[NK]=q;cn[NK]=n;NK++;}k[J]=cl[n][q];J++;}}
    for(int j=0;j<J;j++){const int t=type[j],z=J+2;d0[j]=s0[j];d1[j]=s1[j];di[j]=i[j];t0[j]=s0[j]?at(t,s0[j]-1,s1[j],i[j]+1):z;t1[j]=s1[j]?at(t,s0[j],s1[j]-1,i[j]+1):z;tr[j]=i[j]?at(t,s0[j],s1[j],i[j]-1):z;}   // z: a dummy that is never read
  }
};
static const Layout G;
const int D=JMAX+3;                                                   // length of a stored state: J households states, I_0, I_1, dummy
inline int len(){return G.J+3;}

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
inline void initial(v8*y){for(int j=0;j<len();j++)y[j]=set1(0.);const double r=I0/N;                        // I0 infected people chosen at random, at most one per household
  for(int t=0;t<NT;t++){const int c=TC[t],a=TA[t];const double h=G.H[t];y[G.at(t,c,a,0)]=set1(h*(1-r*(c+a)));if(c)y[G.at(t,c-1,a,1)]=set1(h*r*c);y[G.at(t,c,a-1,1)]=set1(h*r*a);y[G.J]+=h*r*c;y[G.J+1]+=h*r*a;}}

inline void susceptible(const v8*__restrict y,v8*S){v8 a=set1(0.),b=set1(0.);for(int j=0;j<G.J;j++){a+=G.d0[j]*y[j];b+=G.d1[j]*y[j];}S[0]=a;S[1]=b;}
struct Haz{v8 h0[KMAX],h1[KMAX],r[NMAX+1];};                          // hazards per susceptible child and adult by class; recovery rate by number infectious
inline void hazards(const v8*__restrict y,const v8 bc,const Theta&q,Haz&h){const v8 a=y[G.J],b=y[G.J+1],l0=bc*(q.B[0][0]*a+q.B[0][1]*b),l1=bc*(q.B[1][0]*a+q.B[1][1]*b);for(int k=0;k<G.NK;k++){h.h0[k]=l0+q.b[k];h.h1[k]=l1+q.b[k];}for(int i=0;i<=NMAX;i++)h.r[i]=q.a*(double)i;}
inline void rhs(const v8*__restrict y,const v8 bc,const Theta&q,v8*__restrict d){
  const int J=G.J;Haz h;hazards(y,bc,q,h);for(int j=0;j<J+3;j++)d[j]=set1(0.);v8 x0=set1(0.),x1=set1(0.);
  for(int j=0;j<J;j++){const v8 u=y[j],a=G.d0[j]*h.h0[G.k[j]]*u,b=G.d1[j]*h.h1[G.k[j]]*u,c=h.r[G.i[j]]*u;d[j]-=a+b+c;d[G.t0[j]]+=a;d[G.t1[j]]+=b;d[G.tr[j]]+=c;x0+=a;x1+=b;}
  d[J]=x0-q.a*y[J];d[J+1]=x1-q.a*y[J+1];
}
inline void step(v8*__restrict y,const v8 bc,const Theta&q,const double h){
  const int J=G.J+2;v8 k[D],u[D],s[D];rhs(y,bc,q,k);for(int j=0;j<J;j++){s[j]=k[j];u[j]=y[j]+.5*h*k[j];}
  rhs(u,bc,q,k);for(int j=0;j<J;j++){s[j]+=2.*k[j];u[j]=y[j]+.5*h*k[j];}
  rhs(u,bc,q,k);for(int j=0;j<J;j++){s[j]+=2.*k[j];u[j]=y[j]+h*k[j];}
  rhs(u,bc,q,k);for(int j=0;j<J;j++)y[j]+=h/6.*(s[j]+k[j]);
}
inline v8 fastest(const Theta&q){v8 m=set1(0.);for(int j=0;j<G.J;j++)m=vmax(m,q.a*G.di[j]+(G.d0[j]+G.d1[j])*q.b[G.k[j]]);return m;}   // largest rate of leaving any household state, community infection excluded
inline int substeps(const v8 fast,const v8 bc,const Theta&q,const v8*y,const int least){                       // steps for one day: every rate times the step length is at most 1 (up to 400 steps)
  const v8 a=y[G.J],b=y[G.J+1],l=vmax(q.B[0][0]*a+q.B[0][1]*b,q.B[1][0]*a+q.B[1][1]*b),m=vmax(fast+9.*bc*l,bc);double r=0;for(int k=0;k<W;k++)if(m[k]>r)r=m[k];return r<=least?least:r<400?(int)std::ceil(r):400;}

struct Bar{v8 a,bc,B[2][2],b[KMAX];void clear(){a=bc=set1(0.);for(auto&r:B)r[0]=r[1]=set1(0.);for(v8&x:b)x=set1(0.);}};   // adjoints
inline void adjoint(const v8*__restrict y,const v8 bc,const Theta&q,const v8*__restrict v,v8*__restrict o,Bar&g){   // o = Jacobian' v, adds parameter adjoints. v[J+2] must be 0
  const int J=G.J;Haz h;hazards(y,bc,q,h);const v8 v0=v[J],v1=v[J+1];v8 t0=set1(0.),t1=set1(0.),ga=set1(0.);
  for(int j=0;j<J;j++){const int k=G.k[j];const v8 w=v[j],u=y[j],a=G.d0[j]*(v[G.t0[j]]-w+v0),b=G.d1[j]*(v[G.t1[j]]-w+v1),c=G.di[j]*(v[G.tr[j]]-w);o[j]=h.h0[k]*a+h.h1[k]*b+q.a*c;const v8 p=a*u,r=b*u;t0+=p;t1+=r;g.b[k]+=p+r;ga+=c*u;}
  const v8 I[2]={y[J],y[J+1]},t[2]={t0,t1};g.a+=ga-I[0]*v0-I[1]*v1;
  for(int b=0;b<2;b++){o[J+b]=bc*(t0*q.B[0][b]+t1*q.B[1][b])-q.a*v[J+b];for(int a=0;a<2;a++){const v8 x=t[a]*I[b];g.B[a][b]+=x*bc;g.bc+=x*q.B[a][b];}}
}
inline void step_back(const v8*__restrict y,const v8 bc,const Theta&q,const double h,v8*__restrict w,Bar&g){          // w: adjoint after the step -> before the step
  const int J=G.J+2;v8 k1[D],k2[D],k3[D],u2[D],u3[D],u4[D],v[D],o[D],acc[D];v[J]=set1(0.);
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

// Household surveys. type 0: how many children and adults were ever infected (blood test); 1: how many members are infectious now (PCR); 2: both.
struct Survey{int K=0;const int*day=nullptr;const int*type=nullptr;};
inline int category(int kind,int j){return kind==0?G.at(G.type[j],G.s0[j],G.s1[j],0):kind==1?G.at(G.type[j],0,0,G.i[j]):j;}

// log-likelihood without constants. y[0..119]: reports of all ages; y[120..239]: reports in children (used when ages is true, given the total).
inline v8 loglik(const v8*z,const v8*y,const bool ages,const Survey&V,const v8*c,v8*grad,std::vector<v8>&Y){
  const int J=G.J,L=len();Theta q;params(z,q);const v8 fast=fastest(q);int at[T+1];at[0]=0;Y.resize((size_t)(T*SUB+1)*L);initial(Y.data());v8 S0[2],lp=set1(0.),dx[T][2];susceptible(Y.data(),S0);
  for(int t=0;t<T;t++){
    const int m=substeps(fast,q.bc[t],q,&Y[(size_t)at[t]*L],SUB);at[t+1]=at[t]+m;if(Y.size()<(size_t)(at[t+1]+1)*L)Y.resize((size_t)(at[t+1]+1)*L);
    for(int k=0;k<m;k++){v8*a=&Y[(size_t)(at[t]+k)*L],*b=a+L;for(int j=0;j<L;j++)b[j]=a[j];step(b,q.bc[t],q,1./m);}
    v8 S1[2];susceptible(&Y[(size_t)at[t+1]*L],S1);const v8 x0=S0[0]-S1[0],x1=S0[1]-S1[1],raw=RHO*(x0+x1);S0[0]=S1[0];S0[1]=S1[1];const i8 ok=raw>1e-6;const v8 mu=sel(ok,raw,set1(1e-6));
    lp+=y[t]*vlog(mu)-(y[t]+KAPPA)*vlog(mu+KAPPA);dx[t][0]=dx[t][1]=sel(ok,RHO*(y[t]/mu-(y[t]+KAPPA)/(mu+KAPPA)),set1(0.));
    if(ages){const v8 u0=vmax(x0,set1(1e-9)),u1=vmax(x1,set1(1e-9)),k=y[T+t],r=y[t]-k,s=u0+u1;lp+=k*vlog(u0)+r*vlog(u1)-y[t]*vlog(s);dx[t][0]+=sel(x0>1e-9,k/u0-y[t]/s,set1(0.));dx[t][1]+=sel(x1>1e-9,r/u1-y[t]/s,set1(0.));}
  }
  std::vector<v8> bar;if(grad)bar.assign((size_t)V.K*J,set1(0.));
  for(int k=0;k<V.K;k++){const v8*x=&Y[(size_t)at[V.day[k]]*L];v8 Q[JMAX];for(int j=0;j<J;j++)Q[j]=set1(0.);for(int j=0;j<J;j++)Q[category(V.type[k],j)]+=x[j];
    for(int j=0;j<J;j++)if(category(V.type[k],j)==j){const v8 u=vmax(Q[j],set1(1e-12)),n=c[k*J+j];lp+=n*vlog(u/G.H[G.type[j]]);Q[j]=n/u;}
    if(grad)for(int j=0;j<J;j++)bar[k*J+j]=Q[category(V.type[k],j)];}
  if(!grad)return lp;
  v8 w[D];for(v8&x:w)x=set1(0.);Bar g;g.clear();v8 gb[T];
  for(int t=T-1;t>=0;t--){
    for(int k=0;k<V.K;k++)if(V.day[k]==t+1)for(int j=0;j<J;j++)w[j]+=bar[k*J+j];
    for(int j=0;j<J;j++)w[j]-=dx[t][0]*G.d0[j]+dx[t][1]*G.d1[j];                                       // infections of day t = S(t) - S(t+1)
    const int m=at[t+1]-at[t];g.bc=set1(0.);for(int k=m-1;k>=0;k--)step_back(&Y[(size_t)(at[t]+k)*L],q.bc[t],q,1./m,w,g);gb[t]=g.bc;
    for(int j=0;j<J;j++)w[j]+=dx[t][0]*G.d0[j]+dx[t][1]*G.d1[j];
  }
  v8 sum=set1(0.);for(int t=T-1;t>=1;t--){sum+=gb[t]*q.bc[t];grad[t]=.05*sum;}grad[0]=.25*(sum+gb[0]*q.bc[0]);constants_back(q,g,grad+T);return lp;
}
}
