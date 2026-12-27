// ABC-MCMC for the household model: the sampler of abc_mcmc.cpp with the household epidemic as simulator. Eight chains per outbreak.
// Summaries: twelve ten-day totals of reports on their unit-noise scale; with household surveys also three learned statistics, the output of a small
// network that was trained on prior simulations to predict (alpha, SAR, psi) from the surveys next to the observed counts (Fearnhead & Prangle 2012).
// The household likelihood is never evaluated.
//
// Target (Marjoram et al. 2003), state = (z, simulated summary):
//   p_eps(z | y) proportional to N(z;0,I) * P( K accepts S(y_sim) | z ).
// kernel 0  standard: one simulated data set per proposal, accept only if ||S(y_sim)-S(y_obs)|| <= eps.
// kernel 1  factorised: Gaussian kernel per summary, M replicate data sets, likelihood estimate = product over
//           summaries of the average kernel value. Unbiased because reporting noise is independent between days,
//           so the chain is a pseudo-marginal chain with exactly the factorised ABC target.
// proposal 0 random walk   1 pCN (prior-preserving)
//          2 gpCN in the subspace that the summaries inform (Rudolf & Sprungk 2018; Cui, Law & Marzouk 2016): the
//            directions come from regressing simulated ten-day totals on z near the observed data, their mean and covariance
//            are learned in burn-in and then frozen; all other directions move by pCN, which leaves the prior invariant.
//            The reference is a multivariate t (scale redrawn at every step), because the posterior is curved.
// The likelihood is never evaluated. Tuning uses the observed counts and simulations only.
#define SUB 2
#include "household_model.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <sys/stat.h>
using namespace hh;using std::vector;
struct Geo{v8 c;Geo(v8 mu){c=1./vlog(mu/(mu+KAPPA));}                 // negative binomial with kappa=10: sum of ten geometric waiting times
  inline v8 draw(Rng&r)const{v8 y=set1(0.);for(int k=0;k<10;k++){v8 g=vlog(r.uniform())*c;y+=__builtin_convertvector(__builtin_convertvector(g,i8),v8);}return y;}};
struct Design{int K=0,visits=0,H=0,F=0;vector<int> day;vector<double> stat,mean,sd,W1,b1,W2,b2,W3,b3;} DS;   // survey days, households per round, the statistics and the trained network
struct Epidemic{                                                     // expected reports one day at a time; keeps the household states on survey days
  Theta q;v8 y[J],S,fast;vector<v8> at;
  explicit Epidemic(const v8*z):at((size_t)DS.K*J){params(z,q);initial(y);S=total_s(y);fast=fastest(q);}
  inline v8 day(const v8*,int t){const int m=substeps(fast,q.bc[t],total_i(y),SUB);for(int k=0;k<m;k++)step(y,q.bc[t],q,1./m);const v8 S1=total_s(y),d=RHO*(S-S1);S=S1;
    for(int k=0;k<DS.K;k++)if(DS.day[k]==t+1)for(int j=0;j<J;j++)at[(size_t)k*J+j]=y[j];return sel(d>1e-6,d,set1(1e-6));}
};
// one simulated survey (visits households per round, all eight lanes) -> three learned statistics
static void features(const v8*c,const double*context,v8*out){         // c[K*J]: households per state
  const int K=DS.K,F=DS.F,H=DS.H;vector<v8> x(F);int f=0;auto lin=[&](int row,int k){v8 s=set1(0.);const double*w=&DS.stat[(size_t)row*J];for(int j=0;j<J;j++)if(w[j]!=0)s+=w[j]*c[(size_t)k*J+j];return s;};
  for(int k=0;k<K;k++)for(int r=0;r<5;r++)x[f++]=lin(r,k);for(int r=5;r<25;r++){v8 s=set1(0.);for(int k=0;k<K;k++)s+=lin(r,k);x[f++]=s;}
  for(int i=0;i<f;i++)x[i]=vlog(x[i]+.5);for(int i=0;f<F;i++)x[f++]=set1(context[i]);for(int i=0;i<F;i++)x[i]=(x[i]-DS.mean[i])/DS.sd[i];
  vector<v8> h(H),g(H);auto silu=[](v8 u){return u/(1.+vexp(-u));};
  for(int i=0;i<H;i++){v8 s=set1(DS.b1[i]);for(int j=0;j<F;j++)s+=DS.W1[(size_t)i*F+j]*x[j];h[i]=silu(s);}
  for(int i=0;i<H;i++){v8 s=set1(DS.b2[i]);for(int j=0;j<H;j++)s+=DS.W2[(size_t)i*H+j]*h[j];g[i]=silu(s);}
  for(int i=0;i<3;i++){v8 s=set1(DS.b3[i]);for(int j=0;j<H;j++)s+=DS.W3[(size_t)i*H+j]*g[j];out[i]=s;}
}
static void visit(const vector<v8>&at,Rng&r,vector<v8>&c){            // multinomial sample by merging sorted uniforms with the cumulative shares
  const int V=DS.visits;for(int k=0;k<DS.K;k++){vector<v8> e(V+1);v8 tot=set1(0.);for(int i=0;i<=V;i++){tot-=vlog(r.uniform());e[i]=tot;}
    const v8*y=&at[(size_t)k*J];v8 sum=set1(0.);for(int j=0;j<J;j++)sum+=vmax(y[j],set1(0.));
    for(int l=0;l<W;l++){double cum=0;int i=0;for(int j=0;j<J;j++){cum+=std::max(y[j][l],0.)/sum[l]*tot[l];int n=0;if(j==J-1){n=V-i;i=V;}else while(i<V&&e[i][l]<cum){i++;n++;}c[(size_t)k*J+j][l]=n;}}}
}
typedef std::chrono::steady_clock Clock;
static double since(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
static double cpu(){rusage r;getrusage(RUSAGE_SELF,&r);return r.ru_utime.tv_sec+r.ru_stime.tv_sec+1e-6*(r.ru_utime.tv_usec+r.ru_stime.tv_usec);}

struct Summary{                                                      // totals over L days on the unit-noise scale, then the learned statistics
  int L,n,m;double w[3]={1,1,1};vector<int> t0,t1;vector<double> a,c;
  explicit Summary(int L_):L(L_),n(0){for(int t=0;t<T;t+=L){int e=std::min(T,t+L);double k=KAPPA*(e-t);t0.push_back(t);t1.push_back(e);a.push_back(2*std::sqrt(k-.5));c.push_back(1./(k-.75));n++;}m=n;if(DS.K)n+=3;}
  inline v8 scale(int b,v8 s)const{return a[b]*vasinh(vsqrt((s+.375)*c[b]));}
  void observe(const double*y,double*s)const{for(int b=0;b<m;b++){double q=0;for(int t=t0[b];t<t1[b];t++)q+=y[t];s[b]=scale(b,set1(q))[0];}
    if(DS.K){vector<v8> c((size_t)DS.K*J);for(size_t i=0;i<c.size();i++)c[i]=set1(y[T+i]);v8 o[3];features(c.data(),y+T+DS.K*J,o);for(int i=0;i<3;i++)s[m+i]=o[i][0];}}
  void survey(const Epidemic&e,const double*context,Rng&r,v8*o)const{thread_local vector<v8> c;c.resize((size_t)DS.K*J);visit(e.at,r,c);features(c.data(),context,o);}
};
#define SIR Epidemic
#define GEO Geo

struct Config{int L=10,kernel=0,M=1,proposal=2;double h=1.,delta=0,rest=0;long burn=100000,iters=400000;int keep=500;uint64_t seed=1;int bank=1<<17;};
struct Bank{int n=0;vector<float> z,s;};                             // prior simulations shared by all outbreaks (starting values, proposal directions)

static bool cholesky(const vector<double>&C,int n,vector<double>&L){
  L.assign(n*n,0.);for(int j=0;j<n;j++){double d=C[j*n+j];for(int k=0;k<j;k++)d-=L[j*n+k]*L[j*n+k];if(!(d>1e-12))return false;d=std::sqrt(d);L[j*n+j]=d;
    for(int i=j+1;i<n;i++){double q=C[i*n+j];for(int k=0;k<j;k++)q-=L[i*n+k]*L[j*n+k];L[i*n+j]=q/d;}}return true;
}

struct Sampler{
  const Config&g;const Summary&S;const double*obs;Rng rng;Rng pick;
  v8 z[P],zn[P],x[T],xn[T],d2,logk,sd[T],sdn[T];const double*context=nullptr;
  int R=0,NU=4;vector<double> U,m,C,Lc;                              // orthonormal U (P x R); reference t_NU(m,C) for w = U'z, C = Lc Lc'
  double eps2=0,h=0;vector<double> delta,rest,prob;vector<long> tried,taken;
  long sims=0,days=0,calls=0,proposals=0;                              // days, calls: simulated days and simulator calls (8 lanes each)
  Sampler(const Config&g_,const Summary&S_,const double*o,uint64_t stream):g(g_),S(S_),obs(o),rng(g_.seed,2*stream+10),pick(g_.seed,2*stream+11){
    if(g.proposal==2)for(double d:{.1,.2,.35,.55,.8,1.}){delta.push_back(d);rest.push_back(d);if(d<1){delta.push_back(d);rest.push_back(1.);}}   // informed step, step elsewhere
    else delta=rest=vector<double>{.0025,.005,.01,.02,.04,.08,.16};
    if(g.delta>0){delta={g.delta};rest={g.rest>0?g.rest:g.delta};}       // fixed step size, for experiments only
    prob.assign(delta.size(),1./delta.size());tried.assign(delta.size(),0);taken=tried;
  }
  void whiten(){for(int i=0;i<R;i++){v8 q=set1(-m[i]);for(int j=0;j<P;j++)q+=U[j*R+i]*z[j];for(int k=0;k<i;k++)q-=Lc[i*R+k]*x[k];x[i]=q/Lc[i*R+i];}}
  // Kernel 0: squared distance, stopping as soon as every chain is beyond its limit (same decision as finishing).
  v8 distance2(const v8*x,v8 lim2,i8 alive){
    SIR e(x);v8 q=set1(0.);calls++;
    for(int b=0;b<S.m;b++){v8 s=set1(0.);for(int t=S.t0[b];t<S.t1[b];t++)s+=GEO(e.day(x,t)).draw(rng);
      days+=S.t1[b]-S.t0[b];
      sdn[b]=S.scale(b,s)-obs[b];
      q+=sdn[b]*sdn[b];alive&=(q<=lim2);bool any=false;for(int l=0;l<W;l++)any|=alive[l]!=0;if(!any)return set1(1e300);}
    if(DS.K){v8 o[3];S.survey(e,context,rng,o);for(int i=0;i<3;i++){sdn[S.m+i]=(o[i]-obs[S.m+i])*S.w[i];q+=sdn[S.m+i]*sdn[S.m+i];}}
    return q;
  }
  // Kernel 1: log of the unbiased estimate; every factor is <= 1, so a chain can be rejected before the last summary.
  v8 logkernel(const v8*x,v8 floor_){
    SIR e(x);v8 q=set1(0.);vector<v8> s(g.M);const double w=-.5/(h*h);calls++;
    for(int b=0;b<S.m;b++){std::fill(s.begin(),s.end(),set1(0.));for(int t=S.t0[b];t<S.t1[b];t++){GEO y(e.day(x,t));for(int k=0;k<g.M;k++)s[k]+=y.draw(rng);}
      days+=S.t1[b]-S.t0[b];v8 a=set1(0.),mean=set1(0.);
      for(int k=0;k<g.M;k++){
        v8 u=S.scale(b,s[k])-obs[b];
        mean+=u;a+=vexp(w*u*u);}
      sdn[b]=mean/(double)g.M;a=vmax(a/(double)g.M,set1(1e-300));q+=vlog(a);
      i8 alive=q>=floor_;bool any=false;for(int l=0;l<W;l++)any|=alive[l]!=0;if(!any)return set1(-1e300);}
    if(DS.K){v8 a=set1(0.),mean[3]={set1(0.),set1(0.),set1(0.)};for(int k=0;k<g.M;k++){v8 o[3],d=set1(0.);S.survey(e,context,rng,o);for(int i=0;i<3;i++){const v8 u=(o[i]-obs[S.m+i])*S.w[i];mean[i]+=u;d+=u*u;}a+=vexp(w*d);}   // surveys are independent of the reports given the epidemic: one more factor
      for(int i=0;i<3;i++)sdn[S.m+i]=mean[i]/(double)g.M;q+=vlog(vmax(a/(double)g.M,set1(1e-300)));}
    return q;
  }
  void step(bool burn){
    double u=pick.uniform()[0];size_t k=0;while(k+1<delta.size()&&u>prob[k]){u-=prob[k];k++;}
    const double d=delta[k],r=std::sqrt(std::max(0.,1-d*d));v8 lr=set1(0.);
    if(g.proposal==0)for(int j=0;j<P;j++){zn[j]=z[j]+d*rng.normal();lr+=z[j]*z[j]-zn[j]*zn[j];}
    else if(g.proposal==1)for(int j=0;j<P;j++)zn[j]=r*z[j]+d*rng.normal();
    else{const double e=rest[k],q=std::sqrt(std::max(0.,1-e*e));v8 xi[P],a[T];
      for(int j=0;j<P;j++)xi[j]=rng.normal();
      v8 n0=set1(NU),n1=set1(NU),ga=set1(0.);for(int i=0;i<R;i++)n0+=x[i]*x[i];
      for(int i=0;i<(NU+R)/2;i++)ga-=vlog(rng.uniform());const v8 sc=d*vsqrt(n0/(2.*ga));                     // Gamma((nu+R)/2) with integer shape
      for(int i=0;i<R;i++){v8 u=set1(0.);for(int j=0;j<P;j++)u+=U[j*R+i]*xi[j];xn[i]=r*x[i]+sc*u;n1+=xn[i]*xn[i];a[i]=-e*u;}      // u = U'xi drives the informed part
      for(int i=0;i<R;i++){v8 w=set1((1-q)*m[i]),wo=set1(m[i]),wn=set1(m[i]);for(int c=0;c<=i;c++){wo+=Lc[i*R+c]*x[c];wn+=Lc[i*R+c]*xn[c];}
        w=wn-q*wo;a[i]+=w;lr+=wo*wo-wn*wn;}
      lr+=(NU+R)*vlog(n1/n0);
      for(int j=0;j<P;j++){v8 w=q*z[j]+e*xi[j];for(int i=0;i<R;i++)w+=U[j*R+i]*a[i];zn[j]=w;}}
    lr*=.5;const v8 lu=vlog(rng.uniform());i8 ok;v8 q;proposals+=W;tried[k]+=W;
    if(g.kernel==0){ok=lu<=lr;int n=0;for(int l=0;l<W;l++)n+=ok[l]!=0;if(!n)return;sims+=n;
      v8 lim=set1(eps2);if(burn)lim=vmax(lim,d2);                    // while annealing a chain may stay as far out as it is
      q=distance2(zn,lim,ok);ok&=(q<=lim);}
    else{sims+=W*(long)g.M;const v8 floor_=lu-lr+logk;q=logkernel(zn,floor_);ok=q>=floor_;}
    int n=0;for(int l=0;l<W;l++)n+=ok[l]!=0;if(!n)return;taken[k]+=n;
    for(int j=0;j<P;j++)z[j]=sel(ok,zn[j],z[j]);
    if(g.proposal==2)for(int i=0;i<R;i++)x[i]=sel(ok,xn[i],x[i]);
    for(int b=0;b<S.n;b++)sd[b]=sel(ok,sdn[b],sd[b]);
    if(g.kernel==0)d2=sel(ok,q,d2);else logk=sel(ok,q,logk);
  }
  void tune(){                                                       // step sizes by expected squared jump
    vector<double> e(delta.size());double top=0,sum=0;
    for(size_t k=0;k<delta.size();k++){double a=(taken[k]+.1)/(tried[k]+20.);auto jump=[&](double q){return g.proposal==0?q*q:2*(1-std::sqrt(std::max(0.,1-q*q)));};e[k]=a*std::sqrt(jump(delta[k])*jump(rest[k]));top=std::max(top,e[k]);}
    for(size_t k=0;k<delta.size();k++){prob[k]=e[k]>=.3*top?e[k]:.02*top;sum+=prob[k];}
    for(size_t k=0;k<delta.size();k++){bool local=g.proposal==2&&delta[k]==rest[k]&&delta[k]<.4;prob[k]=(g.proposal==2?.79:1.)*prob[k]/sum+(local?.07:0.);}   // always keep local moves
  }
};

static void prior_bank(const Config&g,const Summary&S,Bank&B,const double*context){
  B.n=g.bank;B.z.resize((size_t)B.n*P);B.s.resize((size_t)B.n*S.n);Rng r(g.seed^0xBA4CULL,1);v8 x[P];
  for(int q=0;q<B.n;q+=W){for(int j=0;j<P;j++){x[j]=r.normal();for(int l=0;l<W;l++)B.z[(size_t)(q+l)*P+j]=x[j][l];}
    SIR e(x);for(int b=0;b<S.m;b++){v8 s=set1(0.);for(int t=S.t0[b];t<S.t1[b];t++)s+=GEO(e.day(x,t)).draw(r);
      s=S.scale(b,s);
      for(int l=0;l<W;l++)B.s[(size_t)(q+l)*S.n+b]=s[l];}
    if(DS.K){v8 o[3];S.survey(e,context,r,o);for(int i=0;i<3;i++)for(int l=0;l<W;l++)B.s[(size_t)(q+l)*S.n+S.m+i]=o[i][l]*S.w[i];}}
}
// Local linear regression of z on the summaries among the nearest prior simulations: starting mean and covariance.
static void regress(const Bank&B,const double*obs,int d,int near,vector<double>&m,vector<double>&C,double&dist){
  vector<std::pair<float,int>> o(B.n);for(int i=0;i<B.n;i++){double q=0;for(int b=0;b<d;b++){double u=B.s[(size_t)i*d+b]-obs[b];q+=u*u;}o[i]={(float)q,i};}
  std::nth_element(o.begin(),o.begin()+near,o.end());dist=std::sqrt(o[near].first);const int q=d+1;
  vector<double> A(q*q,0.),R(q*P,0.),x(q);for(int k=0;k<near;k++){int i=o[k].second;x[0]=1;for(int b=0;b<d;b++)x[b+1]=B.s[(size_t)i*d+b]-obs[b];
    for(int a=0;a<q;a++){for(int b=0;b<q;b++)A[a*q+b]+=x[a]*x[b];for(int j=0;j<P;j++)R[a*P+j]+=x[a]*B.z[(size_t)i*P+j];}}
  for(int a=0;a<q;a++)A[a*q+a]+=(a?1e-3:1e-9)*near;vector<double> L;if(!cholesky(A,q,L)){fprintf(stderr,"regression failed\n");exit(1);}
  for(int j=0;j<P;j++){for(int a=0;a<q;a++){double u=R[a*P+j];for(int k=0;k<a;k++)u-=L[a*q+k]*R[k*P+j];R[a*P+j]=u/L[a*q+a];}
    for(int a=q-1;a>=0;a--){double u=R[a*P+j];for(int k=a+1;k<q;k++)u-=L[k*q+a]*R[k*P+j];R[a*P+j]=u/L[a*q+a];}}
  m.assign(R.begin(),R.begin()+P);C.assign(P*P,0.);vector<double> e(P);
  for(int k=0;k<near;k++){int i=o[k].second;for(int j=0;j<P;j++){double u=B.z[(size_t)i*P+j]-R[j];for(int b=0;b<d;b++)u-=(B.s[(size_t)i*d+b]-obs[b])*R[(b+1)*P+j];e[j]=u;}
    for(int a=0;a<P;a++)for(int b=0;b<=a;b++)C[a*P+b]+=e[a]*e[b];}
  for(int a=0;a<P;a++)for(int b=0;b<=a;b++){double u=.97*C[a*P+b]/(near-q)+(a==b?.03:0.);C[a*P+b]=C[b*P+a]=u;}
}

// Repeated simulation and linear regression s = c + J z + noise around the current Gaussian guess N(m,C), followed by the
// linear-Gaussian update. Gives the directions of z that move the summaries, and a starting mean and covariance.
static long linearise(Rng&r,Summary&S,const double*obs,const double*context,double h2,vector<double>&m,vector<double>&C,vector<double>&U,int&R){
  const int d=S.n,q=P+1;long sims=0;vector<double> L,J(d*P),bias(d);
  for(int it=0;it<7;it++){
    const int N=it<4?4096:16384;if(!cholesky(C,P,L))return -1;
    vector<double> A(q*q,0.),B(q*d,0.),Q(d*d,0.);vector<v8> X(N/W*P),Y(N/W*d);
    for(int k=0;k<N/W;k++){v8*x=&X[(size_t)k*P],z[P];for(int j=0;j<P;j++){x[j]=r.normal();z[j]=set1(m[j]);}
      for(int c=0;c<P;c++)for(int i=c;i<P;i++)z[i]+=L[i*P+c]*x[c];
      SIR e(z);for(int b=0;b<S.m;b++){v8 s=set1(0.);for(int t=S.t0[b];t<S.t1[b];t++)s+=GEO(e.day(z,t)).draw(r);
        s=S.scale(b,s);
        Y[(size_t)k*d+b]=s-obs[b];}
      if(DS.K){v8 o[3];S.survey(e,context,r,o);for(int i=0;i<3;i++)Y[(size_t)k*d+S.m+i]=(o[i]-obs[S.m+i])*S.w[i];}
      for(int i=0;i<q;i++){v8 a=i?x[i-1]:set1(1.);for(int j=0;j<=i;j++){v8 u=j?a*x[j-1]:a;double w=0;for(int l=0;l<W;l++)w+=u[l];A[i*q+j]+=w;}
        for(int b=0;b<d;b++){v8 u=a*Y[(size_t)k*d+b];double w=0;for(int l=0;l<W;l++)w+=u[l];B[i*d+b]+=w;}}}
    sims+=N;for(int i=0;i<q;i++){A[i*q+i]+=1e-6*N;for(int j=0;j<i;j++)A[j*q+i]=A[i*q+j];}vector<double> F;if(!cholesky(A,q,F))return -1;
    for(int b=0;b<d;b++){for(int i=0;i<q;i++){double u=B[i*d+b];for(int k=0;k<i;k++)u-=F[i*q+k]*B[k*d+b];B[i*d+b]=u/F[i*q+i];}
      for(int i=q-1;i>=0;i--){double u=B[i*d+b];for(int k=i+1;k<q;k++)u-=F[k*q+i]*B[k*d+b];B[i*d+b]=u/F[i*q+i];}}      // B: intercept, then J L
    for(int k=0;k<N/W;k++){v8 e[T];for(int b=0;b<d;b++){e[b]=Y[(size_t)k*d+b]-B[b];for(int j=0;j<P;j++)e[b]-=B[(j+1)*d+b]*X[(size_t)k*P+j];}
      for(int b=0;b<d;b++)for(int c=0;c<=b;c++){v8 u=e[b]*e[c];double w=0;for(int l=0;l<W;l++)w+=u[l];Q[b*d+c]+=w;}}
    if(DS.K&&it<6){double f[3];for(int i=0;i<3;i++){const int b=S.m+i;f[i]=1/std::sqrt(std::max(1e-6,Q[b*d+b]/(N-q)));S.w[i]*=f[i];}            // learned statistics: put their noise on the unit scale, using simulations near the current guess
      for(int i=0;i<3;i++){const int b=S.m+i;for(int c=0;c<=b;c++)Q[b*d+c]*=f[i];for(int c=b;c<d;c++)Q[c*d+b]*=f[i];for(int j=0;j<=P;j++)B[j*d+b]*=f[i];}}
    for(int b=0;b<d;b++)for(int c=0;c<=b;c++){Q[b*d+c]=Q[b*d+c]/(N-q)+(b==c?h2+1e-3:0.);Q[c*d+b]=Q[b*d+c];}
    for(int b=0;b<d;b++)for(int j=P-1;j>=0;j--){double u=B[(j+1)*d+b];for(int k=j+1;k<P;k++)u-=J[b*P+k]*L[k*P+j];J[b*P+j]=u/L[j*P+j];}   // J = (J L) L^-1
    vector<double> G;if(!cholesky(Q,d,G))return -1;vector<double> K=J,w(d);for(int b=0;b<d;b++){w[b]=-B[b];for(int j=0;j<P;j++)w[b]+=J[b*P+j]*m[j];}   // noise-whitened J and target
    for(int b=0;b<d;b++){for(int k=0;k<b;k++){for(int j=0;j<P;j++)K[b*P+j]-=G[b*d+k]*K[k*P+j];w[b]-=G[b*d+k]*w[k];}for(int j=0;j<P;j++)K[b*P+j]/=G[b*d+b];w[b]/=G[b*d+b];}
    vector<double> E(d*d);for(int b=0;b<d;b++)for(int c=0;c<d;c++){double u=b==c;for(int j=0;j<P;j++)u+=K[b*P+j]*K[c*P+j];E[b*d+c]=u;}           // C = I - K'(I+KK')^-1 K
    vector<double> H;if(!cholesky(E,d,H))return -1;vector<double> V=K;for(int b=0;b<d;b++){for(int k=0;k<b;k++){for(int j=0;j<P;j++)V[b*P+j]-=H[b*d+k]*V[k*P+j];w[b]-=H[b*d+k]*w[k];}for(int j=0;j<P;j++)V[b*P+j]/=H[b*d+b];w[b]/=H[b*d+b];}
    for(int i=0;i<P;i++){m[i]=0;for(int b=0;b<d;b++)m[i]+=V[b*P+i]*w[b];for(int j=0;j<=i;j++){double u=i==j;for(int b=0;b<d;b++)u-=V[b*P+i]*V[b*P+j];C[i*P+j]=C[j*P+i]=u;}}
    if(it==6){vector<vector<double>> u;for(int b=0;b<d;b++){vector<double> x(K.begin()+(size_t)b*P,K.begin()+(size_t)(b+1)*P);             // orthonormal basis of the rows of J
        for(int rep=0;rep<2;rep++)for(auto&e:u){double a=0;for(int j=0;j<P;j++)a+=e[j]*x[j];for(int j=0;j<P;j++)x[j]-=a*e[j];}
        double nn=0;for(double e:x)nn+=e*e;if(nn>1e-4){for(double&e:x)e/=std::sqrt(nn);u.push_back(x);}}
      R=u.size();U.assign(P*R,0.);for(int i=0;i<R;i++)for(int j=0;j<P;j++)U[j*R+i]=u[i][j];}
  }
  return sims;
}

int main(int c,char**a){
  if(c<6){fprintf(stderr,"abc_mcmc in.bin outdir first stride last [key=value ...]\n");return 1;}
  Config g;for(int i=6;i<c;i++){std::string s=a[i];size_t e=s.find('=');std::string k=s.substr(0,e);double x=atof(s.c_str()+e+1);
    if(k=="L")g.L=x;else if(k=="kernel")g.kernel=x;else if(k=="h")g.h=x;else if(k=="M")g.M=x;else if(k=="proposal")g.proposal=x;else if(k=="burn")g.burn=x;else if(k=="iters")g.iters=x;else if(k=="keep")g.keep=x;else if(k=="seed")g.seed=x;else if(k=="bank")g.bank=x;else if(k=="delta")g.delta=x;else if(k=="rest")g.rest=x;else{fprintf(stderr,"unknown option %s\n",k.c_str());return 1;}}
  const std::string out=a[2];FILE*f=fopen(a[1],"rb");int32_t hd[5];if(!f||fread(hd,4,5,f)!=5){fprintf(stderr,"cannot read input\n");return 1;}
  const int n=hd[0];DS.K=hd[1];DS.visits=hd[2];DS.H=hd[3];DS.F=hd[4];const int CX=DS.K?DS.F-5*DS.K-20:0;const size_t REC=T+(size_t)DS.K*J+CX;
  if(DS.K){DS.day.resize(DS.K);if(fread(DS.day.data(),4,DS.K,f)!=(size_t)DS.K)return 1;auto rd=[&](vector<double>&v,size_t k){v.resize(k);if(fread(v.data(),8,k,f)!=k)exit(1);};const size_t F=DS.F,H=DS.H;
    rd(DS.stat,25*J);rd(DS.mean,F);rd(DS.sd,F);rd(DS.W1,H*F);rd(DS.b1,H);rd(DS.W2,H*H);rd(DS.b2,H);rd(DS.W3,3*H);rd(DS.b3,3);}
  vector<double> Y((size_t)n*REC);if(fread(Y.data(),8,Y.size(),f)!=Y.size())return 1;fclose(f);const int LB=10;
  Summary S(g.L),SB(LB);Bank B;double bank_seconds=0;const int first=atoi(a[3]),stride=atoi(a[4]),last=std::min(atoi(a[5]),n);
  for(int q=first;q<last;q+=stride){
    char name[64];snprintf(name,64,"/%04d",q);struct stat st;if(!stat((out+name+".json").c_str(),&st))continue;   // finished earlier: resume after it
    const double*rec=&Y[(size_t)q*REC],*context=rec+T+DS.K*J;SB=Summary(LB);S=Summary(g.L);
    if(!B.n||DS.K){auto t=Clock::now();prior_bank(g,SB,B,context);bank_seconds=since(t);}
    auto t0=Clock::now();double c0=cpu();vector<double> obs(S.n),ob(SB.n);
    S.observe(rec,obs.data());SB.observe(rec,ob.data());
    Sampler s(g,S,obs.data(),q);s.context=context;double near;vector<double> m0,C0,L0,mr,Cr;regress(B,ob.data(),SB.n,2000,m0,C0,near);
    long start_sims=linearise(s.rng,SB,ob.data(),context,g.h*g.h,m0,C0,s.U,s.R);for(int i=0;i<3;i++)S.w[i]=SB.w[i];if(start_sims<0||!cholesky(C0,P,L0)){fprintf(stderr,"case %d: starting regression failed\n",q);return 1;}
    if(g.proposal!=2)s.R=0;else{const int R=s.R;mr.assign(R,0.);Cr.assign(R*R,0.);
      for(int i=0;i<R;i++){for(int j=0;j<P;j++)mr[i]+=s.U[j*R+i]*m0[j];for(int k=0;k<=i;k++){double e=0;for(int j=0;j<P;j++)for(int l=0;l<P;l++)e+=s.U[j*R+i]*C0[j*P+l]*s.U[l*R+k];Cr[i*R+k]=Cr[k*R+i]=e;}}
      s.NU=R%2?5:4;s.m=mr;s.C=Cr;if(!cholesky(Cr,R,s.Lc)){fprintf(stderr,"case %d: reference covariance failed\n",q);return 1;}}
    v8 e[P];for(int j=0;j<P;j++){e[j]=1.5*s.rng.normal();s.z[j]=set1(m0[j]);}for(int k=0;k<P;k++)for(int i=k;i<P;i++)s.z[i]+=L0[i*P+k]*e[k];   // over-dispersed starts
    const double target=g.h*std::sqrt(S.n+2.);                       // uniform ball of this radius has variance h^2 per axis
    const i8 all={-1,-1,-1,-1,-1,-1,-1,-1};
    if(g.kernel==0){s.d2=s.distance2(s.z,set1(1e299),all);for(int b=0;b<S.n;b++)s.sd[b]=s.sdn[b];double w=0;for(int l=0;l<W;l++)w=std::max(w,(double)s.d2[l]);s.eps2=std::max(w,target*target);}
    else{s.h=std::max(g.h,4.);s.logk=s.logkernel(s.z,set1(-1e299));for(int b=0;b<S.n;b++)s.sd[b]=s.sdn[b];}
    if(g.proposal==2)s.whiten();
    // burn-in: 25 stages, tolerance shrinks to its target, then the proposal is learned at the target and frozen
    const int ST=25;const long K=std::max(1L,g.burn/ST);const int every=std::max(1L,K/400);double wn=0,wa=0;const int R=s.R;vector<double> A1(R,0.),A2(R*R,0.);int reached=-1;vector<float> dist;
    for(int k=0;k<ST;k++){
      vector<double> b1(R,0.),b2(R*R,0.);double bn=0;long acc0=0;for(long x:s.taken)acc0+=x;dist.clear();
      for(long i=0;i<K;i++){s.step(true);if(i%every==0){if(g.kernel==0)for(int l=0;l<W;l++)dist.push_back(s.d2[l]);
        if(g.proposal==2)for(int l=0;l<W;l++){double x[T];for(int i=0;i<R;i++){x[i]=-mr[i];for(int j=0;j<P;j++)x[i]+=s.U[j*R+i]*s.z[j][l];}bn++;for(int i1=0;i1<R;i1++){b1[i1]+=x[i1];for(int i2=0;i2<=i1;i2++)b2[i1*R+i2]+=x[i1]*x[i2];}}}}
      long acc=-acc0;for(long x:s.taken)acc+=x;
      bool at=g.kernel==0?s.eps2<=target*target*(1+1e-12):s.h<=g.h*(1+1e-12);if(at&&reached<0)reached=k;
      if(g.proposal==2&&k<ST-3){                                     // learn the reference; frozen for the last 3 stages
        const double keep=at?.8:.3;wn=keep*wn+bn;wa=keep*wa+acc;for(int j=0;j<R;j++)A1[j]=keep*A1[j]+b1[j];for(size_t j=0;j<A2.size();j++)A2[j]=keep*A2[j]+b2[j];
        const double w=wa/(wa+100.);vector<double> mn(R),Cn(R*R);for(int j=0;j<R;j++)mn[j]=mr[j]+A1[j]/wn;
        for(int i1=0;i1<R;i1++)for(int i2=0;i2<=i1;i2++){double u=A2[i1*R+i2]/wn-(A1[i1]/wn)*(A1[i2]/wn);Cn[i1*R+i2]=Cn[i2*R+i1]=w*u+(1-w)*Cr[i1*R+i2]+(i1==i2?1e-6:0.);}
        vector<double> Ln;if(cholesky(Cn,R,Ln)){for(int j=0;j<R;j++)s.m[j]=w*mn[j]+(1-w)*mr[j];s.C=Cn;s.Lc=Ln;s.whiten();}
      }
      if(k>=ST-8||k%3==2||k<3){s.tune();if(k<ST-1&&k!=ST-4){for(size_t j=0;j<s.tried.size();j++){s.tried[j]=(long)(.3*s.tried[j]);s.taken[j]=(long)(.3*s.taken[j]);}}}
      if(g.kernel==0&&!at){std::nth_element(dist.begin(),dist.begin()+dist.size()/4,dist.end());s.eps2=std::max(target*target,std::min(s.eps2*.98,(double)dist[dist.size()/4]));}
      if(g.kernel==1&&!at){s.h=std::max(g.h,s.h*.75);s.logk=s.logkernel(s.z,set1(-1e299));}
    }
    const double burn_seconds=since(t0);bool inside=true;if(g.kernel==0)for(int l=0;l<W;l++)inside&=s.d2[l]<=target*target*(1+1e-12);else inside=s.h<=g.h*(1+1e-12);
    const long burn_sims=s.sims;s.sims=s.proposals=0;std::fill(s.tried.begin(),s.tried.end(),0);std::fill(s.taken.begin(),s.taken.end(),0);
    const int cols=P+1+S.n;vector<float> keep((size_t)W*g.keep*cols);const long thin=std::max(1L,g.iters/g.keep);auto t1=Clock::now();
    for(int k=0;k<g.keep;k++){for(long i=0;i<thin;i++)s.step(false);
      for(int l=0;l<W;l++){float*r=&keep[((size_t)l*g.keep+k)*cols];for(int j=0;j<P;j++)r[j]=s.z[j][l];r[P]=g.kernel==0?std::sqrt(s.d2[l]):s.logk[l];for(int b=0;b<S.n;b++)r[P+1+b]=s.sd[b][l];}}
    const double run_seconds=since(t1);long tk=0;for(long x:s.taken)tk+=x;rusage ru;getrusage(RUSAGE_SELF,&ru);
    std::string tmp=out+name+".tmp";f=fopen(tmp.c_str(),"wb");if(!f||fwrite(keep.data(),4,keep.size(),f)!=keep.size()){fprintf(stderr,"write failed\n");return 1;}fclose(f);rename(tmp.c_str(),(out+name+".bin").c_str());
    f=fopen(tmp.c_str(),"w");fprintf(f,"{\"case\":%d,\"chains\":%d,\"keep\":%d,\"columns\":%d,\"summary_dim\":%d,\"tolerance\":%.6g,\"tolerance_reached_stage\":%d,\"inside\":%s,\"iterations_per_chain\":%ld,\"burn_per_chain\":%ld,\"acceptance\":%.6g,"
      "\"simulations\":%ld,\"burn_simulations\":%ld,\"start_simulations\":%ld,\"informed_dim\":%d,\"mean_days_per_call\":%.4g,\"burn_seconds\":%.4g,\"run_seconds\":%.4g,\"cpu_seconds\":%.4g,\"bank_seconds\":%.4g,\"bank_distance\":%.4g,\"peak_memory_mb\":%.1f,\"step_probabilities\":[",
      q,W,g.keep,cols,S.n,g.kernel==0?target:g.h,reached,inside?"true":"false",thin*g.keep,K*ST,(double)tk/s.proposals,s.sims,burn_sims,start_sims,s.R,(double)s.days/s.calls,burn_seconds,run_seconds,cpu()-c0,bank_seconds,near,ru.ru_maxrss/1024.);
    for(size_t k=0;k<s.prob.size();k++)fprintf(f,"%s[%.4g,%.4g,%.4g,%.4g]",k?",":"",s.delta[k],s.rest[k],s.prob[k],s.tried[k]?(double)s.taken[k]/s.tried[k]:0.);fprintf(f,"]}\n");fclose(f);rename(tmp.c_str(),(out+name+".json").c_str());
  }
}
