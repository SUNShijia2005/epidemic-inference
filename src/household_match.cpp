// "Same epidemic, other constants": given a reference epidemic (path of beta_c and constants), find for other values of alpha, SAR and psi
// the path of beta_c(t) that keeps the total infection rate at the start of every day unchanged. Counts alone cannot tell these epidemics apart.
// Both maps have exact reverse-mode derivatives, so a network can be trained through them.
#include "household_model.hpp"
#include <algorithm>
using namespace hh;
static const double LOW=.005,SOFT=.02;                                // beta_c cannot go below LOW: reached smoothly when household transmission alone would exceed the target
template<class F> static void lanes(int n,F f){
  #pragma omp parallel for schedule(dynamic,1)
  for(int a=0;a<n;a+=W)f(a,std::min(W,n-a));
}
static void load(const double*x,int a,int m,int d,v8*o){for(int j=0;j<d;j++)for(int l=0;l<W;l++)o[j][l]=x[(size_t)(a+std::min(l,m-1))*d+j];}
static void save(const v8*x,int a,int m,int d,double*o){for(int j=0;j<d;j++)for(int l=0;l<m;l++)o[(size_t)(a+l)*d+j]=x[j][l];}
static inline v8 household(const v8*y,const Theta&q){v8 h=set1(0.);for(int p=0;p<NT;p++)h+=G.si[p]*q.b[p]*y[G.fi[p]];return h;}
static void constants_back(const Theta&q,const Bar&g,v8*o){v8 gh=set1(0.),gp=set1(0.);for(int p=0;p<NT;p++){const v8 e=g.b[p]*q.b[p];gh+=e;if(G.ni[p]>1)gp-=e*std::log(G.ni[p]-1.);}o[0]=.2*(g.a*q.a+gh);o[1]=.6*gh;o[2]=.4*gp;}
static void clear(Bar&g){g.a=set1(0.);g.bc=set1(0.);for(int p=0;p<NT;p++)g.b[p]=set1(0.);}

// target=true: given z[120..122] and F[120], beta_c is computed; false: given the full z, F is computed
struct Run{Theta q;std::vector<v8> Y;int at[T+1];v8 F[T],x[T];};
static void forward(Run&R,bool target){
  Theta&q=R.q;const v8 fast=fastest(q);R.at[0]=0;R.Y.resize((size_t)(T*SUB+1)*J);initial(R.Y.data());
  for(int t=0;t<T;t++){
    const v8*s=&R.Y[(size_t)R.at[t]*J];const v8 S=total_s(s),I=total_i(s),h=household(s,q),c=I*S*(1./N);
    if(target){R.x[t]=(R.F[t]-h)/c;const v8 u=(R.x[t]-LOW)/SOFT;q.bc[t]=LOW+SOFT*(sel(u>30.,u,vlog(1.+vexp(sel(u>30.,set1(0.),u)))));}else R.F[t]=q.bc[t]*c+h;
    const int m=substeps(fast,q.bc[t],I,SUB);R.at[t+1]=R.at[t]+m;if(R.Y.size()<(size_t)(R.at[t+1]+1)*J)R.Y.resize((size_t)(R.at[t+1]+1)*J);
    for(int k=0;k<m;k++){v8*a=&R.Y[(size_t)(R.at[t]+k)*J],*b=a+J;for(int j=0;j<J;j++)b[j]=a[j];step(b,q.bc[t],q,1./m);}
  }
}
extern "C"{
void hh_reference(int n,const double*z,double*F){lanes(n,[&](int a,int m){thread_local Run R;v8 u[P];load(z,a,m,P,u);params(u,R.q);forward(R,false);save(R.F,a,m,T,F);});}
void hh_reference_back(int n,const double*z,const double*cF,double*gz){lanes(n,[&](int a,int m){
  thread_local Run R;v8 u[P],c[T],o[P],gb[T],w[J];load(z,a,m,P,u);load(cF,a,m,T,c);params(u,R.q);const Theta&q=R.q;forward(R,false);Bar g;clear(g);for(int j=0;j<J;j++)w[j]=set1(0.);
  for(int t=T-1;t>=0;t--){const int M=R.at[t+1]-R.at[t];g.bc=set1(0.);for(int k=M-1;k>=0;k--)step_back(&R.Y[(size_t)(R.at[t]+k)*J],q.bc[t],q,1./M,w,g);
    const v8*s=&R.Y[(size_t)R.at[t]*J];const v8 S=total_s(s),I=total_i(s);gb[t]=g.bc+c[t]*I*S*(1./N);const v8 e=c[t]*q.bc[t]*(1./N);
    for(int j=0;j<J;j++)w[j]+=e*(S*(double)G.i[j]+I*(double)G.s[j]);for(int p=0;p<NT;p++){w[G.fi[p]]+=c[t]*G.si[p]*q.b[p];g.b[p]+=c[t]*G.si[p]*s[G.fi[p]];}}
  v8 sum=set1(0.);for(int t=T-1;t>=1;t--){sum+=gb[t]*q.bc[t];o[t]=.05*sum;}o[0]=.25*(sum+gb[0]*q.bc[0]);constants_back(q,g,o+T);save(o,a,m,P,gz);});}
// th[n,3]: latents of alpha, SAR, psi; lb[n,120]: log beta_c(t)
static void constants(const v8*th,Theta&q){v8 u[P];for(int j=0;j<T;j++)u[j]=set1(0.);for(int d=0;d<3;d++)u[T+d]=th[d];params(u,q);}
void hh_match(int n,const double*th,const double*F,double*lb){lanes(n,[&](int a,int m){thread_local Run R;v8 u[3],o[T];load(th,a,m,3,u);load(F,a,m,T,R.F);constants(u,R.q);forward(R,true);for(int t=0;t<T;t++)o[t]=vlog(R.q.bc[t]);save(o,a,m,T,lb);});}
void hh_match_back(int n,const double*th,const double*F,const double*c_lb,double*g_th,double*g_F){lanes(n,[&](int a,int m){
  thread_local Run R;v8 u[3],c[T],o[3],gF[T],w[J];load(th,a,m,3,u);load(F,a,m,T,R.F);load(c_lb,a,m,T,c);constants(u,R.q);const Theta&q=R.q;forward(R,true);Bar g;clear(g);for(int j=0;j<J;j++)w[j]=set1(0.);
  for(int t=T-1;t>=0;t--){const int M=R.at[t+1]-R.at[t];g.bc=set1(0.);for(int k=M-1;k>=0;k--)step_back(&R.Y[(size_t)(R.at[t]+k)*J],q.bc[t],q,1./M,w,g);
    const v8*s=&R.Y[(size_t)R.at[t]*J];const v8 S=total_s(s),I=total_i(s),v=(R.x[t]-LOW)/SOFT,e=vexp(-sel(v>0.,v,-v)),sg=sel(v>0.,1./(1.+e),e/(1.+e)),aq=(g.bc+c[t]/q.bc[t])*sg,r=aq*N/(I*S);
    gF[t]=r;const v8 rI=aq*R.x[t]/I,rS=aq*R.x[t]/S;for(int j=0;j<J;j++)w[j]-=rI*(double)G.i[j]+rS*(double)G.s[j];for(int p=0;p<NT;p++){w[G.fi[p]]-=r*G.si[p]*q.b[p];g.b[p]-=r*G.si[p]*s[G.fi[p]];}}
  constants_back(q,g,o);save(o,a,m,3,g_th);save(gF,a,m,T,g_F);});}
}
