// "Same epidemic, other constants" for the two-age model: given an epidemic, find for other values of the five constants the path of beta_c(t)
// that keeps the total infection rate at the start of every day unchanged. As household_match.cpp; exact reverse-mode derivatives.
#include "age_model.hpp"
#include <algorithm>
using namespace ag;
static const double LOW=.005,SOFT=.02;                                // beta_c cannot go below LOW: reached smoothly when household transmission alone would exceed the target
template<class F> static void lanes(int n,F f){
  #pragma omp parallel for schedule(dynamic,1)
  for(int a=0;a<n;a+=W)f(a,std::min(W,n-a));
}
static void load(const double*x,int a,int m,int d,v8*o){for(int j=0;j<d;j++)for(int l=0;l<W;l++)o[j][l]=x[(size_t)(a+std::min(l,m-1))*d+j];}
static void save(const v8*x,int a,int m,int d,double*o){for(int j=0;j<d;j++)for(int l=0;l<m;l++)o[(size_t)(a+l)*d+j]=x[j][l];}
// at the start of a day: susceptibles S, pressure p_g = sum_h B_gh I_h, household infections h_g
struct Now{v8 S[2],p[2],h[2];};
static inline Now now(const v8*y,const Theta&q){Now o;o.h[0]=o.h[1]=o.S[0]=o.S[1]=set1(0.);for(int j=0;j<G.J;j++){const v8 a=G.d0[j]*y[j],b=G.d1[j]*y[j],k=q.b[G.k[j]];o.S[0]+=a;o.S[1]+=b;o.h[0]+=a*k;o.h[1]+=b*k;}for(int g=0;g<2;g++)o.p[g]=q.B[g][0]*y[G.J]+q.B[g][1]*y[G.J+1];return o;}
// target=true: given the constants and the total rate F0, beta_c is computed; false: given the full parameters, both rates are computed
struct Run{Theta q;std::vector<v8> Y;int at[T+1];v8 F[2*T],x[T];};
static void forward(Run&R,bool target){
  const int L=len();Theta&q=R.q;const v8 fast=fastest(q);R.at[0]=0;R.Y.resize((size_t)(T*SUB+1)*L);initial(R.Y.data());
  for(int t=0;t<T;t++){
    const v8*s=&R.Y[(size_t)R.at[t]*L];const Now a=now(s,q);const v8 c=a.S[0]*a.p[0]+a.S[1]*a.p[1];
    if(target){R.x[t]=(R.F[t]-a.h[0]-a.h[1])/c;const v8 u=(R.x[t]-LOW)/SOFT;q.bc[t]=LOW+SOFT*(sel(u>30.,u,vlog(1.+vexp(sel(u>30.,set1(0.),u)))));}else for(int g=0;g<2;g++)R.F[g*T+t]=q.bc[t]*a.S[g]*a.p[g]+a.h[g];
    const int m=substeps(fast,q.bc[t],q,s,SUB);R.at[t+1]=R.at[t]+m;if(R.Y.size()<(size_t)(R.at[t+1]+1)*L)R.Y.resize((size_t)(R.at[t+1]+1)*L);
    for(int k=0;k<m;k++){v8*a=&R.Y[(size_t)(R.at[t]+k)*L],*b=a+L;for(int j=0;j<L;j++)b[j]=a[j];step(b,q.bc[t],q,1./m);}
  }
}
// adds to the adjoint w of the state (and to g) the derivative of  e_g [ v S_g p_g + h_g ]  summed over ages: v multiplies the community part only
static inline void rate_back(const v8*s,const Theta&q,const Now&a,const v8*e,const v8*f,v8*w,Bar&g){   // e_g: weight of h_g; f_g: weight of S_g p_g
  for(int j=0;j<G.J;j++){const v8 k=q.b[G.k[j]],u=G.d0[j]*(f[0]*a.p[0]+e[0]*k)+G.d1[j]*(f[1]*a.p[1]+e[1]*k);w[j]+=u;g.b[G.k[j]]+=(e[0]*G.d0[j]+e[1]*G.d1[j])*s[j];}
  for(int h=0;h<2;h++)for(int c=0;c<2;c++){const v8 u=f[c]*a.S[c];w[G.J+h]+=u*q.B[c][h];g.B[c][h]+=u*s[G.J+h];}
}
extern "C"{
// log-scale is left to the caller. F[n,2,120]: infection rate of children and adults at the start of every day
void ag_reference(int n,const double*z,double*F){lanes(n,[&](int a,int m){thread_local Run R;v8 u[P];load(z,a,m,P,u);params(u,R.q);forward(R,false);save(R.F,a,m,2*T,F);});}
void ag_reference_back(int n,const double*z,const double*cF,double*gz){lanes(n,[&](int a,int m){
  const int L=len();thread_local Run R;v8 u[P],c[2*T],o[P],gb[T],w[D];load(z,a,m,P,u);load(cF,a,m,2*T,c);params(u,R.q);const Theta&q=R.q;forward(R,false);Bar g;g.clear();for(v8&x:w)x=set1(0.);
  for(int t=T-1;t>=0;t--){const int M=R.at[t+1]-R.at[t];g.bc=set1(0.);for(int k=M-1;k>=0;k--)step_back(&R.Y[(size_t)(R.at[t]+k)*L],q.bc[t],q,1./M,w,g);
    const v8*s=&R.Y[(size_t)R.at[t]*L];const Now b=now(s,q);const v8 e[2]={c[t],c[T+t]},f[2]={e[0]*q.bc[t],e[1]*q.bc[t]};gb[t]=g.bc+e[0]*b.S[0]*b.p[0]+e[1]*b.S[1]*b.p[1];rate_back(s,q,b,e,f,w,g);}
  v8 sum=set1(0.);for(int t=T-1;t>=1;t--){sum+=gb[t]*q.bc[t];o[t]=.05*sum;}o[0]=.25*(sum+gb[0]*q.bc[0]);constants_back(q,g,o+T);save(o,a,m,P,gz);});}
// th[n,5]: constants in prior units; F[n,120]: total infection rate; lb[n,120]: log beta_c(t)
void ag_match(int n,const double*th,const double*F,double*lb){lanes(n,[&](int a,int m){thread_local Run R;v8 u[C],o[T];load(th,a,m,C,u);load(F,a,m,T,R.F);constants(u,R.q);forward(R,true);for(int t=0;t<T;t++)o[t]=vlog(R.q.bc[t]);save(o,a,m,T,lb);});}
void ag_match_back(int n,const double*th,const double*F,const double*c_lb,double*g_th,double*g_F){lanes(n,[&](int a,int m){
  const int L=len();thread_local Run R;v8 u[C],c[T],o[C],gF[T],w[D];load(th,a,m,C,u);load(F,a,m,T,R.F);load(c_lb,a,m,T,c);constants(u,R.q);const Theta&q=R.q;forward(R,true);Bar g;g.clear();for(v8&x:w)x=set1(0.);
  for(int t=T-1;t>=0;t--){const int M=R.at[t+1]-R.at[t];g.bc=set1(0.);for(int k=M-1;k>=0;k--)step_back(&R.Y[(size_t)(R.at[t]+k)*L],q.bc[t],q,1./M,w,g);
    const v8*s=&R.Y[(size_t)R.at[t]*L];const Now b=now(s,q);const v8 cc=b.S[0]*b.p[0]+b.S[1]*b.p[1],v=(R.x[t]-LOW)/SOFT,e=vexp(-sel(v>0.,v,-v)),sg=sel(v>0.,1./(1.+e),e/(1.+e)),r=(g.bc+c[t]/q.bc[t])*sg/cc;
    gF[t]=r;const v8 x[2]={-r,-r},y[2]={-r*R.x[t],-r*R.x[t]};rate_back(s,q,b,x,y,w,g);}
  constants_back(q,g,o);save(o,a,m,C,g_th);save(gF,a,m,T,g_F);});}
}
