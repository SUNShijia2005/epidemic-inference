// The complete two-age model (age_full.hpp): expected epidemic and exact stochastic simulation, both returned in the shorter states of age_model.hpp.
#include "age_full.hpp"
#include <algorithm>
#include <random>
using namespace af;
extern "C"{
int af_size(){return G.J;}
void af_states(int*type,int*s0,int*i0,int*s1,int*i1){for(int j=0;j<G.J;j++){type[j]=G.type[j];s0[j]=G.s0[j];i0[j]=G.i0[j];s1[j]=G.s1[j];i1[j]=G.i1[j];}}
void af_curve(int n,const double*z,int K,const int*day,double*x,double*Y,int sub){
  const int J=G.J;
  #pragma omp parallel for schedule(dynamic,1)
  for(int a=0;a<n;a+=W){const int m=std::min(W,n-a);v8 u[P],y[JMAX];for(int j=0;j<P;j++)for(int l=0;l<W;l++)u[j][l]=z[(size_t)(a+std::min(l,m-1))*P+j];Theta q;params(u,q);initial(y);Tot p=totals(y);const v8 fast=fastest(q);
    for(int t=0;t<T;t++){const int ms=substeps(fast,q.bc[t],q,p.I,sub);for(int k=0;k<ms;k++)step(y,q.bc[t],q,1./ms);const Tot r=totals(y);
      for(int l=0;l<m;l++){for(int g=0;g<2;g++)x[((size_t)(a+l)*2+g)*T+t]=p.S[g][l]-r.S[g][l];for(int k=0;k<K;k++)if(day[k]==t+1)for(int j=0;j<J;j++)Y[((size_t)(a+l)*K+k)*J+j]=y[j][l];}p=r;}}
}
// Gillespie simulation of 100,000 people: every infection and recovery is one event; beta_c is constant within a day.
// x[n,2,120]: infections of children and adults per day; Y[n,K,J]: number of households in each state at the end of the listed days
void af_simulate(int n,const double*z,long seed,int K,const int*day,double scale,int*x,int*Y,int*events){
  const int J=G.J;
  #pragma omp parallel for schedule(dynamic,1)
  for(int c=0;c<n;c++){
    v8 u[P];for(int j=0;j<P;j++)u[j]=set1(z[(size_t)c*P+j]);Theta q;params(u,q);const double a=q.a[0];double b[KMAX],B[2][2];for(int k=0;k<G.NK;k++)b[k]=q.b[k][0];for(int g=0;g<2;g++)for(int h=0;h<2;h++)B[g][h]=q.B[g][h][0]/scale;
    std::seed_seq sq{(int)seed,(int)(seed>>32),c};std::mt19937_64 r(sq);std::uniform_real_distribution<double> U;std::exponential_distribution<double> E;
    std::vector<long> y(J,0);double S[2]={0,0},I[2]={0,0};long pop=0;for(int t=0;t<NT;t++){const long h=std::lround(scale*G.H[t]);y[G.at(t,TC[t],0,TA[t],0)]=h;pop+=h*(TC[t]+TA[t]);S[0]+=h*TC[t];S[1]+=h*TA[t];}
    for(int k=0;k<std::lround(scale*I0);k++){double v=U(r)*pop;int t=0,g=0;for(;t<NT;t++){const double h=(double)std::lround(scale*G.H[t]);v-=h*TC[t];if(v<0){g=0;break;}v-=h*TA[t];if(v<0){g=1;break;}}   // one infected person chosen at random, in a household without cases
      if(t==NT){k--;continue;}const int f=G.at(t,TC[t],0,TA[t],0),o=g?G.at(t,TC[t],0,TA[t]-1,1):G.at(t,TC[t]-1,1,TA[t],0);if(!y[f]){k--;continue;}y[f]--;y[o]++;S[g]--;I[g]++;}
    double t=0;long ev=0;int d=0;long today[2]={0,0};
    auto endday=[&](){for(int g=0;g<2;g++){x[((size_t)c*2+g)*T+d]=today[g];today[g]=0;}for(int k=0;k<K;k++)if(day[k]==d+1)for(int j=0;j<J;j++)Y[((size_t)c*K+k)*J+j]=y[j];d++;t=d;};
    double hh[2]={0,0};auto home=[&](){hh[0]=hh[1]=0;for(int p=0;p<G.NI;p++)if(y[G.fi[p]])hh[p>=G.NI0]+=G.si[p]*b[G.ki[p]]*y[G.fi[p]];};home();
    while(d<T){
      const double bc=q.bc[d][0],l[2]={bc*(B[0][0]*I[0]+B[0][1]*I[1]),bc*(B[1][0]*I[0]+B[1][1]*I[1])},rc[2]={l[0]*S[0],l[1]*S[1]},rr=a*(I[0]+I[1]),R=rc[0]+rc[1]+rr+hh[0]+hh[1];
      if(I[0]+I[1]<=0){endday();continue;}
      const double dt=E(r)/R;if(t+dt>=d+1){endday();continue;}t+=dt;ev++;double v=U(r)*R;
      if(v<rr){v/=a;int k=0;for(;k<G.NR-1;k++){v-=G.ir[k]*y[G.fr[k]];if(v<0)break;}while(!y[G.fr[k]])k=(k+G.NR-1)%G.NR;y[G.fr[k]]--;y[G.tr[k]]++;I[k>=G.NR0]--;}
      else{v-=rr;int p=0;bool done=false;
        for(int g=0;g<2&&!done;g++){if(v<rc[g]){v/=l[g];for(p=g?G.NI0:0;p<(g?G.NI:G.NI0)-1;p++){v-=G.si[p]*y[G.fi[p]];if(v<0)break;}done=true;}else v-=rc[g];}
        if(!done)for(;p<G.NI-1;p++){v-=G.si[p]*b[G.ki[p]]*y[G.fi[p]];if(v<0)break;}
        while(!y[G.fi[p]]||(!done&&b[G.ki[p]]<=0))p=(p+G.NI-1)%G.NI;const int g=p>=G.NI0;y[G.fi[p]]--;y[G.ti[p]]++;S[g]--;I[g]++;today[g]++;}
      home();
    }
    events[c]=ev;
  }
}
}
