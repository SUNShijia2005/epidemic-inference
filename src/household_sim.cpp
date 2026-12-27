// Exact stochastic simulation (Gillespie) of the household epidemic in a population of 100,000. No approximation:
// every infection and every recovery is one event; beta_c is constant within a day. Households in the same state are exchangeable,
// so only the number of households in each state is stored.
#include "household_model.hpp"
#include <random>
using namespace hh;
extern "C" void hh_simulate(int n,const double*z,long seed,int K,const int*day,double scale,int*x,int*Y,int*events){   // scale multiplies population and initial infections (tests only)
  #pragma omp parallel for schedule(dynamic,1)
  for(int c=0;c<n;c++){
    v8 u[P];for(int j=0;j<P;j++)u[j]=set1(z[(size_t)c*P+j]);Theta q;params(u,q);double a=q.a[0],b[NT];for(int p=0;p<NT;p++)b[p]=q.b[p][0];
    std::seed_seq sq{(int)seed,(int)(seed>>32),c};std::mt19937_64 r(sq);std::uniform_real_distribution<double> U;std::exponential_distribution<double> E;
    long y[J]={0};double tot=0;for(int k=0;k<NMAX;k++){y[G.id[k+1][k+1][0]]=std::lround(scale*HN[k]);tot+=(k+1)*std::lround(scale*HN[k]);}
    for(int k=0;k<std::lround(scale*I0);k++){double v=U(r)*tot;int s=1;for(;s<NMAX;s++){v-=s*(double)y[G.id[s][s][0]];if(v<0)break;}y[G.id[s][s][0]]--;y[G.id[s][s-1][1]]++;tot-=s;}   // one infected person, household chosen in proportion to its size
    double pop=0,S=0,I=0,Hh=0;for(int j=0;j<J;j++){pop+=(double)G.n[j]*y[j];S+=(double)G.s[j]*y[j];I+=(double)G.i[j]*y[j];}for(int p=0;p<NT;p++)Hh+=G.si[p]*b[p]*y[G.fi[p]];
    double t=0;long ev=0;int d=0;long today=0;
    auto endday=[&](){x[(size_t)c*T+d]=today;today=0;for(int k=0;k<K;k++)if(day[k]==d+1)for(int j=0;j<J;j++)Y[((size_t)c*K+k)*J+j]=y[j];d++;t=d;};
    while(d<T){
      const double lam=q.bc[d][0]*I/pop,rc=lam*S,rr=a*I,R=rc+rr+(Hh>1e-9?Hh:0.);
      if(R<=0){endday();continue;}
      const double dt=E(r)/R;if(t+dt>=d+1){endday();continue;}t+=dt;ev++;double v=U(r)*R;
      if(v<rr){v/=a;int k=0;for(;k<NT-1;k++){v-=G.ir[k]*y[G.fr[k]];if(v<0)break;}while(!y[G.fr[k]])k=(k+NT-1)%NT;y[G.fr[k]]--;y[G.tr[k]]++;I--;}
      else{v-=rr;int p=0;
        if(v<rc){v/=lam;for(;p<NT-1;p++){v-=G.si[p]*y[G.fi[p]];if(v<0)break;}}
        else{v-=rc;for(;p<NT-1;p++){v-=G.si[p]*b[p]*y[G.fi[p]];if(v<0)break;}}
        while(!y[G.fi[p]])p=(p+NT-1)%NT;y[G.fi[p]]--;y[G.ti[p]]++;S--;I++;today++;}
      Hh=0;for(int p=0;p<NT;p++)Hh+=G.si[p]*b[p]*y[G.fi[p]];
    }
    events[c]=ev;
  }
}
