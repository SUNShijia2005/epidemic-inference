// joint_hmc.cpp with the accurate-integrator likelihood (joint_core_rk4.cpp). Otherwise identical.
// Build: see results_brownian/reference_ceiling_20261224/REPORT.md
// counts and initial dispersion), one case at a time. Counts and preconditioner only.
// usage: joint_hmc in.bin outdir first last warmup draws seed step_scale
// in.bin: int32 N, then per case y[120], mu[121], A[121*121] row-major, float64.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "joint_core_rk4_sigma.cpp"
const int D=121,C=4;
typedef std::vector<double> V;
struct Case{
 V y,mu,A,At;
 void target(const double*v,double&lp,double*g,double*w)const{
  for(int i=0;i<D;i++){double s=mu[i];const double*a=&A[i*D];
   #pragma omp simd reduction(+:s)
   for(int j=0;j<D;j++)s+=a[j]*v[j];w[i]=s;}
  bool ok=true;for(int i=0;i<D;i++)ok&=std::isfinite(w[i]);
  double gw[D];
  if(ok){joint_likelihood_batch(1,w,y.data(),&lp,gw);double q=0;for(int i=0;i<D;i++){q+=w[i]*w[i];gw[i]-=w[i];ok&=std::isfinite(gw[i]);}lp-=.5*q;ok&=std::isfinite(lp);}
  if(!ok){lp=-INFINITY;memset(gw,0,sizeof gw);}
  for(int i=0;i<D;i++){double s=0;const double*a=&At[i*D];
   #pragma omp simd reduction(+:s)
   for(int j=0;j<D;j++)s+=a[j]*gw[j];g[i]=s;}
 }
};
int main(int c,char**a){
 std::string out=a[2];int first=atoi(a[3]),last=atoi(a[4]),warm=atoi(a[5]),draws=atoi(a[6]);long seed=atol(a[7]);double ss=atof(a[8]);
 FILE*f=fopen(a[1],"rb");int N;if(fread(&N,4,1,f)!=1)return 1;
 const double disp[4]={.5,1.,1.5,2.},shift[4]={-2.,-.5,.5,2.};
 size_t rec=(120+D+D*D)*8;
 for(int id=first;id<last&&id<N;id++){
  Case K;K.y.resize(120);K.mu.resize(D);K.A.resize(D*D);K.At.resize(D*D);
  fseek(f,4+rec*id,SEEK_SET);
  if(fread(K.y.data(),8,120,f)!=120||fread(K.mu.data(),8,D,f)!=(size_t)D||fread(K.A.data(),8,D*D,f)!=(size_t)D*D)return 2;
  for(int i=0;i<D;i++)for(int j=0;j<D;j++)K.At[j*D+i]=K.A[i*D+j];
  std::vector<float> S((size_t)C*draws*(D+1));double acc=0,smin=1e9,smax=0;int div=0;
  for(int ch=0;ch<C;ch++){
   std::seed_seq sq{(int)seed,id,ch};std::mt19937_64 r(sq);std::normal_distribution<double> n;std::uniform_real_distribution<double> u;
   double v[D],g[D],w[D],lp,vv[D],p[D],gg[D],ww[D],ln;
   for(int i=0;i<D;i++)v[i]=n(r)*disp[ch];v[120]+=shift[ch];
   K.target(v,lp,g,w);if(!std::isfinite(lp))return 3;
   double step=.08,lb=std::log(step);
   for(int it=0;it<warm+draws;it++){
    double sc=it>=warm?ss:1.;int lo=std::max(10,(int)std::lround(10/sc)),hi=std::max(31,(int)std::lround(30/sc)+1);
    int L=lo+(int)(u(r)*(hi-lo));double k0=0,k1=0;
    for(int i=0;i<D;i++){p[i]=n(r);k0+=p[i]*p[i];p[i]+=.5*step*g[i];vv[i]=v[i];}
    for(int l=0;l<L;l++){for(int i=0;i<D;i++)vv[i]+=step*p[i];K.target(vv,ln,gg,ww);double h=l<L-1?step:.5*step;for(int i=0;i<D;i++)p[i]+=h*gg[i];}
    for(int i=0;i<D;i++)k1+=p[i]*p[i];
    double dl=ln-lp-.5*(k1-k0);double pr=std::isfinite(dl)?std::exp(std::min(dl,0.)):0.;
    if(u(r)<pr){memcpy(v,vv,sizeof v);memcpy(g,gg,sizeof g);memcpy(w,ww,sizeof w);lp=ln;}
    if(it<warm){double rate=.05/std::sqrt(1+it/100.);step=std::min(.6,std::max(1e-4,step*std::exp(rate*(pr-.85))));
     double wt=std::pow(it+1.,-.75);lb=(1-wt)*lb+wt*std::log(step);if(it==warm-1){step=std::exp(lb)*ss;smin=std::min(smin,step);smax=std::max(smax,step);}}
    else{acc+=pr;div+=!std::isfinite(dl)||std::fabs(dl)>1000;float*o=&S[((size_t)ch*draws+it-warm)*(D+1)];for(int i=0;i<D;i++)o[i]=w[i];o[D]=lp;}
   }
  }
  char nm[64];snprintf(nm,64,"/%04d",id);std::string b=out+nm;
  FILE*o=fopen((b+".tmp").c_str(),"wb");fwrite(S.data(),4,S.size(),o);fclose(o);
  o=fopen((b+".json").c_str(),"w");fprintf(o,"{\"divergences\":%d,\"acceptance\":%.6f,\"step_min\":%.6f,\"step_max\":%.6f}\n",div,acc/(C*draws),smin,smax);fclose(o);
  rename((b+".tmp").c_str(),(b+".bin").c_str());printf("%d\n",id);fflush(stdout);
 }
}
