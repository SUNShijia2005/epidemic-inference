// Negative-binomial log-likelihood (without the y-only constant) and gradient for the
// 121 latent coordinates, SIR solved by one RK4 step per day on s=log(S/S0), i=log(I).
// Same interface and constants as brownian_joint_core.cpp; only the integrator differs.
#ifndef SIGMA
#define SIGMA .05   // daily SD of log beta; set with -DSIGMA=...
#endif
#include <cmath>
#include <algorithm>
namespace rk4core{
const double N=100000.,S0=99980.,I0=20.,RHO=.1,K=10.;
// F_s=-b e^i, F_i=b S0 e^s - a, b=beta/N. T caches the two exponentials of each stage.
struct Stage{double es,ei;};
inline void rhs(double s,double i,double b,double a,Stage&c,double&fs,double&fi){c.es=S0*std::exp(s);c.ei=std::exp(i);fs=-b*c.ei;fi=b*c.es-a;}
inline void back(const Stage&c,double b,double ks,double ki,double&us,double&ui,double&gb,double&ga){us=b*c.es*ki;ui=-b*c.ei*ks;gb+=(c.es*ki-c.ei*ks)/N;ga-=ki;}
}
extern "C" void joint_likelihood_batch(int B,const double* w,const double* y,double* lp,double* grad){
 using namespace rk4core;
 for(int q=0;q<B;q++){
  const double*x=w+q*121,*yy=y+q*120;double*g=grad+q*121;
  double a=.2*std::exp(.2*x[120]),z=std::log(.35)+.25*x[0],logp=0,s=0,i=std::log(I0);
  Stage c[120][4];double beta[120],ss[121],og[120];ss[0]=0;
  for(int t=0;t<120;t++){
   if(t)z+=SIGMA*x[t];beta[t]=std::exp(z);double b=beta[t]/N,ks[4],ki[4];
   rhs(s,i,b,a,c[t][0],ks[0],ki[0]);rhs(s+.5*ks[0],i+.5*ki[0],b,a,c[t][1],ks[1],ki[1]);
   rhs(s+.5*ks[1],i+.5*ki[1],b,a,c[t][2],ks[2],ki[2]);rhs(s+ks[2],i+ki[2],b,a,c[t][3],ks[3],ki[3]);
   double ds=(ks[0]+2*ks[1]+2*ks[2]+ks[3])/6,inc=-S0*std::exp(s)*std::expm1(ds);
   s+=ds;i+=(ki[0]+2*ki[1]+2*ki[2]+ki[3])/6;ss[t+1]=s;
   double m=std::max(RHO*inc,1e-6);logp+=yy[t]*std::log(m)-(yy[t]+K)*std::log(m+K);
   og[t]=RHO*inc>1e-6?RHO*(yy[t]/m-(yy[t]+K)/(m+K)):0.;
  }
  double as=0,ai=0,ga=0,gb[120];
  for(int t=119;t>=0;t--){
   double b=beta[t]/N,db=0;as-=og[t]*S0*std::exp(ss[t+1]);
   double us[4],ui[4],ks,ki;
   ks=as/6;ki=ai/6;back(c[t][3],b,ks,ki,us[3],ui[3],db,ga);
   ks=as/3+us[3];ki=ai/3+ui[3];back(c[t][2],b,ks,ki,us[2],ui[2],db,ga);
   ks=as/3+.5*us[2];ki=ai/3+.5*ui[2];back(c[t][1],b,ks,ki,us[1],ui[1],db,ga);
   ks=as/6+.5*us[1];ki=ai/6+.5*ui[1];back(c[t][0],b,ks,ki,us[0],ui[0],db,ga);
   as+=us[0]+us[1]+us[2]+us[3]+og[t]*S0*std::exp(ss[t]);ai+=ui[0]+ui[1]+ui[2]+ui[3];
   gb[t]=db*beta[t];
  }
  double cum=0;for(int t=119;t>=0;t--){cum+=gb[t];g[t]=(t?SIGMA:.25)*cum;}
  g[120]=.2*a*ga;lp[q]=logp;
 }
}
