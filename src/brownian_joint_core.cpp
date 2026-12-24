#include <cmath>
#include <algorithm>
extern "C" void joint_likelihood_batch(int B,const double* w,const double* y,double* lp,double* grad){
 for(int b=0;b<B;b++){
  double alpha=std::exp(std::log(.2)+.2*w[b*121+120]);double ga=0;
  double S[241],I[241],inf[240],beta[120],obsgrad[120],gb[120]={0};
  S[0]=99980.;I[0]=20.;double z=std::log(.35)+.25*w[b*121],logp=0;
  for(int t=0;t<120;t++){
   if(t)z+=.05*w[b*121+t];beta[t]=std::exp(z);double acc=0;
   for(int j=0;j<2;j++){int k=2*t+j;double raw=beta[t]*S[k]*I[k]/200000.;inf[k]=std::min(std::max(raw,0.),S[k]);S[k+1]=S[k]-inf[k];I[k+1]=std::max(I[k]*(1-.5*alpha)+inf[k],0.);acc+=inf[k];}
   double mean=std::max(.1*acc,1e-6),yy=y[b*120+t];
   logp+=yy*std::log(mean)-(yy+10)*std::log(mean+10);
   obsgrad[t]=(.1*acc>1e-6)? .1*(yy/mean-(yy+10)/(mean+10)):0.;
  }
  double aS=0,aI=0;
  for(int k=239;k>=0;k--){int t=k/2;double raw=beta[t]*S[k]*I[k]/200000.;double ai=(I[k]*(1-.5*alpha)+inf[k]>0)?aI:0.;double an=-aS+ai+obsgrad[t];
   double ds=0,di=0,db=0;
   if(raw>0 && raw<S[k]){ds=beta[t]*I[k]/200000.;di=beta[t]*S[k]/200000.;db=raw;}
   else if(raw>=S[k])ds=1.;
   ga-=.5*I[k]*ai*alpha;gb[t]+=an*db;aS+=an*ds;aI=(1-.5*alpha)*ai+an*di;
  }
  double cum=0;for(int t=119;t>=0;t--){cum+=gb[t];grad[b*121+t]=(t==0?.25:.05)*cum;}
  grad[b*121+120]=.2*ga;lp[b]=logp;
 }
}
