// Hamiltonian Monte Carlo for the household model: eight chains per outbreak, one per lane. Uses the data only.
// The three constants (alpha, SAR, psi) and the path of beta_c(t) are strongly and non-linearly related in the posterior: more household
// transmission means less community transmission. So the sampler moves in coordinates v that remove most of this:
//   u = v[0..2],  (z[120],z[121],z[122]) = m + S u,   z[0..119] = M(u) + A v[3..122],
//   M(u) = l0 + l1 u0 + l2 u1 + l3 u2 + sum_k w_k |u - c_k|^3   (a spline through the most probable paths for given constants; household_posterior.py)
// This is a one-to-one map with a constant Jacobian, so the target is still exactly likelihood x prior, whatever the quality of M, m, S and A.
// usage: household_hmc in.bin outdir first stride last warmup draws seed target_acceptance
// in.bin: int32 n, K, Q; int32 day[K], type[K]; then per outbreak float64 y[120], c[K*83], m[3], S[9], nodes[3Q], w[120Q], l[480], A[14400] (row-major)
#include "household_model.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
using namespace hh;using std::vector;
static const double WILD=40.;
struct Target{
  vector<v8> y,c;vector<double> m,S,nodes,w,l,A;Survey V;int Q=0;mutable vector<v8> Y;
  v8 operator()(const v8*v,v8*g,v8*z)const{                          // log posterior density of v and its gradient
    for(int d=0;d<3;d++){z[T+d]=set1(m[d]);for(int e=0;e<=d;e++)z[T+d]+=S[3*d+e]*v[e];}
    vector<v8> r(Q),f(Q);for(int k=0;k<Q;k++){v8 q=set1(0.);for(int d=0;d<3;d++){const v8 x=v[d]-nodes[3*k+d];q+=x*x;}r[k]=vsqrt(q);f[k]=q*r[k];}
    for(int i=0;i<T;i++){v8 s=l[i]+l[T+i]*v[0]+l[2*T+i]*v[1]+l[3*T+i]*v[2];const double*a=&A[(size_t)i*T];for(int j=0;j<=i;j++)s+=a[j]*v[3+j];z[i]=s;}
    for(int k=0;k<Q;k++){const double*b=&w[(size_t)k*T];for(int i=0;i<T;i++)z[i]+=b[i]*f[k];}
    // parameters with a transition rate above WILD per day are rejected without solving the equations (prior probability below 1e-9, and very slow to solve)
    Theta th;params(z,th);v8 top=fastest(th);for(int t=0;t<T;t++)top=vmax(top,th.bc[t]);const i8 calm=top<WILD;v8 zs[P];for(int i=0;i<P;i++)zs[i]=sel(calm,z[i],set1(0.));
    v8 gz[P],lp=loglik(zs,y.data(),V,c.data(),gz,Y);for(int i=0;i<P;i++){lp-=.5*z[i]*z[i];gz[i]-=z[i];}
    i8 ok=calm&(lp==lp)&(lp<1e300)&(lp>-1e300);for(int i=0;i<P;i++)ok&=(gz[i]==gz[i])&(gz[i]<1e150)&(gz[i]>-1e150);
    for(int i=0;i<P;i++)gz[i]=sel(ok,gz[i],set1(0.));for(int j=0;j<P;j++)g[j]=set1(0.);
    for(int i=0;i<T;i++){const double*a=&A[(size_t)i*T];for(int j=0;j<=i;j++)g[3+j]+=a[j]*gz[i];for(int d=0;d<3;d++)g[d]+=l[(d+1)*T+i]*gz[i];}
    for(int k=0;k<Q;k++){const double*b=&w[(size_t)k*T];v8 s=set1(0.);for(int i=0;i<T;i++)s+=b[i]*gz[i];s*=3.*r[k];for(int d=0;d<3;d++)g[d]+=s*(v[d]-nodes[3*k+d]);}
    for(int d=0;d<3;d++)for(int e=0;e<=d;e++)g[e]+=S[3*d+e]*gz[T+d];
    return sel(ok,lp,set1(-1e300));}
};
int main(int argc,char**a){
  std::string out=a[2];const int first=atoi(a[3]),stride=atoi(a[4]);int last=atoi(a[5]);const int warm=atoi(a[6]),draws=atoi(a[7]);const uint64_t seed=atoll(a[8]);const double goal=atof(a[9]);
  FILE*f=fopen(a[1],"rb");int H[3];if(!f||fread(H,4,3,f)!=3)return 1;const int K=H[1],Q=H[2];vector<int> day(K),type(K);if(K&&(fread(day.data(),4,K,f)!=(size_t)K||fread(type.data(),4,K,f)!=(size_t)K))return 1;
  const size_t R=T+(size_t)K*J+12+(size_t)Q*(3+T)+4*T+T*T;last=std::min(last,H[0]);vector<double> b(R);
  for(int id=first;id<last;id+=stride){
    char nm[64];snprintf(nm,64,"/%04d",id);struct stat st;if(!stat((out+nm+".json").c_str(),&st))continue;
    fseek(f,12+8*(long)K+(long)(R*8)*id,SEEK_SET);if(fread(b.data(),8,R,f)!=R)return 2;const double*p0=b.data();auto take=[&](vector<double>&x,size_t n){x.assign(p0,p0+n);p0+=n;};
    Target U;U.Q=Q;U.V.K=K;U.V.day=day.data();U.V.type=type.data();U.y.resize(T);U.c.resize((size_t)std::max(K,1)*J);for(int t=0;t<T;t++)U.y[t]=set1(*p0++);for(int k=0;k<K*J;k++)U.c[k]=set1(*p0++);
    take(U.m,3);take(U.S,9);take(U.nodes,3*Q);take(U.w,(size_t)Q*T);take(U.l,4*T);take(U.A,T*T);
    Rng r(seed,2*(uint64_t)id+1),pick(seed,2*(uint64_t)id+2);v8 v[P],g[P],z[P],vv[P],p[P],gg[P],zz[P];const v8 disp={.5,1.,1.5,2.,.5,1.,1.5,2.};for(int i=0;i<P;i++)v[i]=disp*r.normal();   // over-dispersed starts
    v8 lp=U(v,g,z);for(int tries=0;tries<50;tries++){i8 bad=lp<-1e299;bool any=false;for(int l=0;l<W;l++)any|=bad[l]!=0;if(!any)break;for(int i=0;i<P;i++)v[i]=sel(bad,v[i]*.7,v[i]);lp=U(v,g,z);}
    double step=.1,lbar=std::log(step),B=0;const double mu0=std::log(.5);vector<float> D((size_t)W*draws*P),E((size_t)W*draws*3);double acc=0;int div=0;long grads=0;
    for(int it=0;it<warm+draws;it++){
      const int L=6+(int)(pick.uniform()[0]*11);v8 k0=set1(0.),k1=set1(0.);for(int i=0;i<P;i++){p[i]=r.normal();k0+=p[i]*p[i];p[i]+=.5*step*g[i];vv[i]=v[i];}
      v8 ln=lp;for(int l=0;l<L;l++){for(int i=0;i<P;i++)vv[i]+=step*p[i];ln=U(vv,gg,zz);const double h=l<L-1?step:.5*step;for(int i=0;i<P;i++)p[i]+=h*gg[i];}grads+=L;
      for(int i=0;i<P;i++)k1+=p[i]*p[i];v8 dl=ln-lp-.5*(k1-k0);const v8 lu=vlog(r.uniform());i8 ok=(dl==dl)&(lu<dl);double m=0;for(int l=0;l<W;l++){double q=std::isfinite(dl[l])?std::exp(std::min(dl[l],0.)):0.;m+=q/W;if(it>=warm)div+=!(dl[l]>-1000);}
      for(int i=0;i<P;i++){v[i]=sel(ok,vv[i],v[i]);g[i]=sel(ok,gg[i],g[i]);z[i]=sel(ok,zz[i],z[i]);}lp=sel(ok,ln,lp);
      if(it<warm){const double n=it+1;B=(1-1/(n+10))*B+(goal-m)/(n+10);const double lx=mu0-std::sqrt(n)/.05*B,e=std::pow(n,-.75);step=std::exp(std::min(lx,std::log(1.)));lbar=e*std::log(step)+(1-e)*lbar;if(it==warm-1)step=std::exp(lbar);}   // dual averaging
      else{acc+=m;for(int l=0;l<W;l++){float*o=&D[((size_t)l*draws+it-warm)*P],*q=&E[((size_t)l*draws+it-warm)*3];for(int i=0;i<P;i++)o[i]=z[i][l];for(int i=0;i<3;i++)q[i]=v[i][l];}}
    }
    double far=0;for(size_t k=0;k<E.size();k+=3)far=std::max(far,(double)std::sqrt(E[k]*E[k]+E[k+1]*E[k+1]+E[k+2]*E[k+2]));   // largest |u| visited: should stay within the nodes of M
    FILE*o=fopen((out+nm+".tmp").c_str(),"wb");fwrite(D.data(),4,D.size(),o);fclose(o);rename((out+nm+".tmp").c_str(),(out+nm+".bin").c_str());
    o=fopen((out+nm+".json").c_str(),"w");fprintf(o,"{\"chains\":%d,\"draws\":%d,\"divergences\":%d,\"acceptance\":%.5f,\"step\":%.5f,\"gradients\":%ld,\"largest_u\":%.2f}\n",W,draws,div,acc/draws,step,grads*W,far);fclose(o);printf("%d ",id);fflush(stdout);
  }
}
