// Hamiltonian Monte Carlo for the two-age household model: eight chains per outbreak, one per lane. Uses the data only.
// Same sampler as household_hmc.cpp. It moves in coordinates v:
//   u = v[0..3],  (alpha, SAR, psi, eps) = m + S u,   (log beta_c path, q) = M(u) + A v[4..124],
//   M(u) = l0 + sum_d l_d u_d + sum_k w_k |u - c_k|^3   (a spline through the most probable path and q for given values of the other four; age_posterior.py)
// q is treated like the path because the ages of the cases tie it closely, and not linearly, to eps.
// This is a one-to-one map with a constant Jacobian, so the target is still exactly likelihood x prior, whatever the quality of M, m, S and A.
// usage: age_hmc in.bin outdir first stride last warmup draws seed target_acceptance
// in.bin: int32 n, K, Q, ages; int32 day[K], type[K]; then per outbreak float64 y[240], c[K*J], m[4], S[16], nodes[4Q], w[121Q], l[605], A[14641] (row-major)
#include "age_model.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
using namespace ag;using std::vector;
static const double WILD=40.;static const int E_=4,F_=P-E_;       // four constants in u; the other 121 latents follow them
static inline int iu(int d){return T+(d<3?d:4);}static inline int iv(int i){return i<T?i:T+3;}
struct Target{
  vector<v8> y,c;vector<double> m,S,nodes,w,l,A;Survey V;int Q=0;bool ages=false;mutable vector<v8> Y;
  v8 operator()(const v8*v,v8*g,v8*z)const{                          // log posterior density of v and its gradient
    for(int d=0;d<E_;d++){v8 s=set1(m[d]);for(int e=0;e<=d;e++)s+=S[E_*d+e]*v[e];z[iu(d)]=s;}
    vector<v8> r(Q),f(Q);for(int k=0;k<Q;k++){v8 q=set1(0.);for(int d=0;d<E_;d++){const v8 x=v[d]-nodes[E_*k+d];q+=x*x;}r[k]=vsqrt(q);f[k]=q*r[k];}
    v8 x[F_];for(int i=0;i<F_;i++){v8 s=set1(l[i]);for(int d=0;d<E_;d++)s+=l[(d+1)*F_+i]*v[d];const double*a=&A[(size_t)i*F_];for(int j=0;j<=i;j++)s+=a[j]*v[E_+j];x[i]=s;}
    for(int k=0;k<Q;k++){const double*b=&w[(size_t)k*F_];for(int i=0;i<F_;i++)x[i]+=b[i]*f[k];}
    for(int i=0;i<F_;i++)z[iv(i)]=x[i];
    // parameters with a transition rate above WILD per day are rejected without solving the equations (prior probability below 1e-9, and very slow to solve)
    Theta th;params(z,th);v8 top=fastest(th);for(int t=0;t<T;t++)top=vmax(top,th.bc[t]);const i8 calm=top<WILD;v8 zs[P];for(int i=0;i<P;i++)zs[i]=sel(calm,z[i],set1(0.));
    v8 gz[P],lp=loglik(zs,y.data(),ages,V,c.data(),gz,Y);for(int i=0;i<P;i++){lp-=.5*z[i]*z[i];gz[i]-=z[i];}
    i8 ok=calm&(lp==lp)&(lp<1e300)&(lp>-1e300);for(int i=0;i<P;i++)ok&=(gz[i]==gz[i])&(gz[i]<1e150)&(gz[i]>-1e150);
    for(int i=0;i<P;i++)gz[i]=sel(ok,gz[i],set1(0.));for(int j=0;j<P;j++)g[j]=set1(0.);
    v8 h[F_];for(int i=0;i<F_;i++)h[i]=gz[iv(i)];
    for(int i=0;i<F_;i++){const double*a=&A[(size_t)i*F_];for(int j=0;j<=i;j++)g[E_+j]+=a[j]*h[i];for(int d=0;d<E_;d++)g[d]+=l[(d+1)*F_+i]*h[i];}
    for(int k=0;k<Q;k++){const double*b=&w[(size_t)k*F_];v8 s=set1(0.);for(int i=0;i<F_;i++)s+=b[i]*h[i];s*=3.*r[k];for(int d=0;d<E_;d++)g[d]+=s*(v[d]-nodes[E_*k+d]);}
    for(int d=0;d<E_;d++)for(int e=0;e<=d;e++)g[e]+=S[E_*d+e]*gz[iu(d)];
    return sel(ok,lp,set1(-1e300));}
};
int main(int argc,char**a){
  if(argc<10)return 1;std::string out=a[2];const int first=atoi(a[3]),stride=atoi(a[4]),J=G.J;int last=atoi(a[5]);const int warm=atoi(a[6]),draws=atoi(a[7]);const uint64_t seed=atoll(a[8]);const double goal=atof(a[9]);
  FILE*f=fopen(a[1],"rb");int H[4];if(!f||fread(H,4,4,f)!=4)return 1;const int K=H[1],Q=H[2];vector<int> day(K),type(K);if(K&&(fread(day.data(),4,K,f)!=(size_t)K||fread(type.data(),4,K,f)!=(size_t)K))return 1;
  const size_t R=2*T+(size_t)K*J+E_+E_*E_+(size_t)Q*(E_+F_)+(E_+1)*F_+F_*F_;last=std::min(last,H[0]);vector<double> b(R);
  for(int id=first;id<last;id+=stride){
    char nm[64];snprintf(nm,64,"/%04d",id);struct stat st;if(!stat((out+nm+".json").c_str(),&st))continue;
    fseek(f,16+8*(long)K+(long)(R*8)*id,SEEK_SET);if(fread(b.data(),8,R,f)!=R)return 2;const double*p0=b.data();auto take=[&](vector<double>&x,size_t n){x.assign(p0,p0+n);p0+=n;};
    Target U;U.Q=Q;U.ages=H[3]!=0;U.V.K=K;U.V.day=day.data();U.V.type=type.data();U.y.resize(2*T);U.c.resize((size_t)std::max(K,1)*J);for(int t=0;t<2*T;t++)U.y[t]=set1(*p0++);for(int k=0;k<K*J;k++)U.c[k]=set1(*p0++);
    take(U.m,E_);take(U.S,E_*E_);take(U.nodes,E_*(size_t)Q);take(U.w,(size_t)Q*F_);take(U.l,(E_+1)*F_);take(U.A,F_*F_);
    Rng r(seed,2*(uint64_t)id+1),pick(seed,2*(uint64_t)id+2);v8 v[P],g[P],z[P],vv[P],p[P],gg[P],zz[P];const v8 disp={.5,1.,1.5,2.,.5,1.,1.5,2.};for(int i=0;i<P;i++)v[i]=disp*r.normal();   // over-dispersed starts
    v8 lp=U(v,g,z);for(int tries=0;tries<50;tries++){i8 bad=lp<-1e299;bool any=false;for(int l=0;l<W;l++)any|=bad[l]!=0;if(!any)break;for(int i=0;i<P;i++)v[i]=sel(bad,v[i]*.7,v[i]);lp=U(v,g,z);}
    double step=.1,lbar=std::log(step),B=0;const double mu0=std::log(.5);vector<float> E((size_t)W*draws*P),F((size_t)W*draws*E_);double acc=0;int div=0;long grads=0;
    for(int it=0;it<warm+draws;it++){
      const int L=6+(int)(pick.uniform()[0]*11);v8 k0=set1(0.),k1=set1(0.);for(int i=0;i<P;i++){p[i]=r.normal();k0+=p[i]*p[i];p[i]+=.5*step*g[i];vv[i]=v[i];}
      v8 ln=lp;for(int l=0;l<L;l++){for(int i=0;i<P;i++)vv[i]+=step*p[i];ln=U(vv,gg,zz);const double h=l<L-1?step:.5*step;for(int i=0;i<P;i++)p[i]+=h*gg[i];}grads+=L;
      for(int i=0;i<P;i++)k1+=p[i]*p[i];v8 dl=ln-lp-.5*(k1-k0);const v8 lu=vlog(r.uniform());i8 ok=(dl==dl)&(lu<dl);double m=0;for(int l=0;l<W;l++){double q=std::isfinite(dl[l])?std::exp(std::min(dl[l],0.)):0.;m+=q/W;if(it>=warm)div+=!(dl[l]>-1000);}
      for(int i=0;i<P;i++){v[i]=sel(ok,vv[i],v[i]);g[i]=sel(ok,gg[i],g[i]);z[i]=sel(ok,zz[i],z[i]);}lp=sel(ok,ln,lp);
      if(it<warm){const double n=it+1;B=(1-1/(n+10))*B+(goal-m)/(n+10);const double lx=mu0-std::sqrt(n)/.05*B,e=std::pow(n,-.75);step=std::exp(std::min(lx,std::log(1.)));lbar=e*std::log(step)+(1-e)*lbar;if(it==warm-1)step=std::exp(lbar);}   // dual averaging
      else{acc+=m;for(int l=0;l<W;l++){float*o=&E[((size_t)l*draws+it-warm)*P],*q=&F[((size_t)l*draws+it-warm)*E_];for(int i=0;i<P;i++)o[i]=z[i][l];for(int i=0;i<E_;i++)q[i]=v[i][l];}}
    }
    double far=0;for(size_t k=0;k<F.size();k+=E_){double s=0;for(int d=0;d<E_;d++)s+=(double)F[k+d]*F[k+d];far=std::max(far,std::sqrt(s));}   // largest |u| visited
    FILE*o=fopen((out+nm+".tmp").c_str(),"wb");fwrite(E.data(),4,E.size(),o);fclose(o);rename((out+nm+".tmp").c_str(),(out+nm+".bin").c_str());
    o=fopen((out+nm+".json").c_str(),"w");fprintf(o,"{\"chains\":%d,\"draws\":%d,\"divergences\":%d,\"acceptance\":%.5f,\"step\":%.5f,\"gradients\":%ld,\"largest_u\":%.2f}\n",W,draws,div,acc/draws,step,grads*W,far);fclose(o);printf("%d ",id);fflush(stdout);
  }
}
