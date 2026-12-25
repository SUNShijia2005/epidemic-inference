// Portable 8-lane math and random numbers for the ABC simulator.
// Uses only GCC/Clang vector extensions, so it runs on x86 (AVX-512/AVX2) and on Apple silicon.
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
typedef double   v8 __attribute__((vector_size(64)));
typedef int64_t  i8 __attribute__((vector_size(64)));
typedef uint64_t u8 __attribute__((vector_size(64)));
static const int W = 8;                                              // lanes = chains run side by side

static inline v8 set1(double x){return (v8){x,x,x,x,x,x,x,x};}
static inline v8 sel(i8 m,v8 a,v8 b){return (v8)(((i8)a&m)|((i8)b&~m));}  // m ? a : b
static inline v8 vmax(v8 a,v8 b){return sel(a>b,a,b);}
static inline v8 rnd(v8 x){const v8 c=set1(6755399441055744.);return (x+c)-c;}   // nearest integer; needs strict floating point, so never compile with -ffast-math
static inline v8 pow2(v8 n){return (v8)((__builtin_convertvector(n,i8)+1023)<<52);}

static inline v8 poly_exp(v8 r){                                     // sum_{k>=1} r^k/k!  = exp(r)-1, |r|<0.36
  v8 p=set1(1./6227020800.);
  const double c[]={1./479001600.,1./39916800.,1./3628800.,1./362880.,1./40320.,1./5040.,1./720.,1./120.,1./24.,1./6.,.5,1.};
  for(double a:c)p=p*r+a;
  return p*r;
}
static inline v8 vexp(v8 x){
  x=sel(x<-700.,set1(-700.),x);v8 n=rnd(x*1.4426950408889634);
  v8 r=(x-n*6.93147180369123816490e-01)-n*1.90821492927058770002e-10;
  return (poly_exp(r)+1.)*pow2(n);
}
static inline v8 vexpm1(v8 x){i8 small=(x<.35)&(x>-.35);return sel(small,poly_exp(sel(small,x,set1(0.))),vexp(x)-1.);}
static inline v8 vlog(v8 x){                                         // x>0, normal numbers
  i8 b=(i8)x;i8 e=((b>>52)&2047)-1023;v8 m=(v8)((b&0x000fffffffffffffLL)|0x3ff0000000000000LL);
  i8 big=m>1.4142135623730951;m=sel(big,m*.5,m);e=e-big;                 // big is -1 where true
  v8 f=(m-1.)/(m+1.),g=f*f,p=set1(1./23.);
  const double c[]={1./21.,1./19.,1./17.,1./15.,1./13.,1./11.,1./9.,1./7.,1./5.,1./3.,1.};
  for(double a:c)p=p*g+a;
  v8 k=__builtin_convertvector(e,v8);
  return k*6.93147180369123816490e-01+(2.*f*p+k*1.90821492927058770002e-10);
}
static inline v8 vsqrt(v8 x){v8 y=x;for(int l=0;l<W;l++)y[l]=__builtin_sqrt(x[l]);return y;}   // -fno-math-errno lets this vectorise
static inline v8 vasinh(v8 x){return vlog(x+vsqrt(x*x+1.));}                                 // x>=0
static inline void vsincos2pi(v8 u,v8&s,v8&c){                       // sin and cos of 2*pi*u, 0<=u<1
  v8 q=rnd(4.*u),r=(u-.25*q)*6.283185307179586,g=r*r;
  v8 a=set1(-1./1307674368000.),b=set1(1./20922789888000.);
  const double cs[]={1./6227020800.,-1./39916800.,1./362880.,-1./5040.,1./120.,-1./6.,1.};
  const double cc[]={-1./87178291200.,1./479001600.,-1./3628800.,1./40320.,-1./720.,1./24.,-.5,1.};
  for(double k:cs)a=a*g+k;
  for(double k:cc)b=b*g+k;
  a=a*r;
  i8 k=__builtin_convertvector(q,i8)&3;i8 odd=(k&1)==1;
  s=sel(odd,b,a);c=sel(odd,a,b);
  s=sel(k>=2,-s,s);c=sel((k==1)|(k==2),-c,c);
}

struct Rng{                                                          // xoshiro256++, one independent stream per lane
  u8 s[4];v8 spare;bool has=false;
  static uint64_t mix(uint64_t&x){uint64_t z=(x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
  Rng(uint64_t seed,uint64_t stream){
    for(int l=0;l<W;l++){uint64_t x=seed;uint64_t h=mix(x)^(stream*0x9e3779b97f4a7c15ULL+(uint64_t)l*0xd1342543de82ef95ULL);for(int k=0;k<4;k++)s[k][l]=mix(h);}
  }
  static inline u8 rotl(u8 x,int k){return (x<<k)|(x>>(64-k));}
  inline u8 next(){u8 r=rotl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;}
  inline v8 uniform(){return (v8)((next()>>12)|0x3ff0000000000000ULL)-1.+1.1102230246251565e-16;}  // in (0,1)
  inline v8 normal(){                                                // Box-Muller
    if(has){has=false;return spare;}
    v8 r=vsqrt(-2.*vlog(uniform())),s1,c1;vsincos2pi(uniform(),s1,c1);spare=r*s1;has=true;return r*c1;
  }
};
