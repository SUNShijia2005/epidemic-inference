// Python interface to the simulator, used by the tests and by the design analysis.
#include "abc_model.hpp"
#include <vector>
using namespace model;
extern "C" void abc_curves(int n,const double*z,double*mu){
  for(int q=0;q<n;q+=W){v8 x[P],m[T];for(int l=0;l<W;l++){int r=q+l<n?q+l:n-1;for(int j=0;j<P;j++)x[j][l]=z[r*P+j];}
    curve(x,m);for(int l=0;l<W&&q+l<n;l++)for(int t=0;t<T;t++)mu[(q+l)*T+t]=m[t][l];}
}
extern "C" void abc_simulate(int n,const double*z,uint64_t seed,double*y){
  Rng rng(seed,0);for(int q=0;q<n;q+=W){v8 x[P],m[T];for(int l=0;l<W;l++){int r=q+l<n?q+l:n-1;for(int j=0;j<P;j++)x[j][l]=z[r*P+j];}
    curve(x,m);for(int t=0;t<T;t++){v8 d=Geo(m[t]).draw(rng);for(int l=0;l<W&&q+l<n;l++)y[(q+l)*T+t]=d[l];}}
}
extern "C" void abc_nb(int n,double mu,uint64_t seed,double*y){Rng r(seed,1);Geo g(set1(mu));for(int q=0;q<n;q+=W){v8 d=g.draw(r);for(int l=0;l<W&&q+l<n;l++)y[q+l]=d[l];}}
extern "C" void abc_normals(int n,uint64_t seed,double*y){Rng r(seed,2);for(int q=0;q<n;q+=W){v8 d=r.normal();for(int l=0;l<W&&q+l<n;l++)y[q+l]=d[l];}}
extern "C" void abc_math(int n,const double*x,double*e,double*m,double*g){for(int q=0;q<n;q+=W){v8 a;for(int l=0;l<W;l++)a[l]=x[q+l<n?q+l:n-1];v8 A=vexp(a),B=vexpm1(a),C=vlog(vexp(a));for(int l=0;l<W&&q+l<n;l++){e[q+l]=A[l];m[q+l]=B[l];g[q+l]=C[l];}}}
