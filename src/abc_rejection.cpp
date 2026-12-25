// Rejection ABC from the prior with one set of simulations shared by all outbreaks. Same model, summaries, distance and
// tolerance as abc_mcmc.cpp with kernel=0, so accepted draws are independent draws from the same ABC posterior:
// a check of the MCMC that involves no Markov chain, and a competitor when many outbreaks share one model.
// usage: abc_rejection in.bin out.bin simulations h seed stream cap
// Keeps the first `cap` accepted draws of every outbreak (these are independent draws) and counts all accepted ones.
// out.bin: per kept draw int32 outbreak, float distance, float summary difference[12], float z[121]
#include "abc_model.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace model;
int main(int c,char**a){
  if(c<8)return 1;FILE*f=fopen(a[1],"rb");int32_t n;if(!f||fread(&n,4,1,f)!=1)return 1;std::vector<double> Y((size_t)n*T);if(fread(Y.data(),8,Y.size(),f)!=Y.size())return 1;fclose(f);
  const long sims=atof(a[3]),cap=atol(a[7]);const double h=atof(a[4]),eps2=h*h*14.;const double k=KAPPA*10,A=2*std::sqrt(k-.5),C=1./(k-.75);
  auto scale=[&](v8 s){return A*vasinh(vsqrt((s+.375)*C));};
  std::vector<double> so((size_t)n*12);for(int i=0;i<n;i++)for(int b=0;b<12;b++){double q=0;for(int t=0;t<10;t++)q+=Y[(size_t)i*T+b*10+t];so[(size_t)i*12+b]=scale(set1(q))[0];}
  f=fopen(a[2],"wb");if(!f)return 1;Rng r(atol(a[5]),1000+atol(a[6]));auto t0=std::chrono::steady_clock::now();std::vector<long> hit(n,0);v8 z[P],s[12];
  for(long q=0;q<sims;q+=W){
    for(int j=0;j<P;j++)z[j]=r.normal();
    Sir e(z);for(int b=0;b<12;b++){v8 u=set1(0.);for(int t=0;t<10;t++)u+=Geo(e.day(z,b*10+t)).draw(r);s[b]=scale(u);}
    for(int i=0;i<n;i++){const double*o=&so[(size_t)i*12];v8 d=set1(0.);for(int b=0;b<12;b++){v8 u=s[b]-o[b];d+=u*u;}
      i8 ok=d<=eps2;for(int l=0;l<W;l++)if(ok[l]&&hit[i]++<cap){float v[134];v[0]=std::sqrt(d[l]);for(int b=0;b<12;b++)v[1+b]=s[b][l]-o[b];for(int j=0;j<P;j++)v[13+j]=z[j][l];int32_t id=i;fwrite(&id,4,1,f);if(fwrite(v,4,134,f)!=134)return 2;}}
  }
  fclose(f);printf("{\"simulations\":%ld,\"h\":%g,\"cap\":%ld,\"seconds\":%.1f,\"accepted\":[",sims,h,cap,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());for(int i=0;i<n;i++)printf("%s%ld",i?",":"",hit[i]);printf("]}\n");
}
