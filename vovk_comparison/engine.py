#!/usr/bin/env python3
"""Direct comparison with Simple Jumper conformal CUSUM.

Implements the betting algorithm in Vovk et al. (2021), Algorithm 1, with
J=0.01, and its conformal-CUSUM stopping rule. Sequential randomized ranks
include the initial calibration sample and every monitored observation.
Residual generation matches ../simulation.py. Rank randomization has separate
path-specific RNGs and therefore never changes a shared residual path.
"""
from __future__ import annotations
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from simulation import LAWS, SCENARIOS
CHARTS=['3C-CRS','Magnitude-CRS','Vovk-SJ-signed','Vovk-SJ-magnitude','Vovk-CAO-positive','Vovk-CAO-negative','Vovk-CAO-scale']
NCHARTS=len(CHARTS)
CPP=r'''
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <limits>
#include <omp.h>
static const int NC=7;
static double open_probability(double p){return std::max(std::nextafter(0.,1.),std::min(std::nextafter(1.,0.),p));}
static double normal_quantile(double p){
 p=open_probability(p);double x,q,r;
 const double a1=-3.969683028665376e+01,a2=2.209460984245205e+02,a3=-2.759285104469687e+02,a4=1.383577518672690e+02,a5=-3.066479806614716e+01,a6=2.506628277459239e+00;
 const double b1=-5.447609879822406e+01,b2=1.615858368580409e+02,b3=-1.556989798598866e+02,b4=6.680131188771972e+01,b5=-1.328068155288572e+01;
 const double c1=-7.784894002430293e-03,c2=-3.223964580411365e-01,c3=-2.400758277161838e+00,c4=-2.549732539343734e+00,c5=4.374664141464968e+00,c6=2.938163982698783e+00;
 const double d1=7.784695709041462e-03,d2=3.224671290700398e-01,d3=2.445134137142996e+00,d4=3.754408661907416e+00;
 if(p<.02425){q=std::sqrt(-2.*std::log(p));x=(((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q+c6)/((((d1*q+d2)*q+d3)*q+d4)*q+1.);}
 else if(p>1.-.02425){q=std::sqrt(-2.*std::log1p(-p));x=-(((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q+c6)/((((d1*q+d2)*q+d3)*q+d4)*q+1.);}
 else{q=p-.5;r=q*q;x=((((((a1*r+a2)*r+a3)*r+a4)*r+a5)*r+a6)*q)/(((((b1*r+b2)*r+b3)*r+b4)*r+b5)*r+1.);}
 // Halley correction uses the smaller normal tail, avoiding cancellation.
 double e=x<0.?.5*std::erfc(-x/std::sqrt(2.))-p:(1.-p)-.5*std::erfc(x/std::sqrt(2.));
 double u=e*std::sqrt(2.*std::acos(-1.))*std::exp(.5*x*x);
 if(std::isfinite(u))x-=u/(1.+.5*x*u);
 return x;
}
extern "C" void quantiles(int n,const double* p,double* out){for(int j=0;j<n;j++)out[j]=normal_quantile(p[j]);}
struct Record { double value; int time; };
struct PathRecords { std::vector<Record> chart[NC]; };
struct RecordCache { int n; double upper[NC]; std::vector<PathRecords> paths; };
static uint64_t mix(uint64_t x) {x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
static inline void remember(RecordCache* cache,int r,int j,double x,int t) {
 if(!cache)return;auto& a=cache->paths[r].chart[j];if(a.empty()||x>a.back().value)a.push_back({x,t});
}
struct SequentialRanks {
 const double* bank;int m;std::vector<double> previous;
 SequentialRanks(const double* b,int size):bank(b),m(size) {previous.reserve(512);}
 double step(double x,double u,double* upper=nullptr) {
  auto bl=std::lower_bound(bank,bank+m,x),bu=std::upper_bound(bank,bank+m,x);
  auto pl=std::lower_bound(previous.begin(),previous.end(),x),pu=std::upper_bound(previous.begin(),previous.end(),x);
  double lower=(bl-bank)+(pl-previous.begin());
  double equal=(bu-bl)+(pu-pl)+1.;
  double total=m+previous.size()+1.;double p=(lower+u*equal)/total;
  if(upper)*upper=open_probability((total-lower-equal+(1.-u)*equal)/total);
  previous.insert(pu,x);return open_probability(p);
 }
};
struct SimpleJumper {
 double w[3]={1./3.,1./3.,1./3.};double q=0.;
 double step(double p) {
  double v[3],g=0.;for(int j=0;j<3;j++){v[j]=(.99*w[j]+.01/3.)*(1.+(j-1)*(p-.5));g+=v[j];}
  for(int j=0;j<3;j++)w[j]=v[j]/g;
  double lg=std::log(g);q=std::max(0.,q+lg);return lg;
 }
};
extern "C" void configure_threads(int n){omp_set_dynamic(0);omp_set_num_threads(std::max(1,n));}
static int simulate(int n,int m,const double* sb,const double* ab,double mu,double sd,double k,const double* h,int law,int scenario,uint64_t seed,uint64_t signed_seed,uint64_t abs_seed,const double* pop,int npop,int cap,int* out,RecordCache* cache) {
 std::vector<double> ev(m+1);for(int j=0;j<=m;j++)ev[j]=-std::log((1.+j)/(m+1.))-k;
 int status=n+1;
 #pragma omp parallel for schedule(dynamic,32) reduction(min:status)
 for(int r=0;r<n;r++) {
  std::mt19937_64 rng(mix(seed+uint64_t(r))), rngs(mix(signed_seed+uint64_t(r))), rnga(mix(abs_seed+uint64_t(r)));
  std::normal_distribution<double> normal(0.,1.);std::gamma_distribution<double> chi(2.5,2.);
  std::uniform_real_distribution<double> unif(0.,1.);std::exponential_distribution<double> expo(.25);
  auto draw=[&](){if(law==0)return normal(rng);if(law==1){double x=normal(rng);return x*std::sqrt(3./chi(rng));}if(law==2)return (std::exp(.6*normal(rng))-std::exp(.18))/std::sqrt((std::exp(.36)-1.)*std::exp(.36));if(law==3){double s=unif(rng)<.05?3.:1.;return s*normal(rng)/std::sqrt(1.4);}return pop[std::min(npop-1,int(unif(rng)*npop))];};
  double cp=0.,cn=0.,cm=0.,cao[3]={0.,0.,0.};SimpleJumper sj[2];SequentialRanks ranks[2]={{sb,m},{ab,m}};
  int remaining=0;for(int j=0;j<NC;j++){out[r*NC+j]=0;if(std::isfinite(h[j]))remaining++;}
  for(int t=1;t<=cap && remaining;t++) {
   double x=draw();if(scenario==1)x*=1.2;else if(scenario==2)x*=1.5;else if(scenario==3)x+=.5;else if(scenario==4)x-=.5;else if(scenario==8)x*=1.35;
   else if(scenario>=5 && scenario<=7){bool shocked=unif(rng)<.05;if(shocked){if(scenario==5)x+=4.*normal(rng);else if(scenario==6)x+=expo(rng);else x-=expo(rng);}}
   double z=(x-mu)/sd,az=std::abs(z);
   bool c0=std::isfinite(h[0])&&!out[r*NC],c1=std::isfinite(h[1])&&!out[r*NC+1];
   if(c0||c1){int nm=m-int(std::lower_bound(ab,ab+m,az)-ab);cm=std::max(0.,cm+ev[nm]);
    if(c0){int np=m-int(std::lower_bound(sb,sb+m,z)-sb),nn=int(std::upper_bound(sb,sb+m,z)-sb);cp=std::max(0.,cp+ev[np]);cn=std::max(0.,cn+ev[nn]);double q=std::max(cm,std::max(cp,cn));remember(cache,r,0,q,t);if(q>h[0]){out[r*NC]=t;remaining--;}}
    if(c1){remember(cache,r,1,cm,t);if(cm>h[1]){out[r*NC+1]=t;remaining--;}}
   }
   auto alive=[&](int j){return std::isfinite(h[j])&&!out[r*NC+j];};
   auto check=[&](int j,double q){remember(cache,r,j,q,t);if(q>h[j]){out[r*NC+j]=t;remaining--;}};
   if(alive(2)||alive(4)||alive(5)){
    double pu;double p=ranks[0].step(z,unif(rngs),&pu);
    if(alive(2)){sj[0].step(p);check(2,sj[0].q);}
    if(alive(4)||alive(5)){double nq=p<=.5?normal_quantile(p):-normal_quantile(pu);
     if(alive(4)){cao[0]=std::max(0.,cao[0]+.5*nq-.125);check(4,cao[0]);}
     if(alive(5)){cao[1]=std::max(0.,cao[1]-.5*nq-.125);check(5,cao[1]);}
    }
   }
   if(alive(3)||alive(6)){
    double pu;double p=ranks[1].step(az,unif(rnga),&pu);
    if(alive(3)){sj[1].step(p);check(3,sj[1].q);}
    if(alive(6)){double nq=normal_quantile(pu/2.);cao[2]=std::max(0.,cao[2]-std::log(1.2)+.5*(1.-1./(1.2*1.2))*nq*nq);check(6,cao[2]);}
   }
  }
  if(remaining)status=std::min(status,r+1);
 }
 return status==n+1?0:status;
}
extern "C" int run_charts(int n,int m,const double* sb,const double* ab,double mu,double sd,double k,const double* h,int law,int scenario,uint64_t seed,uint64_t signed_seed,uint64_t abs_seed,const double* pop,int npop,int cap,int* out){return simulate(n,m,sb,ab,mu,sd,k,h,law,scenario,seed,signed_seed,abs_seed,pop,npop,cap,out,nullptr);}
extern "C" void* build_cache(int n,int m,const double* sb,const double* ab,double mu,double sd,double k,const double* h,int law,int scenario,uint64_t seed,uint64_t signed_seed,uint64_t abs_seed,const double* pop,int npop,int cap,int* status){RecordCache* cache=new RecordCache;cache->n=n;std::copy(h,h+NC,cache->upper);cache->paths.resize(n);std::vector<int> out(size_t(n)*NC);*status=simulate(n,m,sb,ab,mu,sd,k,h,law,scenario,seed,signed_seed,abs_seed,pop,npop,cap,out.data(),cache);if(*status){delete cache;return nullptr;}return cache;}
extern "C" int query_cache(void* handle,const double* h,int* out){auto* cache=static_cast<RecordCache*>(handle);for(int j=0;j<NC;j++)if(std::isfinite(h[j])&&(!std::isfinite(cache->upper[j])||h[j]>cache->upper[j]))return j+1;
 #pragma omp parallel for schedule(static)
 for(int r=0;r<cache->n;r++)for(int j=0;j<NC;j++){out[r*NC+j]=0;if(!std::isfinite(h[j]))continue;const auto&a=cache->paths[r].chart[j];auto p=std::upper_bound(a.begin(),a.end(),h[j],[](double x,const Record& y){return x<y.value;});out[r*NC+j]=p==a.end()?-1:p->time;}return 0;}
extern "C" void free_cache(void* handle){delete static_cast<RecordCache*>(handle);}
extern "C" void trace(int n,int m,const double* sb,const double* ab,const double* z,const double* us,const double* ua,double* out){SequentialRanks ranks[2]={{sb,m},{ab,m}};SimpleJumper sj[2];double cao[3]={0.,0.,0.};for(int t=0;t<n;t++){double pu[2],p[2];for(int j=0;j<2;j++){p[j]=ranks[j].step(j==0?z[t]:std::abs(z[t]),j==0?us[t]:ua[t],&pu[j]);double lg=sj[j].step(p[j]);out[t*12+j*3]=p[j];out[t*12+j*3+1]=lg;out[t*12+j*3+2]=sj[j].q;}
 double nq=p[0]<=.5?normal_quantile(p[0]):-normal_quantile(pu[0]),sq=normal_quantile(pu[1]/2.);double inc[3]={.5*nq-.125,-.5*nq-.125,-std::log(1.2)+.5*(1.-1./(1.2*1.2))*sq*sq};for(int j=0;j<3;j++){cao[j]=std::max(0.,cao[j]+inc[j]);out[t*12+6+2*j]=inc[j];out[t*12+7+2*j]=cao[j];}}}
'''

def dp(a):return a.ctypes.data_as(ct.POINTER(ct.c_double))
def ip(a):return a.ctypes.data_as(ct.POINTER(ct.c_int))
_LIB=None
def library():
    global _LIB
    if _LIB is not None:return _LIB
    digest=hashlib.sha256(CPP.encode()).hexdigest()[:12]
    libpath=HERE/f'_vovk_{digest}.so'
    if not libpath.exists():
        src=HERE/f'_vovk_{digest}.cpp';src.write_text(CPP)
        subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-shared','-fPIC',str(src),'-o',str(libpath)],check=True)
    lib=ct.CDLL(str(libpath));D=ct.POINTER(ct.c_double);I=ct.POINTER(ct.c_int)
    args=[ct.c_int,ct.c_int,D,D,ct.c_double,ct.c_double,ct.c_double,D,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64,D,ct.c_int,ct.c_int,I]
    lib.run_charts.argtypes=args;lib.run_charts.restype=ct.c_int
    lib.build_cache.argtypes=args;lib.build_cache.restype=ct.c_void_p
    lib.query_cache.argtypes=[ct.c_void_p,D,I];lib.query_cache.restype=ct.c_int
    lib.free_cache.argtypes=[ct.c_void_p];lib.free_cache.restype=None
    lib.configure_threads.argtypes=[ct.c_int];lib.configure_threads(int(os.environ.get('CHART_THREADS','8')))
    lib.trace.argtypes=[ct.c_int,ct.c_int,D,D,D,D,D,D];lib.trace.restype=None
    lib.quantiles.argtypes=[ct.c_int,D,D];lib.quantiles.restype=None
    _LIB=lib;return lib

class Engine:
    def __init__(self,existing):
        self.mu=existing.mu;self.sd=existing.sd;self.k=existing.k
        self.sb=existing.sb.copy();self.ab=existing.ab.copy();self.calibration=[]
    def arguments(self,n,h,law,scenario,seed,population,cap):
        h=np.ascontiguousarray(h,dtype='float64');pop=np.ascontiguousarray([] if population is None else population,dtype='float64')
        if len(h)!=NCHARTS:raise ValueError('Wrong threshold count')
        if law=='empirical' and not len(pop):raise ValueError('Empirical population missing')
        # Three disjoint seed-key namespaces; same SplitMix64 transformation.
        return [n,len(self.sb),dp(self.sb),dp(self.ab),self.mu,self.sd,self.k,dp(h),LAWS[law],SCENARIOS[scenario],seed,seed+10**13,seed+2*10**13,dp(pop),len(pop),cap],(h,pop)
    def run(self,n,h,law,scenario='null',seed=12345,population=None,cap=1000000):
        lib=library();args,keep=self.arguments(n,h,law,scenario,seed,population,cap);out=np.zeros((n,NCHARTS),dtype='int32')
        status=lib.run_charts(*args,ip(out))
        if status:raise RuntimeError(f'Hard safety cap {cap} at path {status}; no estimate produced')
        return out
    def cache(self,n,h,law,seed,population=None,cap=1000000):
        args,keep=self.arguments(n,h,law,'null',seed,population,cap);status=ct.c_int();handle=library().build_cache(*args,ct.byref(status))
        if status.value or not handle:raise RuntimeError(f'Hard safety cap {cap} at path {status.value}; no cache produced')
        return handle
    @staticmethod
    def query(handle,n,h):
        h=np.ascontiguousarray(h,dtype='float64');out=np.zeros((n,NCHARTS),dtype='int32')
        status=library().query_cache(handle,dp(h),ip(out))
        if status or np.any(out<0):raise RuntimeError('Cache threshold outside range')
        return out
    def calibrate(self,law,n,seed,population=None,target=200.,iterations=18):
        active=np.array([False,False,True,True,True,True,True]);lo=np.zeros(NCHARTS);hi=np.array([np.inf,np.inf,1.,1.,2.,2.,1.]);best=hi.copy();err=np.full(NCHARTS,np.inf)
        for bracket in range(20):
            rl=self.run(n,hi,law,seed=seed,population=population);means=rl.mean(axis=0);dif=np.abs(means-target);better=active&(dif<err);best[better]=hi[better];err[better]=dif[better]
            need=active&(means<target)
            if not np.any(need):break
            lo[need]=hi[need];hi[need]*=1.5
        else:raise RuntimeError('Cannot bracket Vovk thresholds')
        handle=self.cache(n,hi,law,seed,population)
        try:
            for _ in range(iterations):
                mid=(lo+hi)/2;mid[~active]=np.inf;rl=self.query(handle,n,mid);means=rl.mean(axis=0);dif=np.abs(means-target);better=active&(dif<err);best[better]=mid[better];err[better]=dif[better];below=active&(means<target);lo[below]=mid[below];hi[active&~below]=mid[active&~below]
            rl=self.query(handle,n,best)
        finally:library().free_cache(handle)
        self.calibration=summary(rl,best,law=law,phase='search',seed=seed)
        return best

def summary(rl,h,**meta):
    rows=[]
    for j,name in enumerate(CHARTS):
        if not np.isfinite(h[j]):continue
        x=rl[:,j].astype(float);a=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(len(x)))
        rows.append(dict(meta,chart=name,n=len(x),h=float(h[j]),arl=a,mcse=se,ci_low=a-1.96*se,ci_high=a+1.96*se,median=float(np.median(x)),p_gt1000=float(np.mean(x>1000)),max_run=int(x.max())))
    return rows
