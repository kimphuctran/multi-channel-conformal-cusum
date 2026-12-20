#!/usr/bin/env python3
"""Reproducible uncensored run-length experiments for fixed conformal CUSUM.
Requires Python 3, NumPy, pandas, and a C++17 compiler (g++).  All reported
simulation paths are followed to signal. A safety limit raises an exception;
it is never entered as an observed run length.  Run `python simulation.py`.

Shared API: Engine(bank_raw, mu, sd, ewma0, k=1.1).calibrate(...), .run(...).
The empirical law samples raw residuals with replacement. Its results describe
that empirical resampling law, not prospective performance on a time series.
"""
from __future__ import annotations
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CHARTS = ['3C-CRS','Magnitude-CRS','Two-sided-CUSUM','Absolute-EWMA','Absolute-Shewhart']
LAWS = {'normal':0,'t5':1,'skew':2,'contaminated':3,'empirical':4}
SCENARIOS = {'null':0,'scale120':1,'scale150':2,'shift_pos':3,'shift_neg':4,'symmetric_shocks':5,'positive_shocks':6,'negative_shocks':7,'scale135':8}
CPP = r'''
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <limits>
#include <omp.h>
struct Record { double value; int time; };
struct PathRecords { std::vector<Record> chart[5]; };
struct RecordCache { int n; double upper[5]; std::vector<PathRecords> paths; };
static inline void remember(RecordCache* cache, int r, int j, double value, int t) {
 if(!cache) return;
 auto& a=cache->paths[r].chart[j];
 if(a.empty() || value>a.back().value) a.push_back({value,t});
}
extern "C" void configure_threads(int n) { omp_set_dynamic(0); omp_set_num_threads(std::max(1,n)); }
static uint64_t mix(uint64_t x) { x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31); }
static int simulate(int n, int m, const double* sb, const double* ab,
 double mu, double sd, double ewma0, double k, const double* h, int law,
 int scenario, double phi, uint64_t seed, const double* population, int npop,
 int cap, int* output, RecordCache* cache) {
 std::vector<double> ev(m+1);
 for(int j=0;j<=m;j++) ev[j]=-std::log((1.+j)/(m+1.))-k;
 int status=n+1;
 #pragma omp parallel for schedule(dynamic,32) reduction(min:status)
 for(int r=0;r<n;r++) {
  std::mt19937_64 rng(mix(seed+uint64_t(r)));
  std::normal_distribution<double> normal(0.,1.);
  std::gamma_distribution<double> chi(2.5,2.);
  std::uniform_real_distribution<double> unif(0.,1.);
  std::exponential_distribution<double> expo(.25);
  auto draw=[&]() {
   if(law==0) return normal(rng);
   if(law==1) { double x=normal(rng); return x*std::sqrt(3./chi(rng)); }
   if(law==2) return (std::exp(.6*normal(rng))-std::exp(.18))/std::sqrt((std::exp(.36)-1.)*std::exp(.36));
   if(law==3) { double s=unif(rng)<.05?3.:1.; return s*normal(rng)/std::sqrt(1.4); }
   int j=std::min(npop-1,int(unif(rng)*npop)); return population[j];
  };
  double last=0.;
  if(phi!=0.) for(int b=0;b<200;b++) last=phi*last+std::sqrt(1.-phi*phi)*draw();
  double cp=0.,cn=0.,cm=0.,crp=0.,crn=0.,ew=ewma0;
  int remaining=0;
  for(int j=0;j<5;j++) { output[r*5+j]=0; if(std::isfinite(h[j])) remaining++; }
  for(int t=1;t<=cap && remaining;t++) {
   double x=draw();
   if(phi!=0.) { last=phi*last+std::sqrt(1.-phi*phi)*x; x=last; }
   if(scenario==1) x*=1.2;
   else if(scenario==2) x*=1.5;
   else if(scenario==3) x+=.5;
   else if(scenario==4) x-=.5;
   else if(scenario==8) x*=1.35;
   else if(scenario>=5 && scenario<=7) {
    bool contaminated=unif(rng)<.05;
    if(contaminated) { if(scenario==5) x+=4.*normal(rng); else if(scenario==6) x+=expo(rng); else x-=expo(rng); }
   }
   double z=(x-mu)/sd;
   double az=std::abs(z);
   bool c0=std::isfinite(h[0]) && !output[r*5],c1=std::isfinite(h[1]) && !output[r*5+1];
   if(c0 || c1) {
    int nm=m-int(std::lower_bound(ab,ab+m,az)-ab);
    cm=std::max(0.,cm+ev[nm]);
    if(c0) {
     int npos=m-int(std::lower_bound(sb,sb+m,z)-sb);
     int nneg=int(std::upper_bound(sb,sb+m,z)-sb);
     cp=std::max(0.,cp+ev[npos]); cn=std::max(0.,cn+ev[nneg]);
     remember(cache,r,0,std::max(cm,std::max(cp,cn)),t);
     if(std::max(cm,std::max(cp,cn))>h[0]) { output[r*5]=t; remaining--; }
    }
    if(c1) remember(cache,r,1,cm,t);
    if(c1 && cm>h[1]) { output[r*5+1]=t; remaining--; }
   }
   if(std::isfinite(h[2]) && !output[r*5+2]) {
    crp=std::max(0.,crp+z-.5); crn=std::max(0.,crn-z-.5);
    remember(cache,r,2,std::max(crp,crn),t);
    if(std::max(crp,crn)>h[2]) { output[r*5+2]=t; remaining--; }
   }
   if(std::isfinite(h[3]) && !output[r*5+3]) {
    ew=.8*ew+.2*az;
    remember(cache,r,3,ew,t);
    if(ew>h[3]) { output[r*5+3]=t; remaining--; }
   }
   if(std::isfinite(h[4]) && !output[r*5+4]) {
    remember(cache,r,4,az,t);
    if(az>h[4]) { output[r*5+4]=t; remaining--; }
   }
  }
  if(remaining) status=std::min(status,r+1);
 }
 return status==n+1?0:status;
}
extern "C" int run_charts(int n, int m, const double* sb, const double* ab,
 double mu, double sd, double ewma0, double k, const double* h, int law,
 int scenario, double phi, uint64_t seed, const double* population, int npop,
 int cap, int* output) {
 return simulate(n,m,sb,ab,mu,sd,ewma0,k,h,law,scenario,phi,seed,population,npop,cap,output,nullptr);
}
extern "C" void* build_cache(int n, int m, const double* sb, const double* ab,
 double mu, double sd, double ewma0, double k, const double* h, int law,
 int scenario, double phi, uint64_t seed, const double* population, int npop,
 int cap, int* status) {
 RecordCache* cache=new RecordCache;
 cache->n=n; std::copy(h,h+5,cache->upper); cache->paths.resize(n);
 std::vector<int> output(size_t(n)*5);
 *status=simulate(n,m,sb,ab,mu,sd,ewma0,k,h,law,scenario,phi,seed,population,npop,cap,output.data(),cache);
 if(*status) { delete cache; return nullptr; }
 return cache;
}
extern "C" int query_cache(void* handle, const double* h, int* output) {
 auto* cache=static_cast<RecordCache*>(handle);
 for(int j=0;j<5;j++) if(std::isfinite(h[j]) && (!std::isfinite(cache->upper[j]) || h[j]>cache->upper[j])) return j+1;
 #pragma omp parallel for schedule(static)
 for(int r=0;r<cache->n;r++) for(int j=0;j<5;j++) {
  output[r*5+j]=0;
  if(!std::isfinite(h[j])) continue;
  const auto& a=cache->paths[r].chart[j];
  auto p=std::upper_bound(a.begin(),a.end(),h[j],[](double x,const Record& y){return x<y.value;});
  output[r*5+j]=p==a.end()?-1:p->time;
 }
 return 0;
}
extern "C" void free_cache(void* handle) { delete static_cast<RecordCache*>(handle); }
'''

def _library():
    digest=hashlib.sha256(CPP.encode()).hexdigest()[:12]
    lib=ROOT/f'_charts_{digest}.so'
    if not lib.exists():
        source=ROOT/f'_charts_{digest}.cpp'; source.write_text(CPP)
        subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-shared','-fPIC',str(source),'-o',str(lib)],check=True)
    x=ct.CDLL(str(lib)); x.run_charts.restype=ct.c_int
    x.run_charts.argtypes=[ct.c_int,ct.c_int,ct.POINTER(ct.c_double),ct.POINTER(ct.c_double),ct.c_double,ct.c_double,ct.c_double,ct.c_double,ct.POINTER(ct.c_double),ct.c_int,ct.c_int,ct.c_double,ct.c_uint64,ct.POINTER(ct.c_double),ct.c_int,ct.c_int,ct.POINTER(ct.c_int)]
    x.configure_threads.argtypes=[ct.c_int]; x.configure_threads.restype=None
    x.configure_threads(int(os.environ.get('CHART_THREADS','1')))
    x.build_cache.argtypes=x.run_charts.argtypes; x.build_cache.restype=ct.c_void_p
    x.query_cache.argtypes=[ct.c_void_p,ct.POINTER(ct.c_double),ct.POINTER(ct.c_int)]; x.query_cache.restype=ct.c_int
    x.free_cache.argtypes=[ct.c_void_p]; x.free_cache.restype=None
    return x
_LIB=None

def dp(x): return x.ctypes.data_as(ct.POINTER(ct.c_double))

class Engine:
    def __init__(self,bank_raw,mu,sd,ewma0,k=1.1):
        if sd<=0: raise ValueError('Positive preprocessing standard deviation required')
        self.mu=float(mu); self.sd=float(sd); self.ewma0=float(ewma0); self.k=float(k)
        b=(np.asarray(bank_raw,dtype=float)-mu)/sd
        self.sb=np.sort(b).astype('float64'); self.ab=np.sort(np.abs(b)).astype('float64')
        self.calibration_diagnostics=[]
    def run(self,n,thresholds,law='t5',scenario='null',seed=2026092401,population=None,phi=0.,cap=1000000):
        global _LIB
        if _LIB is None: _LIB=_library()
        h=np.ascontiguousarray(thresholds,dtype=np.float64)
        if len(h)!=5: raise ValueError('Five thresholds required')
        pop=np.ascontiguousarray([] if population is None else population,dtype=np.float64)
        if law=='empirical' and len(pop)==0: raise ValueError('Empirical law needs a population')
        out=np.zeros((n,5),dtype=np.int32)
        status=_LIB.run_charts(n,len(self.sb),dp(self.sb),dp(self.ab),self.mu,self.sd,self.ewma0,self.k,dp(h),LAWS[law],SCENARIOS[scenario],phi,int(seed),dp(pop),len(pop),cap,out.ctypes.data_as(ct.POINTER(ct.c_int)))
        if status: raise RuntimeError(f'Hard safety cap {cap} reached at path {status}; no ARL estimate produced')
        return out
    def _cache(self,n,thresholds,law,seed,population=None,phi=0.,cap=1000000):
        """Cache exact record values/times up to each chart's upper limit.

        Querying a lower limit then uses its first strictly larger record.
        RNG consumption and all recursions are identical to run(), with no
        approximation of the statistic, stopping time, or threshold.
        """
        global _LIB
        if _LIB is None: _LIB=_library()
        h=np.ascontiguousarray(thresholds,dtype=np.float64)
        pop=np.ascontiguousarray([] if population is None else population,dtype=np.float64)
        if law=='empirical' and len(pop)==0: raise ValueError('Empirical law needs a population')
        status=ct.c_int()
        handle=_LIB.build_cache(n,len(self.sb),dp(self.sb),dp(self.ab),self.mu,self.sd,self.ewma0,self.k,dp(h),LAWS[law],0,phi,int(seed),dp(pop),len(pop),cap,ct.byref(status))
        if status.value or not handle: raise RuntimeError(f'Hard safety cap {cap} reached at path {status.value}; no calibration produced')
        return handle
    @staticmethod
    def _query_cache(handle,n,thresholds):
        h=np.ascontiguousarray(thresholds,dtype=np.float64)
        out=np.zeros((n,5),dtype=np.int32)
        status=_LIB.query_cache(handle,dp(h),out.ctypes.data_as(ct.POINTER(ct.c_int)))
        if status or np.any(out<0): raise RuntimeError('Threshold outside complete record-cache range')
        return out
    def calibrate(self,law='t5',population=None,n=200000,seed=2026092401,target=200.,phi=0.,active=None,iterations=15):
        active=np.ones(5,bool) if active is None else np.array(active,dtype=bool)
        lo=np.zeros(5); hi=np.array([9.,7.,6.,1.4,3.2 if law=='normal' else 4.5]); hi[~active]=np.inf
        if law=='empirical':
            a=np.unique(np.abs((np.asarray(population)-self.mu)/self.sd))
            survival=(len(population)-np.searchsorted(np.sort(np.abs((np.asarray(population)-self.mu)/self.sd)),a,side='right'))/len(population)
            valid=survival>0
            j=np.argmin(np.abs(1/survival[valid]-target)); hsw=float(a[valid][j])
            hi[4]=hsw; lo[4]=hsw
        best=hi.copy(); error=np.full(5,np.inf)
        for bracket in range(20):
            rl=self.run(n,hi,law=law,seed=seed,population=population,phi=phi)
            means=rl.mean(axis=0); need=(means<target)&active
            if law=='empirical': need[4]=False
            diff=np.abs(means-target)
            better=diff<error; best[better]=hi[better]; error[better]=diff[better]
            if not np.any(need): break
            lo[need]=hi[need]
            hi[need & np.array([1,1,1,0,0],bool)]*=1.25
            if need[3]: hi[3]+=.1
            if need[4]: hi[4]+=.3
        else: raise RuntimeError('Could not bracket control limits')
        handle=self._cache(n,hi,law,seed,population,phi)
        try:
            for it in range(iterations):
                mid=(lo+hi)/2; mid[~active]=np.inf
                rl=self._query_cache(handle,n,mid)
                means=rl.mean(axis=0); diff=np.abs(means-target)
                better=diff<error; best[better]=mid[better]; error[better]=diff[better]
                below=(means<target)&active; lo[below]=mid[below]; hi[(~below)&active]=mid[(~below)&active]
            best[~active]=np.inf
            rl=self._query_cache(handle,n,best)
        finally:
            _LIB.free_cache(handle)
        self.calibration_diagnostics=self.summary(rl,best,phase='search',law=law,phi=phi,k=self.k,m=len(self.sb),seed=seed)
        return best
    @staticmethod
    def summary(rl,thresholds,**metadata):
        rows=[]
        for j,c in enumerate(CHARTS):
            if not np.isfinite(thresholds[j]): continue
            x=rl[:,j].astype(float); mean=float(x.mean()); se=float(x.std(ddof=1)/np.sqrt(len(x)))
            rows.append(dict(metadata,chart=c,n=len(x),h=float(thresholds[j]),arl=mean,mcse=se,ci_low=mean-1.96*se,ci_high=mean+1.96*se,median=float(np.median(x)),p_gt1000=float(np.mean(x>1000)),mean_min1000=float(np.minimum(x,1000).mean()),truncation_bias=mean-float(np.minimum(x,1000).mean()),max_run=int(x.max())))
        return rows

def sample(rng,n,law,phi=0.):
    if law=='normal': x=rng.normal(size=n+200 if phi else n)
    elif law=='t5': x=rng.standard_t(5,size=n+200 if phi else n)*np.sqrt(3/5)
    elif law=='skew': x=(rng.lognormal(0,.6,size=n)-np.exp(.18))/np.sqrt((np.exp(.36)-1)*np.exp(.36))
    elif law=='contaminated': x=rng.normal(size=n)*np.where(rng.random(n)<.05,3,1)/np.sqrt(1.4)
    else: raise ValueError(law)
    if phi:
        last=0.; a=np.sqrt(1-phi*phi); y=[]
        for e in x: last=phi*last+a*e; y.append(last)
        return np.array(y[200:])
    return x

def make_engine(law,m=1000,k=1.1,seed=20260924,phi=0.):
    # Independent streams and separate observations for preprocessing and bank.
    s=np.random.SeedSequence(seed).spawn(2)
    pre=sample(np.random.default_rng(s[0]),2000,law,phi)
    bank=sample(np.random.default_rng(s[1]),m,law,phi)
    mu=pre.mean(); sd=pre.std(ddof=1); ewma0=np.mean(np.abs((pre-mu)/sd))
    return Engine(bank,mu,sd,ewma0,k),dict(mu=float(mu),sd=float(sd),ewma0=float(ewma0),bank_seed=seed,preprocess_n=2000,bank_n=m)

def main():
    """Run the complete 200,000-path protocol through its canonical driver."""
    from rerun_200k import main as run_protocol
    run_protocol()

if __name__ == '__main__':
    main()
