#!/usr/bin/env python3
"""Small, deterministic verification of the optimized run-length engine.

These are software checks, not additional scientific Monte Carlo experiments.
Run: CHART_THREADS=8 python test_engine.py
The reference bisection regenerates full paths at every candidate threshold.
Independent Python recursions also check C++ stopping times from raw draws.
"""
from __future__ import annotations
import ctypes as ct
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import simulation
from simulation import Engine, make_engine

DRAW_CPP = r'''
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdint>
static uint64_t mix(uint64_t x) {x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
extern "C" void draws(int n,int horizon,int law,int scenario,double phi,uint64_t seed,const double* pop,int npop,double* out) {
 for(int r=0;r<n;r++) {
  std::mt19937_64 rng(mix(seed+uint64_t(r)));
  std::normal_distribution<double> normal(0.,1.);
  std::gamma_distribution<double> chi(2.5,2.);
  std::uniform_real_distribution<double> unif(0.,1.);
  std::exponential_distribution<double> expo(.25);
  auto draw=[&]() {
   if(law==0) return normal(rng);
   if(law==1) {double x=normal(rng);return x*std::sqrt(3./chi(rng));}
   if(law==2) return (std::exp(.6*normal(rng))-std::exp(.18))/std::sqrt((std::exp(.36)-1.)*std::exp(.36));
   if(law==3) {double s=unif(rng)<.05?3.:1.;return s*normal(rng)/std::sqrt(1.4);}
   return pop[std::min(npop-1,int(unif(rng)*npop))];
  };
  double last=0.;
  if(phi!=0.) for(int b=0;b<200;b++) last=phi*last+std::sqrt(1.-phi*phi)*draw();
  for(int t=0;t<horizon;t++) {
   double x=draw();
   if(phi!=0.) {last=phi*last+std::sqrt(1.-phi*phi)*x;x=last;}
   if(scenario==1) x*=1.2;
   else if(scenario==2) x*=1.5;
   else if(scenario==3) x+=.5;
   else if(scenario==4) x-=.5;
   else if(scenario==8) x*=1.35;
   else if(scenario>=5 && scenario<=7) {
    bool shocked=unif(rng)<.05;
    if(shocked) {if(scenario==5) x+=4.*normal(rng);else if(scenario==6) x+=expo(rng);else x-=expo(rng);}
   }
   out[r*horizon+t]=x;
  }
 }
}
'''


def manual_stopping_times(raw, engine, thresholds):
    """Literal mathematical recursions, with independently counted ties."""
    h=np.asarray(thresholds); out=np.zeros((len(raw),5),dtype=np.int32)
    m=len(engine.sb)
    for r,path in enumerate(raw):
        cp=cn=cm=up=down=0.; ew=engine.ewma0
        for t,x in enumerate(path,1):
            z=(x-engine.mu)/engine.sd; az=abs(z)
            pp=(1+np.count_nonzero(engine.sb>=z))/(m+1)
            pn=(1+np.count_nonzero(engine.sb<=z))/(m+1)
            pm=(1+np.count_nonzero(engine.ab>=az))/(m+1)
            cp=max(0.,cp-math.log(pp)-engine.k)
            cn=max(0.,cn-math.log(pn)-engine.k)
            cm=max(0.,cm-math.log(pm)-engine.k)
            up=max(0.,up+z-.5); down=max(0.,down-z-.5)
            ew=.8*ew+.2*az
            values=(max(cp,cn,cm),cm,max(up,down),ew,az)
            for j,value in enumerate(values):
                if np.isfinite(h[j]) and not out[r,j] and value>h[j]:out[r,j]=t
            if np.all((out[r]>0)|~np.isfinite(h)):break
        assert np.all((out[r]>0)|~np.isfinite(h)), 'Reference raw prefix too short'
    return out


def reference_calibrate(engine,law='t5',population=None,n=128,seed=12345,target=200.,phi=0.,active=None,iterations=15):
    """Original complete-path calibration, without cached-record queries."""
    active=np.ones(5,bool) if active is None else np.array(active,dtype=bool)
    lo=np.zeros(5);hi=np.array([9.,7.,6.,1.4,3.2 if law=='normal' else 4.5]);hi[~active]=np.inf
    if law=='empirical':
        a=np.unique(np.abs((np.asarray(population)-engine.mu)/engine.sd))
        survival=(len(population)-np.searchsorted(np.sort(np.abs((np.asarray(population)-engine.mu)/engine.sd)),a,side='right'))/len(population)
        valid=survival>0;j=np.argmin(np.abs(1/survival[valid]-target));hi[4]=lo[4]=float(a[valid][j])
    best=hi.copy();error=np.full(5,np.inf)
    for bracket in range(20):
        rl=engine.run(n,hi,law=law,seed=seed,population=population,phi=phi)
        means=rl.mean(axis=0);need=(means<target)&active
        if law=='empirical':need[4]=False
        diff=np.abs(means-target);better=diff<error;best[better]=hi[better];error[better]=diff[better]
        if not np.any(need):break
        lo[need]=hi[need];hi[need & np.array([1,1,1,0,0],bool)]*=1.25
        if need[3]:hi[3]+=.1
        if need[4]:hi[4]+=.3
    else:raise AssertionError('Reference bracketing failed')
    for _ in range(iterations):
        mid=(lo+hi)/2;mid[~active]=np.inf
        rl=engine.run(n,mid,law=law,seed=seed,population=population,phi=phi)
        means=rl.mean(axis=0);diff=np.abs(means-target);better=diff<error
        best[better]=mid[better];error[better]=diff[better]
        below=(means<target)&active;lo[below]=mid[below];hi[(~below)&active]=mid[(~below)&active]
    best[~active]=np.inf
    return best


def main():
    start=time.time();checks=[]
    # Deterministic crossings: raw CUSUM and EWMA equal the limit at t=1,
    # so strict '>' requires t=2. The Shewhart limit is exceeded at t=1.
    engine=Engine([-2.,-1.,0.,0.,1.,2.],0.,1.,0.)
    h=np.array([3.,3.,3.5,.8,3.99]);pop=np.array([4.])
    got=engine.run(8,h,law='empirical',population=pop,seed=100)
    assert np.array_equal(got,np.tile([4,4,2,2,1],(8,1))), got
    checks.append('deterministic strict crossings and tied reference ranks')
    try:engine.run(8,[np.inf]*4+[4.],law='empirical',population=pop,seed=100,cap=5)
    except RuntimeError as exc:assert 'path 1' in str(exc)
    else:raise AssertionError('Equality at the Shewhart boundary must not signal')
    checks.append('hard safety cap raises; equality is not an alarm')
    with tempfile.TemporaryDirectory(prefix='chart_raw_reference_') as td:
        source=Path(td)/'draw.cpp';library=Path(td)/'draw.so';source.write_text(DRAW_CPP)
        subprocess.run(['g++','-O2','-std=c++17','-shared','-fPIC',str(source),'-o',str(library)],check=True)
        lib=ct.CDLL(str(library));lib.draws.restype=None
        lib.draws.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_double,ct.c_uint64,ct.POINTER(ct.c_double),ct.c_int,ct.POINTER(ct.c_double)]
        cases=[('normal','null',0.),('t5','null',0.),('skew','shift_neg',0.),('contaminated','positive_shocks',0.),('t5','symmetric_shocks',.6),('t5','negative_shocks',.3),('empirical','scale135',0.)]
        for law,scenario,phi in cases:
            engine,_=make_engine('t5' if law=='empirical' else law,phi=phi)
            pop=np.array([-4.,-2.,-1.,0.,0.,.5,1.,2.,4.]) if law=='empirical' else np.array([],dtype=float)
            if law=='empirical':engine=Engine([-2.,-1.,0.,0.,1.,2.],0,1,1)
            raw=np.empty((24,6000),dtype=np.float64);h=np.array([4.,3.,2.,1.05,2.])
            lib.draws(len(raw),raw.shape[1],simulation.LAWS[law],simulation.SCENARIOS[scenario],phi,135791,simulation.dp(pop),len(pop),simulation.dp(raw))
            ref=manual_stopping_times(raw,engine,h)
            got=engine.run(len(raw),h,law,scenario,seed=135791,population=pop,phi=phi)
            assert np.array_equal(ref,got),(law,scenario,np.argwhere(ref!=got))
            checks.append(f'Python mathematical recursions match raw C++ draws: {law}, {scenario}, phi={phi}')
    for law,phi,k,active in [('t5',0.,1.1,None),('skew',0.,1.1,None),('t5',.6,1.1,None),('t5',0.,.8,[1,1,0,0,0])]:
        engine,_=make_engine(law,phi=phi,k=k)
        kw=dict(law=law,n=128,seed=246802,phi=phi,active=active)
        ref=reference_calibrate(engine,**kw);got=engine.calibrate(**kw)
        assert np.array_equal(ref,got),(law,phi,k,ref,got)
        checks.append(f'Cached calibration equals full-path bisection: {law}, phi={phi}, k={k}')
    engine=Engine([-2.,-1.,0.,0.,1.,2.],0.,1.,1.)
    pop=np.array([-4.,-1.,0.,0.,1.,4.,5.])
    kw=dict(law='empirical',population=pop,n=128,target=10.,seed=86420)
    assert np.array_equal(reference_calibrate(engine,**kw),engine.calibrate(**kw))
    checks.append('Cached calibration equals full-path bisection with empirical ties')
    report=dict(status='passed',purpose='Deterministic software verification, not scientific study results',checks=checks,elapsed_seconds=time.time()-start)
    target=Path(__file__).resolve().parent/'results'/'engine_tests.json';target.parent.mkdir(exist_ok=True);target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
