#!/usr/bin/env python3
"""Independent numerical and stopping-rule checks for the Vovk comparison."""
from pathlib import Path
import json
import math
import sys
import time
import numpy as np
from scipy.special import ndtri
import engine
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from simulation import make_engine, Engine as ExistingEngine

HERE=Path(__file__).resolve().parent

def main():
    start=time.time();checks=[];lib=engine.library()
    probabilities=np.unique(np.r_[np.geomspace(1e-100,.02,1000),np.linspace(.02,.98,2001),1-np.geomspace(1e-15,.02,1000)])
    got=np.zeros_like(probabilities);lib.quantiles(len(got),engine.dp(probabilities),engine.dp(got));want=ndtri(probabilities)
    error=float(np.max(np.abs(got-want)));assert error<2e-12,error
    checks.append(dict(name='Normal quantiles against scipy.special.ndtri',points=len(got),maximum_absolute_error=error))
    for bank in [np.array([-2.,-1.,0.,0.,1.,2.]),np.array([0.]),np.linspace(-3.,3.,1001)]:
        r=np.random.default_rng(654321);z=np.r_[[-3.,-2.,0.,0.,1.,3.,6.],r.normal(size=100)]
        us=r.uniform(size=len(z));ua=r.uniform(size=len(z));sb=np.sort(bank);ab=np.sort(abs(bank));out=np.zeros((len(z),12))
        lib.trace(len(z),len(bank),engine.dp(sb),engine.dp(ab),engine.dp(z),engine.dp(us),engine.dp(ua),engine.dp(out))
        ref=np.zeros_like(out);past=[list(sb),list(ab)];weights=np.full((2,3),1/3);q=np.zeros(5)
        for t,x in enumerate(z):
            lower=[];upper=[]
            for j,score in enumerate([x,abs(x)]):
                a=np.array(past[j]);u=[us[t],ua[t]][j];p=(np.sum(a<score)+u*(np.sum(a==score)+1))/(len(a)+1)
                pu=(np.sum(a>score)+(1-u)*(np.sum(a==score)+1))/(len(a)+1)
                lower.append(p);upper.append(pu);past[j].append(score)
                v=(.99*weights[j]+.01/3)*(1+np.array([-1,0,1])*(p-.5));g=v.sum();weights[j]=v/g;lg=math.log(g);q[j]=max(0,q[j]+lg);ref[t,j*3:j*3+3]=[p,lg,q[j]]
            inc=[.5*ndtri(lower[0])-.125,-.5*ndtri(lower[0])-.125,-math.log(1.2)+.5*(1-1/1.2**2)*ndtri(upper[1]/2)**2]
            for j in range(3):q[j+2]=max(0,q[j+2]+inc[j]);ref[t,6+2*j:8+2*j]=[inc[j],q[j+2]]
        assert np.allclose(ref,out,rtol=1e-12,atol=1e-12),np.max(abs(ref-out))
        checks.append(dict(name='Literal Python ranks, betting updates and reflected CUSUM agree',bank_size=len(bank),observations=len(z),includes_ties=True))
    for law,scenario in [('normal','null'),('t5','shift_pos'),('skew','shift_neg'),('contaminated','positive_shocks'),('t5','negative_shocks'),('t5','symmetric_shocks'),('empirical','scale135')]:
        old,_=make_engine('t5' if law=='empirical' else law,seed=202609240);new=engine.Engine(old)
        pop=np.array([-3.,-1.,0.,0.,.2,1.,2.,4.]) if law=='empirical' else None
        h=[4.,3.,np.inf,np.inf,np.inf];baseline=old.run(256,h,law=law,scenario=scenario,seed=445566,population=pop)
        supplemental=new.run(256,[4.,3.,1.,1.,1.,1.,1.],law=law,scenario=scenario,seed=445566,population=pop)
        assert np.array_equal(baseline[:,:2],supplemental[:,:2]),(law,scenario)
        checks.append(dict(name='Residual-path and original-chart equality',law=law,scenario=scenario,paths=256))
    old,_=make_engine('t5',seed=202609240);new=engine.Engine(old);upper=np.array([4.,3.,1.5,1.5,2.,2.,1.5]);handle=new.cache(128,upper,'t5',87654)
    try:
        for h in [upper,upper*.75,upper*.5]:
            direct=new.run(128,h,'t5',seed=87654);cached=new.query(handle,128,h);assert np.array_equal(direct,cached)
    finally:lib.free_cache(handle)
    checks.append(dict(name='Record-cache stopping times equal independently regenerated full paths',paths=128,threshold_vectors=3))
    # At a high threshold a safety cap must raise, never enter a censored ARL.
    try:new.run(16,[np.inf,np.inf,999.,999.,999.,999.,999.],'normal',seed=34,cap=2)
    except RuntimeError as exc:assert 'Hard safety cap' in str(exc)
    else:raise AssertionError('Safety cap did not raise')
    checks.append(dict(name='Hard safety cap raises before returning an estimate'))
    report=dict(status='passed',checks=checks,elapsed_seconds=time.time()-start)
    target=HERE/'results'/'engine_tests.json';target.parent.mkdir(exist_ok=True);target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
