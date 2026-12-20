#!/usr/bin/env python3
"""Execute 200,000 complete paths for search and independent validation.

Stream namespaces reserve one million integer path keys per phase/scenario.
Checkpoints contain genuine computed outputs and permit interruption recovery.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from simulation import Engine, CHARTS, SCENARIOS, make_engine, sample

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
CHECK=OUT/'checkpoints_200k'
N=200_000
BASE=1_000_000_000_000
STRIDE=1_000_000

def seed(stream):
    return BASE+int(stream)*STRIDE

def paired(rl,h,**meta):
    result=[]
    x=rl[:,0].astype(float)
    for j,name in enumerate(CHARTS[1:],1):
        if not np.isfinite(h[j]): continue
        y=rl[:,j].astype(float);d=x-y
        mean=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(len(d)))
        result.append(dict(meta,chart_a=CHARTS[0],chart_b=name,n=len(d),
            difference_arl_a_minus_b=mean,mcse_difference=se,
            ci_low=mean-1.96*se,ci_high=mean+1.96*se,
            sample_covariance=float(np.cov(x,y,ddof=1)[0,1])))
    return result

def task(spec):
    start=time.time();name=spec['name'];cp=CHECK/(name+'.json')
    if spec.get('resume',False) and cp.exists():
        old=json.loads(cp.read_text())
        if old.get('n')==N and old.get('finished') is True:return old
    law=spec.get('law','t5');m=spec.get('m',1000);k=spec.get('k',1.1);phi=spec.get('phi',0.)
    eng,config=make_engine(law,m,k,spec['bankseed'],phi)
    searchstream=spec['stream'];streams=[];cal=[];rows=[];pairs=[];hist={};hashes={}
    if spec.get('bank') is not None:
        bank=sample(np.random.default_rng(202609300+spec['bank']),1000,'t5')
        eng=Engine(bank,eng.mu,eng.sd,eng.ewma0,k)
        config['bank_seed']=202609300+spec['bank']
    designlaw=law;population=None;designphi=phi
    if spec.get('iid_ar'):
        designlaw='empirical';designphi=0.
        population=sample(np.random.default_rng(spec['marginal_seed']),200000,law,phi)
    h=eng.calibrate(law=designlaw,population=population,n=N,seed=seed(searchstream),
                    phi=designphi,active=spec.get('active'))
    streams.append(dict(stream_id=searchstream,phase='search',seed=seed(searchstream),n=N))
    cal.extend([dict(experiment=spec.get('search_name',name),**r) for r in eng.calibration_diagnostics])
    scenarios=spec['scenarios']
    def run_scenario(scenario,thresholds,stream,calibration=None):
        key=scenario if calibration is None else calibration
        print(f'START {name} {key} N={N}',flush=True)
        rl=eng.run(N,thresholds,law=law,scenario=scenario,seed=seed(stream),phi=phi)
        meta=dict(experiment=name,law=law,m=m,k=k,phi=phi,scenario=scenario,seed=seed(stream))
        if calibration is not None:meta.update(bank=spec['bank'],calibration=calibration)
        rows.extend(eng.summary(rl,thresholds,**meta));pairs.extend(paired(rl,thresholds,**meta))
        streams.append(dict(stream_id=stream,phase=key,seed=seed(stream),n=N))
        hashes[key]=hashlib.sha256(rl.tobytes()).hexdigest()
        for j,c in enumerate(CHARTS):
            if np.isfinite(thresholds[j]):hist[key+'__'+c]=np.bincount(rl[:,j])
    if spec.get('bank') is not None:
        fixed=np.array([spec['fixed_h'],np.inf,np.inf,np.inf,np.inf])
        run_scenario('null',fixed,searchstream+1,'fixed_initial_bank_h')
        run_scenario('null',h,searchstream+2,'bank_specific_h')
    else:
        for i,scenario in enumerate(scenarios):run_scenario(scenario,h,searchstream+1+i)
    cfg=dict(experiment=name,law=law,m=m,k=k,phi=phi,searchseed=seed(searchstream),
             valseed=seed(searchstream+1),thresholds=[None if not np.isfinite(v) else float(v) for v in h],**config)
    result=dict(n=N,finished=True,name=name,rows=rows,calibration=cal,pairs=pairs,
                config=cfg,streams=streams,runlength_sha256=hashes,elapsed_seconds=time.time()-start)
    np.savez_compressed(CHECK/(name+'_histograms.npz'),**hist)
    cp.write_text(json.dumps(result,indent=2)+'\n')
    print(f'DONE {name} {result["elapsed_seconds"]:.1f}s h={h}',flush=True)
    return result

def initial_specs():
    specs=[]
    for i,law in enumerate(['t5','skew','contaminated','normal']):
        specs.append(dict(name='primary_'+law,law=law,bankseed=202609240+i,stream=100+i*100,scenarios=list(SCENARIOS)[:8]))
    for i,phi in enumerate([.3,.6]):
        specs.append(dict(name=f'AR_iid_applied_{phi}',search_name=f'AR_iid_design_{phi}',
            law='t5',phi=phi,bankseed=202609260+i,marginal_seed=202609270+i,
            stream=500+i*200,iid_ar=True,scenarios=['null']))
        specs.append(dict(name=f'AR_matched_{phi}',law='t5',phi=phi,bankseed=202609260+i,
            stream=600+i*200,scenarios=['null','shift_pos','shift_neg','scale120']))
    active=[True,True,False,False,False]
    for i,m in enumerate([100,250,25000]):
        specs.append(dict(name=f'bank_size_{m}',m=m,bankseed=202609240,stream=1000+i*100,
            active=active,scenarios=['null','shift_pos','shift_neg','scale120']))
    for i,k in enumerate([.8,1.4]):
        specs.append(dict(name=f'reference_{k}',k=k,bankseed=202609240,stream=1400+i*100,
            active=active,scenarios=['null','shift_pos','shift_neg','scale120']))
    return specs

def collect(results):
    main=[r for r in results if not r['name'].startswith('between_bank_')]
    banks=[r for r in results if r['name'].startswith('between_bank_')]
    if main:
        pd.DataFrame([x for r in main for x in r['rows']]).to_csv(OUT/'simulation_results.csv',index=False)
        (OUT/'simulation_configurations.json').write_text(json.dumps([r['config'] for r in main],indent=2)+'\n')
    if banks:pd.DataFrame([x for r in banks for x in r['rows']]).to_csv(OUT/'between_bank_results.csv',index=False)
    pd.DataFrame([x for r in results for x in r['calibration']]).to_csv(OUT/'calibration_search.csv',index=False)
    pd.DataFrame([x for r in results for x in r['pairs']]).to_csv(OUT/'paired_differences.csv',index=False)
    streamlist=[dict(experiment=r['name'],**s) for r in results for s in r['streams']]
    regions=sorted((s['seed'],s['seed']+s['n'],s) for s in streamlist)
    assert all(b[0]>=a[1] for a,b in zip(regions,regions[1:])), 'Path seed range overlap'
    (OUT/'random_streams.json').write_text(json.dumps(streamlist,indent=2)+'\n')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--resume',action='store_true',help='Reuse completed checkpoints for an interrupted identical run')
    args=parser.parse_args()
    os.environ['OMP_NUM_THREADS']=str(args.threads)
    os.environ['CHART_THREADS']=str(args.threads)
    OUT.mkdir(exist_ok=True);CHECK.mkdir(exist_ok=True)
    start=time.time();results=[]
    # Precompile once, before independent workers import the engine.
    import simulation
    simulation._library()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        specifications=initial_specs()
        for s in specifications:s['resume']=args.resume
        jobs={pool.submit(task,s):s['name'] for s in specifications}
        for f in as_completed(jobs):
            results.append(f.result());collect(results)
        h=next(r for r in results if r['name']=='primary_t5')['config']['thresholds'][0]
        specs=[dict(name=f'between_bank_{i:02d}',bank=i,bankseed=202609240,stream=3000+i*10,
             fixed_h=h,active=[True,False,False,False,False],scenarios=['null']) for i in range(20)]
        for s in specs:s['resume']=args.resume
        for f in as_completed([pool.submit(task,s) for s in specs]):
            results.append(f.result());collect(results)
    results.sort(key=lambda r:r['name']);collect(results)
    codehash={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['simulation.py','rerun_200k.py']}
    metadata=dict(master_seed=20260924,calibration_paths=N,validation_paths=N,safety_cap=1000000,
        hard_cap_hits=0,target_arl=200,preprocessing_n=2000,primary_m=1000,between_bank_count=20,
        random_stream_base=BASE,random_stream_stride=STRIDE,
        random_stream_definition='Path r is keyed by mix(stream_base+r); disjoint reserved ranges for every search, validation, scenario and bank. Charts share residual paths within a scenario. Search candidates reuse paths.',
        conditional_calibration='Frozen preprocessing/reference bank; known generating law. No distribution-free sequential ARL guarantee.',
        ar_iid_design='IID resampling of a separate 200000-point stationary AR series approximates the stationary marginal; it removes serial dependence only in the design generator.',
        timing='Zero state; post-change from first monitored epoch. Dependent paths discard 200 burn-in observations.',
        uncertainty='Pointwise normal Monte Carlo intervals conditional on setup, selected threshold and generator. Do not include model, reference-bank or threshold-selection uncertainty.',
        calibration_computation='Exact cached running-record maxima for common calibration paths; strict upper crossings; full path completion at bracket limits. See Engine implementation.',
        software=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,
            compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]),
        code_sha256=codehash['simulation.py'],code_hashes=codehash,elapsed_seconds=time.time()-start,
        workers=args.workers,threads_per_worker=args.threads)
    (OUT/'simulation_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('ALL SYNTHETIC AND BETWEEN-BANK EXPERIMENTS COMPLETE',flush=True)

if __name__=='__main__':main()
