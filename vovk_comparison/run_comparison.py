#!/usr/bin/env python3
"""Execute the prespecified direct Vovk comparison on 200,000 complete paths.

The first two chart limits are preserved from the main experiment. Five
Vovk limits are chosen on new null paths; all seven charts then share new
independent residual trajectories. No alternative-specific limit tuning.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import engine
from engine import CHARTS
from simulation import Engine as ExistingEngine, make_engine

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CHECK=OUT/'checkpoints'
N=200_000
BASE=10**12
WIDTH=10**6
SCENARIOS=['null','scale120','scale150','shift_pos','shift_neg','symmetric_shocks','positive_shocks','negative_shocks']
METHODS={
 'Vovk-SJ-signed':dict(source='Vovk et al. (2021), Algorithm 1 and signed conformity score',score='z',rank='expanding randomized lower-tail',jump_rate=.01),
 'Vovk-SJ-magnitude':dict(source='Vovk et al. (2021), Algorithm 1 and magnitude conformity score',score='abs(z)',rank='expanding randomized lower-tail',jump_rate=.01),
 'Vovk-CAO-positive':dict(source='Vovk et al. (2025), Eq. (8)',score='z',rank='expanding randomized upper-tail',gaussian_mean_change=.5),
 'Vovk-CAO-negative':dict(source='Vovk et al. (2025), Eq. (8), negative signed score',score='-z',rank='expanding randomized upper-tail',gaussian_mean_change=.5),
 'Vovk-CAO-scale':dict(source='Vovk et al. (2025), Eq. (14)',score='abs(z)',rank='expanding randomized upper-tail',gaussian_sd_ratio=1.2),
}

def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def seed(s):return BASE+WIDTH*s

def setup(label):
    if label=='airfoil':
        pools=np.load(HERE.parent/'benchmark'/'residual_pools.npz');mu=float(pools['mu']);sd=float(pools['sd']);pop=(pools['population']-mu)/sd
        old=ExistingEngine((pools['calibration']-mu)/sd,0.,1.,float(pools['ewma0']),1.1)
        meta=json.loads((HERE.parent/'benchmark'/'benchmark_metadata.json').read_text())
        h=[meta['thresholds'][c] for c in CHARTS[:2]]
        cfg=dict(mu=0.,sd=1.,original_mu=mu,original_sd=sd,m=len(old.sb),frozen_predictor='Random forest from preserved Airfoil split',population_size=len(pop))
        return old,pop,'empirical',h,cfg,['null','shift_pos','shift_neg','scale135']
    ix=['t5','skew','contaminated','normal'].index(label);old,cfg=make_engine(label,seed=202609240+ix)
    original=json.loads((HERE.parent/'results'/'checkpoints_200k'/f'primary_{label}.json').read_text());h=original['config']['thresholds'][:2]
    cfg['m']=len(old.sb)
    return old,None,label,h,cfg,SCENARIOS

def pairs(rl,label,scenario,stream):
    rows=[]
    # Both the three-channel chart and magnitude ablation are compared against
    # every external method on the same residual paths, without selecting a winner.
    for a in [0,1]:
        for b in range(2,len(CHARTS)):
            x=rl[:,a].astype(float);y=rl[:,b].astype(float);d=x-y;mean=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(N))
            rows.append(dict(law=label,scenario=scenario,chart_a=CHARTS[a],chart_b=CHARTS[b],n=N,stream_id=stream,seed=seed(stream),arl_a=float(x.mean()),arl_b=float(y.mean()),difference_arl_a_minus_b=mean,mcse_difference=se,ci_low=mean-1.96*se,ci_high=mean+1.96*se,fraction_a_first=float(np.mean(d<0)),fraction_tied=float(np.mean(d==0))))
    return rows

def task(label,index,resume):
    start=time.time();cp=CHECK/f'{label}.json';eh=filehash(HERE/'engine.py');dh=filehash(Path(__file__))
    if resume and cp.exists():
        old=json.loads(cp.read_text())
        if old.get('finished') and old.get('n')==N and old.get('engine_sha256')==eh and old.get('driver_sha256')==dh:
            print(f'REUSE {label}',flush=True);return old
        raise RuntimeError(f'Checkpoint for {label} is from a different protocol/code; do not silently reuse it')
    old,pop,law,hmain,cfg,scenarios=setup(label);e=engine.Engine(old);search=12000+index*100
    print(f'START {label} calibration N={N}',flush=True)
    h=e.calibrate(law,n=N,seed=seed(search),population=pop);cal=[dict(r,law=label,stream_id=search) for r in e.calibration];h[:2]=hmain
    print(f'CALIBRATED {label} h={h.tolist()} elapsed={time.time()-start:.1f}s',flush=True)
    rows=[];pr=[];arrays={};hashes={};streams=[dict(stream_id=search,phase='search',seed=seed(search),n=N)]
    for i,scenario in enumerate(scenarios,1):
        sid=search+i;t=time.time();rl=e.run(N,h,law,scenario,seed(sid),pop)
        rows.extend(engine.summary(rl,h,law=label,scenario=scenario,stream_id=sid,seed=seed(sid)));pr.extend(pairs(rl,label,scenario,sid))
        hashes[scenario]=hashlib.sha256(rl.tobytes()).hexdigest()
        arrays[scenario]=rl.astype('uint16' if rl.max()<=65535 else 'uint32')
        streams.append(dict(stream_id=sid,phase=scenario,seed=seed(sid),n=N))
        print(f'COMPLETE {label} {scenario} seconds={time.time()-t:.1f} means={np.round(rl.mean(0),6).tolist()} max={rl.max(0).tolist()}',flush=True)
    archive=OUT/f'raw_runlengths_{label}.npz';np.savez_compressed(archive,**arrays)
    result=dict(name=label,n=N,finished=True,thresholds=dict(zip(CHARTS,map(float,h))),configuration=cfg,rows=rows,calibration=cal,pairs=pr,streams=streams,runlength_sha256_int32=hashes,raw_runlength_file=archive.name,raw_runlength_sha256=filehash(archive),engine_sha256=eh,driver_sha256=dh,elapsed_seconds=time.time()-start)
    cp.write_text(json.dumps(result,indent=2)+'\n');print(f'DONE {label} {time.time()-start:.1f}s',flush=True);return result

def collect(results):
    pd.DataFrame([x for r in results for x in r['rows']]).to_csv(OUT/'results.csv',index=False)
    pd.DataFrame([x for r in results for x in r['calibration']]).to_csv(OUT/'calibration_search.csv',index=False)
    pd.DataFrame([x for r in results for x in r['pairs']]).to_csv(OUT/'paired_differences.csv',index=False)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--threads',type=int,default=8);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    os.environ['CHART_THREADS']=str(args.threads);OUT.mkdir(exist_ok=True);CHECK.mkdir(exist_ok=True)
    start=time.time();engine.library();results=[]
    for i,label in enumerate(['t5','skew','contaminated','normal','airfoil']):
        results.append(task(label,i,args.resume));collect(results)
    regions=[]
    for r in results:
        for s in r['streams']:
            for offset,role in [(0,'residual'),(10**13,'signed randomizer'),(2*10**13,'magnitude randomizer')]:regions.append((s['seed']+offset,s['seed']+offset+N-1,r['name'],s['phase'],role))
    regions.sort();assert all(a[1]<b[0] for a,b in zip(regions,regions[1:]))
    metadata=dict(status='complete',calibration_paths_per_law=N,evaluation_paths_per_scenario=N,charts=CHARTS,methods=METHODS,laws=[r['name'] for r in results],synthetic_scenarios=SCENARIOS,airfoil_scenarios=['null','shift_pos','shift_neg','scale135'],target_arl=200.,hard_safety_cap=1000000,hard_cap_hits=0,bisection_iterations=18,
        initialization='Frozen preprocessing and initial bank from the main study. Every Vovk rank history starts with that bank, then retains all monitored scores. Simple Jumper weights start at 1/3; all monitoring CUSUM statistics start at zero. Bank observations are not bet on before monitoring.',
        rank_randomization='Independent signed-score and magnitude-score MT19937_64 RNGs, independent of residual RNG. Within each score family, lower-tail randomized p is shared with Simple Jumper and its complementary upper-tail p is used for CAO. CAO negative uses the signed lower-tail p as the upper-tail p of -z. Uniforms are independent over monitoring epochs.',
        probabilities='p_lower=(count_previous_less+U*(count_previous_equal+1))/(m+t); p_upper=(count_previous_greater+(1-U)*(count_previous_equal+1))/(m+t). Machine endpoints alone are moved to the nearest interior floating-point number.',
        cusum='Reflected log CUSUM q=max(0,q+log betting factor), alarm q>h. For positive h, first crossing equals the published drawup max over earlier martingale ratios, including its possibly negative current log value.',
        selected_designs='All five published-method implementations are fixed before alternatives are evaluated. Gaussian design changes +0.5, -0.5 and standard-deviation ratio1.2 are used under every generating law and every alternative; no oracle rowwise method selection or fault-specific recalibration.',
        threshold_calibration='New 200000-path conditional null search for each of five Vovk methods and each law; 18 bisections using exact record maxima on common search trajectories. Original 3C and magnitude limits retained. Independent evaluation paths for every null and alternative.',
        uncertainty='Pointwise normal Monte Carlo intervals conditional on frozen setup, generator and selected limits; paired differences use within-path variance. These intervals exclude threshold-selection and data-fitting uncertainty.',
        dependence_scope='All direct-comparison experiments use the independent baseline generators and zero-state immediate changes. No general distribution-free ARL claim conditional on the fixed bank.',
        path_seed_base=BASE,path_seed_width=WIDTH,streams=[dict(law=r['name'],**s) for r in results for s in r['streams']],all_reserved_seed_ranges_disjoint=True,seed_ranges=regions,
        software=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]),
        engine_sha256=filehash(HERE/'engine.py'),driver_sha256=filehash(Path(__file__)),original_engine_sha256=filehash(HERE.parent/'simulation.py'),threads=args.threads,elapsed_seconds=time.time()-start)
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n');print('ALL VOVK COMPARISONS COMPLETE',flush=True)

if __name__=='__main__':main()
