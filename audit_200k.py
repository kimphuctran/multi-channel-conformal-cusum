#!/usr/bin/env python3
"""Verify completed 200,000-path study outputs without retuning any limit.

Run only AFTER rerun_200k.py and benchmark/run_benchmark.py finish:
  CHART_THREADS=8 python audit_200k.py --threads 8

The audit reconstructs validation summaries from saved histograms/raw arrays,
replays selected calibration limits on their original search seeds, verifies
paired SE formulae, and checks exact finite-support Shewhart probabilities.
Calibration replay is deterministic verification, not an extra study estimate.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import simulation
from simulation import CHARTS, Engine, make_engine, sample
from rerun_200k import initial_specs

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results';CHECK=OUT/'checkpoints_200k';BENCH=ROOT/'benchmark'
N=200_000;CAP=1_000_000
METRICS=['arl','mcse','ci_low','ci_high','median','p_gt1000','mean_min1000','truncation_bias','max_run']


def require(condition,message):
    if not condition:raise AssertionError(message)


def close(actual,expected,label,atol=2e-10,rtol=3e-10):
    require(np.isfinite(actual) and np.isfinite(expected),f'{label}: nonfinite value')
    require(np.isclose(actual,expected,atol=atol,rtol=rtol),f'{label}: {actual!r} != {expected!r}')


def hist_summary(counts):
    counts=np.asarray(counts)
    require(counts.ndim==1 and np.issubdtype(counts.dtype,np.integer),'Histogram must contain integer counts')
    require(np.all(counts>=0) and counts[0]==0,'Histogram has negative counts or zero run lengths')
    n=int(counts.sum());require(n==N,f'Histogram n={n}, expected {N}')
    v=np.flatnonzero(counts);w=counts[v].astype(float)
    require(len(v)>0 and int(v.max())<=CAP,'Run exceeds safety cap')
    mean=float(np.dot(v,w)/n)
    var=float(np.dot((v-mean)**2,w)/(n-1));se=math.sqrt(var/n)
    cumulative=np.cumsum(counts)
    median=.5*(np.searchsorted(cumulative,n//2,side='left')+np.searchsorted(cumulative,n//2+1,side='left'))
    restricted=float(np.dot(np.minimum(v,1000),w)/n)
    return dict(n=n,arl=mean,mcse=se,ci_low=mean-1.96*se,ci_high=mean+1.96*se,
                median=float(median),p_gt1000=float(w[v>1000].sum()/n),mean_min1000=restricted,
                truncation_bias=mean-restricted,max_run=int(v.max()),sample_variance=var)


def check_row(row,summary,label):
    require(int(row['n'])==N,f'{label}: n is not 200000')
    require(np.isfinite(float(row['h'])),f'{label}: invalid active threshold')
    for key in METRICS:close(float(row[key]),float(summary[key]),label+':'+key)
    require(float(row['ci_low'])<=float(row['arl'])<=float(row['ci_high']),label+': malformed interval')


def compare_csv(actual,expected,keys,label):
    require(len(actual)==len(expected),f'{label}: row count {len(actual)} != {len(expected)}')
    a=actual.sort_values(keys).reset_index(drop=True);b=expected.sort_values(keys).reset_index(drop=True)
    require(a[keys].astype(str).equals(b[keys].astype(str)),label+': row identities differ')
    for col in ['n','h']+METRICS:
        if col in a and col in b:
            require(np.allclose(a[col],b[col],rtol=3e-10,atol=2e-10),label+': different '+col)


def replay_calibration(cp,spec):
    law=spec.get('law','t5');m=spec.get('m',1000);k=spec.get('k',1.1);phi=spec.get('phi',0.)
    eng,_=make_engine(law,m,k,spec['bankseed'],phi)
    if spec.get('bank') is not None:
        bank=sample(np.random.default_rng(202609300+spec['bank']),1000,'t5')
        eng=Engine(bank,eng.mu,eng.sd,eng.ewma0,k)
    designlaw=law;designphi=phi;population=None
    if spec.get('iid_ar'):
        designlaw='empirical';designphi=0.
        population=sample(np.random.default_rng(spec['marginal_seed']),200000,law,phi)
    h=np.array([np.inf if x is None else x for x in cp['config']['thresholds']])
    search=next(s for s in cp['streams'] if s['phase']=='search')
    rl=eng.run(N,h,law=designlaw,seed=search['seed'],population=population,phi=designphi)
    hist={}
    for row in cp['calibration']:
        j=CHARTS.index(row['chart']);counts=np.bincount(rl[:,j]);hist[row['chart']]=counts
        check_row(row,hist_summary(counts),cp['name']+':search:'+row['chart'])
    np.savez_compressed(OUT/'audit_calibration_histograms'/f'{cp["name"]}.npz',**hist)
    return hashlib.sha256(rl.tobytes()).hexdigest()


def audit_synthetic_pairs(cp,summaries):
    for pair in cp['pairs']:
        require(int(pair['n'])==N,cp['name']+': paired n mismatch')
        key=pair.get('calibration',pair['scenario'])
        a=summaries[(key,pair['chart_a'])];b=summaries[(key,pair['chart_b'])]
        covariance=float(pair['sample_covariance'])
        require(abs(covariance)<=math.sqrt(a['sample_variance']*b['sample_variance'])+1e-6,'Impossible covariance')
        vardiff=a['sample_variance']+b['sample_variance']-2*covariance
        require(vardiff>=-1e-7,'Negative paired variance')
        se=math.sqrt(max(0.,vardiff)/N);mean=a['arl']-b['arl']
        close(pair['difference_arl_a_minus_b'],mean,'Paired mean')
        close(pair['mcse_difference'],se,'Paired SE')
        close(pair['ci_low'],mean-1.96*se,'Paired lower CI')
        close(pair['ci_high'],mean+1.96*se,'Paired upper CI')


def audit_benchmark(replay):
    meta=json.loads((BENCH/'benchmark_metadata.json').read_text())
    require(meta['calibration_paths']==N and meta['evaluation_paths_each_scenario']==N,'Benchmark path counts')
    require(meta['hard_cap_hits']==0 and meta['safety_cap']==CAP,'Benchmark safety metadata')
    pools=np.load(BENCH/'residual_pools.npz');mu=float(pools['mu']);sd=float(pools['sd'])
    pop=(pools['population']-mu)/sd;bank=(pools['calibration']-mu)/sd
    h=np.array([meta['thresholds'][c] for c in CHARTS])
    rows=pd.read_csv(BENCH/'results.csv',keep_default_na=False,float_precision='round_trip');pairs=pd.read_csv(BENCH/'paired_differences.csv',keep_default_na=False,float_precision='round_trip')
    require(len(rows)==20 and len(pairs)==16,'Benchmark output dimensions')
    exact=[];raw=np.load(BENCH/'runlengths.npz')
    for scenario in ['null','shift_pos','shift_neg','scale135']:
        rl=raw[scenario]
        require(rl.shape==(N,5) and np.issubdtype(rl.dtype,np.integer),'Benchmark raw run shape/type')
        require(np.all(rl>=1) and np.all(rl<=CAP),'Benchmark incomplete run')
        for j,chart in enumerate(CHARTS):
            matches=rows[(rows.scenario==scenario)&(rows.chart==chart)]
            require(len(matches)==1,'Missing/duplicate benchmark result')
            check_row(matches.iloc[0],hist_summary(np.bincount(rl[:,j])),scenario+':'+chart)
        for _,row in pairs[pairs.scenario==scenario].iterrows():
            require(int(row.n_pairs)==N,'Benchmark paired count')
            a=rl[:,CHARTS.index(row.chart_a)].astype(float);b=rl[:,CHARTS.index(row.chart_b)].astype(float);d=a-b
            mean=float(d.mean());se=float(d.std(ddof=1)/math.sqrt(N))
            for field,value in [('arl_a',a.mean()),('arl_b',b.mean()),('mean_difference_a_minus_b',mean),('paired_mcse',se),('paired_ci_low',mean-1.96*se),('paired_ci_high',mean+1.96*se),('fraction_a_signals_first',np.mean(d<0)),('fraction_tied',np.mean(d==0)),('fraction_b_signals_first',np.mean(d>0))]:
                close(float(row[field]),float(value),'Benchmark '+scenario+':'+field)
        changed={'null':pop,'shift_pos':pop+.5,'shift_neg':pop-.5,'scale135':1.35*pop}[scenario]
        p=float(np.mean(np.abs(changed)>h[4]));require(p>0,'Shewhart cannot signal')
        exact_mean=1/p;exact_se=math.sqrt((1-p)/(p*p*N));mean=float(rl[:,4].mean())
        first_count=int(np.count_nonzero(rl[:,4]==1));count_se=math.sqrt(N*p*(1-p))
        mean_z=(mean-exact_mean)/exact_se;first_z=(first_count-N*p)/count_se
        # This diagnostic is not a requirement that every nominal 95% CI covers.
        require(abs(mean_z)<8 and abs(first_z)<8,'Gross Shewhart Monte Carlo/analytic inconsistency')
        exact.append(dict(scenario=scenario,atoms_exceeding=int(np.sum(np.abs(changed)>h[4])),one_step_probability=p,
            exact_geometric_mean=exact_mean,exact_mcse_mean=exact_se,monte_carlo_mean=mean,mean_z=mean_z,
            observed_first_step_alarms=first_count,binomial_expected_first_step_alarms=N*p,binomial_first_step_z=first_z))
    close(meta['shewhart_exact_baseline_arl'],exact[0]['exact_geometric_mean'],'Exact benchmark baseline')
    supplemental=pd.read_csv(BENCH/'supplemental_randomized_shewhart_exact.csv',keep_default_na=False,float_precision='round_trip')
    for _,row in supplemental.iterrows():
        values={'null':pop,'shift_pos':pop+.5,'shift_neg':pop-.5,'scale135':1.35*pop}[row.scenario]
        above=int(np.sum(np.abs(values)>row.boundary));equal=int(np.sum(np.abs(values)==row.boundary))
        p=(above+row.boundary_alarm_probability*equal)/len(pop)
        require(above==row.atoms_above and equal==row.atoms_equal,'Randomized Shewhart atom counts')
        close(row.one_step_alarm_probability,p,'Randomized Shewhart probability');close(row.exact_arl,1/p,'Randomized Shewhart mean')
    close(supplemental[supplemental.scenario=='null'].iloc[0].exact_arl,200.,'Randomized baseline target')
    calibration=pd.read_csv(BENCH/'calibration_search.csv',keep_default_na=False,float_precision='round_trip');require(len(calibration)==5,'Benchmark calibration dimensions')
    require((calibration.n==N).all(),'Benchmark calibration n mismatch')
    if replay:
        eng=Engine(bank,0.,1.,float(pools['ewma0']),1.1)
        rl=eng.run(N,h,law='empirical',population=pop,seed=meta['threshold_search_seed'])
        hist={}
        for j,chart in enumerate(CHARTS):
            counts=np.bincount(rl[:,j]);hist[chart]=counts
            check_row(calibration[calibration.chart==chart].iloc[0],hist_summary(counts),'Benchmark search '+chart)
        np.savez_compressed(OUT/'audit_calibration_histograms'/'airfoil.npz',**hist)
    streams=[dict(experiment='airfoil',phase=phase,seed=s['seed'],n=s['paths'],stream_id=s['stream_id']) for phase,s in meta['path_seed_streams'].items()]
    require({s['stream_id'] for s in streams}=={9000,9001,9002,9003,9004},'Unexpected benchmark stream IDs')
    return exact,streams,meta


def audit(args):
    start=time.time();specs={s['name']:s for s in initial_specs()}
    specs.update({f'between_bank_{i:02d}':dict(name=f'between_bank_{i:02d}',bank=i,bankseed=202609240,active=[True,False,False,False,False]) for i in range(20)})
    require(len(specs)==33,'Unexpected study design')
    meta=json.loads((OUT/'simulation_metadata.json').read_text())
    require(meta['calibration_paths']==N and meta['validation_paths']==N,'Synthetic metadata is not completed 200000-path output')
    require(meta['hard_cap_hits']==0 and meta['safety_cap']==CAP,'Synthetic safety metadata')
    (OUT/'audit_calibration_histograms').mkdir(exist_ok=True)
    checkpoints=[];streams=[];search_hashes={}
    for name,spec in specs.items():
        cp=json.loads((CHECK/(name+'.json')).read_text());checkpoints.append(cp)
        require(cp['n']==N and cp['finished'] is True,name+': checkpoint incomplete')
        hist=np.load(CHECK/(name+'_histograms.npz'));summaries={}
        require(len(hist.files)==len(cp['rows']),name+': histogram/result count mismatch')
        for row in cp['rows']:
            key=row.get('calibration',row['scenario']);summary=hist_summary(hist[key+'__'+row['chart']])
            check_row(row,summary,name+':'+key+':'+row['chart']);summaries[(key,row['chart'])]=summary
        for row in cp['calibration']:
            require(int(row['n'])==N,name+': calibration n mismatch')
            close(row['ci_low'],row['arl']-1.96*row['mcse'],name+': search CI low')
            close(row['ci_high'],row['arl']+1.96*row['mcse'],name+': search CI high')
        audit_synthetic_pairs(cp,summaries)
        for s in cp['streams']:
            require(s['n']==N,name+': stream count');streams.append(dict(experiment=name,**s))
    main=[r for cp in checkpoints if not cp['name'].startswith('between_bank_') for r in cp['rows']]
    banks=[r for cp in checkpoints if cp['name'].startswith('between_bank_') for r in cp['rows']]
    cal=[r for cp in checkpoints for r in cp['calibration']]
    compare_csv(pd.read_csv(OUT/'simulation_results.csv',keep_default_na=False,float_precision='round_trip'),pd.DataFrame(main),['experiment','scenario','chart'],'Synthetic CSV')
    compare_csv(pd.read_csv(OUT/'between_bank_results.csv',keep_default_na=False,float_precision='round_trip'),pd.DataFrame(banks),['experiment','calibration','chart'],'Bank CSV')
    compare_csv(pd.read_csv(OUT/'calibration_search.csv',keep_default_na=False,float_precision='round_trip'),pd.DataFrame(cal),['experiment','chart'],'Calibration CSV')
    expected_pairs=pd.DataFrame([r for cp in checkpoints for r in cp['pairs']]);actual_pairs=pd.read_csv(OUT/'paired_differences.csv',keep_default_na=False,float_precision='round_trip')
    keys=['experiment','scenario','chart_a','chart_b'];a=actual_pairs.sort_values(keys).reset_index(drop=True);b=expected_pairs.sort_values(keys).reset_index(drop=True)
    require(len(a)==len(b) and a[keys].equals(b[keys]),'Paired CSV rows')
    for col in ['n','difference_arl_a_minus_b','mcse_difference','ci_low','ci_high','sample_covariance']:
        require(np.allclose(a[col],b[col],rtol=3e-10,atol=2e-10),'Paired CSV differs: '+col)
    savedstreams=json.loads((OUT/'random_streams.json').read_text())
    require(sorted((s['seed'],s['n'],s['experiment'],s['phase']) for s in savedstreams)==sorted((s['seed'],s['n'],s['experiment'],s['phase']) for s in streams),'Stream manifest differs from checkpoints')
    exact,bs,bmeta=audit_benchmark(not args.no_replay_calibration);streams.extend(bs)
    regions=sorted((s['seed'],s['seed']+s['n'],s['experiment'],s['phase']) for s in streams)
    require(all(b[0]>=a[1] for a,b in zip(regions,regions[1:])),'Search/evaluation path-key ranges overlap')
    require(all(s['seed']==10**12+s['stream_id']*10**6 for s in streams),'Stream-key namespace mismatch')
    if not args.no_replay_calibration:
        for cp in checkpoints:
            print('VERIFY SEARCH',cp['name'],flush=True)
            search_hashes[cp['name']]=replay_calibration(cp,specs[cp['name']])
    verification={'engine_cpp_sha256':'3d955aaa7de95ed3817d52d14b4ba2735bd27918098157a1582efe92f08686ba'}
    cpp_hash=hashlib.sha256(simulation.CPP.encode()).hexdigest()
    require(cpp_hash==verification['engine_cpp_sha256'],'Engine C++ changed since equivalence verification')
    files=['simulation.py','rerun_200k.py','audit_200k.py','test_engine.py','benchmark/run_benchmark.py']
    hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    utc=datetime.now(timezone.utc).isoformat()
    report=dict(status='passed',completed_utc=utc,paths_per_stream=N,synthetic_checkpoints=len(checkpoints),
        synthetic_validation_rows=len(main),between_bank_validation_rows=len(banks),synthetic_calibration_rows=len(cal),
        benchmark_validation_rows=20,benchmark_calibration_rows=5,independent_stream_count=len(streams),
        distinct_reserved_path_keys=sum(s['n'] for s in streams),all_stream_ranges_disjoint=True,
        hard_cap_hits=0,validation_summaries_reconstructed_from_histograms_or_raw_arrays=True,
        calibration_replayed_on_original_search_seeds=not args.no_replay_calibration,
        calibration_replay_sha256=search_hashes,
        paired_verification='Synthetic paired SEs checked against saved sample covariance and histogram-derived marginal variances, including Cauchy bound; Airfoil paired statistics independently recomputed from retained pathwise arrays.',
        paired_limitation='Synthetic raw paired arrays are not retained; their saved covariance is checked algebraically, not reconstructed from joint raw observations.',
        shewhart_analytic_checks=exact,engine_cpp_sha256=cpp_hash,delivered_source_hashes=hashes,
        original_execution_source_hashes=meta.get('code_hashes',{}),
        original_execution_hashes_match_delivered={f:old==hashes.get(f) for f,old in meta.get('code_hashes',{}).items()},
        hash_note='Execution hashes remain unchanged. Delivered-source hashes are separate because packaging/entry-point edits can follow scientific execution; the verified C++ kernel hash must match.',
        elapsed_seconds=time.time()-start)
    (OUT/'execution_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    for path,metadata in [(OUT/'simulation_metadata.json',meta),(BENCH/'benchmark_metadata.json',bmeta)]:
        metadata['audit_completed_utc']=utc;metadata['audit_status']='passed';metadata['audit_report']='results/execution_audit.json'
        metadata['delivered_source_hashes']=hashes;metadata['audited_engine_cpp_sha256']=cpp_hash
        path.write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(report,indent=2));return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=8)
    p.add_argument('--no-replay-calibration',action='store_true',help='Skip deterministic calibration replay; result explicitly records this weaker check')
    args=p.parse_args();os.environ['CHART_THREADS']=str(args.threads)
    try:audit(args)
    except Exception as exc:
        report=dict(status='failed',completed_utc=datetime.now(timezone.utc).isoformat(),error=repr(exc))
        (OUT/'execution_audit.json').write_text(json.dumps(report,indent=2)+'\n');raise

if __name__=='__main__':main()
