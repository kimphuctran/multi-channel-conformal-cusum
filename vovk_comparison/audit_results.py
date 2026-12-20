#!/usr/bin/env python3
"""Recompute published summaries from every stored direct-comparison path."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from engine import CHARTS
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'

def main():
    meta=json.loads((OUT/'metadata.json').read_text());assert meta['status']=='complete'
    results=pd.read_csv(OUT/'results.csv',keep_default_na=False);pairs=pd.read_csv(OUT/'paired_differences.csv',keep_default_na=False);cal=pd.read_csv(OUT/'calibration_search.csv',keep_default_na=False)
    assert len(results)==252 and len(pairs)==360 and len(cal)==25
    assert results.n.eq(200000).all() and pairs.n.eq(200000).all() and cal.n.eq(200000).all()
    assert not results.duplicated(['law','scenario','chart']).any()
    assert not cal.duplicated(['law','chart']).any()
    assert not pairs.duplicated(['law','scenario','chart_a','chart_b']).any()
    assert meta['engine_sha256']==hashlib.sha256((HERE/'engine.py').read_bytes()).hexdigest()
    assert meta['driver_sha256']==hashlib.sha256((HERE/'run_comparison.py').read_bytes()).hexdigest()
    max_arl_error=max_se_error=max_pair_error=0.;count=0;maximum=0
    for label in meta['laws']:
        cp=json.loads((OUT/'checkpoints'/f'{label}.json').read_text())
        archive=OUT/cp['raw_runlength_file'];assert cp['raw_runlength_sha256']==hashlib.sha256(archive.read_bytes()).hexdigest()
        with np.load(archive) as arrays:
            for scenario in arrays.files:
                rl=arrays[scenario].astype('int32');assert rl.shape==(200000,7) and np.all(rl>0) and np.all(rl<1000000)
                assert hashlib.sha256(rl.tobytes()).hexdigest()==cp['runlength_sha256_int32'][scenario]
                count+=1;maximum=max(maximum,int(rl.max()));x=rl.astype(float)
                table=results[(results.law==label)&(results.scenario==scenario)].set_index('chart')
                for j,chart in enumerate(CHARTS):
                    max_arl_error=max(max_arl_error,abs(x[:,j].mean()-table.loc[chart,'arl']))
                    max_se_error=max(max_se_error,abs(x[:,j].std(ddof=1)/np.sqrt(len(x))-table.loc[chart,'mcse']))
                    assert abs(table.loc[chart,'h']-cp['thresholds'][chart])<1e-12
                pt=pairs[(pairs.law==label)&(pairs.scenario==scenario)].set_index(['chart_a','chart_b'])
                for a in [0,1]:
                    for b in range(2,7):
                        d=x[:,a]-x[:,b];r=pt.loc[(CHARTS[a],CHARTS[b])]
                        err=max(abs(d.mean()-r.difference_arl_a_minus_b),abs(d.std(ddof=1)/np.sqrt(len(d))-r.mcse_difference));max_pair_error=max(max_pair_error,err)
    assert count==36 and max(max_arl_error,max_se_error,max_pair_error)<1e-10
    ranges=sorted(meta['seed_ranges']);assert all(a[1]<b[0] for a,b in zip(ranges,ranges[1:]))
    null=results[(results.scenario=='null') & results.chart.str.startswith('Vovk-')]
    report=dict(status='passed',complete_scenarios=count,paths_each=200000,result_rows=len(results),paired_rows=len(pairs),calibration_rows=len(cal),archived_runlength_entries=36*200000*7,maximum_observed_run_length=maximum,hard_cap_hits=0,maximum_arl_recomputation_error=max_arl_error,maximum_mcse_recomputation_error=max_se_error,maximum_paired_recomputation_error=max_pair_error,all_source_archive_and_runlength_hashes_match=True,all_seed_ranges_disjoint=True,vovk_independent_null_mean_min=float(null.arl.min()),vovk_independent_null_mean_max=float(null.arl.max()),vovk_null_pointwise_intervals_excluding200=int(((null.ci_low>200)|(null.ci_high<200)).sum()))
    (OUT/'execution_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
