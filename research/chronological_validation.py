"""Usage: python research/chronological_validation.py PROJECT RESULTS [YYYY-MM-DD]
Optional end date scores later days using the original training and validation windows.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

root, out = map(Path, sys.argv[1:3])
through = sys.argv[3] if len(sys.argv) > 3 else "2026-11-08"
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0,str(root.resolve()))
from src.observability.feature_enrichment import _psi
pollutants=['PM2.5','PM10','NO2','SO2','CO','OZONE']
d=pd.read_csv(root/'logs/delhi_runs/pipeline_runs.csv').sort_values(['run_date','start_time']).drop_duplicates('run_date',keep='last').query('run_date <= @through').reset_index(drop=True)
date=pd.to_datetime(d.run_date)
assert len(d)>=1557 and d.run_date.iloc[1556]=="2026-11-08" and date.diff().dropna().eq(pd.Timedelta(days=1)).all()
d['dq_fail_today']=d.failure_type.eq('DATA_QUALITY_FAILURE').astype(int)
d['sla_fail_today']=d.failure_type.eq('API_SLA_BREACH').astype(int)
fail=d.overall_status.eq('FAIL')
d['fails_last7']=fail.rolling(7,min_periods=1).sum()
d['runtime_warn_last7']=d.warning_reason.fillna('').str.contains('HIGH_RUNTIME').rolling(7,min_periods=1).sum()
d['days_since_fail']=(date-date.where(fail).ffill()).dt.days.fillna(365).clip(upper=365)
d['month_sin']=np.sin(2*np.pi*date.dt.month/12)
d['month_cos']=np.cos(2*np.pi*date.dt.month/12)
d['max_hourly_jump_roll7']=d.max_hourly_jump.rolling(7,min_periods=1).mean()
d['drift_psi_mean_roll7']=d.drift_psi_mean.rolling(7,min_periods=1).mean()
cols='max_hourly_jump drift_psi_mean drift_psi_max max_stagnation_run invalid_value_count max_hourly_jump_roll7 drift_psi_mean_roll7 freshness_lag_hours rows_vs_expected_ratio hazard_exceed_count duration_seconds duration_vs_baseline api_latency_mean api_latency_vs_baseline api_latency_roll7_std runtime_warn_last7 dq_fail_today sla_fail_today fails_last7 days_since_fail month_sin month_cos'.split()
archived=d[cols].copy()
for raw,derived in [('duration_seconds','duration_vs_baseline'),('api_latency_mean','api_latency_vs_baseline')]:
    d[derived]=d[raw]-d[raw].shift().rolling(7,min_periods=1).mean().fillna(d[raw])
d['api_latency_roll7_std']=d.api_latency_mean.rolling(7,min_periods=1).std(ddof=0)
# Rebuild PSI only when the hourly input and every required prior day are available.
rng=np.random.RandomState(42)
history=[]; found=[]; psi=[]
for dt in d.run_date:
    path=root/'data/processed_delhi'/f'processed_{dt}.csv'
    values=pd.read_csv(path)[pollutants].to_numpy(float) if path.exists() else None
    found.append(values is not None)
    prior=history[-7:]
    scores=[]
    if values is not None and all(v is not None for v in prior):
        for j in range(6):
            current=values[:,j]; current=current[np.isfinite(current)]
            if prior and len(current)>=2:
                means=np.array([v[j] for v in prior]); means=means[np.isfinite(means)]
                if len(means): scores.append(_psi(rng.normal(means.mean(),max(means.std(),.001),200),current))
        psi.append((np.mean(scores),max(scores)) if scores else (0.,0.))
    else: psi.append((np.nan,np.nan))
    history.append(np.nanmean(values,axis=0) if values is not None else None)
d[['drift_psi_mean','drift_psi_max']]=psi
d['drift_psi_mean_roll7']=d.drift_psi_mean.rolling(7,min_periods=1).mean().where(d.drift_psi_mean.notna().rolling(7,min_periods=1).mean().eq(1))
d['hourly_file_present']=found
d.to_csv(out/'chronological_delhi_features.csv',index=False)
y=d.dq_fail_today.shift(-1).iloc[:-1].astype(int)
slices=[slice(0,778),slice(778,1167),slice(1167,1556)]
train,val,test=slices
persistence=d.dq_fail_today.iloc[:-1].to_numpy()
budget=int(persistence[val].sum())
pred=pd.DataFrame({'feature_date':d.run_date[:-1],'target_date':d.run_date.shift(-1)[:-1],'outcome':y,'split':np.repeat(['train','validation','test','later'],[778,389,389,len(y)-1556]),'persistence':persistence})
summary=[]
def record(name,score,threshold):
    alerts=score>=threshold
    t=y.iloc[test].to_numpy(); a=alerts[test]; tp=int(t[a].sum())
    summary.append(dict(model=name,threshold=threshold,validation_alerts=int(alerts[val].sum()),test_alerts=int(a.sum()),caught=tp,false_alerts=int(a.sum()-tp),missed=int(t.sum()-tp),AP=average_precision_score(t,score[test])))
    pred[name]=score
record('Persistence',persistence,1)
for name,X in [('Archived',archived),('Chronological_no_PSI',d[[c for c in cols if 'psi' not in c]]),('Chronological_available_PSI',d[cols])]:
    X=X.iloc[:-1]; X=X.loc[:,X.iloc[train].nunique()>1];X=X.fillna(X.iloc[train].median())
    rf=RandomForestClassifier(n_estimators=500,min_samples_leaf=20,max_depth=6,max_features='sqrt',random_state=42,n_jobs=-1).fit(X.iloc[train],y.iloc[train])
    raw=np.clip(rf.predict_proba(X)[:,1],1e-6,1-1e-6)
    z=np.log(raw/(1-raw)).reshape(-1,1)
    score=LogisticRegression(C=1000).fit(z[val],y.iloc[val]).predict_proba(z)[:,1]
    threshold=np.sort(score[val])[-budget]
    record(name,score,threshold)
pred.to_csv(out/'daily_scores.csv',index=False)
pd.DataFrame(summary).to_csv(out/'comparison.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False)); print('Hourly files, PSI available:',sum(found),d.drift_psi_mean.count())
# Paired circular moving-block bootstrap for the primary AP difference.
t=y.iloc[test].to_numpy(); n=len(t); rng=np.random.default_rng(42)
deltas=[]
for _ in range(2000):
    idx=((rng.integers(n,size=(n+6)//7)[:,None]+np.arange(7))%n).ravel()[:n]
    if np.unique(t[idx]).size<2: continue
    deltas.append(average_precision_score(t[idx],pred.Chronological_no_PSI.to_numpy()[test][idx])-average_precision_score(t[idx],persistence[test][idx]))
ci=np.quantile(deltas,[.025,.975])
print('Primary AP difference 95% block bootstrap interval',ci)
pd.DataFrame([dict(block_days=7,resamples=len(deltas),lower=ci[0],upper=ci[1])]).to_csv(out/'paired_AP_interval.csv',index=False)
