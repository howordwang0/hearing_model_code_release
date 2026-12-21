from pathlib import Path
import warnings, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from run_us_incremental_and_occult import load_all, analytic, fit_model, BASE, EXT, CORE, point_metrics
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parent; OUT=ROOT.parent/'outputs'
data=load_all(); cohorts={k:analytic(v) for k,v in data.items()}
train=cohorts['2011_2012']
base=fit_model(train,BASE); ext=fit_model(train,EXT)
# Reverse: routine-only vs routine + self-report
routine_feat=CORE
full_feat=CORE+['self_hearing_difficulty']
routine=fit_model(train,routine_feat); full=fit_model(train,full_feat)
rows=[]
for cyc in ['2015_2016','2003_2004','2001_2002']:
    d=cohorts[cyc]
    p_r=routine.predict_proba(d[routine_feat])[:,1]; p_f=full.predict_proba(d[full_feat])[:,1]
    mr=point_metrics(d.outcome_100,p_r,d.weight); mf=point_metrics(d.outcome_100,p_f,d.weight)
    rows.append({'evaluation_cycle':cyc,'n':len(d),'events':int(d.outcome_100.sum()),
                 'routine_only_auc':mr['auc_weighted'],'routine_plus_self_report_auc':mf['auc_weighted'],
                 'delta_auc_self_report_added':mf['auc_weighted']-mr['auc_weighted'],
                 'routine_only_brier':mr['brier_weighted'],'routine_plus_self_brier':mf['brier_weighted']})
pd.DataFrame(rows).to_csv(OUT/'us_reverse_self_report_increment.csv',index=False)
print('REVERSE\n',pd.DataFrame(rows).to_string(index=False))

# Subgroups: evaluate full incremental model (trained on all train) in validation subgroups
subgroups={
 'age_40_59':lambda d:d.age.between(40,59),
 'age_60_69':lambda d:d.age.between(60,69),
 'female':lambda d:d.female.eq(1),
 'male':lambda d:d.female.eq(0),
 'self_report_negative':lambda d:d.self_hearing_difficulty.eq(0),
 'self_report_positive':lambda d:d.self_hearing_difficulty.eq(1),
 'diabetes_yes':lambda d:d.diabetes.eq(1),
 'diabetes_no':lambda d:d.diabetes.eq(0),
 'obese':lambda d:d.bmi.ge(30),
 'not_obese':lambda d:d.bmi.lt(30),
}
rows=[]
for cyc in ['2015_2016','2003_2004','2001_2002']:
    d0=cohorts[cyc]
    for name,fn in subgroups.items():
        d=d0[fn(d0)].copy()
        if len(d)<80 or d.outcome_100.sum()<15: continue
        pb=base.predict_proba(d[BASE])[:,1]; pe=ext.predict_proba(d[EXT])[:,1]
        mb=point_metrics(d.outcome_100,pb,d.weight); me=point_metrics(d.outcome_100,pe,d.weight)
        rows.append({'evaluation_cycle':cyc,'subgroup':name,'n':len(d),'events':int(d.outcome_100.sum()),
                     'base_auc':mb['auc_weighted'],'expanded_auc':me['auc_weighted'],
                     'delta_auc':me['auc_weighted']-mb['auc_weighted']})
pd.DataFrame(rows).to_csv(OUT/'us_incremental_subgroups.csv',index=False)
print('\nSUBGROUPS\n',pd.DataFrame(rows).to_string(index=False))
