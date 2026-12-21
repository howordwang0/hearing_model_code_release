from pathlib import Path
import json, warnings
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
import statsmodels.api as sm
from load_nhanes import load_older, load_new

warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'; OUT.mkdir(exist_ok=True)
CORE=['age','female','bmi','diabetes','ever_smoked','current_smoker','creatinine','hemoglobin']
BASE=CORE[:2]+['self_hearing_difficulty']
EXT=CORE+['self_hearing_difficulty']
NEG_BASE=['age','female']
NEG_EXT=CORE

def pipeline(tune=True):
    base=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),
                   ('scale',StandardScaler()),
                   ('logit',LogisticRegression(solver='liblinear',penalty='l1',max_iter=5000,random_state=2026))])
    if not tune:
        return base.set_params(logit__C=1.0)
    return GridSearchCV(base,{'logit__C':[0.03,0.1,0.3,1.,3.,10.]},
                        cv=GroupKFold(n_splits=4),
                        scoring='neg_log_loss',n_jobs=1)

def fit_model(d, features, tune=True):
    m=pipeline(tune)
    m.fit(d[features], d.outcome_100.astype(int), groups=d.SDMVSTRA.astype(str)+'_'+d.SDMVPSU.astype(str))
    return m

def point_metrics(y,p,w):
    y=np.asarray(y,int); p=np.clip(np.asarray(p),1e-6,1-1e-6); w=np.asarray(w,float)
    return {
      'n':len(y),'events':int(y.sum()),
      'prevalence_weighted':float(np.average(y,weights=w)),
      'auc_weighted':float(roc_auc_score(y,p,sample_weight=w)),
      'brier_weighted':float(np.average((y-p)**2,weights=w)),
    }

def operating_point(y,p,w,referral_fraction):
    y=np.asarray(y,int); p=np.asarray(p,float); w=np.asarray(w,float)
    # threshold chosen within evaluation sample to refer top q by score
    k=max(1,int(np.ceil(len(p)*referral_fraction)))
    th=np.sort(p)[::-1][k-1]
    pos=p>=th
    tp=w[(pos)&(y==1)].sum(); fp=w[(pos)&(y==0)].sum()
    fn=w[(~pos)&(y==1)].sum(); tn=w[(~pos)&(y==0)].sum()
    total=tp+fp+fn+tn
    sens=tp/(tp+fn) if tp+fn else np.nan
    spec=tn/(tn+fp) if tn+fp else np.nan
    prev=(tp+fn)/total
    return {
      'referral_fraction_empirical':float(pos.mean()),
      'referral_fraction_weighted':float((tp+fp)/total),
      'threshold':float(th),
      'sensitivity':float(sens),'specificity':float(spec),
      'detected_cases_per_1000':float(1000*tp/total),
      'missed_cases_per_1000':float(1000*fn/total),
      'referrals_per_detected_case':float((tp+fp)/tp) if tp else np.nan,
      'nnr':float((tp+fp)/tp) if tp else np.nan,
    }

def net_benefit(y,pos,w,t):
    y=np.asarray(y,int); pos=np.asarray(pos,bool); w=np.asarray(w,float)
    tp=w[pos&(y==1)].sum(); fp=w[pos&(y==0)].sum(); total=w.sum()
    return float((tp-fp*t/(1-t))/total)

def load_all():
    out={}
    out['2001_2002']=load_older(2001)
    out['2003_2004']=load_older(2003)
    out['2011_2012']=load_new('2011_2012')
    out['2015_2016']=load_new('2015_2016')
    return out

def analytic(d):
    return d[d.age.between(40,69)&d.outcome_100.notna()&d.self_hearing_difficulty.notna()&d.weight.gt(0)].copy()

def main():
    data=load_all()
    cohorts={k:analytic(v) for k,v in data.items()}
    counts=[]
    for k,d in cohorts.items():
        neg=d[d.self_hearing_difficulty.eq(0)]
        counts.append({'cycle':k,'n':len(d),'events':int(d.outcome_100.sum()),
                       'prevalence_weighted':float(np.average(d.outcome_100,weights=d.weight)),
                       'self_report_negative_n':len(neg),
                       'self_report_negative_events':int(neg.outcome_100.sum()),
                       'self_report_negative_prevalence_weighted':float(np.average(neg.outcome_100,weights=neg.weight)) if len(neg) else np.nan,
                       'share_of_cases_self_report_negative_weighted':float(neg.weight[neg.outcome_100.eq(1)].sum()/d.weight[d.outcome_100.eq(1)].sum()) if d.outcome_100.sum() else np.nan,
                       'self_report_positive_n':int(d.self_hearing_difficulty.eq(1).sum())})
    pd.DataFrame(counts).to_csv(OUT/'us_cohort_counts_and_occult_burden.csv',index=False)
    print(pd.DataFrame(counts).to_string(index=False),flush=True)

    train=cohorts['2011_2012']
    # Full incremental models trained in US 2011-2012
    base=fit_model(train,BASE); ext=fit_model(train,EXT)
    print('selected C base/ext',base.best_params_,ext.best_params_,flush=True)
    rows=[]
    for cyc in ['2015_2016','2003_2004','2001_2002']:
        d=cohorts[cyc]
        pb=base.predict_proba(d[BASE])[:,1]; pe=ext.predict_proba(d[EXT])[:,1]
        mb=point_metrics(d.outcome_100,pb,d.weight); me=point_metrics(d.outcome_100,pe,d.weight)
        rows.append({'training_cycle':'2011_2012','evaluation_cycle':cyc,
                     'n':mb['n'],'events':mb['events'],
                     'base_auc':mb['auc_weighted'],'expanded_auc':me['auc_weighted'],
                     'delta_auc':me['auc_weighted']-mb['auc_weighted'],
                     'base_brier':mb['brier_weighted'],'expanded_brier':me['brier_weighted'],
                     'delta_brier':me['brier_weighted']-mb['brier_weighted']})
    pd.DataFrame(rows).to_csv(OUT/'us_incremental_fullcohort_trained_2011_2012.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

    # Self-report-negative subgroup models trained in 2011-2012
    train_neg=train[train.self_hearing_difficulty.eq(0)].copy()
    print('train_neg n events',len(train_neg),int(train_neg.outcome_100.sum()),flush=True)
    neg_base=fit_model(train_neg,NEG_BASE); neg_ext=fit_model(train_neg,NEG_EXT)
    print('neg selected C',neg_base.best_params_,neg_ext.best_params_,flush=True)
    perf=[]; ops=[]; dc=[]
    for cyc in ['2015_2016','2003_2004','2001_2002']:
        d=cohorts[cyc]; d=d[d.self_hearing_difficulty.eq(0)].copy()
        pb=neg_base.predict_proba(d[NEG_BASE])[:,1]; pe=neg_ext.predict_proba(d[NEG_EXT])[:,1]
        mb=point_metrics(d.outcome_100,pb,d.weight); me=point_metrics(d.outcome_100,pe,d.weight)
        perf.append({'training_cycle':'2011_2012','evaluation_cycle':cyc,
                     'n':mb['n'],'events':mb['events'],
                     'prevalence_weighted':mb['prevalence_weighted'],
                     'base_age_sex_auc':mb['auc_weighted'],'expanded_routine_auc':me['auc_weighted'],
                     'delta_auc':me['auc_weighted']-mb['auc_weighted'],
                     'base_age_sex_brier':mb['brier_weighted'],'expanded_routine_brier':me['brier_weighted'],
                     'delta_brier':me['brier_weighted']-mb['brier_weighted']})
        for frac in [0.10,0.20,0.30]:
            for strategy,p in [('routine_model',pe),('age_sex_model',pb)]:
                ops.append({'evaluation_cycle':cyc,'referral_fraction_target':frac,'strategy':strategy,
                            **operating_point(d.outcome_100,p,d.weight,frac)})
        for t in [0.05,0.10,0.15,0.20,0.25,0.30]:
            for strategy,pos in [('routine_model',pe>=t),('age_sex_model',pb>=t),
                                 ('refer_all',np.ones(len(d),bool)),('refer_none',np.zeros(len(d),bool))]:
                dc.append({'evaluation_cycle':cyc,'threshold':t,'strategy':strategy,
                           'net_benefit_weighted':net_benefit(d.outcome_100,pos,d.weight,t)})
    pd.DataFrame(perf).to_csv(OUT/'self_report_negative_model_performance.csv',index=False)
    pd.DataFrame(ops).to_csv(OUT/'self_report_negative_operating_points.csv',index=False)
    pd.DataFrame(dc).to_csv(OUT/'self_report_negative_decision_curves.csv',index=False)
    print('\nSELF-REPORT NEGATIVE PERF\n',pd.DataFrame(perf).to_string(index=False),flush=True)
    print('\nOPS 20%\n',pd.DataFrame([x for x in ops if abs(x['referral_fraction_target']-0.2)<1e-9]).to_string(index=False),flush=True)
    print('\nDC 20%\n',pd.DataFrame([x for x in dc if abs(x['threshold']-0.2)<1e-9]).to_string(index=False),flush=True)

    # Also summarize occult burden and model capture overall
    summary={'note':'US-only exploratory analysis; models trained in NHANES 2011-2012, evaluated in later/earlier NHANES cycles. Weights used for point estimates only.',
             'cohort_counts':counts,'incremental_full':rows,'self_report_negative_performance':perf,
             'self_report_negative_operating_points':ops,'decision_curves':dc}
    (OUT/'us_added_value_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__': main()
