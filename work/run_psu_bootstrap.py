from pathlib import Path
import warnings, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from run_us_incremental_and_occult import load_all, analytic, fit_model, BASE, EXT, NEG_BASE, NEG_EXT, point_metrics, operating_point, net_benefit
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parent; OUT=ROOT.parent/'outputs'
data=load_all(); cohorts={k:analytic(v) for k,v in data.items()}
train=cohorts['2011_2012']; train_neg=train[train.self_hearing_difficulty.eq(0)].copy()
neg_base=fit_model(train_neg,NEG_BASE); neg_ext=fit_model(train_neg,NEG_EXT)

def psu_bootstrap(df, fn, reps=500, seed=20261220):
    rng=np.random.default_rng(seed)
    out=[]
    strata=df.SDMVSTRA.to_numpy(); psu=df.SDMVPSU.to_numpy()
    groups={}
    for s in np.unique(strata):
        ps=np.unique(psu[strata==s])
        groups[s]=ps
    n=len(df)
    for _ in range(reps):
        idx=[]
        for s,ps in groups.items():
            chosen=rng.choice(ps,size=len(ps),replace=True)
            for p in chosen:
                idx.extend(np.where((strata==s)&(psu==p))[0].tolist())
        idx=np.array(idx)
        try:
            out.append(fn(df.iloc[idx]))
        except Exception:
            pass
    return out

def ci(vals):
    vals=np.asarray([v for v in vals if v is not None and np.isfinite(v)])
    return float(np.quantile(vals,.025)), float(np.quantile(vals,.975))

def main():
    cyc='2015_2016'; d=cohorts[cyc]; dn=d[d.self_hearing_difficulty.eq(0)].copy()
    p_base=neg_base.predict_proba(dn[NEG_BASE])[:,1]
    p_ext=neg_ext.predict_proba(dn[NEG_EXT])[:,1]
    dn=dn.assign(p_base=p_base,p_ext=p_ext)
    def metrics(sub):
        y=sub.outcome_100.astype(int).to_numpy(); w=sub.weight.to_numpy()
        res={'n':len(sub),'prevalence_neg':float(np.average(y,weights=w))}
        res['auc_age_sex']=float(roc_auc_score(y,sub.p_base,sample_weight=w))
        res['auc_routine']=float(roc_auc_score(y,sub.p_ext,sample_weight=w))
        res['delta_auc']=res['auc_routine']-res['auc_age_sex']
        for frac in [0.2]:
            for name,col in [('age_sex','p_base'),('routine','p_ext')]:
                op=operating_point(y,sub[col].to_numpy(),w,frac)
                for k in ['sensitivity','detected_cases_per_1000','missed_cases_per_1000','nnr']:
                    res[f'{name}_{k}']=op[k]
        for t in [0.10,0.15,0.20]:
            res[f'nb_routine_{t}']=net_benefit(y,sub.p_ext.to_numpy()>=t,w,t)
            res[f'nb_age_sex_{t}']=net_benefit(y,sub.p_base.to_numpy()>=t,w,t)
        return res
    point=metrics(dn)
    boot=psu_bootstrap(dn,metrics,reps=500)
    rows=[]
    for k,v in point.items():
        lo,hi=ci([b[k] for b in boot])
        rows.append({'metric':k,'point':v,'ci_low':lo,'ci_high':hi})
    pd.DataFrame(rows).to_csv(OUT/'self_report_negative_2015_2016_psu_bootstrap_ci.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    # also prevalence among all and share of all cases in full cohort? already
    # CI for occult prevalence and share in all cycles using same PSU bootstrap without model
    rows=[]
    for cyc2 in ['2001_2002','2003_2004','2011_2012','2015_2016']:
        d2=cohorts[cyc2]
        def f_all(sub):
            y=sub.outcome_100.astype(int).to_numpy(); w=sub.weight.to_numpy()
            neg=sub.self_hearing_difficulty.eq(0).to_numpy()
            return (float(np.average(y[neg],weights=w[neg])), float(w[neg&(y==1)].sum()/w[y==1].sum()))
        point2=f_all(d2)
        boot2=psu_bootstrap(d2,f_all,reps=500,seed=20261220)
        p_lo,p_hi=ci([b[0] for b in boot2]); s_lo,s_hi=ci([b[1] for b in boot2])
        rows.append({'cycle':cyc2,'neg_prevalence':point2[0],'neg_prevalence_ci_low':p_lo,'neg_prevalence_ci_high':p_hi,
                     'share_cases_neg':point2[1],'share_cases_neg_ci_low':s_lo,'share_cases_neg_ci_high':s_hi})
    pd.DataFrame(rows).to_csv(OUT/'occult_burden_psu_bootstrap_ci.csv',index=False)
    print('\nOCCULT CI\n',pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__': main()
