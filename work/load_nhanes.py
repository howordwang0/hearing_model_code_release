from pathlib import Path
import numpy as np, pandas as pd, pyreadstat

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'nhanes'

def load_older(year):
    suffix='b' if year==2001 else 'c'
    folder=DATA/f'{year}_{year+1}'
    creat='LBDSCR' if year==2001 else 'LBXSCR'
    specs={
        f'demo_{suffix}':['SEQN','RIDAGEYR','RIAGENDR','SDMVPSU','SDMVSTRA'],
        f'aux_{suffix}':['SEQN','WTSAU2YR','AUXU500R','AUXU1K1R','AUXU2KR','AUXU4KR','AUXU500L','AUXU1K1L','AUXU2KL','AUXU4KL'],
        f'bmx_{suffix}':['SEQN','BMXBMI'], f'l40_{suffix}':['SEQN',creat],
        f'l25_{suffix}':['SEQN','LBXHGB'], f'diq_{suffix}':['SEQN','DIQ010'],
        f'smq_{suffix}':['SEQN','SMQ020','SMQ040'], f'auq_{suffix}':['SEQN','AUQ130'],
    }
    d=None
    for file,cols in specs.items():
        frame,_=pyreadstat.read_xport(folder/(file+'.xpt'),usecols=cols)
        d=frame if d is None else d.merge(frame,on='SEQN',how='left',validate='one_to_one')
    d['age']=d.RIDAGEYR; d['female']=d.RIAGENDR.map({1.:0.,2.:1.})
    d['bmi'],d['creatinine'],d['hemoglobin']=d.BMXBMI,d[creat],d.LBXHGB
    d['diabetes']=d.DIQ010.map({1.:1.,2.:0.})
    d['ever_smoked']=d.SMQ020.map({1.:1.,2.:0.})
    d['current_smoker']=np.nan
    d.loc[d.SMQ020.eq(2),'current_smoker']=0
    d.loc[d.SMQ020.eq(1)&d.SMQ040.eq(3),'current_smoker']=0
    d.loc[d.SMQ020.eq(1)&d.SMQ040.isin([1,2]),'current_smoker']=1
    d['self_hearing_difficulty']=d.AUQ130.map({1.:0.,2.:1.,3.:1.,4.:1.})
    d['self_report_raw']=d.AUQ130
    freq=specs[f'aux_{suffix}'][2:]
    d['no_response_any']=d[freq].eq(666).any(axis=1)
    d['n_could_not_obtain_888']=d[freq].eq(888).sum(axis=1)
    for value in (100,120):
        vals=d[freq].replace(666,value)
        vals=vals.where(vals.ge(-10)&vals.le(120))
        complete=vals.notna().all(axis=1)
        pta=np.minimum(vals.iloc[:,:4].mean(axis=1),vals.iloc[:,4:].mean(axis=1))
        d[f'outcome_{value}']=np.where(complete,(pta>25).astype(float),np.nan)
        d[f'outcome_{value}_40']=np.where(complete,(pta>=40).astype(float),np.nan)
    d['weight']=d.WTSAU2YR
    d['cycle']=f'{year}_{year+1}'
    return d

def load_new(cycle):
    names={'2011_2012':('demo_g','aux_g','bmx_g','biopro_g','cbc_g','diq_g','smq_g','auq_g'),
           '2015_2016':('demo_i','aux_i','bmx_i','biopro_i','cbc_i','diq_i','smq_i','auq_i')}[cycle]
    folder=DATA/cycle
    frames=[pyreadstat.read_xport(folder/(n+'.xpt'))[0] for n in names]
    d=frames[0][['SEQN','RIDAGEYR','RIAGENDR','SDMVPSU','SDMVSTRA','WTMEC2YR']].copy()
    fields=[['AUXU500R','AUXU1K1R','AUXU2KR','AUXU4KR','AUXU500L','AUXU1K1L','AUXU2KL','AUXU4KL'],
            ['BMXBMI'],['LBXSCR'],['LBXHGB'],['DIQ010'],['SMQ020','SMQ040'],
            ['AUQ054','AUQ191','AUQ331' if cycle=='2015_2016' else 'AUQ330']]
    for f,cols in zip(frames[1:],fields):
        d=d.merge(f[['SEQN']+cols],on='SEQN',how='left',validate='one_to_one')
    d['age']=d.RIDAGEYR; d['female']=d.RIAGENDR.map({1.:0.,2.:1.})
    d['bmi'],d['creatinine'],d['hemoglobin']=d.BMXBMI,d.LBXSCR,d.LBXHGB
    for new,col in [('diabetes','DIQ010'),('ever_smoked','SMQ020'),('tinnitus','AUQ191')]:
        d[new]=d[col].map({1.:1.,2.:0.})
    d['current_smoker']=np.nan
    d.loc[d.SMQ020.eq(2),'current_smoker']=0
    d.loc[d.SMQ020.eq(1)&d.SMQ040.eq(3),'current_smoker']=0
    d.loc[d.SMQ020.eq(1)&d.SMQ040.isin([1,2]),'current_smoker']=1
    col='AUQ331' if cycle=='2015_2016' else 'AUQ330'
    d['occupational_noise']=d[col].map({1.:1.,2.:0.,3.:0.})
    d['self_hearing_difficulty']=d.AUQ054.map({1.:0.,2.:0.,3.:1.,4.:1.,5.:1.,6.:1.})
    d['self_report_raw']=d.AUQ054
    freq=fields[0]
    d['no_response_666']=d[freq].eq(666).sum(axis=1)
    d['n_could_not_obtain_888']=d[freq].eq(888).sum(axis=1)
    for replacement in (100,120):
        vals=d[freq].copy().replace(666,replacement)
        vals=vals.where((vals>=-10)&(vals<=120))
        complete=vals.notna().all(axis=1)
        right,left=vals.iloc[:,:4].mean(axis=1),vals.iloc[:,4:].mean(axis=1)
        better=np.minimum(right,left)
        d[f'outcome_{replacement}']=np.where(complete,better>25,np.nan)
        d[f'outcome_{replacement}_40']=np.where(complete,better>=40,np.nan)
    d['weight']=d.WTMEC2YR
    d['cycle']=cycle
    return d

if __name__=='__main__':
    for cyc in ['2001_2002','2003_2004','2011_2012','2015_2016']:
        d=load_older(int(cyc[:4])) if cyc.startswith(('2001','2003')) else load_new(cyc)
        e=d[d.age.between(40,69)&d.outcome_100.notna()&d.self_hearing_difficulty.notna()&d.weight.gt(0)]
        print(cyc,len(e),int(e.outcome_100.sum()),'prev',round(e.outcome_100.mean(),4),'self_dif',round(e.self_hearing_difficulty.mean(),4))
