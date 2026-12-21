"""从项目虚拟环境运行。每个样本单独保存，支持中断续跑。"""
from pathlib import Path
import os,sys,time
for k in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
D=Path(__file__).resolve().parent
Q=D.parents[1]/'第二问解答'/'模型'
sys.path.insert(0,str(Q))
if 'Net' in sys.argv: import torch
from core import b,KEY,pd,np,ColumnTransformer,StandardScaler,OneHotEncoder,fast_metric,seeds
from models import fitters
from paths import solve,Cs
OUT=D/'结果'
CACHE=OUT/'分批'
CACHE.mkdir(parents=True,exist_ok=True)
params=pd.read_csv(Q/'结果/滚动锁定.csv').query("window=='full'").set_index('model')
def save(df,path):
    tmp=path.with_suffix('.tmp')
    df.to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(path)
def read(lo,hi):
    df=pd.read_parquet(D.parents[1]/'特征工程第二版/输出/development/model_features_v2_full.parquet',filters=[
        ('timestamp','>=',pd.Timestamp(2019,11,lo)),('timestamp','<',pd.Timestamp(2019,11,hi))]).reset_index(drop=True)
    assert df.source.eq('train').all() and df.split.eq('development').all()
    assert df.groupby(KEY,sort=False).cumcount().add(1).eq(df.candidate_position).all()
    return df
def jobs():
    for day in (13,12,11):
        for draw in range(11,111,11):
            for pct in (15,35):
                yield day,draw,pct
        yield day,0,100
def run(kind,idx,total):
    prev=None
    for j,(day,draw,pct) in enumerate(jobs()):
        if j%total!=idx:continue
        stem=f'{day}_{draw}_{pct}'
        file=CACHE/f'{kind}_{stem}.csv'
        if file.exists():continue
        start=time.time()
        if prev!=day:
            base,v=read(9,day),read(day,day+1)
            assert not set(base.impression_id)&set(v.impression_id)
            keys=base.loc[base.candidate_position==1,KEY].reset_index(drop=True)
            assert keys.impression_id.is_unique
            prev=day
        n=round(len(keys)*pct/100)
        ids=np.random.default_rng([draw,day]).permutation(len(keys))[:n] if draw else np.arange(n)
        group=keys.iloc[ids]
        t=base[base.impression_id.isin(group.impression_id)].reset_index(drop=True)
        assert t.candidate_position.eq(1).sum()==n
        if kind=='linear':save(group,CACHE/f'keys_{stem}.csv')
        cat=['category','subcategory']
        num=[c for c in t if c not in b.META+cat]
        assert len(num)==73
        enc=ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)],sparse_threshold=1.)
        X=enc.fit_transform(t)
        V=enc.transform(v)
        names=enc.get_feature_names_out()
        rows=[];weights=[]
        info=dict(day=day,draw=draw,pct=pct,groups=n,rows=len(t),dim=len(names),valid_groups=v.impression_id.nunique())
        if kind=='linear':
            f,g=fast_metric(t),fast_metric(v)
            for m in ['Logistic','Ridge','Lasso','EN']:
                p=params.loc[m]
                # 复用第二问正则路径的初始化，只对锁定参数评分
                grid=Cs[:Cs.index(float(p.C))+1] if m!='Logistic' else [0]
                for c,w,bias,it in solve(t,X,p.mix,grid):
                    pass
                assert c==p.C
                rows.append(dict(**info,model=m,seed=0,train=f(X@w+bias),val=g(V@w+bias),nonzero=sum(abs(w)>1e-7)))
                weights.append(dict(**info,model=m,intercept=bias,**dict(zip(names,w))))
            save(pd.DataFrame(weights),CACHE/f'coef_{stem}.csv')
        else:
            p=params.loc[kind]
            fit=fitters(t,v,X,V,kind)
            for seed in seeds:
                _,train,val,_=next(fit(int(p.config),[int(p.step)],seed))
                rows.append(dict(**info,model=kind,seed=seed,train=train,val=val))
            del fit
        save(pd.DataFrame(rows),file)
        print(file.name,round(time.time()-start,2),flush=True)
        del X,V,t
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
