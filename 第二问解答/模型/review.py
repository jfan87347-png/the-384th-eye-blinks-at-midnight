import sys
if 'Net' in sys.argv: import torch
from core import *
from models import kinds,fitters,trees,nets
from paths import solve
def read(name):return pd.read_csv(OUT/(name+'.csv'),engine='pyarrow')
def merge(linear_only=False):
    frames=[]
    for w in WINDOWS:
        for day in (11,12,13):
            lin=read(f'{w}_{day}_linear')
            assert len(lin)==92 and lin.val.notna().all()
            frames.append(lin.assign(seed=-1,config=-1,step=0))
            if linear_only:continue
            for kind in kinds:
                df=read(f'{w}_{kind}_{day}')
                assert len(df)==25 and all(sorted(s)==sorted(seeds) for _,s in df.groupby(['config','step']).seed)
                frames.append(df.assign(C=0.,mix=-1.))
    scores=pd.concat(frames,ignore_index=True)
    key=['window','model','C','mix','config','step']
    daily=scores.groupby(key+['day']).agg(train=('train','mean'),val=('val','mean'),seed_sd=('val','std'),nonzero=('nonzero','mean'),norm=('norm','mean')).reset_index()
    assert daily.groupby(key).size().eq(3).all()
    summary=daily.groupby(key).agg(mean=('val','mean'),day_sd=('val','std'),seed_sd=('seed_sd','mean'),train=('train','mean'),nonzero=('nonzero','mean'),norm=('norm','mean')).reset_index()
    summary=summary.merge(daily.pivot(index=key,columns='day',values='val').reset_index(),on=key)
    summary=summary.sort_values(['mean','step','C','model','config'],ascending=[False,True,True,True,True])
    winners=summary.drop_duplicates(['window','model']).copy()
    if not linear_only:
        assert len(winners)==14 and len(summary)==214
        write(scores,'逐折逐种子')
        write(summary,'参数比较')
        winners['primary']=np.arange(len(winners))==0
        write(winners,'滚动锁定')
    return winners,summary
def sparse(winners):
    result=[]
    for w in WINDOWS:
        for day in (11,12,13):
            co=read(f'{w}_{day}_linear_coef')
            for r in winners[(winners.window==w)&winners.model.isin(['Lasso','EN'])].itertuples():
                row=co[(co.model==r.model)&(co.mix==r.mix)&(co.C==r.C)].iloc[0]
                for col in co.columns[6:]:
                    result.append(dict(window=w,day=day,model=r.model,feature=col,coef=row[col],selected=int(abs(row[col])>1e-7)))
    long=pd.DataFrame(result)
    write(long,'稀疏系数逐折')
    z=long.groupby(['window','model','feature']).agg(available=('coef','size'),selected=('selected','sum'),mean_abs=('coef',lambda x:x.abs().mean()),min_coef=('coef','min'),max_coef=('coef','max')).reset_index()
    write(z[z.selected>0].sort_values(['selected','mean_abs'],ascending=False),'变量入选频次')
def test(w,kind):
    lock=read('滚动锁定')
    stem=w+'_'+kind+'_hold'
    if (OUT/(stem+'.csv')).exists():return
    t,v,X,V,names=inputs(w,14)
    rows=[]; parts=[]; coef=[]
    seen=set(t.user_id)
    ids=v.drop_duplicates(KEY).set_index(KEY).user_id
    def evaluate(name,seed,pred,check=None):
        res=b.evaluate(v,pred)
        if check is not None:assert abs(res['nDCG@5'].mean()-check)<1e-9
        res['user_id']=ids.reindex(res.index)
        res['seen']=res.user_id.isin(seen)
        res['model']=name
        res['seed']=seed
        parts.append(res.reset_index())
        for group,sub in [('all',res),('seen',res[res.seen]),('unseen',res[~res.seen])]:
            rows.append(dict(window=w,model=name,seed=seed,group=group,n=len(sub),**sub[['AUC','MRR','nDCG@5','nDCG@10']].mean().to_dict()))
        print(w,name,seed,round(res['nDCG@5'].mean(),6),flush=True)
    if kind=='linear':
        for r in lock[(lock.window==w)&~lock.model.isin(kinds)].itertuples():
            c,beta,bias,nit=next(solve(t,X,r.mix,[r.C]))
            evaluate(r.model,-1,V@beta+bias)
            coef.extend(dict(model=r.model,feature=n,coef=a,selected=int(abs(a)>1e-7)) for n,a in zip(names,beta))
        write(pd.DataFrame(coef),w+'_最终系数')
    else:
        fit=fitters(t,v,X,V,kind,False)
        r=lock[(lock.window==w)&(lock.model==kind)].iloc[0]
        for seed in seeds:
            _,_,check,pred=next(fit(int(r.config),[int(r.step)],seed))
            evaluate(kind,seed,pred,check)
    pd.concat(parts).to_parquet(OUT/(stem+'.parquet'),index=False)
    write(pd.DataFrame(rows),stem)
def report():
    tables=[]; bs=[]; windows=[]
    for w in WINDOWS:
        cols=[]
        for kind in ['linear']+kinds:
            stem=w+'_'+kind+'_hold'
            tables.append(read(stem))
            cols.append(pd.read_parquet(OUT/(stem+'.parquet')))
        d=pd.concat(cols)
        wide=d.pivot_table(index=['user_id']+KEY,columns='model',values='nDCG@5')
        assert wide.shape==(6049,7) and wide.notna().all().all()
        windows.append(wide.add_prefix(w+' '))
    assert windows[0].index.equals(windows[1].index)
    Z=pd.concat(windows,axis=1)
    by=Z.groupby(level=0)
    a=by.sum().to_numpy()
    n=by.size().to_numpy()
    rng=np.random.default_rng(2026)
    draws=[]
    for _ in range(1000):
        j=rng.integers(0,len(n),len(n))
        draws.append(a[j].sum(axis=0)/n[j].sum())
    D=pd.DataFrame(draws,columns=Z.columns)
    def compare(i,j):
        lo,hi=np.quantile(D[i]-D[j],[.025,.975])
        bs.append(dict(A=i,B=j,delta=(Z[i]-Z[j]).mean(),lo=lo,hi=hi))
    for m in wide:
        compare('full '+m,'last5 '+m)
        if m!='Logistic':
            for w in WINDOWS:compare(w+' '+m,w+' Logistic')
    write(pd.DataFrame(bs),'留出配对区间')
    data=pd.concat(tables)
    write(data,'留出逐种子')
    group=data.groupby(['window','model','group'])
    out=group[['n','AUC','MRR','nDCG@5','nDCG@10']].mean()
    out['seed_sd']=group['nDCG@5'].std()
    write(out.reset_index(),'留出汇总')
if __name__=='__main__':
    if sys.argv[1]=='lock':
        best,_=merge()
        sparse(best)
    elif sys.argv[1]=='test':
        for w in WINDOWS:test(w,sys.argv[2])
    elif sys.argv[1]=='report':report()
