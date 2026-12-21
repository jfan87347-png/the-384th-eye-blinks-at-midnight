"""检查抽样与运行完整性，再生成可阅读的 CSV。"""
from stage1 import D,Q,OUT,CACHE,jobs,pd,np,seeds,params,save,KEY,read,fast_metric
from itertools import combinations
names={'Logistic':'Logistic','Ridge':'Ridge','Lasso':'Lasso','EN':'Elastic Net','Tree':'LightGBM','Rank':'LambdaRank','Net':'MLP'}
def export(df,name):
    save(df,OUT/(name+'.csv'))
def join(k):
    return pd.concat([pd.read_csv(CACHE/f'{k}_{day}_{draw}_{pct}.csv') for day,draw,pct in jobs()],ignore_index=True)
def audit():
    for day in (11,12,13):
        t=read(9,day)
        groups=t.groupby(KEY,sort=False).size()
        assert groups.index.get_level_values('source').unique().tolist()==['train']
        entire=pd.read_csv(CACHE/f'keys_{day}_0_100.csv')
        assert pd.MultiIndex.from_frame(entire).equals(groups.index)
        for draw in range(11,111,11):
            idx=np.random.default_rng([draw,day]).permutation(len(groups))
            for pct in [15,35]:
                got=pd.read_csv(CACHE/f'keys_{day}_{draw}_{pct}.csv')
                k=round(len(groups)*pct/100)
                assert got.equals(entire.iloc[idx[:k]].reset_index(drop=True))
                info=pd.read_csv(CACHE/f'linear_{day}_{draw}_{pct}.csv').iloc[0]
                assert k==info.groups and info.rows==groups.iloc[idx[:k]].sum()
def sparse():
    df=join('coef')
    first=df.columns.get_loc('intercept')+1
    features=df.columns[first:]
    freq=[];stab=[]
    for (day,m,p),g in df[df.model.isin(['EN','Lasso'])].groupby(['day','model','pct']):
        a=g[features]
        z=a.abs()>1e-7
        sim=[]
        for u,v in combinations(z.to_numpy(),2):
            if (u|v).sum():sim.append((u&v).sum()/(u|v).sum())
        stab.append([day,names[m],p,len(a),z.sum(axis=1).mean(),int((z.sum(axis=1)==0).sum()),np.mean(sim) if sim else np.nan])
        for c in features:
            avail=a[c].count()
            freq.append([day,names[m],p,c,len(a),avail,z[c].sum(),z[c].mean(),z[c].sum()/avail if avail else np.nan])
    st=pd.DataFrame(stab,columns=['day','model','pct','draws','mean_nonzero','all_zero','jaccard'])
    export(st,'稀疏性与稳定性')
    export(pd.DataFrame(freq,columns=['day','model','pct','feature','draws','available','selected','frequency','conditional_frequency']),'变量入选频率')
    return st
def totals():
    raw=pd.concat([join(k) for k in ['linear','Net','Tree','Rank']],ignore_index=True)
    assert len(raw)==1197 and np.isfinite(raw[['train','val']]).all().all()
    assert raw[['train','val']].apply(lambda s:s.between(0,1)).all().all()
    for (day,draw,p),g in raw.groupby(['day','draw','pct']):
        assert g[['groups','rows','dim','valid_groups']].nunique().max()==1
        assert g.valid_groups.iloc[0]=={11:6712,12:6836,13:6327}[day]
        assert set(g.model)==set(names)
        for m,x in g.groupby('model'):
            assert sorted(x.seed)==(seeds if m in ['Net','Tree','Rank'] else [0])
    raw.model=raw.model.map(names)
    raw['gap']=raw.train-raw.val
    export(raw,'逐折逐抽样逐种子')
    d=raw.groupby(['day','draw','pct','model'],as_index=False).agg(train=('train','mean'),val=('val','mean'),gap=('gap','mean'),seed_sd=('val','std'),nonzero=('nonzero','mean'),dim=('dim','first'),groups=('groups','first'),rows=('rows','first'))
    export(d,'逐折逐抽样')
    ref=params[['11','12','13']].rename(index=names).rename_axis('model').reset_index().melt(id_vars='model',var_name='day',value_name='q2')
    ref.day=ref.day.astype(int)
    check=d[d.pct==100].merge(ref,on=['model','day'],validate='1:1')
    check['diff']=check.val-check.q2
    export(check,'全量复现核对')
    print('Max deviation',check['diff'].abs().max())
    units=d.drop_duplicates(['day','draw','pct']).groupby(['day','pct'],as_index=False).agg(groups=('groups','first'),rows_mean=('rows','mean'),rows_min=('rows','min'),rows_max=('rows','max'),dim_min=('dim','min'),dim_max=('dim','max'))
    export(units,'样本规模')
    byday=d.groupby(['day','model','pct'],as_index=False).agg(val=('val','mean'),sd=('val','std'),train=('train','mean'),gap=('gap','mean'),seed_sd=('seed_sd','mean'))
    export(byday,'各验证日表现')
    rep=d.groupby(['model','pct','draw'],as_index=False)[['train','val','gap','seed_sd','nonzero']].mean()
    rep['rank']=rep.groupby(['pct','draw']).val.rank(ascending=False,method='min')
    export(rep,'三折逐抽样')
    agg=rep.groupby(['model','pct'],as_index=False).agg(val=('val','mean'),sd=('val','std'),train=('train','mean'),gap=('gap','mean'),wins=('rank',lambda a:(a==1).sum()),n=('rank','size'),nonzero=('nonzero','mean'),seed_sd=('seed_sd','mean'))
    agg['rank']=agg.groupby('pct').val.rank(ascending=False,method='min').astype(int)
    base=agg[agg.pct==100].set_index('model').val
    agg['loss']=agg.model.map(base)-agg.val
    agg['loss_pct']=100*agg.loss/agg.model.map(base)
    agg=agg.sort_values(['pct','rank'])
    export(agg,'三折表现与损失')
    pairs=[]
    for p,g in rep.groupby('pct'):
        wide=g.pivot(index='draw',columns='model',values='val')
        for m in wide.columns.drop('LambdaRank'):
            diff=wide.LambdaRank-wide[m]
            pairs.append([p,m,diff.mean(),diff.std(),diff.min(),diff.max(),(diff>0).sum(),len(diff)])
    pair=pd.DataFrame(pairs,columns=['pct','opponent','mean_diff','sd','min','max','wins','draws'])
    export(pair,'LambdaRank配对差异')
    # 同次抽样中，排序树相对 Ridge 的优势与全量的配对差
    w=d.pivot(index=['day','pct','draw'],columns='model',values='val').reset_index()
    w['rank_minus_ridge']=w.LambdaRank-w.Ridge
    refgap=w[w.pct==100].set_index('day').rank_minus_ridge
    w['change_from_full']=w.rank_minus_ridge-w.day.map(refgap)
    export(w,'逐日模型配对')
    export(w.groupby(['day','pct'],as_index=False).agg(diff=('rank_minus_ridge','mean'),change=('change_from_full','mean'),wins=('rank_minus_ridge',lambda x:(x>0).sum()),draws=('draw','size')),'逐日模型差异')
    assert len(check)==21 and check['diff'].abs().max()<1e-6, '全量得分需复查'
    # 余弦排序不依赖训练比例，在三个固定验证日直接计算。
    cosine=[]
    for day in [11,12,13]:
        v=read(day,day+1)
        cosine.append(fast_metric(v)(v.cosine_similarity.to_numpy()))
    ref_cos=pd.read_csv(Q/'结果/余弦基准逐日指标.csv').query("window=='full' and day<14")
    np.testing.assert_allclose(cosine,ref_cos.sort_values('day')['nDCG@5'],rtol=0,atol=1e-10)
    scores=agg.pivot(index='model',columns='pct',values='val').sort_values(100,ascending=False)
    scores.loc['Cosine Similarity']=np.mean(cosine)
    export(scores.reset_index(),'模型与余弦基准')
    print(agg[['pct','model','val','sd','rank','wins','gap']].to_string(index=False))
    return agg,byday,pair
if __name__=='__main__':
    audit()
    sparse()
    totals()
