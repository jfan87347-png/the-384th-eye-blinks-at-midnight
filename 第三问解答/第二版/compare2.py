"""从两阶段的实际拟合输出生成配对比较，先种子、再日期、最后抽样。"""
from itertools import combinations
from stage2 import pd,np,O,B,CACHE,save,seeds,jobs,D,params
R=O/'结果'
R.mkdir(exist_ok=True)
names={'Rank':'LambdaRank','EN':'Elastic Net','Net':'MLP','Lasso':'Lasso','Ridge':'Ridge'}
cases=[z for z in jobs() if z[2]!=100]
key=['day','draw','pct']
def load(tag):
    frames=[]
    for day,draw,pct in cases:
        stem=f'{day}_{draw}_{pct}'
        x=pd.read_csv(B/f'{tag}_{stem}.csv')
        if 'day' in x:
            assert (x[key].to_numpy()==[day,draw,pct]).all()
        frames.append(x.assign(day=day,draw=draw,pct=pct))
    df=pd.concat(frames,ignore_index=True)
    assert set(df.model)<=set(names)
    df.model=df.model.map(names)
    return df
def emit(x,fn):
    save(x,R/(fn+'.csv'))
def sparse():
    rows=[]; freq=[]
    for day,draw,pct in cases:
        for which,path in [('base',CACHE),('adjust',B)]:
            d=pd.read_csv(path/f'coef_{day}_{draw}_{pct}.csv')
            for _,z in d[d.model.isin(['EN','Lasso'])].iterrows():
                available={k for k in d if k.startswith(('num__','cat__'))}
                coeff=z[list(available)].astype(float)
                selected=coeff[coeff.abs()>1e-7]
                config='base' if which=='base' else z['mode']
                rows.append(dict(day=day,draw=draw,pct=pct,mode=config,model=names[z.model],nonzero=len(selected),chosen=set(selected.index)))
                for c,w in coeff.items():
                    freq.append([day,draw,pct,config,names[z.model],c,int(w>1e-7),int(w< -1e-7)])
    df=pd.DataFrame(rows)
    freq=pd.DataFrame(freq,columns=['day','draw','pct','mode','model','feature','pos','neg'])
    a=freq.groupby(['day','pct','mode','model','feature'],as_index=False).agg(available=('draw','size'),pos=('pos','sum'),neg=('neg','sum'))
    a['frequency']=(a.pos+a.neg)/10
    a['sign_agreement']=a[['pos','neg']].max(axis=1)/(a.pos+a.neg).replace(0,np.nan)
    emit(a,'入选频率与符号')
    results=[]
    for (day,p,m,mode),z in df.groupby(['day','pct','model','mode']):
        assert len(z)==10
        s=[len(u&v)/len(u|v) for u,v in combinations(z.chosen,2) if u|v]
        results.append([day,p,m,mode,z.nonzero.mean(),np.mean(s) if s else np.nan,len(s)])
    out=pd.DataFrame(results,columns=['day','pct','model','mode','nonzero','jaccard','pairs'])
    emit(out,'逐日稀疏性')
    emit(out.groupby(['model','pct','mode'],as_index=False)[['nonzero','jaccard']].mean(),'稀疏性汇总')
def verify():
    gr,gl=load('gridRank'),load('gridLin')
    assert (gr.groupby(key).size()==20).all() and (gl.groupby(key+['model']).size()==8).all()
    assert np.isfinite(pd.concat([gr.val,gl.val])).all()
    emit(gr,'排序树内部验证')
    emit(gl,'正则模型内部验证')
    a=load('linear');b=load('rank');c=load('net')
    assert len(a)==360 and len(b)==300 and len(c)==900
    for z in (b,c):
        for _,g in z.groupby(key+['mode']):
            assert sorted(g.seed)==seeds
    gg=gr.sort_values(['val','steps','depth'],ascending=[False,True,True]).drop_duplicates(key)
    assert b.merge(gg,on=key+['depth','steps','leaves']).shape[0]==len(b)
    gg=gl.sort_values(['val','C'],ascending=[False,True]).drop_duplicates(key+['model'])
    assert a[a['mode']=='tuned'].merge(gg,on=key+['model','factor']).shape[0]==180
    allrows=pd.read_csv(D/'结果/逐折逐抽样.csv')
    total=allrows[allrows.pct==100].groupby('day').rows.first()
    assert c.steps.eq(8*np.ceil(c.day.map(total)/2048)).all()
    raw=pd.concat([a,b,c],ignore_index=True)
    assert not raw.duplicated(key+['model','mode','seed']).any()
    assert raw[['train','val']].apply(lambda s:s.between(0,1)).all().all()
    raw=raw.merge(allrows[key+['model','train','val','rows']].rename(columns={'val':'base','train':'base_train'}),on=key+['model'],validate='many_to_one')
    assert len(raw)==1560
    for name,m in [('Ridge','Ridge'),('Lasso','Lasso'),('Elastic Net','EN')]:
        t=raw[raw.model==name]
        expect=np.where(t.factor==0,1,t.factor*t.day.map(total)/t.rows)*params.loc[m,'C']
        assert np.allclose(expect,t.C,rtol=1e-9,atol=1e-14)
    raw['gain']=raw.val-raw.base
    emit(raw,'外层逐种子')
    return raw
def summarize():
    z=verify()
    base=pd.read_csv(D/'结果/逐折逐抽样.csv')
    a=z.groupby(key+['model','mode'],as_index=False).agg(val=('val','mean'),train=('train','mean'),base=('base','first'),base_train=('base_train','first'),seed_sd=('val','std'),depth=('depth','first'),steps=('steps','first'),factor=('factor','first'),C=('C','first'),nonzero=('nonzero','first'))
    a=a.merge(base[base.model=='Ridge'][key+['val']].rename(columns={'val':'ridge'}),on=key,validate='many_to_one')
    a['gain']=a.val-a.base
    a['vs_ridge']=a.val-a.ridge
    a['gap']=a.train-a.val
    a['gap_before']=a.base_train-a.base
    assert len(a)==600
    emit(a,'外层逐次配对')
    metrics=['val','train','base','gain','vs_ridge','gap','gap_before','nonzero']
    emit(a.groupby(['day','pct','model','mode'],as_index=False)[metrics].mean(),'逐日调整效果')
    b=a.groupby(['draw','pct','model','mode'],as_index=False)[metrics].mean()
    emit(b,'三折逐次配对')
    wide=b.pivot(index=['pct','draw'],columns=['model','mode'],values='val')
    paired=pd.DataFrame(index=wide.index)
    paired['rank_vs_scaled_ridge']=wide['LambdaRank','tuned']-wide['Ridge','scaled']
    paired['small_vs_steps']=wide['MLP','small']-wide['MLP','steps']
    paired['drop_vs_steps']=wide['MLP','drop']-wide['MLP','steps']
    paired['scaled_en_vs_scaled_ridge']=wide['Elastic Net','scaled']-wide['Ridge','scaled']
    emit(paired.reset_index(),'调整方案直接比较')
    rule=load('gridRank')
    inner=rule.groupby(key).val.max()-rule[(rule.depth==5)&(rule.steps==200)].set_index(key).val
    paired_tree=a[a.model=='LambdaRank'].set_index(key)[['depth','steps','gain']].copy()
    paired_tree['inner_gain']=inner
    emit(paired_tree.reset_index(),'排序树内外层增益')
    out=b.groupby(['model','mode','pct'],as_index=False).agg(base=('base','mean'),val=('val','mean'),gain=('gain','mean'),gain_sd=('gain','std'),wins=('gain',lambda x:sum(x>1e-10)),ties=('gain',lambda x:sum(abs(x)<=1e-10)),vs_ridge=('vs_ridge','mean'),beats_ridge=('vs_ridge',lambda x:sum(x>1e-10)),gap_before=('gap_before','mean'),gap=('gap','mean'),nonzero=('nonzero','mean'))
    full=base[base.pct==100].groupby('model').val.mean()
    loss=out.model.map(full)-out.base
    out['recovery_pct']=100*out.gain/loss.where(loss>.001)
    emit(out,'调整前后汇总')
    print(out[['model','mode','pct','base','val','gain','gain_sd','wins','vs_ridge','beats_ridge']].round(6).to_string(index=False))
    emit(a[a.model=='LambdaRank'].groupby(['pct','depth','steps']).size().reset_index(name='count'),'树参数选择次数')
    sparse()
    return out
if __name__=='__main__':summarize()
