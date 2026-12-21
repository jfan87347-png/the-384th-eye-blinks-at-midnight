"""同窗口余弦排序与锁定模型的配对比较。运行前需完成第二版滚动实验。"""
from core import ROOT, OUT, KEY, b, np, pd, seeds, write

metric = 'nDCG@5'
keys = KEY + ['user_id']
names = {'Rank':'LambdaRank','Tree':'LightGBM','Net':'MLP','EN':'Elastic Net'}
locked = pd.read_csv(OUT/'滚动锁定.csv')
days = ['11','12','13']
rows, diffs, daily = [], {}, []
for w in ['full','last5']:
    path = ROOT.parent.parent/'特征工程第二版/输出/development'/f'model_features_v2_{w}.parquet'
    base = {}
    for day, n in zip(range(11,15), [6712,6836,6327,6049]):
        df = pd.read_parquet(path, columns=keys+['label','candidate_news_id','has_history','cosine_similarity'],
            filters=[('timestamp','>=',pd.Timestamp(2019,11,day)),('timestamp','<',pd.Timestamp(2019,11,day+1))])
        res = b.evaluate(df, df.cosine_similarity.to_numpy())
        assert len(res)==n and df.groupby(KEY).user_id.nunique().eq(1).all()
        res['user_id'] = df.groupby(KEY).user_id.first()
        daily.append(dict(window=w, day=day, impressions=n, users=res.user_id.nunique(),
                          **res[['AUC','MRR',metric,'nDCG@10']].mean().to_dict()))
        base[str(day)] = res[metric].mean()
    cos = res.reset_index().set_index(keys)[metric].sort_index()
    rows.append(dict(window=w,model='Cosine',**base,mean=np.mean([base[d] for d in days])))
    data = pd.concat([pd.read_parquet(OUT/f'{w}_{kind}_hold.parquet')
                      for kind in ['linear','Tree','Rank','Net']])
    assert not data.duplicated(keys+['model','seed']).any()
    for _, r in locked[locked.window==w].iterrows():
        model = r.model
        part = data[data.model==model]
        runs = seeds if model in ('Tree','Rank','Net') else [-1]
        assert set(part.seed)==set(runs)
        g = part.groupby(keys)[metric]
        assert g.size().eq(len(runs)).all() and g.mean().index.equals(cos.index)
        score = g.mean()
        name = names.get(model,model)
        diffs[w,name] = score-cos
        rows.append(dict(window=w,model=name,**r[days].to_dict(),mean=r['mean'],
                         **{'14':score.mean()},gain=(score-cos).mean()))
wide = pd.DataFrame(diffs)
assert wide.shape==(6049,14) and not wide.isna().any().any()
group = wide.groupby(level='user_id')
sums, counts = group.sum().to_numpy(), group.size().to_numpy()
rng = np.random.default_rng(2026)
# 每次抽取同一批用户，保留每名用户的所有展示。分批计算重抽样权重。
draws = []
for _ in range(100):
    idx = rng.integers(len(counts), size=(200,len(counts)))
    weights = np.array([np.bincount(i,minlength=len(counts)) for i in idx],dtype=float)
    draws.append((weights@sums)/(weights@counts)[:,None])
rep = np.vstack(draws)
lo,hi = np.quantile(rep,[.025,.975],axis=0)
# 用14个差值的最大绝对偏差构造同时置信区间。
max_err = np.abs(rep-wide.mean().to_numpy()).max(axis=1)
radius, radius99 = np.quantile(max_err,[.95,.99])
out = pd.DataFrame(rows).set_index(['window','model'])
for j,key in enumerate(diffs):
    delta = out.loc[key,'gain']
    out.loc[key,['lo95','hi95','sim_lo95','sim_hi95']] = [lo[j],hi[j],delta-radius,delta+radius]
    out.loc[key,['sim_lo99','sim_hi99']] = [delta-radius99,delta+radius99]
    out.loc[key,'p_adjusted'] = (1+np.count_nonzero(max_err>=abs(delta)))/(1+len(max_err))
write(out.reset_index(),'余弦基准配对比较')
write(pd.DataFrame(daily),'余弦基准逐日指标')
print(len(counts),out.round(5).to_string())
