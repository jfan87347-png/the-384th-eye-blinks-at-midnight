"""14 日完整历史 LambdaRank 与文本余弦排序，按训练期读者分组配对。"""
from core import ROOT, OUT, KEY, b, np, pd, seeds, write


def main():
    path = ROOT.parent.parent/'特征工程第二版/输出/development/model_features_v2_full.parquet'
    cutoff = pd.Timestamp('2019-11-14')
    train = pd.read_parquet(path, columns=['user_id'], filters=[('timestamp','<',cutoff)])
    keys = KEY + ['user_id']
    test = pd.read_parquet(path, columns=keys+['candidate_news_id','label','has_history','cosine_similarity'],
                           filters=[('timestamp','>=',cutoff),('timestamp','<',cutoff+pd.Timedelta(days=1))])
    cos = b.evaluate(test,test.cosine_similarity.to_numpy())
    cos['user_id'] = test.groupby(KEY).user_id.first()
    cos = cos.reset_index().set_index(keys)['nDCG@5'].sort_index()
    rank = pd.read_parquet(OUT/'full_Rank_hold.parquet')
    assert rank.seen.equals(rank.user_id.isin(train.user_id))
    assert set(rank.seed)==set(seeds) and not rank.duplicated(keys+['seed']).any()
    grouped = rank.groupby(keys)
    assert grouped.size().eq(len(seeds)).all() and grouped.size().index.equals(cos.index)
    df = pd.DataFrame(dict(cosine=cos,rank_score=grouped['nDCG@5'].mean(),seen=grouped.seen.first()))
    assert len(df)==6049 and not df.isna().any().any()
    df['gain'] = df.rank_score-df.cosine
    ref = pd.read_csv(OUT/'余弦基准配对比较.csv').query("window=='full' and model=='LambdaRank'")
    np.testing.assert_allclose(df.gain.mean(),ref.gain.item(),atol=1e-10)
    rng = np.random.default_rng(2026)
    rows, draws = [], []
    for seen,name in [(True,'已见'),(False,'未见')]:
        part = df[df.seen==seen]
        users = part.groupby(level='user_id').gain
        totals,counts = users.sum().to_numpy(),users.size().to_numpy()
        rep = []
        for _ in range(100):
            idx = rng.integers(len(counts),size=(200,len(counts)))
            rep.append(totals[idx].sum(1)/counts[idx].sum(1))
        draws.append(np.concatenate(rep))
        rows.append(dict(group=name,users=len(counts),shows=len(part),cosine=part.cosine.mean(),
                         rank_score=part.rank_score.mean(),gain=part.gain.mean()))
    rows.append(dict(group='已见减未见',gain=rows[0]['gain']-rows[1]['gain']))
    out = pd.DataFrame(rows)
    boot = np.column_stack([*draws,draws[0]-draws[1]])
    out['lo95'],out['hi95'] = np.quantile(boot,[.025,.975],axis=0)
    out['lo99'],out['hi99'] = np.quantile(boot,[.005,.995],axis=0)
    out['stars'] = np.where(out.lo99*out.hi99>0,'**',np.where(out.lo95*out.hi95>0,'*',''))
    write(out,'完整历史LambdaRank相对余弦的读者分组检验')
    print(out.round(5).to_string(index=False))


if __name__=='__main__':
    main()
