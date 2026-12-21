"""Su et al. (2021) 表 1 的跨数据复现。参考 https://github.com/bojone/BERT-whitening/blob/main/demo.py"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / '第二问解答'))
from ranking import evaluate, KEY

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

def variants(v, train):
    # 与原作者 compute_kernel_bias 相同，按方差降序保留主方向。
    yield '原始', v
    x = v[train]
    u, s, _ = np.linalg.svd(np.cov(x.T))
    rank = int((s > s[0] * len(s) * np.finfo(float).eps).sum())
    assert rank >= 128
    centered = v - x.mean(axis=0)
    yield '中心化', unit(centered)
    z = centered @ u
    yield 'PCA128', unit(z[:, :128])
    for k in (rank, 128):
        w = z[:, :k] / np.sqrt(s[:k])
        assert np.allclose(np.cov(w[train].T), np.eye(k), atol=1e-7)
        yield f'白化{k}', unit(w)

def main():
    out = HERE / '输出'
    out.mkdir(exist_ok=True)
    v = np.load(ROOT/'data/news_embedding.npy').astype(float)
    idx = pd.read_csv(ROOT/'data/news_embedding_index.tsv', sep='\t').set_index('news_id')['row']
    assert idx.index.is_unique and np.array_equal(np.sort(idx), np.arange(len(v)))
    a = pd.read_parquet(ROOT/'特征工程第二版/输出/development/model_features_v2_full.parquet',
        columns=KEY+['timestamp','candidate_news_id','user_id','label','cosine_similarity','has_history'])
    a['row'] = a.candidate_news_id.map(idx).astype(int)
    a['day'] = a.timestamp.dt.day
    assert set(a.day)==set(range(9,15)) and set(a.source)=={'train'}
    h = pd.read_parquet(ROOT/'数据预处理/输出/development/history_detail.parquet')
    h = h.merge(a[KEY+['day']].drop_duplicates(), on=KEY, validate='many_to_one')
    results, details = [], []
    for day in range(11,15):
        train = np.union1d(a.loc[a.day<day,'row'], h.loc[h.day<day,'embedding_row']).astype(int)
        test = a[a.day==day].reset_index(drop=True)
        groups = test[KEY+['user_id']].drop_duplicates().reset_index(drop=True)
        groups['g'] = np.arange(len(groups))
        hist = h[h.day==day].merge(groups, on=KEY+['user_id'], validate='many_to_one')
        mat = csr_matrix((np.ones(len(hist)), (hist.g, hist.embedding_row)), shape=(len(groups),len(v)))
        g = test.merge(groups, on=KEY+['user_id'], validate='many_to_one', sort=False).g.to_numpy()
        assert np.array_equal((mat.getnnz(axis=1)>0)[g], test.has_history)
        c = test.row.to_numpy()
        scores = groups.set_index(KEY)[['user_id']]
        for name, emb in variants(v,train):
            # 归一化后的历史向量和与归一化后的均值方向相同。
            profile = unit(mat @ emb)
            pred = np.concatenate([np.einsum('ij,ij->i',profile[g[i:i+8192]],emb[c[i:i+8192]])
                                   for i in range(0,len(g),8192)])
            if name=='原始':
                np.testing.assert_allclose(pred,test.cosine_similarity,atol=2e-6)
                pred = test.cosine_similarity.to_numpy()
            m = evaluate(test,pred)
            scores[name] = m['nDCG@5']
            results.append(dict(day=day,method=name,fit_news=len(train),impressions=len(m),
                                **m.iloc[:,:4].mean().to_dict()))
        details.append(scores.assign(day=day).reset_index())
    daily = pd.DataFrame(results)
    detail = pd.concat(details,ignore_index=True)
    val = daily[daily.day<14].groupby('method',sort=False)['nDCG@5'].mean()
    tab = daily.pivot(index='method',columns='day',values='nDCG@5').loc[val.index]
    tab.insert(3,'三折均值',val)
    tab['14日相对原始差值'] = tab[14]-tab.loc['原始',14]
    for name,df in [('逐日指标',daily),('展示得分',detail),('对照结果',tab.reset_index())]:
        df.to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(tab.round(6))
    print(daily[daily.method=='原始'])
if __name__=='__main__':
    main()
