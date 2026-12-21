from pathlib import Path
import pandas as pd
import numpy as np
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "特征工程/输出/development/model_features_full.parquet"
KEY = ["source", "impression_id"]
META = KEY + ["split", "timestamp", "user_id", "candidate_position", "candidate_news_id", "label"]
SEED = 42
def evaluate(df, score):
    """展示内 AUC 用平均秩处理并列，前 k 和倒数排名用固定哈希破同分。"""
    assert np.isfinite(score).all()
    t = df[KEY+['candidate_news_id','label','has_history']].copy()
    t['score'] = score
    t['tie'] = pd.util.hash_pandas_object(t[KEY+['candidate_news_id']],index=False) ^ np.uint64(SEED)
    t = t.sort_values(KEY+['score','tie'],ascending=[True,True,False,True])
    g = t.groupby(KEY,sort=False)
    y = t.label
    rank = g.cumcount()+1
    t['rr'] = y/rank
    t['positive_rank'] = y*g.score.rank(ascending=True,method='average')
    for k in (5,10):
        t[f'dcg{k}'] = (rank<=k)*y/np.log2(1+rank)
    agg = t.groupby(KEY,sort=False)
    pos, size = agg.label.sum().astype('int64'), agg.size()
    assert ((pos>0)&(size>pos)).all(), '本项目评估组应同时含有点击和未点击新闻'
    result = pd.DataFrame(index=pos.index)
    result['AUC'] = (agg.positive_rank.sum()-pos*(pos+1)/2)/(pos*(size-pos))
    result['MRR'] = agg.rr.sum()/pos
    for k in (5,10):
        ideal = np.r_[0,np.cumsum(1/np.log2(np.arange(2,k+2)))]
        result[f'nDCG@{k}'] = agg[f'dcg{k}'].sum()/ideal[np.minimum(pos,k)]
    result['has_history'] = agg.has_history.first()
    assert result.iloc[:,:4].to_numpy().min()>=0 and result.iloc[:,:4].to_numpy().max()<1.000001
    return result


