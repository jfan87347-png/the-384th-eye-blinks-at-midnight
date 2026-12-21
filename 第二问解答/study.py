import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
import ranking as b
KEY=b.KEY
WINDOWS=["full","last5"]
def fast_metric(v):
    """按候选得分降序及固定哈希处理同分，计算展示等权 nDCG@5。"""
    start=np.flatnonzero(v.candidate_position.to_numpy()==1)
    g=np.cumsum(v.candidate_position.to_numpy()==1)-1
    y=v.label.to_numpy()
    tie=pd.util.hash_pandas_object(v[KEY+['candidate_news_id']],index=False).to_numpy()^np.uint64(42)
    discounts=np.r_[0,1/np.log2(np.arange(2,7))]
    ideal=np.cumsum(discounts)[np.minimum(np.add.reduceat(y,start),5)]
    weights=discounts[np.where(v.candidate_position<=5,v.candidate_position,0)]/ideal[g]
    def metric(score):
        return (weights*y[np.lexsort((tie,-score,g))]).sum()/len(start)
    return metric

