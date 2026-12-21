"""仅用去重后的候选文本向量选 K，不读取点击标签。"""
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
PRE = ROOT / '数据预处理/输出/development'

def corpus():
    ids = pd.read_parquet(PRE/'candidate_detail.parquet',columns=['candidate_news_id'])
    news = pd.read_parquet(PRE/'dim_news.parquet').set_index('news_id').loc[sorted(ids.candidate_news_id.unique())]
    rows = pd.read_csv(ROOT/'data/news_embedding_index.tsv',sep='\t').set_index('news_id').loc[news.index,'row']
    assert rows.equals(news.embedding_row.astype(rows.dtype))
    X = np.load(ROOT/'data/news_embedding.npy')[rows.to_numpy()]
    X /= np.linalg.norm(X,axis=1,keepdims=True)
    return news, X

def fit(X,k):
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=int(k),n_init=5,random_state=2026).fit(X)

def loss(X,k):
    return fit(X,k).inertia_

def elbow(t):
    x=(t.K-t.K.min())/(t.K.max()-t.K.min())
    gain=(t.sse.iloc[0]-t.sse)/(t.sse.iloc[0]-t.sse.iloc[-1])
    return gain-x

def run():
    news,X=corpus()
    t=pd.DataFrame({'K':range(1,31)})
    t['sse']=Parallel(n_jobs=4,verbose=5)(delayed(loss)(X,k) for k in t.K)
    t['drop_pct']=100*(1-t.sse/t.sse.shift())
    t['distance']=elbow(t)/np.sqrt(2)
    t['selected']=t.distance==t.distance.max()
    t.to_csv(OUT/'肘部法.csv',index=False,encoding='utf-8-sig')
    for k in (20,25,30):
        print('上限',k,'肘点',t.K.loc[elbow(t.head(k)).idxmax()])
    chosen=t[t.selected].iloc[0]
    model=fit(X,chosen.K)
    assert np.isclose(model.inertia_,chosen.sse,rtol=1e-4)
    news['topic']=model.labels_
    # 按簇内距离选代表标题供人工阅读，不作为候选特征。
    r=np.linalg.norm(X-model.cluster_centers_[model.labels_],axis=1)
    sample=news.iloc[np.argsort(r)].groupby('topic').head(8).sort_values('topic',kind='stable')
    sample.reset_index()[['topic','news_id','title']].to_csv(OUT/'主题代表标题.csv',index=False,encoding='utf-8-sig')
    news.reset_index()[['news_id','topic']].to_csv(OUT/'新闻主题映射.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':
    run()
