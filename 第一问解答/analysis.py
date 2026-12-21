"""在项目根目录运行 .venv/bin/python 第一问解答/analysis.py"""
from pathlib import Path
import numpy as np
import pandas as pd
from elbow import corpus, PRE
from threadpoolctl import threadpool_limits

out=Path(__file__).resolve().parent
root=out.parent
v2=root/'特征工程第二版/输出/development'
key=['source','impression_id','candidate_news_id']
def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.8g')

themes='餐饮与节庆 天气与灾害 治安与事故 校园体育与赛况 球员与球队 政治与弹劾 明星与生活 城市建设与社区'.split()
def load():
    cols=['split','timestamp','label','history_len','entity_match_available','cosine_similarity','entity_cosine_similarity']
    d=pd.read_parquet(v2/'model_features_v2_full.parquet',columns=key+cols)
    assert d.source.eq('train').all() and d.split.eq('development').all()
    assert not d.duplicated(key).any()
    d['date']=pd.to_datetime(d.timestamp).dt.strftime('%Y-%m-%d')
    assert sorted(d.date.unique())==[f'2019-11-{i:02}' for i in range(9,15)]
    d.loc[d.history_len==0,'cosine_similarity']=np.nan
    d.loc[d.entity_match_available!=1,'entity_cosine_similarity']=np.nan
    return d

def topics(d):
    n,X=corpus()
    membership=pd.read_csv(out/'新闻主题映射.csv').set_index('news_id').topic
    assert membership.index.equals(n.index)
    ids=n.index.get_indexer(d.candidate_news_id)
    assert (ids>=0).all()
    d['topic']=membership.to_numpy()[ids]
    t=d.groupby('topic').agg(news=('candidate_news_id','nunique'),rows=('label','size'),clicks=('label','sum'),ctr=('label','mean')).reset_index()
    assert len(t)==len(themes)
    t['主题示例']=t.topic.map(dict(enumerate(themes)))
    save(t.sort_values('ctr'),'主题统计含名称')

def curves(d):
    # 复现论文表格的分箱，保留稀疏尾部及实际分母
    cuts=[-np.inf,0,.2,.4,.6,.8,np.inf]
    labels=['≤0','(0,0.2]','(0.2,0.4]','(0.4,0.6]','(0.6,0.8]','>0.8']
    fixed=[]
    for f in ['cosine_similarity','entity_cosine_similarity']:
        b=pd.cut(d[f],cuts,labels=labels)
        z=d.groupby(b,observed=False).label.agg(rows='size',clicks='sum',ctr='mean')
        fixed.append(z.rename_axis('band').reset_index().assign(feature=f))
    save(pd.concat(fixed),'论文区间点击率')

if __name__=='__main__':
    d=load()
    topics(d)
    curves(d)
