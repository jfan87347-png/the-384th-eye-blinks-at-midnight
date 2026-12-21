from pathlib import Path
import sys,time,os
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent.parent/"第二问解答"))
from study import b,KEY,WINDOWS,ColumnTransformer,StandardScaler,OneHotEncoder,fast_metric,np,pd
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1,user_api='blas')
OUT=ROOT/'结果'
OUT.mkdir(exist_ok=True)
seeds=[42,123,2024,2025,2026]
def write(df,name):
    df.to_csv(OUT/(name+'.tmp'),index=False,encoding='utf-8-sig')
    (OUT/(name+'.tmp')).replace(OUT/(name+'.csv'))
def inputs(w,day):
    if day==14: assert (OUT/'滚动锁定.csv').exists()
    def read(lo,hi):
        t=pd.read_parquet(ROOT.parent.parent/'特征工程第二版/输出/development'/('model_features_v2_'+w+'.parquet'),filters=[
            ('timestamp','>=',pd.Timestamp(2019,11,lo)),('timestamp','<',pd.Timestamp(2019,11,hi))]).reset_index(drop=True)
        assert t.source.eq('train').all() and t.split.eq('development').all()
        assert t.groupby(KEY,sort=False).cumcount().add(1).eq(t.candidate_position).all()
        return t
    t,v=read(9,day),read(day,day+1)
    assert not set(t.impression_id)&set(v.impression_id)
    cat=['category','subcategory']
    num=[c for c in t if c not in b.META+cat]
    assert len(num)==73
    enc=ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)],sparse_threshold=1.)
    X=enc.fit_transform(t)
    V=enc.transform(v)
    names=enc.get_feature_names_out()
    return t[b.META+["has_history"]],v[b.META+["has_history"]],X,V,names
