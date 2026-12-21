"""固定完整历史线性模型的系数，逐个屏蔽编码列，计算各验证日 nDCG@5 下降量。"""
from pathlib import Path
import sys
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'第二问解答/模型'))
from core import inputs,OUT,fast_metric
lock=pd.read_csv(OUT/'滚动锁定.csv').query("window=='full' and model in ['Lasso','EN','Ridge','Logistic']")
rows=[]
for day in [11,12,13]:
    _,v,_,V,names=inputs('full',day)
    metric=fast_metric(v)
    c=pd.read_csv(OUT/f'full_{day}_linear_coef.csv')
    V=V.tocsc()
    for r in lock.itertuples():
        a=c[(c.model==r.model)&(c.C==r.C)&(c.mix==r.mix)].iloc[0]
        w=a[names].to_numpy(float)
        score=V@w+a.intercept
        base=metric(score)
        assert abs(base-lock.loc[lock.model==r.model,str(day)].item())<1e-7
        for j,f in enumerate(names):
            z=V[:,[j]].toarray().ravel()
            use=abs(w[j])>1e-7
            if not use or not (np.diff(z)[v.candidate_position.values[1:]!=1]!=0).any(): diff=0
            else:diff=base-metric(score-z*w[j])
            rows.append([r.model,day,f,w[j],int(use),diff])
        print(day,r.model,flush=True)
z=pd.DataFrame(rows,columns=['model','day','feature','coef','selected','loss'])
z['abs_coef']=z.coef.abs()
summary=z.groupby(['model','feature']).agg(folds=('day','size'),selected=('selected','sum'),avg_abs_coef=('abs_coef','mean'),avg_loss=('loss','mean'),positive_days=('loss',lambda s: (s>0).sum()))
for f in ['coef','loss']:
    summary=summary.join(z.pivot(index=['model','feature'],columns='day',values=f).add_prefix(f+'_'))
# 某折尚未出现的类别没有对应系数，该折移除它的排序影响为零。
summary.avg_loss*=summary.folds/3
summary=summary.sort_values(['model','avg_loss'],ascending=[True,False])
summary.reset_index().to_csv(root/'q2_single_features.csv',index=False,encoding='utf-8-sig')
for m in lock.model:
    print(m,summary.loc[m].head(7)[['selected','avg_loss','positive_days','loss_11','loss_12','loss_13']].round(6).to_string())
