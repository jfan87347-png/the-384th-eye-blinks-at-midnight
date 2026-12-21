"""完整历史下比较两种 LightGBM 目标，输出配对结果及论文图。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
src = root.parent/'第二问解答/模型/结果'
models = ['Tree','Rank']
lock = pd.read_csv(src/'滚动锁定.csv').query("window=='full'").set_index('model').loc[models]
assert lock[['config','step']].drop_duplicates().shape[0] == 1
daily = pd.read_csv(src/'逐折逐种子.csv').query("window=='full'").merge(
    lock[['config','step']].reset_index(),on=['model','config','step'])
scores = daily.pivot(index=['day','seed'],columns='model',values='val')[models]
assert scores.shape==(15,2) and scores.notna().all().all()
result = scores.groupby(level='day').mean()
np.testing.assert_allclose(result.values,lock[['11','12','13']].values.T)
result.loc['三折均值'] = result.mean()
key = ['source','impression_id','user_id','seed']
hold = pd.DataFrame({m:pd.read_parquet(src/f'full_{m}_hold.parquet').set_index(key)['nDCG@5'] for m in models})
assert hold.index.is_unique and hold.notna().all().all()
assert set(hold.index.get_level_values('seed'))==set(scores.index.get_level_values('seed'))
g = hold.groupby(level=key[:-1])
assert len(g)==6049 and g.size().eq(5).all()
by_show = g.mean()
result.loc[14] = by_show.mean()
result['delta'] = result.Rank-result.Tree
by_user = (by_show.Rank-by_show.Tree).groupby(level='user_id')
sums,n = by_user.sum().values,by_user.size().values
assert len(n)==4024
rng = np.random.default_rng(2026)
draws = []
for _ in range(100):
    i = rng.integers(len(n),size=(200,len(n)))
    draws.append(sums[i].sum(1)/n[i].sum(1))
rep = np.concatenate(draws)
result.loc[14,['lo99','hi99']] = np.quantile(rep,[.005,.995])
result.loc[14,['lo95','hi95']] = np.quantile(rep,[.025,.975])
result.to_csv(src/'完整历史分类与排序对比.csv',encoding='utf-8-sig',index_label='日期')
print(result.round(5).to_string())
plt.rcParams.update({'font.family':['DejaVu Sans','Heiti SC'],'pdf.fonttype':42,'font.size':11})
fig,ax=plt.subplots(figsize=(10,2.46))
ax.set(xlim=(-.030,.020),ylim=(-.55,5.7))
ax.axis('off')
ax.axhspan(.51,1.49,color='0.93')
ax.axhline(.5,color='0.5',lw=.7)
ax.axhline(4.55,color='black',lw=1)
ax.vlines(0,-.42,4.42,color='0.4',lw=1)
for x,t in zip([-.0265,-.0185,-.0105,.004,.017],['11 月','分类模型','LambdaRank','LambdaRank − 分类模型','差值']):
    ax.text(x,5.1,t,ha='center',va='center',weight='bold')
for y,(_,r),label in zip(range(4,-1,-1),result.iterrows(),['11 日','12 日','13 日','三折均值','14 日复核']):
    color='black' if r.delta>0 else 'white'
    for x,t in zip([-.0265,-.0185,-.0105,.017],[label,f'{r.Tree:.5f}',f'{r.Rank:.5f}',f'{r.delta:+.5f}']):
        ax.text(x,y,t,ha='center',va='center',color='black',weight='bold' if y==1 else 'normal')
    ax.barh(y,r.delta,height=.38,color=color,edgecolor='black',linewidth=.9)
fig.savefig(root/'figures/q2_objectives.pdf',bbox_inches='tight',pad_inches=.03)
