"""从第二版逐折验证、锁定结果与读者配对区间生成论文图表。"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parent
src=root.parent/'第二问解答/模型/结果'
def read(name):
    return pd.read_csv(src/(name+'.csv'))
lock=read('滚动锁定')
v=lock.query("window=='full'").set_index('model')
short=lock.query("window=='last5'").set_index('model')
d=read('留出汇总').query("group=='all'").pivot(index='model',columns='window',values='nDCG@5')
names=dict(Logistic='Logistic',Ridge='Ridge',Lasso='Lasso',EN='Elastic Net',Rank='LambdaRank',Tree='LightGBM',Net='MLP')
assert len(v)==len(short)==len(d)==7
assert v.loc['Rank','primary'] and np.allclose(v[['11','12','13']].mean(axis=1),v['mean'])
plt.rcParams.update({'font.family':['DejaVu Sans','Heiti SC'],'pdf.fonttype':42,'font.size':11,
                     'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#aabbc5'})
# 左右图按两张验证表 的模型顺序对齐。用原始精度计算窗口差值。
models=v.sort_values('mean',ascending=False).index
days=['11','12','13']
full=v.loc[models]
last=short.loc[models]
gain=full[days]-last[days]
assert np.allclose(gain.mean(axis=1),full['mean']-last['mean'])
fig,(ax,heat)=plt.subplots(1,2,figsize=(9.6,4.2),sharey=True,
                           gridspec_kw={'width_ratios':[1.45,1]})
fig.subplots_adjust(left=.145,right=.99,top=.86,bottom=.2,wspace=.09)
y=np.arange(len(models))
ax.hlines(y,last['mean'],full['mean'],lw=2.5,color='#aebac1',zorder=2)
ax.scatter(last['mean'],y,s=56,marker='s',color='#be5925',label='末五条',zorder=3)
ax.scatter(full['mean'],y,s=68,color='#066963',label='完整历史',zorder=3)
ax.set_yticks(y,[names[m] for m in models])
ax.set(xticks=np.arange(.32,.381,.01),xlim=(.317,.38))
ax.set_title('（a）三折平均 nDCG@5',pad=11)
ax.grid(axis='x',alpha=.25)
ax.legend(loc='upper center',bbox_to_anchor=(.49,-.13),ncol=2,frameon=False)
heat.imshow(gain.to_numpy(),cmap='GnBu',vmin=.019,vmax=.036,aspect='auto')
heat.set_xticks(range(3),[d+' 日' for d in days])
heat.tick_params(axis='y',left=False,labelleft=False)
heat.set_title('（b）逐日 nDCG@5 差值',pad=11)
heat.set_xlabel('完整历史减去末五条',labelpad=9)
for (i,j),x in np.ndenumerate(gain.to_numpy()):
    heat.text(j,i,f'{x:+.4f}',ha='center',va='center',fontsize=11,
              color='white' if x>=.0305 else '#112734')
heat.set_ylim(6.5,-.5)
for sp in heat.spines.values():
    sp.set_visible(False)
fig.savefig(root/'figures/q2_v2_windows.pdf',bbox_inches='tight')
plt.close(fig)
# 两种历史窗口各自使用对应的余弦排序，统一控制十四项比较的区间覆盖率。
paired = read('余弦基准配对比较').set_index(['window','model'])
order = list(v.index)
fig,axes = plt.subplots(1,2,figsize=(10,3.75),sharey=True,sharex=True)
for ax,w,title,color in zip(axes,['full','last5'],['完整历史','末五条历史'],['#345476','#0c7a74']):
    base = paired.loc[(w,'Cosine'),'14']
    ax.axvline(0,ls='--',lw=1,color='#8d99a0')
    for y,m in enumerate(reversed(order)):
        r=paired.loc[(w,names[m])]
        assert np.isclose(r.gain,d.loc[m,w]-base)
        assert r.sim_lo99 < r.gain < r.sim_hi99
        ax.errorbar(r.gain,y,xerr=[[r.gain-r.sim_lo99],[r.sim_hi99-r.gain]],
                    fmt='o',capsize=3,color=color)
    ax.set_yticks(range(len(order)),[names[m] for m in reversed(order)])
    ax.grid(axis='y',alpha=.17)
    ax.set_title(title,pad=12)
    ax.set_xlim(-.003,.038)
    ax.set_xticks([0,.01,.02,.03])
    ax.set_xlabel('相对余弦排序的 nDCG@5 增益')
fig.tight_layout()
fig.savefig(root/'figures/q2_v2_gains.pdf',bbox_inches='tight')
plt.close(fig)

def hold_rows():
    for model in ['Cosine']+[names[m] for m in order]:
        a,b=[paired.loc[(w,model)] for w in ('full','last5')]
        values=['余弦排序' if model=='Cosine' else model]
        for r in (a,b):
            stars = '^{**}' if r.p_adjusted<.01 else ('^{*}' if r.p_adjusted<.05 else '')
            values.extend([f"{r['14']:.5f}",'---' if model=='Cosine' else f'${r.gain:+.5f}{stars}$'])
        values.append(f"${a['14']-b['14']:+.5f}$")
        yield ' & '.join(values)+r'\\'

print('\n'.join(hold_rows()))
