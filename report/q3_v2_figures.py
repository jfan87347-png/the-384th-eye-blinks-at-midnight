"""第三问第二版。用每次抽样的三折均分生成学习曲线和配对差值图。"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
src=root.parent/'第三问解答/第二版'
base=pd.read_csv(src/'结果/三折逐抽样.csv')
adj=pd.read_csv(src/'第二阶段/结果/三折逐次配对.csv')
cos=pd.read_csv(src/'结果/模型与余弦基准.csv').set_index('model').loc['Cosine Similarity','100']
plt.rcParams.update({'font.family':['DejaVu Sans','Heiti SC'],'pdf.fonttype':42,'font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'.6'})
palette={'Ridge':'#245ca4','Lasso':'#cd532e','Elastic Net':'#008579','Logistic':'#8555ac',
         'LambdaRank':'#245ca4','LightGBM':'#cf6519','MLP':'#8555ac'}
fig,axes=plt.subplots(1,2,figsize=(10,3.55),sharey=True,layout='constrained')
for ax,models,title in zip(axes,[['Ridge','Lasso','Elastic Net','Logistic'],['LambdaRank','LightGBM','MLP']],['线性模型','树模型与神经网络']):
    for name,style,mark,c in zip(models,['-','--',':','-.'],['o','s','^','D'],[palette[m] for m in models]):
        g=base[base.model==name].groupby('pct').val
        ax.errorbar([15,35,100],g.mean(),yerr=g.std().fillna(0),marker=mark,ms=5,mfc='white',mew=1.3,lw=1.9,
                    color=c,ls=style,label=name,capsize=3)
    ax.axhline(cos,ls=(0,(6,3)),color='#607587',lw=.9)
    ax.set_xticks([15,35,100],['15%','35%','100%'])
    ax.set_xlim(9,106)
    ax.set_ylim(.308,.378)
    ax.set_title(title)
    ax.grid(axis='y',color='.91')
    ax.legend(frameon=False,loc='lower right',ncol=2,fontsize=9)
axes[0].set_ylabel('三折平均 nDCG@5')
fig.savefig(root/'figures/q3_learning_v2.pdf',bbox_inches='tight')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,2.95),sharey=True,layout='constrained')
for ax,p in zip(axes,[15,35]):
    a=adj[adj.pct==p].pivot(index='draw',columns=['model','mode'],values='val')
    b=base[base.pct==p].pivot(index='draw',columns='model',values='val')
    assert len(a)==10 and a.index.equals(b.index)
    ref=b.LambdaRank
    ax.axvline(0,color='#536678',ls='--',lw=1)
    for y,x in enumerate([a['Elastic Net','scaled'],a['LambdaRank','tuned'],a['Ridge','scaled']]):
        z=x-ref
        assert z.notna().all() and z.between(-.0085,.0195).all()
        print(p,y,'mean,sd,wins',z.mean(),z.std(),(z>0).sum(),'score sd',x.std(),ref.std())
        color=['#008579','#cf6519','#245ca4'][y]
        ax.scatter(z,y+np.linspace(-.16,.16,10),facecolors='white',edgecolors=color,s=28,linewidth=1.3)
        ax.scatter(z.mean(),y,color=color,marker='D',s=48,edgecolor='white',linewidth=.55)
    ax.set_yticks([0,1,2],['校正 Elastic Net','调整后 LambdaRank','校正 Ridge'])
    ax.set_title(f'保留 {p}% 训练展示')
    ax.set_xlim(-.009,.020)
    ax.set_xticks([-.005,0,.005,.010,.015])
    ax.set_ylim(-.47,2.47)
    ax.set_xlabel('nDCG@5 差值')
    ax.grid(axis='y',color='.90')
    ax.set_axisbelow(True)
fig.savefig(root/'figures/q3_paired_v2.pdf',bbox_inches='tight')
