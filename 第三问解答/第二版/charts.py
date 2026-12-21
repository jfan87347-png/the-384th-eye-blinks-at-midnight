from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path(__file__).resolve().parent
out=root/'结果'
figs=root/'图表'
figs.mkdir(exist_ok=True)
fonts={f.name for f in font_manager.fontManager.ttflist}
cjk=next(x for x in ['PingFang SC','Heiti SC','Noto Sans CJK SC','Microsoft YaHei','Arial Unicode MS'] if x in fonts)
plt.rcParams.update({'font.family':['DejaVu Sans',cjk],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c1cfdb','text.color':'#15334c','xtick.color':'#344f64','ytick.color':'#344f64','axes.unicode_minus':False,'pdf.fonttype':42})
colors={'LambdaRank':'#047572','LightGBM':'#1874bf','MLP':'#aa4672','Logistic':'#72808a','Ridge':'#ca5023','Lasso':'#8064b3','Elastic Net':'#678539'}
def save(fig,key,note):
    fig.text(.065,.044,note,fontsize=10,color='#496277')
    for ext in ['png','pdf']:fig.savefig(figs/(key+'.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
def create():
    a=pd.read_csv(out/'三折表现与损失.csv')
    cosine=pd.read_csv(out/'模型与余弦基准.csv').set_index('model').loc['Cosine Similarity','100']
    fig,axs=plt.subplots(1,2,figsize=(12,5.4))
    fig.subplots_adjust(left=.075,bottom=.19,top=.78,right=.97,wspace=.22)
    fig.suptitle('训练展示数量与验证集排序表现',x=.065,y=.96,ha='left',fontsize=17)
    for ax,ms,lab in zip(axs,[['Ridge','Elastic Net','Lasso','Logistic'],['LambdaRank','LightGBM','MLP','Ridge']],['线性模型','树模型与神经网络 · 以 Ridge 为参照']):
        ax.set_title(lab,loc='left',fontsize=12)
        for i,m in enumerate(ms):
            z=a[a.model==m].sort_values('pct')
            ax.errorbar(z.pct,z.val,yerr=z.sd.fillna(0),label=m,marker='osD^'[i],ms=5,lw=1.9,elinewidth=1,color=colors[m],capsize=3)
        ax.axhline(cosine,color='#555555',ls='--',lw=1.1,label='Cosine')
        ax.set_xticks([15,35,100],['15%','35%','100%'])
        ax.set_xlim(9,105)
        ax.legend(fontsize=9,ncol=2,loc='best',framealpha=.94,edgecolor='none')
        ax.set_xlabel('保留训练展示比例')
        ax.set_ylabel('三折平均 nDCG@5')
        ax.grid(axis='y',alpha=.22)
    save(fig,'学习曲线','每点先在折内平均模型种子，再对三个验证日等权平均。误差线为 10 次抽样的标准差。全量只拟合一组，不设抽样误差线。两图纵轴不同。')
    fig,axs=plt.subplots(1,2,figsize=(12,5.2))
    fig.subplots_adjust(left=.15,bottom=.17,top=.77,right=.97,wspace=.19)
    fig.suptitle('减少训练展示后的得分变化与训练验证差距',x=.065,y=.96,ha='left',fontsize=17)
    models=a[a.pct==100].sort_values('val').model.tolist()
    for i,(ax,col,title) in enumerate(zip(axs,['loss','gap'],['全量验证分 − 当前验证分','当前训练分 − 当前验证分'])):
        ax.set_title(title,loc='left',fontsize=12)
        for j,(p,c) in enumerate(zip([15,35,100][:2+i],['#c65330','#067977','#6b7d9c'])):
            v=a[a.pct==p].set_index('model').loc[models,col]
            ax.barh(np.arange(7)+(j-(1+i)/2)*.23,v,.21,color=c,label=str(p)+'%')
        ax.set_yticks(np.arange(7),models if i==0 else ['']*7)
        ax.tick_params(axis='y',length=0)
        ax.axvline(0,color='#869aa5',lw=.9)
        ax.legend(loc='lower right',frameon=False,fontsize=9)
        ax.grid(axis='x',alpha=.15)
    save(fig,'得分与泛化差距','左图负值表示子样本验证分更高。右图受训练与验证日期差异影响，差距不能完全归因于过拟合。')
    freq=pd.read_csv(out/'变量入选频率.csv')
    f=freq[(freq.day==13)&freq.feature.str.startswith('num__')].copy()
    h=f.pivot(index='feature',columns=['model','pct'],values='frequency')
    h=h.loc[h.max(axis=1)>0].sort_values(by=[('Lasso',15),('Elastic Net',15)],ascending=False)
    fig,axs=plt.subplots(1,2,figsize=(10,2.35+.29*len(h)))
    fig.subplots_adjust(left=.34,bottom=.12,top=.86,right=.96,wspace=.15)
    fig.suptitle('13 日验证折 · 数值特征的入选频率',x=.065,y=.98,ha='left',fontsize=16)
    for i,m in enumerate(['Lasso','Elastic Net']):
        ax=axs[i];v=h[m][[15,35,100]].values
        ax.imshow(v,cmap='GnBu',aspect='auto',vmin=0,vmax=1)
        ax.set_yticks(range(len(h)),h.index.str.replace('num__','') if not i else ['']*len(h),fontsize=9)
        ax.set_xticks(range(3),['15%','35%','100%'])
        ax.set_title(m);ax.xaxis.tick_top();ax.tick_params(length=0)
        for (j,k),x in np.ndenumerate(v):
            ax.text(k,j,f'{x:.0%}',ha='center',va='center',fontsize=9,color='white' if x>.58 else '#19394e')
    save(fig,'变量稳定性','仅展示至少入选一次的数值特征。15%、35% 各抽 10 次。100% 只有一次拟合，取值仅表示是否入选。')
if __name__=='__main__':create()
