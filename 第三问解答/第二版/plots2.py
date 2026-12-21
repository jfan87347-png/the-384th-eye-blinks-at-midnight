"""生成阶段二诊断图及报告用绘图文件。"""
from charts import root,plt,np,pd
R=root/'第二阶段'/'结果'
F=root/'第二阶段'/'图表'
F.mkdir(exist_ok=True)
def load(name):
    return pd.read_csv(R/(name+'.csv'))
def save(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(F/(name+'.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
teal='#057572';rust='#c25429'; navy='#203a53'; grey='#b1c5ce'
def paired():
    z=load('三折逐次配对')
    fig,axes=plt.subplots(1,2,figsize=(11,4.15),sharey=True)
    fig.subplots_adjust(left=.17,right=.98,top=.83,bottom=.18,wspace=.19)
    keys=[('LambdaRank','tuned'),('Ridge','tuned'),('Lasso','tuned'),('Elastic Net','tuned'),('MLP','steps')]
    labels=['LambdaRank','Ridge','Lasso','Elastic Net','MLP 补足步数']
    for ax,p in zip(axes,[15,35]):
        ax.set_title(f'训练展示保留 {p}%',loc='left',fontsize=13,color=navy)
        ax.axvline(0,color='#4f6376',lw=1,ls='--')
        for i,(m,mode) in enumerate(keys):
            y=4-i
            v=z[(z.model==m)&(z['mode']==mode)&(z.pct==p)].gain.values
            color=teal if v.mean()>0 else rust
            ax.hlines(y,v.min(),v.max(),color=grey,lw=1)
            ax.scatter(v,y+np.linspace(-.10,.10,len(v)),s=25,color=grey)
            ax.scatter(v.mean(),y,s=68,marker='D',color=color,edgecolors='white',zorder=5)
        ax.set_yticks(range(5),labels[::-1]);ax.set_ylim(-.5,4.5)
        ax.locator_params(axis='x',nbins=5)
        ax.set_xlabel('调整后减调整前的 nDCG@5')
        ax.grid(axis='x',alpha=.15)
        ax.tick_params(axis='y',length=0)
    save(fig,'配对调整增益')
def detail():
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    fig.subplots_adjust(left=.095,right=.975,bottom=.20,wspace=.28,top=.82)
    gr=load('排序树内部验证')
    for ax,p in zip(axes,[15,35]):
        z=gr[gr.pct==p].groupby(['depth','steps']).val.mean().unstack()
        ax.set_title(f'保留 {p}% · 内部验证均分',loc='left')
        ax.imshow(z,cmap='GnBu',aspect='auto')
        ax.set_xticks(range(5),z.columns);ax.set_yticks(range(4),['2 / 4','3 / 7','4 / 15','5 / 15'])
        ax.set_xlabel('提升轮数');ax.set_ylabel('树深 / 叶节点上限')
        for (j,k),v in np.ndenumerate(z.values):
            ax.text(k,j,f'{v:.4f}',ha='center',va='center',color='white' if v>z.values.min()+.57*np.ptp(z.values) else navy)
    save(fig,'排序树内部验证')
    gl=load('正则模型内部验证')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    fig.subplots_adjust(left=.08,right=.98,bottom=.21,wspace=.28,top=.81)
    for ax,m in zip(axes,['Ridge','Lasso','Elastic Net']):
        for p,color in [(15,rust),(35,teal)]:
            v=gl[(gl.model==m)&(gl.pct==p)]
            mat=v.pivot(index=['draw','day'],columns='factor',values='val')
            delta=mat.sub(mat[0],axis=0).drop(columns=0).mean()
            ax.plot(delta.index,delta,color=color,lw=2,marker='o',label=f'{p}%')
        ax.set_xscale('log')
        ax.axhline(0,color=grey,ls='--')
        ax.set_xlabel('校正后 C 的倍数')
        ax.set_title(m,loc='left')
        ax.grid(axis='y',alpha=.2);ax.legend(frameon=False)
    axes[0].set_ylabel('内部验证相对原 C 的得分变化')
    save(fig,'正则化内部验证')
    z=load('外层逐次配对')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5))
    fig.subplots_adjust(left=.09,right=.98,wspace=.22,bottom=.19,top=.82)
    for ax,p in zip(axes,[15,35]):
        ax.set_title(f'保留 {p}%',loc='left')
        for m,c in [('Lasso',rust),('Elastic Net',teal)]:
            for mode,marker,txt in [('scaled','o','校正'),('tuned','^','内选')]:
                q=z[(z.pct==p)&(z.model==m)&(z['mode']==mode)].groupby('draw')[['nonzero','val']].mean()
                ax.scatter(q.nonzero,q.val,marker=marker,color=c,alpha=.75,label=f'{m} · {txt}')
        ax.legend(frameon=False,fontsize=8,ncol=2)
        ax.grid(axis='y',alpha=.2)
        ax.set_xlabel('三折平均非零系数数目')
    axes[0].set_ylabel('外层三折平均 nDCG@5')
    save(fig,'稀疏性与预测')
    raw=load('外层逐种子')
    a=raw[raw.model=='MLP']
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    fig.subplots_adjust(top=.8,bottom=.2,wspace=.14,left=.08,right=.98)
    for day,ax in zip([11,12,13],axes):
        for p,c in [(15,rust),(35,teal)]:
            q=a[(a.day==day)&(a.pct==p)&(a['mode']=='steps')]
            ax.plot([q.orig_steps.mean(),q.steps.mean()],[q.base.mean(),q.val.mean()],color=c,lw=2,marker='o',label=f'{p}%')
        ax.set_title(f'{day} 日验证',loc='left')
        ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);ax.set_xlabel('平均更新步数')
    axes[0].set_ylabel('MLP 验证 nDCG@5')
    save(fig,'MLP更新预算')
if __name__=='__main__':
    paired()
    detail()
