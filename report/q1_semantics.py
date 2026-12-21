"""从第一问解答结果生成论文第一问图件。加 --project 可重新计算二维坐标。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

figdir=Path(__file__).resolve().parent/'figures'
src=figdir.parent.parent/'第一问解答'
sys.path.insert(0,str(src))
def read(stem):
    return pd.read_csv(src/(stem+'.csv'))

def project():
    from elbow import corpus,threadpool_limits
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    n,x=corpus()
    with threadpool_limits(limits=3):
        z=PCA(50,random_state=2026).fit_transform(x)
        coords=TSNE(n_components=2,perplexity=45,random_state=2026,max_iter=750,
                    init='pca',learning_rate='auto',n_jobs=3).fit_transform(z)
    pd.DataFrame({'news_id':n.index,'x':coords[:,0],'y':coords[:,1]}).to_csv(figdir/'q1_projection.csv',index=False)

plt.rcParams.update({'font.family':['DejaVu Sans','Heiti SC'],'font.size':11,
                     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#9caeb9','text.color':'#17364b','axes.titlepad':9})
blue='#15669a'
red='#bd4f25'

def clusters():
    k=read('肘部法')
    choice=k.loc[k.selected].iloc[0]
    t=read('主题统计含名称')
    coords=pd.read_csv(figdir/'q1_projection.csv')
    d=coords.merge(read('新闻主题映射'),on='news_id',validate='1:1')
    assert len(d)==t.news.sum()==14002 and choice.K==len(t)==8
    assert d.groupby('topic').size().equals(t.set_index('topic').news.sort_index())
    colors=['#347abb','#109c97','#ca4837','#8256a0','#d88a0e','#39516b','#cb669f','#65953f']
    fig,(sc,leg)=plt.subplots(1,2,figsize=(8,3.6),gridspec_kw={'width_ratios':[4.4,3.2]})
    fig.subplots_adjust(wspace=.12,bottom=.03,top=.86,left=.01,right=.99)
    d=d.sample(frac=1,random_state=2026)
    sc.scatter(d.x,d.y,c=np.array(colors)[d.topic],s=2,alpha=.7,lw=0,rasterized=True)
    sc.set_aspect('equal',adjustable='datalim')
    sc.set_title('新闻语义聚类（K = 8）')
    sc.axis('off')
    leg.set(xlim=(0,1),ylim=(-.6,7.6))
    leg.axis('off')
    leg.text(.01,1.06,'簇与代表主题',transform=leg.transAxes)
    leg.text(1,1.06,'点击率',ha='right',transform=leg.transAxes)
    for y,(_,r) in enumerate(t.iterrows()):
        leg.scatter(.035,y,color=colors[r.topic],s=48)
        leg.text(.1,y,f'{r.topic}  {r["主题示例"]}',va='center')
        leg.text(1,y,f'{r.ctr:.2%}',ha='right',va='center')
    fig.savefig(figdir/'q1_clusters.pdf',dpi=300,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)

def curves():
    data=read('论文区间点击率')
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.55))
    for i,(ax,f,color) in enumerate(zip(axes,['cosine_similarity','entity_cosine_similarity'],[blue,red])):
        z=data.loc[data.feature==f]
        assert len(z)==6 and z.rows.sum()==[1155187,901728][i]
        ax.plot(range(6),z.ctr,marker='o',color=color,lw=2)
        for j,(_,r) in enumerate(z.iterrows()):
            ax.annotate(f'{r.ctr:.2%}',(j,r.ctr),xytext=((-14,9) if i==0 and j==4 else (0,10)),textcoords='offset points',ha='center')
        ax.set_xticks(range(6),z.band,rotation=22,fontsize=10)
        ax.set(xlim=(-.38,5.38),ylim=(0,[.635,.081][i]),title=['（a）新闻文本相似度','（b）实体相似度'][i],ylabel='曝光点击率')
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.grid(axis='y',alpha=.22)
    fig.tight_layout(w_pad=1.3)
    fig.savefig(figdir/'q1_cosine_bins.pdf',bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
if __name__=='__main__':
    if '--project' in sys.argv or not (figdir/'q1_projection.csv').exists():
        project()
    clusters()
    curves()
