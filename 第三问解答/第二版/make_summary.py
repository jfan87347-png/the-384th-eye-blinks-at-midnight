"""将已核验的配对统计整理成 Markdown 表格。"""
from compare2 import D,pd,R
def read(name):
    return pd.read_csv(R/(name+'.csv'))
def table(headers,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [headers,['---']+['---:']*(len(headers)-1),*rows])
def make():
    a=read('调整前后汇总')
    st=read('稀疏性汇总')
    ds=read('逐日调整效果')
    ps=read('调整方案直接比较')
    def out(modes):
        return table(['模型及方案','展示比例','调整前','调整后','配对增益','增益标准差','领先次数'],[
            [m+' '+t,f'{r.pct}%',f'{r.base:.5f}',f'{r.val:.5f}',f'{r.gain:+.5f}',f'{r.gain_sd:.5f}',str(r.wins)+'/10']
            for m,c,t in modes for r in a[(a.model==m)&(a['mode']==c)].itertuples()])
    s1=pd.read_csv(D/'结果/三折表现与损失.csv')
    all_scores=pd.read_csv(D/'结果/模型与余弦基准.csv')
    fixed=table(['模型','15%','35%','100%'],[[row.model,*[f'{row[str(p)]:.5f}' for p in (15,35,100)]] for _,row in all_scores.iterrows()])
    winners=[]
    for p in (15,35,100):
        z=s1[s1.pct==p].sort_values('val',ascending=False)
        orig=z.iloc[0]
        lr=z[z.model=='LambdaRank'].iloc[0]
        best,score=orig.model,orig.val
        if p!=100:
            adj=a[a.pct==p].sort_values('val',ascending=False).iloc[0]
            if adj.val>score:
                score=adj.val
                best=adj.model+' '+dict(scaled='校正 C',tuned='内部选参',small='单层',drop='Dropout',steps='补足步数')[adj['mode']]
        winners.append([str(p)+'%',orig.model,f'{orig.val:.5f}',int(lr['rank']),best,f'{score:.5f}'])
    choices=table(['比例','原参数最高','均分','原 LambdaRank 排名','含调整方案最高','均分'],winners)
    sparse=table(['模型','比例','非零数（原）','非零数（校正）','Jaccard（原）','Jaccard（校正）'],[[m,str(p)+'%',*[f'{g[g["mode"]==k][field].iloc[0]:.3f}' for field in ('nonzero','jaccard') for k in ('base','scaled')]] for (m,p),g in st.groupby(['model','pct'])])
    rank=out([('LambdaRank','tuned','内选')])
    reg=out([(m,k,t) for m in ('Ridge','Lasso','Elastic Net') for k,t in [('scaled','校正'),('tuned','内选')]])
    mlp=out([('MLP','steps','补足步数'),('MLP','small','单层 32'),('MLP','drop','Dropout 0.3')])
    rankdays=table(['比例','验证日','原排序树','调整后排序树','校正 Ridge','排序树减校正 Ridge'],[[str(p)+'%',str(d)+' 日',f'{u.base:.5f}',f'{u.val:.5f}',f'{v:.5f}',f'{u.val-v:+.5f}'] for (p,d),group in ds.groupby(['pct','day']) for u in group[group.model=='LambdaRank'].itertuples() for v in group[(group.model=='Ridge')&(group['mode']=='scaled')].val])
    contrast=table(['相减顺序','训练比例','配对差均值','抽样标准差','差值为正'],[[lab,str(p)+'%',f'{g[k].mean():+.5f}',f'{g[k].std():.5f}',str((g[k]>0).sum())+'/10'] for k,lab in [('rank_vs_scaled_ridge','调整排序树 − 校正 Ridge'),('small_vs_steps','单层 32 − 补足步数'),('drop_vs_steps','Dropout 0.3 − 补足步数')] for p,g in ps.groupby('pct')])
    template=(D/'第二阶段'/'解答模板.md').read_text().replace('](../','](')
    for k,v in dict(choices=choices,fixed=fixed,sparse=sparse,rank=rank,reg=reg,mlp=mlp,rankdays=rankdays,contrast=contrast).items():
        template=template.replace('@@'+k+'@@',v)
    (D/'第三问完整解答.md').write_text(template)
if __name__=='__main__':make()
