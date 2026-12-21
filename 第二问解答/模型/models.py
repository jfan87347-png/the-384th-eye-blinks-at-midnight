"""11日粗筛，保留各模型每窗口前五个参数组合，再三折五种子复核。"""
import sys
if 'Net' in sys.argv: import torch
from core import *
# depth, leaves, min_data, alpha, lambda, learning_rate, feature_fraction
trees=[(3,7,300,0,5,.05,1),(5,15,100,0,1,.05,1),(6,31,50,.1,1,.05,1),
       (2,4,300,0,5,.05,1),(4,7,300,0,5,.05,1),(3,7,300,0,5,.1,1),
       (3,7,300,0,5,.03,1),(3,7,300,0,5,.05,.8),(3,7,300,0,50,.05,1),
       (3,7,500,0,5,.05,1),(5,15,100,1,10,.1,.8),(4,12,200,.1,10,.03,.6)]
# hidden, dropout, weight_decay, lr, batch
nets=[([32],.3,.01,.001,2048),([32],0,0,.001,2048),([64,32],0,0,.001,2048),
      ([16],.3,.01,.001,2048),([64],.3,.01,.001,2048),([32],.1,.01,.001,2048),
      ([32],.5,.01,.001,2048),([32],.3,0,.001,2048),([32],.3,.01,.0003,2048),
      ([32],.3,.01,.003,2048),([32],.3,.01,.001,4096),([64,32],.1,.001,.0003,1024)]
kinds=['Tree','Rank','Net']
def fitters(t,v,X,V,kind,measure=True):
    f,g=fast_metric(t),fast_metric(v)
    y=t.label.to_numpy()
    if kind=='Net':
        import torch
        torch.set_num_threads(1)
        xx,vv=[torch.from_numpy(a.astype('float32').toarray()) for a in (X,V)]
        yy=torch.tensor(y,dtype=torch.float32)
        def fit(i,steps,seed):
            nn=torch.nn
            torch.manual_seed(int(seed))
            widths,drop,wd,lr,batch=nets[i]
            layers=[];p=X.shape[1]
            for width in widths:
                layers.extend([nn.Linear(p,width),nn.ReLU(),nn.Dropout(drop)])
                p=width
            model=nn.Sequential(*layers,nn.Linear(p,1))
            opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
            loss=nn.BCEWithLogitsLoss()
            for k in range(1,max(steps)+1):
                model.train()
                for ix in torch.randperm(len(y)).split(batch):
                    opt.zero_grad()
                    loss(model(xx[ix]).flatten(),yy[ix]).backward()
                    opt.step()
                if k in steps:
                    model.eval()
                    with torch.no_grad():
                        a=f(model(xx).flatten().numpy()) if measure else None
                        pred=model(vv).flatten().numpy()
                        yield k,a,g(pred),pred
    else:
        import lightgbm as lgb
        group=t.groupby(KEY,sort=False).size().to_numpy() if kind=='Rank' else None
        vgroup=v.groupby(KEY,sort=False).size().to_numpy() if kind=='Rank' else None
        def fit(i,steps,seed):
            d,l,m,a,r,lr,frac=trees[i]
            param=dict(objective='lambdarank' if kind=='Rank' else 'binary',metric='None',
                max_depth=d,num_leaves=l,min_data_in_leaf=m,lambda_l1=a,lambda_l2=r,
                learning_rate=lr,feature_fraction=frac,seed=int(seed),num_threads=1,
                deterministic=True,force_col_wise=True,verbosity=-1)
            train=lgb.Dataset(X,label=y,group=group)
            valid=lgb.Dataset(V,label=v.label.to_numpy(),group=vgroup,reference=train)
            # 只在指定轮次读取累计预测，验证标签不用于更新参数
            results=[]; count=[0]; acc=[None]
            def ev(pred,ds):
                if ds is train: count[0]+=1
                k=count[0]
                if k in steps:
                    if ds is train:
                        if measure: acc[0]=f(pred)
                    else: results.append((k,acc[0],g(pred),pred.copy()))
                return []
            lgb.train(param,train,num_boost_round=int(max(steps)),valid_sets=[train,valid],feval=ev,keep_training_booster=True)
            assert len(results)==len(steps)
            yield from results
    return fit

def search(w,kind):
    start=time.time()
    grid=nets if kind=='Net' else trees
    steps=list(range(1,9)) if kind=='Net' else [10,20,40,80,120,200]
    stem=w+'_'+kind
    for day in [11,12,13]:
        file=f'{stem}_{day}'
        if (OUT/(file+'.csv')).exists():continue
        t,v,X,V,_=inputs(w,day)
        fit=fitters(t,v,X,V,kind)
        rows=[]
        def record(i,ks,seed):
            for k,a,h,_ in fit(i,ks,seed):
                rows.append(dict(window=w,day=day,model=kind,config=i,step=k,seed=seed,train=a,val=h))
            print(w,kind,day,i,seed,round(time.time()-start,1),flush=True)
        if day==11:
            for i in range(len(grid)):record(i,steps,42)
            first=pd.DataFrame(rows)
            write(first,stem+'_screen')
            top=first.sort_values(['val','step','config'],ascending=[False,True,True]).head(5)
            write(top,stem+'_top')
            rows=top.to_dict('records')
        else:top=pd.read_csv(OUT/(stem+'_top.csv'))
        for seed in (seeds[1:] if day==11 else seeds):
            for i,q in top.groupby('config'):record(int(i),q.step.tolist(),seed)
        assert len(rows)==25
        write(pd.DataFrame(rows),file)
        del fit,t,v,X,V
if __name__=='__main__':
    import fcntl
    with (OUT/('.'+'_'.join(sys.argv[1:])+'.lock')).open('w') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        search(*sys.argv[1:])
