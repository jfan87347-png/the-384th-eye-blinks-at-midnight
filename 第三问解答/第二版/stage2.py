"""复用第一阶段展示清单，按批次保存外层、内部搜索和系数。"""
import sys,os,time
from pathlib import Path
for k in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
if 'net' in sys.argv: import torch
from stage1 import D,CACHE,KEY,b,read,np,pd,save,fast_metric,params,seeds,solve,jobs,ColumnTransformer,OneHotEncoder,StandardScaler
from math import ceil
from models import nets,trees
O=D/'第二阶段'
B=O/'分批'
B.mkdir(parents=True,exist_ok=True)
def encode(t,v):
    cat=['category','subcategory']
    num=[c for c in t if c not in b.META+cat]
    assert len(num)==73 and len(t) and len(v)
    enc=ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)],sparse_threshold=1.)
    X=enc.fit_transform(t)
    return X,enc.transform(v),enc.get_feature_names_out()
def network(t,v,full,stem):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    X,V,_=encode(t,v)
    x,z=[torch.from_numpy(a.astype('float32').toarray()) for a in (X,V)]
    y=torch.tensor(t.label.to_numpy(),dtype=torch.float32)
    f,g=fast_metric(t),fast_metric(v)
    net=params.loc["Net"]
    widths0,drop0,wd,lr,batch=nets[int(net.config)]
    epochs=int(net.step)
    total=epochs*ceil(len(full)/batch)
    orig=epochs*ceil(len(t)/batch)
    prior=pd.read_csv(CACHE/f'Net_{stem}.csv').set_index('seed')
    rows=[]
    for mode,widths,drop in [('steps',widths0,drop0),('small',[32],drop0),('drop',widths0,.3)]:
        for seed in seeds:
            torch.manual_seed(seed)
            layers=[]; p=x.shape[1]
            for w in widths:
                layers.extend([nn.Linear(p,w),nn.ReLU(),nn.Dropout(drop)])
                p=w
            model=nn.Sequential(*layers,nn.Linear(p,1))
            opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
            loss=nn.BCEWithLogitsLoss()
            count=0
            while count<total:
                for ix in torch.randperm(len(y)).split(batch):
                    opt.zero_grad()
                    loss(model(x[ix]).flatten(),y[ix]).backward()
                    opt.step()
                    count+=1
                    if count==orig and mode=='steps' and seed==42:
                        model.eval()
                        with torch.no_grad():
                            check=g(model(z).flatten().numpy())
                        assert abs(check-prior.loc[seed,'val'])<1e-9,(stem,check,prior.loc[seed,'val'])
                        model.train()
                    if count>=total: break
            model.eval()
            with torch.no_grad():
                rows.append(dict(model='Net',mode=mode,seed=seed,orig_steps=orig,steps=total,train=f(model(x).flatten().numpy()),val=g(model(z).flatten().numpy())))
    return rows
def run(kind,idx,total):
    fn={'net':network,'rank':rank,'linear':linear}[kind]
    prev=None
    for j,(day,draw,pct) in enumerate(a for a in jobs() if a[2]!=100):
        if j*total//60!=idx: continue
        stem=f'{day}_{draw}_{pct}'
        out=B/f'{kind}_{stem}.csv'
        if out.exists():continue
        deps=['keys','linear','coef']+(['Net'] if kind=='net' else [])
        deadline=time.monotonic()+600
        while not all((CACHE/f'{k}_{stem}.csv').exists() for k in deps):
            if time.monotonic()>deadline or not os.environ.get("Q3_PIPELINE"): raise FileNotFoundError(f"先运行第一阶段 {stem}")
            time.sleep(5)
        start=time.time()
        if day!=prev:
            full,v=read(9,day),read(day,day+1)
            prev=day
        keys=pd.read_csv(CACHE/f'keys_{stem}.csv')
        assert keys.source.eq('train').all() and keys.impression_id.is_unique
        t=full[full.impression_id.isin(keys.impression_id)].reset_index(drop=True)
        assert len(keys)==t.candidate_position.eq(1).sum() and len(t)==pd.read_csv(CACHE/f'linear_{stem}.csv').rows.iloc[0]
        rows=fn(t,v,full,stem)
        save(pd.DataFrame(rows).assign(day=day,draw=draw,pct=pct),out)
        print(out.name,round(time.time()-start,1),flush=True)
def split(t,full):
    date=full.timestamp.max().normalize()
    a=t[t.timestamp<date].reset_index(drop=True)
    h=t[t.timestamp>=date].reset_index(drop=True)
    assert a.timestamp.max()<h.timestamp.min() and not set(a.impression_id)&set(h.impression_id)
    return a,h,int((full.timestamp<date).sum())
def rank(t,v,full,stem):
    import lightgbm as lgb
    cfg=params.loc["Rank"]
    depth0,leaves0,minleaf,l1,l2,rate,frac=trees[int(cfg.config)]
    assert (depth0,leaves0,cfg.step)==(5,15,200)
    def data(a,h):
        X,V,_=encode(a,h)
        def dataset(M,q,ref):
            return lgb.Dataset(M,label=q.label.to_numpy(),group=q.groupby(KEY,sort=False).size().to_numpy(),reference=ref)
        def run(d,l,steps,seed,outer):
            train=dataset(X,a,None)
            valid=dataset(V,h,train)
            p=dict(objective='lambdarank',metric='None',max_depth=d,num_leaves=l,min_data_in_leaf=minleaf,lambda_l1=l1,lambda_l2=l2,
                   learning_rate=rate,feature_fraction=frac,seed=seed,num_threads=1,deterministic=True,force_col_wise=True,verbosity=-1)
            scores=[]
            f,g=fast_metric(a) if outer else None,fast_metric(h)
            # 仅在预先指定的轮数计算展示等权指标
            def evaluate(env):
                k=env.iteration+1
                if k not in steps:return
                model=env.model
                val=model.eval_valid(lambda pred,ds:[('ndcg5',float(g(pred)),True)])[0][2]
                train_score=model.eval_train(lambda pred,ds:[('ndcg5',float(f(pred)),True)])[0][2] if outer else np.nan
                scores.append(dict(model='Rank',mode='tuned',depth=d,leaves=l,steps=k,seed=seed,train=train_score,val=val))
            lgb.train(p,train,num_boost_round=max(steps),valid_sets=[valid],callbacks=[evaluate],keep_training_booster=True)
            assert len(scores)==len(steps)
            return scores
        return run
    a,h,_=split(t,full)
    fit=data(a,h)
    trials=[]
    for depth,leaves in [(5,15),(4,15),(3,7),(2,4)]:
        trials.extend(fit(depth,leaves,[20,40,80,120,200],42,False))
    best=min(trials,key=lambda r:(-r['val'],r['steps'],r['depth']))
    save(pd.DataFrame(trials).assign(inner_rows=len(a),inner_valid=len(h)),B/f'gridRank_{stem}.csv')
    del fit
    fit=data(t,v)
    rows=[]
    for seed in seeds:
        rows.extend(fit(best['depth'],best['leaves'],[best['steps']],seed,True))
    return rows
def linear(t,v,full,stem):
    a,h,all_n=split(t,full)
    X,V,_=encode(a,h)
    g=fast_metric(h)
    best={}; trials=[]
    for m in ('Ridge','Lasso','EN'):
        cfg=params.loc[m]
        grid={cfg.C*all_n/len(a)*q:q for q in [.01,.03,.1,.3,1.,3.,10.]}
        grid[cfg.C]=0.
        scores=[]
        for c,w,bias,_ in solve(a,X,cfg.mix,sorted(grid)):
            scores.append(dict(model=m,C=c,factor=grid[c],val=g(V@w+bias),nonzero=sum(abs(w)>1e-7)))
        best[m]=min(scores,key=lambda r:(-r['val'],r['C']))['factor']
        trials+=scores
    save(pd.DataFrame(trials).assign(inner_rows=len(a),inner_valid=len(h),inner_all=all_n),B/f'gridLin_{stem}.csv')
    X,V,names=encode(t,v)
    f,g=fast_metric(t),fast_metric(v)
    rows=[]; co=[]
    original=pd.read_csv(CACHE/f'coef_{stem}.csv').set_index('model')
    for m in best:
        cfg=params.loc[m]; base=cfg.C*len(full)/len(t)
        # 内层若选原 C 则直接用第一阶段同一个拟合，避免初始化差异。
        fits={0.:(original.loc[m,names].to_numpy(float),original.loc[m,'intercept'])}
        for c,w,bias,_ in solve(t,X,cfg.mix,sorted({base*q for q in [1.,best[m]] if q})):
            fits[1. if c==base else best[m]]=(w,bias)
        for mode,q in [('scaled',1.),('tuned',best[m])]:
            w,bias=fits[q]
            row=dict(model=m,mode=mode,C=base*q if q else cfg.C,factor=q,seed=0,train=f(X@w+bias),val=g(V@w+bias),nonzero=sum(abs(w)>1e-7))
            rows.append(row)
            co.append(dict(**row,intercept=bias,**dict(zip(names,w))))
    save(pd.DataFrame(co),B/f'coef_{stem}.csv')
    return rows
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
