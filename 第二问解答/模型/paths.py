from core import *
from scipy.special import expit
from scipy.optimize import minimize
from linear import fit
Cs=[1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,.001,.003,.01,.1,1.]
def solve(t,X,mix,grid):
    y=t.label.to_numpy(float)
    p=X.shape[1]
    if mix<0:
        w,n,_=fit(X,y)
        yield 0,w[:-1],w[-1],n
        return
    # 初始截距模型满足 L1 最优条件时可直接给出零斜率
    rate=y.mean()
    bias=np.log(rate/(1-rate))
    beta=np.zeros(p)
    bound=abs(X.T@(rate-y)).max()
    D=X[:,:73].toarray(order='F')
    cats=X[:,73:]
    a=np.sqrt(.04*len(y))
    diag=np.asarray(X.power(2).sum(0)).ravel()*.04
    for C in grid:
        l1,l2=mix/C,(1-mix)/C
        if l1>=bound:
            yield C,beta,bias,0
            continue
        scale=np.sqrt(diag+l1+l2)
        def objective(z):
            u,v=z[:p]/scale,z[p:2*p]/scale
            w=u-v
            s=D@w[:73]+cats@w[73:]+z[-1]/a
            r=expit(s)-y
            grad=np.r_[D.T@r,cats.T@r]+l2*w
            loss=np.logaddexp(0,s).sum()-y@s+l1*(u+v).sum()+.5*l2*(w@w)
            return loss,np.r_[(grad+l1)/scale,(l1-grad)/scale,r.sum()/a]
        init=np.r_[np.maximum(beta,0)*scale,np.maximum(-beta,0)*scale,bias*a]
        sol=minimize(objective,init,method='L-BFGS-B',jac=True,bounds=[(0,None)]*(2*p)+[(None,None)],options={'ftol':1e-10,'maxiter':1500,'maxcor':25})
        if not sol.success: raise RuntimeError(sol.message)
        beta=(sol.x[:p]-sol.x[p:2*p])/scale
        bias=sol.x[-1]/a
        yield C,beta,bias,sol.nit
def run(w,day):
    stem=f'{w}_{day}_linear'
    if (OUT/(stem+'.csv')).exists():return
    start=time.time()
    t,v,X,V,names=inputs(w,day)
    assert all(n.startswith('num__') for n in names[:73]) and names[73].startswith('cat__')
    f,g=fast_metric(t),fast_metric(v)
    rows=[]; co=[]
    for mix in [0.,1.,.1,.3,.5,.7,.9,-1.]:
        model={0:'Ridge',1:'Lasso',-1:'Logistic'}.get(mix,'EN')
        for c,beta,bias,nit in solve(t,X,mix,Cs):
            r=dict(window=w,day=day,model=model,mix=mix,C=c,train=f(X@beta+bias),val=g(V@beta+bias),nonzero=(abs(beta)>1e-7).sum(),norm=np.linalg.norm(beta),iterations=nit,dim=len(names),rows=len(t),val_rows=len(v))
            rows.append(r)
            co.append(dict(window=w,day=day,model=model,mix=mix,C=c,intercept=bias,**dict(zip(names,beta))))
        print(w,day,mix,round(time.time()-start,1),flush=True)
    write(pd.DataFrame(co),stem+'_coef')
    write(pd.DataFrame(rows),stem)
if __name__=='__main__':
    for day in [11,12,13]:run(sys.argv[1],day)
