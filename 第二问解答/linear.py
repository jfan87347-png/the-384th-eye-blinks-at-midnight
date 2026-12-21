"""无正则化逻辑回归。以无惩罚总交叉熵为目标，用正交化改善条件数。"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import hstack
def fit(X,y):
    A = hstack([X,np.ones((len(y),1))],format='csr')
    y = np.asarray(y,float)
    # 完整独热与截距、嵌套类别有线性依赖。只去掉数值零空间，不加惩罚。
    eig,U = np.linalg.eigh((A.T@A).toarray())
    keep = eig > eig.max()*1e-12
    P = U[:,keep]/np.sqrt(eig[keep])
    def objective(z):
        score = A@(P@z)
        loss = np.logaddexp(0,score).sum()-y@score
        grad = P.T@(A.T@(expit(score)-y))
        return loss,grad
    opt = minimize(objective,np.zeros(keep.sum()),jac=True,method='L-BFGS-B',
                   options={'ftol':1e-12,'gtol':1e-7,'maxiter':2000})
    if not opt.success:
        raise RuntimeError(opt.message)
    return P@opt.x, opt.nit, keep.sum()



