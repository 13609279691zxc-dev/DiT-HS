"""Full-sequence reconstruction metrics over the eligible pixels."""
import math

import numpy as np


BANDS=['B2','B3','B4','B8','B5','B6','B7','B8A','B11','B12']


def ssim_map_7x7(target,pred):
    """Wang SSIM, uniform 7x7 window, sample covariance and reflectance range 1."""
    from scipy.ndimage import uniform_filter
    a=np.asarray(target,dtype='float64'); b=np.asarray(pred,dtype='float64')
    ma=uniform_filter(a,size=7); mb=uniform_filter(b,size=7)
    va=(uniform_filter(a*a,size=7)-ma*ma)*(49/48)
    vb=(uniform_filter(b*b,size=7)-mb*mb)*(49/48)
    cov=(uniform_filter(a*b,size=7)-ma*mb)*(49/48)
    return ((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))


class Pooled:
    def __init__(self):
        self.count=np.zeros(10,dtype=np.int64)
        self.sq=np.zeros(10); self.ab=np.zeros(10); self.target=np.zeros(10); self.target_sq=np.zeros(10)
        self.sam_sum=0.; self.sam_count=0

    def add(self,pred,target,valid):
        # Arrays T,C,H,W, pixel mask T,H,W. Accumulate float64 on CPU.
        p=pred.permute(1,0,2,3).double()[:,valid]
        y=target.permute(1,0,2,3).double()[:,valid]
        if not y.numel(): return
        error=p-y
        self.count+=y.shape[1]; self.sq+=error.square().sum(1).numpy(); self.ab+=error.abs().sum(1).numpy()
        self.target+=y.sum(1).numpy(); self.target_sq+=y.square().sum(1).numpy()
        good=(p.norm(dim=0)>0)&(y.norm(dim=0)>0)
        angles=((p[:,good]*y[:,good]).sum(0)/(p[:,good].norm(dim=0)*y[:,good].norm(dim=0))).clamp(-1,1).acos()
        self.sam_sum+=float(angles.sum())*180/math.pi; self.sam_count+=int(angles.numel())

    def report(self):
        def one(sq,ab,n,sy,sy2):
            if n==0: return {'count':0,'rmse':None,'mae':None,'psnr':None,'r2':None}
            mse=float(sq/n); sst=float(sy2-sy*sy/n)
            return {'count':int(n),'rmse':math.sqrt(mse),'mae':float(ab/n),
                    'psnr':-10*math.log10(mse) if mse>0 else None,'r2':1-float(sq)/sst if sst>0 else None}
        return {'overall':one(self.sq.sum(),self.ab.sum(),self.count.sum(),self.target.sum(),self.target_sq.sum()),
                'sam_deg':self.sam_sum/self.sam_count if self.sam_count else None,
                'bands':{b:one(*v) for b,v in zip(BANDS,zip(self.sq,self.ab,self.count,self.target,self.target_sq))}}
