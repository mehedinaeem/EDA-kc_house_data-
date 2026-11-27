"""Explicit saliency metrics at one fixed map resolution; no scanpath metrics."""
import numpy as np

def probability(array):
    a=np.asarray(array,dtype=np.float64)
    if a.ndim!=2 or not np.isfinite(a).all() or (a<0).any() or a.sum()<=0:raise ValueError('Expected finite nonnegative nonempty 2D map')
    return a/a.sum()

def evaluate_maps(prediction,target,fixation_counts):
    p=probability(prediction);q=probability(target);counts=np.asarray(fixation_counts,float)
    if p.shape!=q.shape or counts.shape!=p.shape or not np.isfinite(counts).all() or (counts<0).any() or counts.sum()<=0:raise ValueError('Incompatible maps or absent fixation counts')
    ps=p.std();qs=q.std();eps=1e-12
    return {'CC':float(np.mean((p-p.mean())*(q-q.mean()))/(ps*qs)) if ps>eps and qs>eps else None,
        'NSS':float((((p-p.mean())/ps)*counts).sum()/counts.sum()) if ps>eps else None,
        'SIM':float(np.minimum(p,q).sum()),
        'KL':float(np.sum(q*np.log((q+eps)/(p+eps))))}

def summarize(rows):
    output={}
    for metric in ['CC','NSS','SIM','KL']:
        values=[r[metric] for r in rows if r[metric] is not None]
        output[metric]={'mean':float(np.mean(values)) if values else None,'std':float(np.std(values)) if values else None,'n_defined':len(values),'n_images':len(rows)}
    return output
