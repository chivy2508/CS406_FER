"""Seven-class metrics, independent of model and precision."""
import numpy as np

def classification_metrics(y_true, y_pred):
    true, pred = np.asarray(y_true), np.asarray(y_pred)
    if true.ndim != 1 or pred.shape != true.shape or not len(true):
        raise ValueError("Invalid/empty labels.")
    if true.dtype.kind not in "iu" or pred.dtype.kind not in "iu" or np.any((true<0)|(true>6)|(pred<0)|(pred>6)):
        raise ValueError("Invalid class label.")
    cm = np.bincount(7*true.astype(np.int64)+pred.astype(np.int64), minlength=49).reshape(7,7)
    support = cm.sum(axis=1)
    assigned = cm.sum(axis=0)
    tp = cm.diagonal()
    p = np.divide(tp, assigned, out=np.zeros(7,dtype=float), where=assigned!=0)
    r = np.divide(tp, support, out=np.zeros(7,dtype=float), where=support!=0)
    f = np.divide(2*p*r,p+r,out=np.zeros(7,dtype=float),where=(p+r)!=0)
    return {"accuracy":float(tp.sum()/len(true)),"macro_f1":float(f.mean()),
            "macro_precision":float(p.mean()),"macro_recall":float(r.mean()),
            "n":len(true),"confusion_matrix":cm.tolist(),
            "per_class":[{"label":i,"precision":float(p[i]),"recall":float(r[i]),
                          "f1":float(f[i]),"support":int(support[i])} for i in range(7)]}
