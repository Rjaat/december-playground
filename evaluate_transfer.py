"""Matched comparison of transfer vs scratch, then screen vs submission 60124142."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from evaluate_generative import validate,screen,contributions
from evaluate_hybrid import contrast
from rank_screen import folds,out,y


def main():
    a,b = validate(np.load(out/"transfer/transfer.npz"))
    c,d = validate(np.load(out/"transfer/scratch.npz"))
    gains = [roc_auc_score(y[v],a[v])-roc_auc_score(y[v],c[v])
             for v in (folds==k for k in range(5))]
    se = np.sqrt(sum((s-t).var(ddof=1)/len(s) for s,t in
                     zip(contributions(y,a),contributions(y,c))))
    report = dict(transfer_auc=roc_auc_score(y,a),scratch_auc=roc_auc_score(y,c),
                  transfer_minus_scratch=gains,paired_se=float(se),
                  direct=screen("transfer",a,b),
                  scratch_screen=screen("scratch",c,d),
                  difference=contrast(a,b,c,d,"transfer-difference"))
    print(json.dumps(report,indent=2))
    (out/"transfer-report.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
