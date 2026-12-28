"""Count contiguous outer dark lines on exactly the images used for evaluation."""
import csv,sys
from pathlib import Path
from collections import Counter
from appearance import margins
def audit(root,lookup=margins):
    out=[]
    for split,directory in [('val','hybrid_cbam_val'),('test','final_cbam_test_verified')]:
        count=Counter()
        with (Path(__file__).parent/'runs'/directory/'predictions.csv').open() as f:
            for r in csv.DictReader(f):
                x=lookup(root/r['path'])
                k=r['true_class']
                count[k,'all']+=1
                count[k,'with_margin']+=int(any(x))
                if {k,r['pred_class']}=={'Normal','AD Very Mild'}:
                    count[k,'pair_errors']+=1
                    count[k,'pair_errors_with_margin']+=int(any(x))
        for k in sorted(set(name for name,metric in count)):
            out.append([split,k]+[count[k,col] for col in ('all','with_margin','pair_errors','pair_errors_with_margin')])
    return out
def save(rows,output):
    with output.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['split','class','images','with_margin','normal_very_mild_errors','pair_errors_with_margin'])
        w.writerows(rows)
if __name__=='__main__':save(audit(Path(sys.argv[1])),Path(sys.argv[2]))
