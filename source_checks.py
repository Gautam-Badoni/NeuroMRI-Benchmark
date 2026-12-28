"""Descriptive proxies. File suffixes are not acquisition-site identifiers."""
from pathlib import Path
import pandas as pd
from scipy.stats import fisher_exact
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--from-counts',action='store_true',help='Reproduce tests from published counts, without prediction files')
parser.add_argument('--runs',type=Path,default=Path(__file__).parent/'runs')
args=parser.parse_args()
if args.from_counts:
    for name,counts in [('validation',[[41,810],[3,89]]),('test',[[56,825],[0,62]])]:
        print(name,counts,'two-sided Fisher p',fisher_exact(counts,alternative='two-sided').pvalue)
    raise SystemExit(0)
for split in ('hybrid_cbam_val','final_cbam_test_verified'):
    f=pd.read_csv(args.runs/split/'predictions.csv')
    f['extension']=f.path.map(lambda p:Path(p).suffix.lower())
    f['wrong']=f.true_label!=f.pred_label
    f['to_very_mild']=f.pred_label==2
    print(split)
    print(pd.crosstab(f.true_label,f.extension))
    print(f[f.true_label==8].groupby('extension').agg(images=('path','size'),errors=('wrong','sum'),
        predicted_very_mild=('to_very_mild','sum'),groups=('group_id','nunique')))

    n=f[f.true_label==8]
    assert n.groupby('group_id').extension.nunique().max()==1
    table=pd.crosstab(n.extension,n.wrong).reindex(index=['.jpg','.png'],columns=[True,False],fill_value=0)
    print('Exploratory image-level Fisher test, two-sided',fisher_exact(table.to_numpy(),alternative='two-sided').pvalue)
    print('Mean error proportion, equally weighted groups')
    print(n.groupby(['extension','group_id']).wrong.mean().groupby(level=0).mean())
    print('Actual AD Very Mild files', f[f.true_label==2].extension.value_counts().to_dict())
