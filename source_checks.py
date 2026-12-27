"""Descriptive proxies. File suffixes are not acquisition-site identifiers."""
from pathlib import Path
import pandas as pd
base=Path(__file__).parent
for split in ('hybrid_cbam_val','final_cbam_test_verified'):
    f=pd.read_csv(base/'runs'/split/'predictions.csv')
    f['extension']=f.path.map(lambda p:Path(p).suffix.lower())
    f['wrong']=f.true_label!=f.pred_label
    f['to_very_mild']=f.pred_label==2
    print(split)
    print(pd.crosstab(f.true_label,f.extension))
    print(f[f.true_label==8].groupby('extension').agg(images=('path','size'),errors=('wrong','sum'),
        predicted_very_mild=('to_very_mild','sum'),groups=('group_id','nunique')))
