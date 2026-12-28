"""Verify the exact split, recheck saved predictions and build a class-by-class flow table."""
from pathlib import Path
import argparse,hashlib,json
import pandas as pd
from neuromri import CLASSES
from neuromri.prepare import label_for
from benchmark import DIGEST

def verify(base):
    man=base/'split/manifest.csv'
    if hashlib.sha256(man.read_bytes()).hexdigest()!=DIGEST: raise RuntimeError('Manifest digest mismatch')
    log=man.with_suffix('.excluded.csv')
    if hashlib.sha256(log.read_bytes()).hexdigest()!='821161cd233d5f756955094bd9a6ce1e9be3c17fd371cfabf646c5b4dd173af1':
        raise RuntimeError('Exclusion log digest mismatch')
    meta=json.loads(man.with_suffix('.audit.json').read_text())
    f=pd.read_csv(man)
    r=pd.read_csv(man.with_suffix('.excluded.csv'))
    assert not f.path.duplicated().any() and not r.path.duplicated().any() and not set(r.path)&set(f.path)
    assert f.groupby('group_id').split.nunique().max()==1 and f.groupby('sha256').split.nunique().max()==1
    r['class_name']=r.path.map(lambda p:label_for(Path(p)))
    t=pd.crosstab(f.class_name,f.split).reindex(CLASSES)
    t['excluded']=r.class_name.value_counts()
    t['source']=pd.Series(meta['discovered_class_counts'])
    assert (t[['train','val','test','excluded']].sum(1)==t.source).all()
    print(t.to_string())
    print(r.reason.value_counts())
    print('Groups', f.groupby('split').group_id.nunique().to_dict())
    print('File dimensions', f.groupby(['width','height']).size().to_dict())
    for split,name in [('test','final_cbam_test_verified'),('val','hybrid_cbam_val'),('val','vit_swin_ensemble_val')]:
        if not (base/'runs'/name/'predictions.csv').is_file():continue
        pred=pd.read_csv(base/'runs'/name/'predictions.csv')
        target=f[f.split==split]
        z=target.merge(pred,on=['path','group_id'],validate='one_to_one')
        assert len(z)==len(target)==len(pred) and (z.label==z.true_label).all()
        print(name,len(z),'matching paths, groups and labels')
    for folder in (base/'runs').glob('b200_*'):
        assert (folder/'manifest.sha256').read_text().strip()==DIGEST
    return t
if __name__=='__main__':verify(Path(__file__).resolve().parent)
