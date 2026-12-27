"""Frozen comparisons. Run from the DGX repository, with trusted local checkpoints only."""
from pathlib import Path
import argparse, json, hashlib, zipfile, time
import pandas as pd
import numpy as np
from scipy.stats import binomtest
from scipy.ndimage import binary_propagation
from neuromri import CLASSES, EXPECTED_COUNTS

DIGEST='7c501f8f67dedd66549160a4a69f58fc64fd29990500b58d18df9439b1790206'
MODELS=['mig_vit','vit_bs64','swin_base','convnext_tiny','vit_convnext','vit_convnext_cbam']
EPOCHS=[19,21,36,30,9,4]
CBAM=MODELS[-1]

def paired(a,b):
    cols=['path','true_label','group_id']
    if a.path.duplicated().any() or b.path.duplicated().any():
        raise ValueError('Duplicate test path')
    m=a.merge(b,on=cols,how='outer',validate='1:1',indicator=True)
    if not len(m) or not (m._merge=='both').all():
        raise ValueError('Paired paths, labels or groups differ')
    ok=m.pred_label_x==m.true_label
    alt=m.pred_label_y==m.true_label
    x,y=int((ok&~alt).sum()),int((alt&~ok).sum())
    # Group sign randomization preserves within-group dependence.
    z=(ok.astype(int)-alt.astype(int)).groupby(m.group_id).sum().to_numpy()
    z=z[z!=0]
    rng=np.random.default_rng(42)
    hits=sum(int((np.abs(rng.choice([-1,1],(1000,len(z)))@z)>=abs(z.sum())).sum()) for _ in range(50))
    return dict(n=len(m),both_correct=int((ok&alt).sum()),both_wrong=int((~ok&~alt).sum()),
                cbam_only=x,plain_only=y,accuracy_delta_pp=100*(x-y)/len(m),
                exact_mcnemar_p=float(binomtest(x,x+y,.5).pvalue) if x+y else 1.,
                group_sign_flip_p=(hits+1)/50001)

def border(rgb):
    # Only low-intensity pixels 4-connected to an outer edge, within 16 pixels of it.
    dark=rgb.max(axis=-1)<.02
    ring=np.ones_like(dark)
    ring[16:-16,16:-16]=False
    seed=dark.copy()
    seed[1:-1,1:-1]=False
    return binary_propagation(seed,mask=dark&ring)

def audit(man,out):
    from neuromri.prepare import label_for
    if hashlib.sha256(man.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Split digest differs from the six runs')
    f=pd.read_csv(man)
    counts=pd.crosstab(f.class_name,f.split).reindex(CLASSES)
    counts['source']=pd.Series(EXPECTED_COUNTS)
    counts['difference']=counts.source-counts[['train','val','test']].sum(axis=1)
    counts.to_csv(out/'counts.csv')
    meta=man.with_suffix('.audit.json')
    if meta.exists():
        a=json.loads(meta.read_text())
        for s in ['train','val','test']:
            if any(a['counts'][s][k]!=counts.loc[k,s] for k in CLASSES):
                raise ValueError('Audit does not match manifest')
        (out/'audit.json').write_text(json.dumps(a,indent=2))
    reject=man.with_suffix('.excluded.csv')
    if reject.exists():
        r=pd.read_csv(reject)
        r['class']=r.path.map(lambda p:label_for(Path(p)) or 'Unresolved')
        if set(r.path)&set(f.path) or r.path.duplicated().any():
            raise ValueError('Rejection list overlaps or duplicates files')
        table=pd.crosstab(r['class'],r.reason)
        table['total']=table.sum(axis=1)
        table['unreconciled']=counts.difference.sub(table.total,fill_value=0)
        table.to_csv(out/'exclusions.csv')
    return f[f.split=='test'].copy()

def perturb(ck,root,test,device,out,ref):
    import torch
    from neuromri.models import build_model
    from neuromri.data import make_loader
    from neuromri.train import amp_dtype, amp_context
    state=torch.load(ck,map_location='cpu',weights_only=False)
    cfg=state['config']
    cfg['data'].update(root=str(root),workers=0)
    model=build_model(cfg,pretrained=False)
    model.load_state_dict(state['model'])
    model.to(device).eval()
    mu=np.array(cfg['data']['mean'],dtype='float32')
    sd=np.array(cfg['data']['std'],dtype='float32')
    rows=[]
    with torch.inference_mode():
        for x,y,paths in make_loader(cfg,test):
            rgb=x.permute(0,2,3,1).numpy()*sd+mu
            mask=np.stack([border(a) for a in rgb])
            alt=x.clone().permute(0,2,3,1)
            alt[torch.from_numpy(mask)]=torch.from_numpy((.10-mu)/sd)
            def forward(z):
                with amp_context(amp_dtype(cfg,device),device):
                    return model(z.to(device)).float().softmax(-1).cpu().numpy()
            p=forward(x)
            q=forward(alt.permute(0,3,1,2).contiguous())
            if not np.isfinite([p,q]).all(): raise ValueError('Nonfinite scores')
            for path,k,mask_i,u,v in zip(paths,y.tolist(),mask,p,q):
                rows.append([path,k,int(mask_i.sum()),int(u.argmax()),int(v.argmax()),
                             float(u[k]),float(v[k]),float(v[k]-u[k])])
    t=pd.DataFrame(rows,columns=['path','label','pixels','base','changed','p_true','p_true_changed','delta'])
    t=t.merge(test,on=['path','label'],validate='1:1')
    if len(t)!=len(test) or not (t.set_index('path').base.sort_index()==ref.set_index('path').pred_label.sort_index()).all():
        raise ValueError('Baseline prediction mismatch')
    t['flip']=t.base!=t.changed
    t['original_correct']=t.base==t.label
    t['changed_correct']=t.changed==t.label
    t['affected']=t.pixels>0
    t.to_csv(out/'border_pairs.csv',index=False)
    for name,g in [('all',t),('affected',t[t.affected])]:
        g.groupby('class_name').agg(n=('path','size'),flips=('flip','sum'),before=('original_correct','mean'),
            after=('changed_correct','mean'),mean_delta=('delta','mean'),median_delta=('delta','median')).to_csv(out/f'border_{name}.csv')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,default=Path('data/manifest.csv'))
    p.add_argument('--root',type=Path,default=Path('data/Brain Disease'))
    p.add_argument('--out',type=Path,default=Path('runs/revision_'+time.strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--confirm-final-test',action='store_true')
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    test=audit(args.manifest,out)
    if args.confirm_final_test:
        from neuromri.evaluate import evaluate
        from neuromri.metrics import save_evaluation
        from neuromri.train import resolve_device
        result={}; frames={}
        for name,epoch in zip(MODELS,EPOCHS):
            ck=Path('runs/b200_'+name)/'best.pt'
            if not ck.exists():
                print('Missing',ck)
                continue
            import torch
            st=torch.load(ck,map_location='cpu',weights_only=False)
            if st['epoch']!=epoch or st['manifest_sha256']!=DIGEST:raise ValueError(str(ck))
            if name==CBAM and hashlib.sha256(ck.read_bytes()).hexdigest()!='42642c71f0b583a4f13dcdc82bb02d4c44f80ad961e086084b8e2740d5ba0221':
                raise ValueError('CBAM checkpoint differs from explanation run')
            del st
            result[name]=evaluate([ck],out/name,'test',str(args.root),str(args.manifest),args.device,workers=0)
            f=pd.read_csv(out/name/'predictions.csv')
            frames[name]=f
            if name==CBAM:
                normal=test[test.label==8].merge(f[['path','pred_label']],on='path',validate='1:1')
                normal['error']=normal.pred_label!=8
                normal.groupby(['width','height']).error.agg(['size','sum','mean']).to_csv(out/'normal_manifest_dimensions.csv')
                normal[['path']].sample(frac=1,random_state=42).assign(plane='',outer_contour='').to_csv(out/'normal_blinded_review.csv',index=False)
        if {'mig_vit','swin_base'}<=frames.keys():
            a=frames['mig_vit']; b=frames['swin_base'].set_index('path').loc[a.path].reset_index()
            paired(a,b)
            cols=['prob_'+s for s in CLASSES]
            result['ensemble']=save_evaluation(out/'ensemble',a.path.tolist(),a.true_label.to_numpy(),
                (a[cols].to_numpy()+b[cols].to_numpy())/2,a.group_id.tolist())
        pd.DataFrame(result).T.to_csv(out/'test_results.csv')
        if {CBAM,'vit_convnext'}<=frames.keys():
            (out/'paired.json').write_text(json.dumps(paired(frames[CBAM],frames['vit_convnext']),indent=2))
        if CBAM in frames:
            perturb(Path('runs/b200_'+CBAM)/'best.pt',args.root,test,resolve_device(args.device),out,frames[CBAM])
    with zipfile.ZipFile(str(out)+'.zip','x',zipfile.ZIP_DEFLATED) as z:
        for file in out.rglob('*'):
            if file.suffix in ['.csv','.json']:z.write(file,file.relative_to(out))
    print(str(out)+'.zip')
if __name__=='__main__':main()
