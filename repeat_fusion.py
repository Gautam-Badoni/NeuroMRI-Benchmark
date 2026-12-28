"""Two additional paired runs alongside the existing seed-42 results. Validation only."""
import argparse,hashlib,json,subprocess,sys,statistics,csv,zipfile
from pathlib import Path
from benchmark import DIGEST
BASE=Path(__file__).resolve().parent
RUNS=('mig_vit','vit_convnext','vit_convnext_cbam')
METRICS=['val_accuracy','val_macro_f1','val_balanced_accuracy']
def summarize(records,folder):
    if set(records)!={(s,k) for k in RUNS for s in (42,43,44)}:
        raise ValueError('All nine stage summaries are required')
    with (folder/'paired_validation.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','metric','seed42','seed43','seed44','mean','sample_sd'])
        for m in METRICS:
            v={}
            for k in RUNS:
                v[k]=[100*records[s,k][m] for s in (42,43,44)]
            v['cbam_minus_plain_pp']=[b-a for a,b in zip(v[RUNS[1]],v[RUNS[2]])]
            for k,z in v.items():
                w.writerow([k,m,*z,statistics.mean(z),statistics.stdev(z)])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='data/Brain Disease')
    p.add_argument('--manifest',type=Path,default=Path('data/manifest.csv'))
    p.add_argument('--out',type=Path,default=Path('runs/paired_repeats'))
    p.add_argument('--train',action='store_true',help='Launch six additional training jobs sequentially')
    a=p.parse_args()
    if hashlib.sha256(a.manifest.read_bytes()).hexdigest()!=DIGEST:raise ValueError('Use the original manifest bytes')
    configs={}
    for k in RUNS:
        configs[k]=json.loads((BASE/'configs'/('b200_'+k+'.yaml')).read_text())
    results={}
    for s in (42,43,44):
        parent=Path('runs') if s==42 else a.out/str(s)
        for k in RUNS:
            run=parent/('b200_'+k)
            if s!=42:
                config=json.loads(json.dumps(configs[k]))
                config['train']['seed']=s
                config['data'].update(root=a.root,manifest=str(a.manifest))
                if k!='mig_vit':
                    config['model']['hybrid']['vit_checkpoint']=str(parent/'b200_mig_vit/best.pt')
                if not (run/'summary.json').exists():
                    if run.exists():raise FileExistsError(f'Incomplete run {run}. Inspect or resume with the training CLI.')
                    if not a.train:raise FileNotFoundError(f'{run} missing. Use --train for the additional seeds.')
                    parent.mkdir(parents=True,exist_ok=True)
                    path=parent/(k+'.yaml')
                    path.write_text(json.dumps(config,indent=2))
                    subprocess.run([sys.executable,'-m','neuromri','train','--config',str(path),'--out',str(run),'--device','cuda'],check=True)
            used=json.loads((run/'config.json').read_text())
            if used['train']['seed']!=s or (run/'manifest.sha256').read_text().strip()!=DIGEST:raise ValueError(str(run))
            if s!=42 and (used['train']!=config['train'] or used['model']!=config['model'] or used['augment']!=config['augment']):raise ValueError('Unexpected settings '+str(run))
            results[s,k]=json.loads((run/'summary.json').read_text())['best_record']
    summarize(results,a.out)
    with zipfile.ZipFile(a.out/'paired_validation.zip','w',zipfile.ZIP_DEFLATED) as z:
        for s,k in results:
            parent=Path('runs') if s==42 else a.out/str(s)
            for f in ('history.csv','summary.json','config.json','manifest.sha256'):
                z.write(parent/('b200_'+k)/f,f'{s}/{k}/{f}')
        z.write(a.out/'paired_validation.csv','paired_validation.csv')
    print(a.out/'paired_validation.zip')
if __name__=='__main__':main()
