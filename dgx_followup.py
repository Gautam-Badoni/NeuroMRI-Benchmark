"""Run from the original repository with its trusted weights in runs/ and image root in data/."""
import argparse,hashlib,sys,subprocess,zipfile,os
from pathlib import Path
from benchmark import DIGEST,MODELS
HERE=Path(__file__).resolve().parent
def run(*argv):
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join([str(HERE),env.get('PYTHONPATH','')])
    subprocess.run([sys.executable,*map(str,argv)],check=True,env=env)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/Brain Disease'))
    p.add_argument('--manifest',type=Path,default=Path('data/manifest.csv'))
    p.add_argument('--confirm-final-test',action='store_true')
    p.add_argument('--train-repeats',action='store_true')
    a=p.parse_args()
    man=a.manifest if a.manifest.is_file() else HERE/'split/manifest.csv'
    if not man.is_file() or hashlib.sha256(man.read_bytes()).hexdigest()!=DIGEST:
        raise SystemExit('Missing or different split manifest. Do not mix experiments.')
    if not (a.root/'Brain Disease'/'AD Mild'/'AD Mild 101.jpg').is_file():
        raise SystemExit('Use --root pointing at the parent of the Brain Disease directory with the class folders.')
    flags=['--manifest',man.resolve(),'--root',a.root.resolve()]
    if a.confirm_final_test:
        missing=[k for k in MODELS if not Path('runs/b200_'+k+'/best.pt').is_file()]
        if missing:raise SystemExit('Missing trusted checkpoints for '+str(missing))
        run(HERE/'benchmark.py',*flags,'--confirm-final-test')
    if a.train_repeats:run(HERE/'repeat_fusion.py',*flags,'--train')
    if not a.confirm_final_test and not a.train_repeats:run(HERE/'benchmark.py',*flags)
if __name__=='__main__':main()
