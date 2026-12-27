"""Verify the inferred supports using independent logged precision, recall and F1 equations."""
from pathlib import Path
from itertools import combinations_with_replacement
from functools import lru_cache
import csv,numpy as np
base=Path(__file__).resolve().parent
N=np.array([367,265,957,1990,1911,2086,768,1920,4402,616])
src=np.array([896,489,2240,2999,3024,3472,1278,3190,7475,900])
v=np.array([79,57,205,426,410,447,165,411,943,132])
print('Training, exclusions',N,src-2*v-N)
@lru_cache(None)
def allocations(total):
 return np.array([np.bincount(k,minlength=10) for k in combinations_with_replacement(range(10),total)])
def test(row):
 e=round(N.sum()*(1-float(row['train_clean_accuracy'])))
 if e>14:return False
 x=allocations(e)
 for fn in x[abs((x/N).sum(1)-10*(1-float(row['train_clean_macro_recall'])))<1e-12]:
  tp=N-fn
  for fp in x[abs((x/(tp+x)).sum(1)-10*(1-float(row['train_clean_macro_precision'])))<1e-12]:
   if (fn+fp<=e).all() and abs((2*tp/(N+tp+fp)).mean()-float(row['train_clean_macro_f1']))<1e-12:return True
 raise RuntimeError(row)
z=0
for f in sorted((base/'runs').glob('b200*/history.csv')):
 rows=list(csv.DictReader(f.open()))
 k=sum(test(r) for r in rows)
 print(f.parent.name,k,len(rows),sum(float(r['seconds']) for r in rows)/60)
 z+=k
print('Verified epochs',z)
