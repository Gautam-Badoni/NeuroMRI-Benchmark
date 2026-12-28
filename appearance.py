"""Exploratory audit of image preparation and a four-feature classifier. No model selection."""
from pathlib import Path
import numpy as np, pandas as pd, json, argparse,hashlib
from PIL import Image
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix
from benchmark import DIGEST

def margins(path):
    with Image.open(path) as im:
        assert im.size==(224,224)
        gray=np.asarray(im.convert('L'))
    # Count successive nearly black whole rows/columns inward, starting at each edge.
    horizontal=gray.max(1)<=5
    vertical=gray.max(0)<=5
    return [int(np.logical_and.accumulate(v).sum()) for v in (horizontal,horizontal[::-1],vertical,vertical[::-1])]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('metadata',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    if hashlib.sha256(a.manifest.read_bytes()).hexdigest()!=DIGEST:raise ValueError('Split mismatch')
    m=pd.DataFrame(json.loads(a.metadata.read_text())['images'])
    m['path']='Brain Disease/'+m.class_name+'/'+m.file_name
    d=pd.read_csv(a.manifest).merge(m[['path','class_name','source_dataset','original_width','original_height','padded_to_square']],on=['path','class_name'],validate='one_to_one')
    assert len(d)==21832
    a.out.mkdir(parents=True,exist_ok=False)
    d.groupby(['split','class_name','source_dataset','padded_to_square']).size().rename('images').to_csv(a.out/'sources.csv')
    d[d.label==8].groupby(['split','original_width','original_height']).size().rename('images').to_csv(a.out/'normal_sizes.csv')
    x=np.array([margins(a.root/path) for path in d.path])
    train=d.split=='train'
    clf=DecisionTreeClassifier(max_depth=4,min_samples_leaf=30,class_weight='balanced',random_state=42)
    clf.fit(x[train],d.label[train])
    for split in ['val','test']:
        z=d.split==split
        y=d.label[z].to_numpy()
        pred=clf.predict(x[z])
        cm=confusion_matrix(y,pred,labels=range(10))
        print(split,'accuracy',accuracy_score(y,pred),'balanced',balanced_accuracy_score(y,pred),'recalls',cm.diagonal()/cm.sum(1),flush=True)
        pd.DataFrame(cm).to_csv(a.out/(split+'_margin_confusion.csv'))
if __name__=='__main__':main()
