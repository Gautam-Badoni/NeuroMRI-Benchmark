"""Replay preparation with the case-insensitive relative path ordering of Windows."""
from pathlib import Path,PureWindowsPath
import argparse,hashlib
import neuromri.prepare as prep
original=prep.discover
def windows_paths(root,variant):
    files,chosen,counts=original(root,variant)
    return sorted(files,key=lambda item:PureWindowsPath(item[0].as_posix())),chosen,counts
def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    prep.discover=windows_paths
    prep.prepare(a.root,a.output,seed=42,hash_radius=5,rotation_sweep=(5.,10.))
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())
if __name__=='__main__':main()
