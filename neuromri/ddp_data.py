import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from .data import MRIDataset,build_transform,seed_worker,class_weights
from .distributed import ExactShard,WeightedShard

def loader_for(cfg,frame,rt,training=False,epoch=0):
    d,t=cfg["data"],cfg["train"]
    dataset=MRIDataset(d["root"],frame,build_transform(cfg,training))
    if training:
        if d["balance"]=="sampler":
            weights=class_weights(frame,d["balance_power"])[frame.label.to_numpy(dtype=int)]
            sampler=WeightedShard(weights,rt.rank,rt.world,t["seed"],epoch)
        else:
            sampler=DistributedSampler(dataset,num_replicas=rt.world,rank=rt.rank,shuffle=True,
                                       seed=t["seed"],drop_last=True)
            sampler.set_epoch(epoch)
    else:
        sampler=ExactShard(len(dataset),rt.rank,rt.world)
    gen=torch.Generator().manual_seed(t["seed"]+1009*epoch+rt.rank*100003+(0 if training else 7))
    nworkers=d["workers"]
    opts={"prefetch_factor":2} if nworkers else {}
    return DataLoader(dataset,batch_size=d["batch_size"],sampler=sampler,num_workers=nworkers,
                      generator=gen,worker_init_fn=seed_worker,pin_memory=rt.device.type=="cuda",
                      drop_last=False,**opts)
