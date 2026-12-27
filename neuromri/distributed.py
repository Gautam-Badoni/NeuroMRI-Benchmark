"""Single-node torchrun support; exact evaluation shards and rank-local RNG."""
from dataclasses import dataclass
import os
import random
from datetime import timedelta
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler
from .sharding import exact_indices

@dataclass
class Runtime:
    device: torch.device
    rank: int = 0
    world: int = 1
    local_rank: int = 0

    @property
    def main(self):
        return self.rank == 0

    @property
    def distributed(self):
        return self.world > 1

    @classmethod
    def start(cls, request="auto"):
        world = int(os.environ.get("WORLD_SIZE","1"))
        rank = int(os.environ.get("RANK","0"))
        local = int(os.environ.get("LOCAL_RANK","0"))
        if world > 1:
            if request == "cpu":
                device, backend = torch.device("cpu"), "gloo"
            else:
                if not torch.cuda.is_available():
                    raise RuntimeError("torchrun requested GPU ranks but CUDA is unavailable. Install the cu128 wheels and verify GPU access.")
                if request not in {"auto","cuda"}:
                    raise ValueError("Use --device cuda (not cuda:N) with torchrun; LOCAL_RANK selects each GPU")
                if local >= torch.cuda.device_count():
                    raise RuntimeError("LOCAL_RANK exceeds visible GPUs; reduce --nproc-per-node")
                torch.cuda.set_device(local)
                device,backend = torch.device("cuda",local),"nccl"
            dist.init_process_group(backend=backend,timeout=timedelta(minutes=40))
            return cls(device,rank,world,local)
        request = ("cuda" if torch.cuda.is_available() else "cpu") if request=="auto" else request
        device = torch.device(request)
        if device.type=="cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; use a Blackwell-compatible PyTorch wheel")
            torch.cuda.set_device(device.index if device.index is not None else 0)
            device = torch.device("cuda",torch.cuda.current_device())
        return cls(device)
    def barrier(self):
        if self.distributed:
            dist.barrier()
    def sum(self,tensor):
        if self.distributed:
            dist.all_reduce(tensor,op=dist.ReduceOp.SUM)
        return tensor
    def broadcast(self,obj):
        if not self.distributed:
            return obj
        values=[obj if self.main else None]
        dist.broadcast_object_list(values,src=0)
        return values[0]
    def gather(self,obj):
        if not self.distributed:
            return [obj]
        values=[None]*self.world
        dist.all_gather_object(values,obj)
        return values
    def close(self):
        if self.distributed and dist.is_initialized():
            dist.destroy_process_group()

class ExactShard(Sampler):
    """No padding or repeats: use for evaluation only, not DDP training."""
    def __init__(self,n,rank,world):
        self.n,self.rank,self.world=n,rank,world
    def __iter__(self):
        return iter(exact_indices(self.n,self.rank,self.world))
    def __len__(self):
        return len(exact_indices(self.n,self.rank,self.world))

class WeightedShard(Sampler):
    """One global weighted draw, deterministic and evenly partitioned by rank."""
    def __init__(self,weights,rank,world,seed,epoch):
        self.weights=weights.double().cpu()
        self.rank,self.world,self.seed,self.epoch=rank,world,seed,epoch
        self.count=len(weights)//world
        if not self.count:
            raise ValueError("Training split smaller than world size")
    def __len__(self):
        return self.count
    def __iter__(self):
        gen=torch.Generator().manual_seed(self.seed+self.epoch)
        ids=torch.multinomial(self.weights,self.count*self.world,replacement=True,generator=gen).tolist()
        return iter(ids[self.rank::self.world])

def rng_snapshot(runtime):
    return {"python":random.getstate(),"numpy":np.random.get_state(),
            "torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state(runtime.device) if runtime.device.type=="cuda" else None}

def rng_restore(state,runtime):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if runtime.device.type=="cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"],runtime.device)
