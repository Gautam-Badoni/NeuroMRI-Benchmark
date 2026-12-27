"""No downloads, verifies real model training, DDP gradient sync and exact eval."""
import copy
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from . import CLASSES
from .distributed import Runtime,ExactShard
from .ddp_train import train_epoch,distributed_predictions,make_optimizer,save_atomic
from .models import build_model
from .train import setup_seed,amp_dtype

class Synthetic(Dataset):
    def __init__(self,count,size):
        self.n,self.size=count,size
    def __len__(self):
        return self.n
    def __getitem__(self,i):
        g=torch.Generator().manual_seed(i+123)
        return torch.rand(3,self.size,self.size,generator=g),i%len(CLASSES),f"synthetic_{i}"

def show_devices():
    print(f"PyTorch {torch.__version__}; CUDA runtime {torch.version.cuda}; CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print("Build architectures:",torch.cuda.get_arch_list())
        for i in range(torch.cuda.device_count()):
            p=torch.cuda.get_device_properties(i)
            with torch.cuda.device(i):
                print(f"cuda:{i} {p.name} | {p.total_memory/1024**3:.1f} GiB | SM {p.major}.{p.minor} | BF16 {torch.cuda.is_bf16_supported()}")
    else:
        print("No NVIDIA GPU visible. Do not proceed with a DGX GPU run.")

def smoke_test(config,device_request,steps):
    if steps<1:
        raise ValueError("Smoke steps must be positive")
    c=copy.deepcopy(config)
    rt=Runtime.start(device_request)
    try:
        setup_seed(c["train"]["seed"]+rt.rank,False)
        c["train"]["ema_decay"]=0
        dtype=amp_dtype(c,rt.device)
        model=build_model(c,pretrained=False).to(rt.device)
        net=DDP(model,device_ids=[rt.local_rank] if rt.device.type=="cuda" else None,
                gradient_as_bucket_view=True) if rt.distributed else model
        opt=make_optimizer(model,c,rt)
        scaler=torch.amp.GradScaler("cuda",enabled=dtype==torch.float16)
        head=next(model.get_classifier().parameters())
        before=head.detach().clone()
        batch=c["data"]["batch_size"]
        dset=Synthetic(rt.world*batch*steps,c["data"]["image_size"])
        sampler=DistributedSampler(dset,num_replicas=rt.world,rank=rt.rank,shuffle=False,drop_last=True)
        loader=DataLoader(dset,batch_size=batch,sampler=sampler)
        # Different weights ensure the effective-batch denominator is exercised.
        weights=torch.linspace(.8,1.2,len(CLASSES),device=rt.device)
        loss,updates,draws=train_epoch(net,loader,opt,scaler,None,weights,c,rt,dtype,0,max(2,steps),0,[g["lr"] for g in opt.param_groups])
        if torch.equal(before,head.detach()) or not np.isfinite(loss):
            raise RuntimeError("No finite optimizer update")
        # All ranks' updated classifier must be identical; compare to rank zero.
        if rt.distributed:
            reference=head.detach().clone()
            torch.distributed.broadcast(reference,src=0)
            if not torch.allclose(reference,head,rtol=1e-5,atol=1e-6):
                raise RuntimeError("DDP weights diverged")
        # Intentionally uneven sample count; exact validation must never repeat/drop rows.
        val=Synthetic(rt.world*batch+1,c["data"]["image_size"])
        vl=DataLoader(val,batch_size=batch,sampler=ExactShard(len(val),rt.rank,rt.world))
        result=distributed_predictions(model,vl,rt,dtype,[f"synthetic_{i}" for i in range(len(val))])
        if rt.main:
            labels,prob=result
            assert len(labels)==len(val) and prob.shape==(len(val),len(CLASSES))
            assert np.allclose(prob.sum(axis=1),1,atol=1e-5)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/"checkpoint.pt"
                save_atomic({"model":model.state_dict(),"optimizer":opt.state_dict()},path)
                ck=torch.load(path,map_location="cpu",weights_only=True)
                model.load_state_dict(ck["model"],strict=True)
                opt.load_state_dict(ck["optimizer"])
            print(f"SMOKE PASS: {c['model']['name']}; ranks={rt.world}, device={rt.device}, dtype={dtype}; updates={updates}; draws={draws}; loss={loss:.5f}, exact validation samples={len(val)}")
            print("Synthetic test only, not a real-dataset accuracy result.")
        rt.barrier()
    finally:
        rt.close()
