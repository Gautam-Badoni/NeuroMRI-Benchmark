"""Distributed BF16 training with exact validation and resumable rank-local RNG."""
from contextlib import nullcontext
from pathlib import Path
import json
import math
import os
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm.auto import tqdm
from . import CLASSES
from .config import validate
from .data import load_manifest,manifest_digest,verify_files,class_weights
from .ddp_data import loader_for
from .distributed import Runtime,rng_snapshot,rng_restore
from .sharding import global_grad_scale
from .metrics import metrics,plot_history
from .models import build_model,build_optimizer,EMA
from .train import setup_seed,amp_context,amp_dtype,learning_rate_factor
from timm.data import resolve_model_data_config


def to_cpu(obj):
    # Preserve OrderedDict's state_dict metadata if present.
    from collections import OrderedDict
    if isinstance(obj,torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj,OrderedDict):
        out=OrderedDict((k,to_cpu(v)) for k,v in obj.items())
        if hasattr(obj,"_metadata"):
            out._metadata=obj._metadata
        return out
    if isinstance(obj,dict):
        return {k:to_cpu(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [to_cpu(v) for v in obj]
    if isinstance(obj,tuple):
        return tuple(to_cpu(v) for v in obj)
    return obj

def save_atomic(state,path):
    temp=path.with_suffix(".tmp")
    torch.save(to_cpu(state),temp)
    os.replace(temp,path)

def raw_model(model):
    return model.module if isinstance(model,DDP) else model

def make_optimizer(model,cfg,rt):
    # Build differential-LR params using existing optimizer implementation.
    return build_optimizer(model,cfg,fused=rt.device.type=="cuda" and cfg["train"].get("fused_adamw",False))

def batch_loss(logits,y,weights,smoothing,y2=None,lam=1.):
    """Return summed weighted CE and correct denominator, including MixUp.
    Scaling AFTER DDP reduction makes the global effective-batch objective exact.
    """
    loss=F.cross_entropy(logits,y,weight=weights,label_smoothing=smoothing,reduction="sum")
    denom=weights[y].sum() if weights is not None else logits.new_tensor(y.numel(),dtype=torch.float32)
    if y2 is not None:
        loss=lam*loss+(1-lam)*F.cross_entropy(logits,y2,weight=weights,label_smoothing=smoothing,reduction="sum")
        if weights is not None:
            denom=lam*denom+(1-lam)*weights[y2].sum()
    return loss,denom

def train_epoch(model,loader,opt,scaler,ema,weights,cfg,rt,dtype,step,total,warmup,base_lrs):
    model.train()
    t,a=cfg["train"],cfg["augment"]
    opt.zero_grad(set_to_none=True)
    epoch_stats=torch.zeros(3,device=rt.device,dtype=torch.float64)
    window_den=torch.zeros((),device=rt.device,dtype=torch.float32)
    progress=tqdm(loader,desc="Train",disable=not rt.main,leave=False)
    for i,(x,y,_) in enumerate(progress):
        x=x.to(rt.device,non_blocking=True)
        y=y.to(rt.device,non_blocking=True)
        sync=((i+1)%t["accum_steps"]==0 or i+1==len(loader))
        context=model.no_sync() if rt.distributed and not sync else nullcontext()
        with context:
            alpha=a["mixup_alpha"]
            if alpha>0:
                lam=float(np.random.beta(alpha,alpha))
                perm=torch.randperm(len(y),device=rt.device)
                x=lam*x+(1-lam)*x[perm]
                y2=y[perm]
            else:
                lam,y2=1.,None
            with amp_context(dtype,rt.device):
                loss,denom=batch_loss(model(x),y,weights,t["label_smoothing"],y2,lam)
            # Sum, not a mean; normalize once by actual global weights per window.
            scaler.scale(loss).backward()
        window_den+=denom.detach()
        epoch_stats[0]+=loss.detach().double()
        epoch_stats[1]+=denom.detach().double()
        epoch_stats[2]+=len(y)
        if sync:
            # DDP gradients are averaged across ranks; undo average, then
            # divide by global sample/weight denominator (including partial window).
            reduced=rt.sum(window_den.clone())
            factor=global_grad_scale(rt.world,float(reduced.item()))
            scaler.unscale_(opt)
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(factor)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),t["grad_clip"])
            if dtype!=torch.float16 and not torch.isfinite(norm).item():
                raise RuntimeError("Nonfinite gradients; lower LR or inspect inputs")
            lr_factor=learning_rate_factor(step,total,warmup,t["min_lr_ratio"])
            for group,base in zip(opt.param_groups,base_lrs):
                group["lr"]=base*lr_factor
            old_scale=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if ema is not None and scaler.get_scale()>=old_scale:
                ema.update(raw_model(model))
            opt.zero_grad(set_to_none=True)
            window_den.zero_()
            step+=1
    summed=rt.sum(epoch_stats).cpu().numpy()
    if not np.isfinite(summed).all() or summed[1]<=0:
        raise RuntimeError("Nonfinite training statistics")
    return float(summed[0]/summed[1]),step,int(summed[2])

@torch.no_grad()
def distributed_predictions(model,loader,rt,dtype,expected_paths):
    # No DDP wrapper during eval: rank lengths may differ (no sampler padding).
    model.eval()
    if rt.distributed:
        for buffer in model.buffers():
            torch.distributed.broadcast(buffer,src=0)
    labels,probs,paths=[],[],[]
    for x,y,p in tqdm(loader,desc="Evaluate",disable=not rt.main,leave=False):
        with amp_context(dtype,rt.device):
            logits=model(x.to(rt.device,non_blocking=True))
        result=logits.float().softmax(-1).cpu().numpy()
        if not np.isfinite(result).all():
            raise RuntimeError("Nonfinite predictions")
        labels.extend(y.tolist())
        probs.extend(result.tolist())
        paths.extend(p)
    all_parts=rt.gather((labels,probs,paths))
    if not rt.main:
        return None
    records={}
    for ys,ps,files in all_parts:
        for y,p,file in zip(ys,ps,files):
            if file in records:
                raise RuntimeError(f"Duplicate evaluation sample: {file}")
            records[file]=(y,p)
    if set(records)!=set(expected_paths) or len(records)!=len(expected_paths):
        raise RuntimeError("Missing or additional distributed evaluation samples")
    return np.asarray([records[p][0] for p in expected_paths]),np.asarray([records[p][1] for p in expected_paths],dtype=np.float32)

def _fit(cfg,out,rt,resume,callback):
    validate(cfg)
    out=Path(out)
    t,d=cfg["train"],cfg["data"]
    if rt.main:
        out.mkdir(parents=True,exist_ok=True)
        if not resume and ((out/"last.pt").exists() or (out/"best.pt").exists()):
            raise FileExistsError(f"{out} has a checkpoint; use --resume or a new directory")
        if resume and not (out/"last.pt").is_file():
            raise FileNotFoundError("Missing last.pt")
    rt.barrier()
    setup_seed(t["seed"]+rt.rank,t["deterministic"])
    if rt.device.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=bool(t.get("tf32",True))
        torch.backends.cudnn.allow_tf32=bool(t.get("tf32",True))
    dtype=amp_dtype(cfg,rt.device)
    frame=load_manifest(d["manifest"])
    digest=manifest_digest(d["manifest"])
    train_frame=frame[frame.split=="train"]
    val_frame=frame[frame.split=="val"]
    if len(train_frame)<rt.world:
        raise ValueError("Fewer training rows than ranks")
    if rt.main:
        verify_files(d["root"],frame[frame.split!="test"])
        print(f"Training {len(train_frame)} / validation {len(val_frame)}; held-out test locked; {rt.world} ranks; per GPU batch {d['batch_size']}; effective batch {d['batch_size']*rt.world*t['accum_steps']}; AMP {dtype}",flush=True)
    rt.barrier()
    # Download pretrained weights on rank zero only, then DDP broadcasts weights.
    model=build_model(cfg,pretrained=False if resume or not rt.main else None).to(rt.device)
    norm=resolve_model_data_config(model)
    d["mean"],d["std"]=list(norm["mean"]),list(norm["std"])
    if rt.distributed:
        ddp=DDP(model,device_ids=[rt.local_rank] if rt.device.type=="cuda" else None,
                broadcast_buffers=True,gradient_as_bucket_view=True)
    else:
        ddp=model
    opt=make_optimizer(model,cfg,rt)
    base_lrs=[g["lr"] for g in opt.param_groups]
    scaler=torch.amp.GradScaler("cuda",enabled=dtype==torch.float16)
    ema=EMA(model,t["ema_decay"]) if t["ema_decay"] else None
    weights=class_weights(train_frame,d["balance_power"]).to(rt.device) if d["balance"]=="weighted_loss" else None
    probe_loader=loader_for(cfg,train_frame,rt,training=True,epoch=0)
    steps_epoch=math.ceil(len(probe_loader)/t["accum_steps"])
    del probe_loader
    total,warmup=steps_epoch*t["epochs"],steps_epoch*t["warmup_epochs"]
    val_loader=loader_for(cfg,val_frame,rt)
    clean_loader=loader_for(cfg,train_frame,rt) if t["clean_train_eval"] else None
    history,start,step,best,best_epoch,waited=[],0,0,-float("inf"),0,0
    if resume:
        ck=torch.load(out/"last.pt",map_location="cpu",weights_only=False)
        if ck["config"]!=cfg or ck["manifest_sha256"]!=digest or tuple(ck["classes"])!=CLASSES or ck["world_size"]!=rt.world:
            raise ValueError("Resume requires identical config, manifest, classes and world size")
        if ck["backend"]!=rt.device.type:
            raise ValueError("Resume requires same backend type")
        model.load_state_dict(ck["model"],strict=True)
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        if ema:
            ema.model.load_state_dict(ck["ema"])
            ema.updates=ck["ema_updates"]
        start,step,best,best_epoch,waited,history=(ck[k] for k in ["epoch","step","best","best_epoch","waited","history"])
        rng_restore(ck["rng_by_rank"][rt.rank],rt)
        del ck
    if rt.main:
        (out/"config.json").write_text(json.dumps(cfg,indent=2))
        (out/"manifest.sha256").write_text(digest+"\n")
        hardware={"world_size":rt.world,"device":str(rt.device),"torch":torch.__version__,"cuda":torch.version.cuda,
                  "gpu":torch.cuda.get_device_name(rt.device) if rt.device.type=="cuda" else None}
        (out/"runtime.json").write_text(json.dumps(hardware,indent=2))
    for epoch in range(start,t["epochs"]):
        if waited>=t["patience"] and epoch>=t["min_epochs"]:
            break
        tic=time.time()
        loader=loader_for(cfg,train_frame,rt,True,epoch)
        loss,step,n=train_epoch(ddp,loader,opt,scaler,ema,weights,cfg,rt,dtype,step,total,warmup,base_lrs)
        selected=ema.model if ema else model
        result=distributed_predictions(selected,val_loader,rt,dtype,val_frame.path.tolist())
        train_result=distributed_predictions(selected,clean_loader,rt,dtype,train_frame.path.tolist()) if clean_loader is not None else None
        if rt.main:
            vm=metrics(*result)
            record={"epoch":epoch+1,"optimization_loss":loss,**{f"val_{k}":v for k,v in vm.items()}}
            if train_result is not None:
                tm=metrics(*train_result)
                record.update({f"train_clean_{k}":v for k,v in tm.items()})
                record["accuracy_gap"]=tm["accuracy"]-vm["accuracy"]
            record.update(seconds=time.time()-tic,backbone_lr=min(g["lr"] for g in opt.param_groups),training_draws=n)
            history.append(record)
            score=vm[t["selection_metric"]]
            improved=score>best+t["min_delta"]
            if improved:
                best,best_epoch,waited=score,epoch+1,0
            else:
                waited+=1
            status=(best,best_epoch,waited,improved,score)
        else:
            status=None
        best,best_epoch,waited,improved,score=rt.broadcast(status)
        states=rt.gather(rng_snapshot(rt))
        if rt.main:
            common={"config":cfg,"classes":CLASSES,"manifest_sha256":digest,"epoch":epoch+1,"world_size":rt.world,"backend":rt.device.type}
            if improved:
                save_atomic({**common,"score":score,"model":selected.state_dict()},out/"best.pt")
            save_atomic({**common,"step":step,"best":best,"best_epoch":best_epoch,"waited":waited,
                         "model":model.state_dict(),"ema":ema.model.state_dict() if ema else None,
                         "ema_updates":ema.updates if ema else 0,"optimizer":opt.state_dict(),
                         "scaler":scaler.state_dict(),"history":history,"rng_by_rank":states},out/"last.pt")
            plot_history(history,out)
            print(f"Epoch {epoch+1} | val accuracy {vm['accuracy']:.4f} | macro-F1 {vm['macro_f1']:.4f} | gap {record.get('accuracy_gap','n/a')} | best epoch {best_epoch}",flush=True)
            if callback is not None:
                callback(epoch+1,score)
        rt.barrier()
    if rt.main:
        record=next((r for r in history if r["epoch"]==best_epoch),{})
        summary={"best_epoch":best_epoch,"selection_metric":t["selection_metric"],"best_score":best,"best_record":record,
                 "target_reached_on_validation":record.get("val_accuracy",0)>=.95,"test_used_for_selection":False}
        (out/"summary.json").write_text(json.dumps(summary,indent=2))
        return summary
    return None

def fit(cfg,out,device_request="auto",resume=False,epoch_callback=None):
    rt=Runtime.start(device_request)
    try:
        if epoch_callback is not None and rt.distributed:
            raise ValueError("Optuna callback supported in a single-process trial only")
        return _fit(cfg,out,rt,resume,epoch_callback)
    finally:
        rt.close()
