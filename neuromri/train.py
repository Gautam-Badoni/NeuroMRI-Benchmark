import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm
from . import CLASSES
from .config import validate
from .data import load_manifest, manifest_digest, make_loader, class_weights, verify_files
from .metrics import metrics, plot_history
from .models import build_model, build_optimizer, EMA


def setup_seed(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def resolve_device(request):
    device = torch.device("cuda" if request == "auto" and torch.cuda.is_available() else
                          "cpu" if request == "auto" else request)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install a compatible CUDA PyTorch build or use --device cpu.")
    return device


def amp_dtype(cfg, device):
    mode = cfg["train"]["amp"]
    if device.type != "cuda" or mode == "off":
        return None
    if mode == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16; choose fp16 or auto.")
    return torch.bfloat16 if mode == "bf16" or (mode == "auto" and torch.cuda.is_bf16_supported()) else torch.float16


def amp_context(dtype, device):
    return torch.autocast(device_type=device.type, dtype=dtype) if dtype is not None else nullcontext()


@torch.inference_mode()
def predict(model, loader, device, dtype):
    model.eval()
    p, y, paths = [], [], []
    for x, target, path in loader:
        with amp_context(dtype, device):
            logits = model(x.to(device, non_blocking=True))
        probs = logits.float().softmax(dim=-1)
        if not torch.isfinite(probs).all():
            raise RuntimeError("Non-finite evaluation probability; disable AMP and check learning rate/data.")
        p.append(probs.cpu().numpy())
        y.append(target.numpy())
        paths.extend(path)
    return np.concatenate(y), np.concatenate(p), paths


def learning_rate_factor(step, total, warmup, minimum):
    if warmup > 0 and step < warmup:
        return (step + 1)/warmup
    span = max(total-warmup-1, 1)
    progress = min(1, max(0,(step-warmup)/span))
    return minimum + (1-minimum)*0.5*(1+math.cos(math.pi*progress))


def train_epoch(model, loader, criterion, optimizer, scaler, ema, cfg, device, dtype, step, total, warmup, base_lrs):
    model.train()
    t, a = cfg["train"], cfg["augment"]
    accum = t["accum_steps"]
    optimizer.zero_grad(set_to_none=True)
    total_loss, n = 0.0, 0
    for i, (x,y,_) in enumerate(tqdm(loader, desc="Training", leave=False)):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        start = (i//accum)*accum
        window = min(accum, len(loader)-start)
        with amp_context(dtype, device):
            if a["mixup_alpha"] > 0:
                lam = float(np.random.beta(a["mixup_alpha"], a["mixup_alpha"]))
                perm = torch.randperm(x.shape[0],device=device)
                logits = model(lam*x+(1-lam)*x[perm])
                loss = lam*criterion(logits,y)+(1-lam)*criterion(logits,y[perm])
            else:
                loss = criterion(model(x), y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss; inspect logs, lower LR or disable AMP.")
        scaler.scale(loss/window).backward()
        if (i-start+1) == window:
            factor = learning_rate_factor(step,total,warmup,t["min_lr_ratio"])
            for g, lr in zip(optimizer.param_groups,base_lrs):
                g["lr"] = lr*factor
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if ema and scaler.get_scale() >= old_scale:
                ema.update(model)
            optimizer.zero_grad(set_to_none=True)
            step += 1
        total_loss += float(loss.detach())*len(y)
        n += len(y)
    return total_loss/n, step


def atomic_save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state,tmp)
    os.replace(tmp,path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def fit(cfg, out, device_request="auto", resume=False, epoch_callback=None):
    validate(cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not resume and ((out/"last.pt").exists() or (out/"best.pt").exists()):
        raise FileExistsError(f"{out} already contains checkpoints; use --resume or choose a new directory.")
    t,d = cfg["train"],cfg["data"]
    setup_seed(t["seed"],t["deterministic"])
    device = resolve_device(device_request)
    dtype = amp_dtype(cfg,device)
    frame = load_manifest(d["manifest"])
    digest = manifest_digest(d["manifest"])
    train_frame = frame[frame.split=="train"]
    val_frame = frame[frame.split=="val"]
    print(f"Device {device}; AMP {dtype}; training {len(train_frame)}, validation {len(val_frame)}; test is locked.")
    # Validate the train/validation bytes only; test images are not opened here.
    verify_files(d["root"], frame[frame.split != "test"])
    model = build_model(cfg, pretrained=False if resume else None).to(device)
    from timm.data import resolve_model_data_config
    pretrained_data = resolve_model_data_config(model)
    d["mean"] = list(pretrained_data["mean"])
    d["std"] = list(pretrained_data["std"])
    optimizer = build_optimizer(model,cfg)
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=dtype==torch.float16)
    ema = EMA(model,t["ema_decay"]) if t["ema_decay"] else None
    weights = class_weights(train_frame,d["balance_power"]).to(device) if d["balance"]=="weighted_loss" else None
    criterion = nn.CrossEntropyLoss(weight=weights,label_smoothing=t["label_smoothing"])
    val_loader = make_loader(cfg,val_frame)
    clean_loader = make_loader(cfg,train_frame) if t["clean_train_eval"] else None
    steps_epoch = math.ceil(math.ceil(len(train_frame)/d["batch_size"])/t["accum_steps"])
    total = t["epochs"]*steps_epoch
    warmup = t["warmup_epochs"]*steps_epoch
    history, start, step, best, best_epoch, waited = [], 0, 0, -float("inf"), 0, 0
    if resume:
        if not (out/"last.pt").exists():
            raise FileNotFoundError("No last.pt checkpoint to resume")
        ck = torch.load(out/"last.pt",map_location="cpu",weights_only=False)
        if ck["config"]!=cfg or ck["manifest_sha256"]!=digest or tuple(ck["classes"])!=CLASSES:
            raise ValueError("Resume config, classes or split manifest changed.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        if ema:
            ema.model.load_state_dict(ck["ema"])
            ema.updates = ck["ema_updates"]
        start,step,best,best_epoch,waited,history = (ck["epoch"],ck["step"],ck["best"],ck["best_epoch"],ck["waited"],ck["history"])
        restore_rng(ck["rng"])
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    (out/"manifest.sha256").write_text(digest+"\n")
    for epoch in range(start,t["epochs"]):
        start_time = time.time()
        loader = make_loader(cfg,train_frame,train=True,epoch=epoch)
        opt_loss, step = train_epoch(model,loader,criterion,optimizer,scaler,ema,cfg,device,dtype,step,total,warmup,base_lrs)
        selected = ema.model if ema else model
        y,p,_ = predict(selected,val_loader,device,dtype)
        vm = metrics(y,p)
        record = {"epoch":epoch+1,"optimization_loss":opt_loss,**{f"val_{k}":v for k,v in vm.items()}}
        if clean_loader is not None:
            y,p,_ = predict(selected,clean_loader,device,dtype)
            tm = metrics(y,p)
            record.update({f"train_clean_{k}":v for k,v in tm.items()})
            record["accuracy_gap"] = tm["accuracy"]-vm["accuracy"]
        record["seconds"] = time.time()-start_time
        record["backbone_lr"] = min(g["lr"] for g in optimizer.param_groups)
        history.append(record)
        score = vm[t["selection_metric"]]
        improved = score > best + t["min_delta"]
        if improved:
            best,best_epoch,waited = score,epoch+1,0
        else:
            waited += 1
        state = {"config":cfg, "classes":CLASSES, "manifest_sha256":digest, "epoch":epoch+1,
                 "step":step,"best":best,"best_epoch":best_epoch,"waited":waited,
                 "model":model.state_dict(),"ema":ema.model.state_dict() if ema else None,
                 "ema_updates":ema.updates if ema else 0,"optimizer":optimizer.state_dict(),
                 "scaler":scaler.state_dict(),"history":history,"rng":rng_state()}
        if improved:
            # Compact checkpoint used for evaluation; no optimizer state.
            atomic_save({"config":cfg,"classes":CLASSES,"manifest_sha256":digest,
                         "epoch":epoch+1,"score":score,"model":selected.state_dict()},out/"best.pt")
        atomic_save(state,out/"last.pt")
        plot_history(history,out)
        gap = record.get("accuracy_gap")
        print(f"Epoch {epoch+1}: val acc={vm['accuracy']:.4f}, macro-F1={vm['macro_f1']:.4f}, "
              f"clean train-val gap={gap if gap is not None else 'not measured'}, best epoch={best_epoch}",flush=True)
        if epoch_callback:
            epoch_callback(epoch+1,score)
        if epoch+1>=t["min_epochs"] and waited>=t["patience"]:
            print("Early stopping on validation plateau.")
            break
    summary = {"best_epoch":best_epoch,"selection_metric":t["selection_metric"],"best_score":best,
               "best_record":next((r for r in history if r["epoch"]==best_epoch),{}),
               "target_reached_on_validation":next((r["val_accuracy"]>=.95 for r in history if r["epoch"]==best_epoch),False),
               "test_used_for_selection":False}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    return summary
