import json
from pathlib import Path
import numpy as np
import torch
from . import CLASSES
from .data import load_manifest, manifest_digest, make_loader, verify_files
from .models import build_model
from .train import predict, resolve_device, amp_dtype
from .metrics import save_evaluation


def evaluate(checkpoints, out, split="val", root=None, manifest=None, device_request="auto",
             batch_size=None, workers=None, external=False):
    device = resolve_device(device_request)
    results, labels, paths, reference_digest, reference_groups = [], None, None, None, None
    for checkpoint in checkpoints:
        # Load trusted files only; PyTorch checkpoint pickle must not be untrusted.
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if tuple(ck["classes"]) != CLASSES:
            raise ValueError("Model class order differs")
        cfg = ck["config"]
        d = cfg["data"]
        training_manifest = Path(d["manifest"])
        if external:
            if manifest is None or root is None:
                raise ValueError("External evaluation requires --manifest and --root")
            if not training_manifest.exists() or manifest_digest(training_manifest) != ck["manifest_sha256"]:
                raise ValueError("Original locked training manifest required to screen external exact overlaps")
            source = load_manifest(training_manifest)
        if root is not None:
            d["root"] = root
        if manifest is not None:
            d["manifest"] = manifest
        if batch_size is not None:
            d["batch_size"] = batch_size
        if workers is not None:
            d["workers"] = workers
        digest = manifest_digest(d["manifest"])
        if not external and digest != ck["manifest_sha256"]:
            raise ValueError("Evaluation manifest differs from training split manifest")
        if reference_digest is not None and ck["manifest_sha256"] != reference_digest:
            raise ValueError("Ensemble checkpoints must share the original split manifest")
        reference_digest = ck["manifest_sha256"]
        frame = load_manifest(d["manifest"],external=external)
        if external:
            if set(frame.sha256) & set(source.sha256):
                raise ValueError("External manifest has exact overlap with source data")
            subset = frame
        else:
            subset = frame[frame.split==split]
        verify_files(d["root"],subset)
        model = build_model(cfg,pretrained=False).to(device)
        model.load_state_dict(ck["model"],strict=True)
        y,p,files = predict(model,make_loader(cfg,subset),device,amp_dtype(cfg,device))
        if labels is not None and (not np.array_equal(labels,y) or paths!=files):
            raise ValueError("Ensemble evaluation order differs")
        labels,paths = y,files
        reference_groups = subset.group_id.tolist()
        results.append(p)
        del model
        if device.type=="cuda":
            torch.cuda.empty_cache()
    if not results:
        raise ValueError("No checkpoints provided")
    probs = np.mean(results,axis=0)
    score = save_evaluation(out,paths,labels,probs,reference_groups)
    Path(out,"evaluation_info.json").write_text(json.dumps({"split":"external" if external else split,
        "checkpoints":[str(p) for p in checkpoints],"aggregation":"equal probability average","manifest_sha256":digest,
        "warning":"Image-level research metrics; not validated for clinical diagnosis."},indent=2))
    print(json.dumps(score,indent=2))
    return score
