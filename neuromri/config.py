from pathlib import Path
import yaml

def load_config(path, root=None, manifest=None, batch_size=None, workers=None, seed=None):
    c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for k, v in {"root": root, "manifest": manifest, "batch_size": batch_size, "workers": workers}.items():
        if v is not None:
            c["data"][k] = v
    if seed is not None:
        c["train"]["seed"] = seed
    validate(c)
    return c

def validate(c):
    d, t, a = c["data"], c["train"], c["augment"]
    if d["balance"] not in {"weighted_loss", "sampler", "none"}:
        raise ValueError("Unknown class balancing method")
    if t["selection_metric"] not in {"macro_f1", "accuracy", "balanced_accuracy"}:
        raise ValueError("Unknown model selection metric")
    if min(d["batch_size"], d["image_size"], t["epochs"], t["accum_steps"], t["patience"]) < 1:
        raise ValueError("Batch/image size, epochs, accumulation, patience must be positive")
    if d["workers"] < 0 or t["min_epochs"] > t["epochs"] or t["warmup_epochs"] < 0 or t["warmup_epochs"] >= t["epochs"]:
        raise ValueError("Invalid workers/epoch settings (warmup < epochs, min_epochs <= epochs)")
    if not 0 <= t["ema_decay"] < 1 or not 0 <= t["label_smoothing"] < 1:
        raise ValueError("Invalid EMA or smoothing")
    if t["amp"] not in {"auto", "off", "fp16", "bf16"}:
        raise ValueError("amp must be auto, off, fp16 or bf16")
    if not 0 <= a["gamma"] < 1 or not 0 <= a["noise_p"] <= 1 or not 0 <= a["horizontal_flip"] <= 1:
        raise ValueError("Invalid augmentations")
