"""Post-hoc explanations and multiclass ROC from a frozen hybrid checkpoint.

Run from the existing DGX repository: python -m neuromri.xai --help
No training, augmentation, weight updates, or test-based model selection.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

from . import CLASSES


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checked_predictions(frame, subset):
    """Match every evaluation row to the locked split, in CSV order."""
    probability_columns = [f"prob_{name}" for name in CLASSES]
    required = {"path", "true_label", "pred_label", "true_class", "pred_class",
                "group_id", "confidence", *probability_columns}
    if not required <= set(frame):
        raise ValueError(f"Missing prediction columns: {required-set(frame)}")
    if frame.empty or frame.path.duplicated().any() or subset.path.duplicated().any():
        raise ValueError("Empty prediction data or duplicate paths")
    if set(frame.path) != set(subset.path):
        raise ValueError("Predictions do not contain exactly the locked split paths")
    matched = subset.set_index("path").loc[frame.path.tolist()]
    y = frame.true_label.to_numpy(dtype=float)
    pred = frame.pred_label.to_numpy(dtype=float)
    if not np.array_equal(y, matched.label.to_numpy(dtype=float)):
        raise ValueError("Prediction labels differ from the locked manifest")
    if not np.isin(y, np.arange(len(CLASSES))).all() or not np.isin(pred, np.arange(len(CLASSES))).all():
        raise ValueError("Invalid numeric label")
    y, pred = y.astype(int), pred.astype(int)
    if not np.array_equal(frame.group_id.astype(str).to_numpy(), matched.group_id.astype(str).to_numpy()):
        raise ValueError("Prediction group IDs differ from manifest")
    if frame.true_class.tolist() != [CLASSES[i] for i in y] or frame.pred_class.tolist() != [CLASSES[i] for i in pred]:
        raise ValueError("Prediction class names differ from expected class order")
    probs = frame[probability_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Invalid saved probabilities")
    sums = probs.sum(axis=1, keepdims=True)
    if (sums <= 0).any() or not np.allclose(sums, 1., atol=1e-4, rtol=0):
        raise ValueError("Saved probabilities must sum to one up to rounding error")
    probs /= sums
    if not np.array_equal(probs.argmax(axis=1), pred):
        raise ValueError("Saved predicted labels do not match probabilities")
    if not np.allclose(frame.confidence.to_numpy(dtype=float), probs.max(axis=1), atol=1e-5, rtol=0):
        raise ValueError("Saved confidence differs from probabilities")
    return y, probs


def roc_outputs(y, probs, out):
    """One-vs-rest AUC, with macro/weighted/micro summaries and curve data."""
    out = Path(out)
    labels = np.eye(len(CLASSES), dtype=int)[y]
    if (labels.sum(0) == 0).any() or (labels.sum(0) == len(y)).any():
        raise ValueError("ROC requires positive and negative examples for every class")
    scores, curve_rows, curves = [], [], []
    for i, name in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(labels[:, i], probs[:, i], drop_intermediate=False)
        auc = float(roc_auc_score(labels[:, i], probs[:, i]))
        curves.append((fpr, tpr))
        scores.append({"class": name, "positive_n": int(labels[:, i].sum()),
                       "negative_n": int(len(y)-labels[:, i].sum()), "roc_auc_ovr": auc})
        curve_rows.extend((name, float(x), float(z)) for x, z in zip(fpr, tpr))
    micro_fpr, micro_tpr, _ = roc_curve(labels.ravel(), probs.ravel(), drop_intermediate=False)
    micro_auc = float(roc_auc_score(labels.ravel(), probs.ravel()))
    macro_auc = float(np.mean([r["roc_auc_ovr"] for r in scores]))
    weighted_auc = float(np.average([r["roc_auc_ovr"] for r in scores],
                                    weights=[r["positive_n"] for r in scores]))
    # Average interpolated TPRs for a visual macro curve. Report the exact mean
    # of per-class AUCs, not numerical integration of the interpolated curve.
    macro_fpr = np.unique(np.concatenate([fpr for fpr, _ in curves]))
    macro_tpr = np.mean([np.interp(macro_fpr, fpr, tpr) for fpr, tpr in curves], axis=0)
    for name, fpr, tpr in [("micro", micro_fpr, micro_tpr), ("macro", macro_fpr, macro_tpr)]:
        curve_rows.extend((name, float(x), float(z)) for x, z in zip(fpr, tpr))
    pd.DataFrame(scores).to_csv(out/"roc_auc_per_class.csv", index=False)
    pd.DataFrame(curve_rows, columns=["curve", "fpr", "tpr"]).to_csv(out/"roc_curve_points.csv", index=False)
    summary = {"n": len(y), "n_classes": len(CLASSES), "accuracy_from_saved_predictions": float((probs.argmax(1)==y).mean()),
               "macro_auc_ovr": macro_auc, "weighted_auc_ovr": weighted_auc, "micro_auc_ovr": micro_auc,
               "per_class": scores,
               "macro_curve_note": "Display interpolates mean TPR; macro AUC is exact arithmetic mean of per-class ROC AUCs.",
               "unit": "image; not independently patient-validated"}
    write_json(out/"roc_auc_summary.json", summary)
    fig, ax = plt.subplots(figsize=(10, 7.4))
    colors = plt.get_cmap("tab10")
    for i, ((fpr, tpr), record) in enumerate(zip(curves, scores)):
        ax.plot(fpr, tpr, color=colors(i), lw=1.5,
                label=f"{record['class']} ({record['roc_auc_ovr']:.4f})")
    ax.plot(macro_fpr, macro_tpr, color="black", lw=2.1, linestyle="--",
            label=f"Macro ({macro_auc:.4f})")
    ax.plot(micro_fpr, micro_tpr, color="black", lw=2.1, linestyle=":",
            label=f"Micro ({micro_auc:.4f})")
    ax.plot([0,1],[0,1], color="gray", lw=1, linestyle="--", label="Chance")
    ax.set(xlim=(0,1), ylim=(0,1.025), xlabel="False positive rate", ylabel="True positive rate",
           title=f"ViT + ConvNeXt + CBAM | One-vs-rest ROC (n={len(y):,})")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.16)
    ax.legend(loc="center left", bbox_to_anchor=(1.01,.5), fontsize=9, title="Class (AUC)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out/f"roc_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9,5.9))
    vals = [r["roc_auc_ovr"] for r in scores]
    ypos = np.arange(len(CLASSES))
    ax.barh(ypos, vals, color="#3978A6")
    for j, value in enumerate(vals):
        ax.text(value+0.009, j, f"{value:.4f}", va="center", fontsize=10)
    ax.set(yticks=ypos, yticklabels=CLASSES, xlim=(0,1.12), xlabel="One-vs-rest ROC AUC",
           title="Class-wise ROC AUC")
    ax.axvline(macro_auc, color="#9A4F21", ls="--", label=f"Macro AUC = {macro_auc:.4f}")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=.15)
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(out/f"auc_per_class.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return summary


def select_examples(frame, correct_per_class, errors_per_class, seed):
    """Fixed random sampling by true class and outcome; one per group per stratum."""
    rng = np.random.default_rng(seed)
    chosen = []
    for i in range(len(CLASSES)):
        for correct, count in ((True, correct_per_class), (False, errors_per_class)):
            if count == 0:
                continue
            rows = frame[(frame.true_label == i) & ((frame.true_label == frame.pred_label) == correct)]
            rows = rows.sort_values("path")
            unique = set()
            for j in rng.permutation(len(rows)):
                row = rows.iloc[j]
                if row.group_id in unique:
                    continue
                chosen.append(row)
                unique.add(row.group_id)
                if len(unique) == count:
                    break
    return pd.DataFrame(chosen, columns=frame.columns).reset_index(drop=True)


def gradcam_map(activation, gradient):
    """NCHW batch size one (after CBAM), gradient of a chosen fusion logit."""
    activation = np.asarray(activation, dtype=np.float32)
    gradient = np.asarray(gradient, dtype=np.float32)
    if activation.ndim != 4 or activation.shape[0] != 1 or gradient.shape != activation.shape:
        raise ValueError("Unexpected Grad-CAM tensor shape")
    if not np.isfinite(activation).all() or not np.isfinite(gradient).all():
        raise ValueError("Non-finite Grad-CAM values")
    weights = gradient.mean(axis=(2,3), keepdims=True)
    return np.maximum((weights * activation).sum(axis=1)[0], 0)


def rollout_map(attentions, grid):
    """Head-averaged post-softmax matrices, forward layer order, CLS token first."""
    n = 1 + grid[0]*grid[1]
    eye = np.eye(n, dtype=np.float64)
    joint = eye.copy()
    if not attentions:
        raise ValueError("No captured ViT attention")
    for a in attentions:
        a = np.asarray(a, dtype=np.float64)
        if a.shape != (n,n) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError(f"Invalid attention matrix {a.shape}; expected {(n,n)}")
        if not np.allclose(a.sum(1), 1, atol=1e-4, rtol=0):
            raise ValueError("Attention is not row-normalized; expected eval-mode softmax weights")
        a = a + eye
        a /= a.sum(1, keepdims=True)
        joint = a @ joint
    return joint[0,1:].reshape(grid).astype(np.float32)


def unit_map(raw):
    raw = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite heatmap")
    lo, hi = float(raw.min()), float(raw.max())
    if hi == lo:
        return np.zeros_like(raw), True
    return (raw-lo)/(hi-lo), False


def explain_one(model, x, target):
    """Capture the full fusion forward, with differentiable input and frozen weights."""
    import torch
    if model.training or not getattr(model.vit, "has_class_token", True):
        raise ValueError("Expected eval-mode ViT with a CLS token")
    if getattr(model.vit, "num_prefix_tokens", 1) != 1:
        raise ValueError("Expected exactly one ViT prefix token")
    grid = tuple(int(v) for v in model.vit.patch_embed.grid_size)
    activation, spatial, attentions, handles, flags = [], [], {}, [], []
    def capture_activation(module, inputs, output):
        activation.append(output)
    def capture_spatial(module, inputs, output):
        spatial.append(output.detach().float().sigmoid().cpu().numpy()[0,0])
    def attention_hook(i):
        def capture(module, inputs, output):
            if output.ndim != 4 or output.shape[0] != 1:
                raise ValueError("Expected B x heads x tokens x tokens attention weights")
            if i in attentions:
                raise ValueError("Attention layer executed more than once")
            attentions[i] = output.detach().float().mean(dim=1)[0].cpu().numpy()
        return capture
    try:
        handles.append(model.head.cbam.register_forward_hook(capture_activation))
        handles.append(model.head.cbam.spatial.register_forward_hook(capture_spatial))
        for i, block in enumerate(model.vit.blocks):
            attn = block.attn
            if not hasattr(attn, "fused_attn") or not hasattr(attn, "attn_drop"):
                raise RuntimeError("Unsupported timm ViT attention; cannot capture real softmax matrices")
            flags.append((attn, attn.fused_attn))
            attn.fused_attn = False
            handles.append(attn.attn_drop.register_forward_hook(attention_hook(i)))
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True))
            if logits.shape != (1, len(CLASSES)) or not torch.isfinite(logits).all():
                raise ValueError("Unexpected or non-finite model logits")
            if len(activation) != 1 or len(spatial) != 1:
                raise RuntimeError("Expected one CBAM forward")
            grad, = torch.autograd.grad(logits[0, target], activation[0])
            cam = gradcam_map(activation[0].detach().float().cpu().numpy(), grad.detach().float().cpu().numpy())
        if len(attentions) != len(model.vit.blocks):
            raise RuntimeError("Not every ViT attention layer was captured")
        rollout = rollout_map([attentions[i] for i in range(len(model.vit.blocks))], grid)
        prob = logits.detach().float().softmax(-1)[0].cpu().numpy()
        if not np.isfinite(spatial[0]).all():
            raise ValueError("Non-finite CBAM spatial gate")
        return cam, rollout, spatial[0], prob, len(attentions)
    finally:
        for handle in handles:
            handle.remove()
        for attention, value in flags:
            attention.fused_attn = value


def draw_case(image, cam, rollout, spatial, row, probability, out):
    from PIL import Image
    cam_scaled, cam_constant = unit_map(cam)
    roll_scaled, rollout_constant = unit_map(rollout)
    def resize(a):
        return np.asarray(Image.fromarray(a.astype(np.float32)).resize(
            (image.shape[1], image.shape[0]), Image.Resampling.BILINEAR)).clip(0,1)
    def overlay(a):
        a = resize(a)
        color = plt.get_cmap("inferno")(a)[...,:3]
        alpha = (0.72*a)[...,None]
        return (1-alpha)*image + alpha*color
    fig, axes = plt.subplots(1,4,figsize=(13,4.2))
    panels = [(image, "Model input"), (overlay(cam_scaled), "Grad-CAM\nFrozen predicted class"),
              (overlay(roll_scaled), "ViT attention rollout\nClass-agnostic"),
              (overlay(spatial), "CBAM spatial gate\nClass-agnostic")]
    for ax, (display, title) in zip(axes, panels):
        ax.imshow(display.clip(0,1))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    frozen = int(row.pred_label)
    current = int(probability.argmax())
    fig.suptitle(f"True: {row.true_class} | Saved prediction: {row.pred_class} ({float(row.confidence):.2%})"
                 + (f" | FP32 prediction differs: {CLASSES[current]}" if current != frozen else ""),
                 fontsize=12)
    fig.text(.5,.04,"Grad-CAM and rollout scaled per image; spatial gate uses its original 0–1 scale. Research visualization, not lesion segmentation.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0,.08,1,.9))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return cam_scaled, roll_scaled, cam_constant, rollout_constant


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--evaluation-dir", required=True, help="Existing verified evaluate output")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True, help="New output directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", choices=("test","val"), default="test")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--correct-per-class", type=int, default=3)
    parser.add_argument("--errors-per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="All ROC rows; one selected explanation only")
    parser.add_argument("--roc-only", action="store_true", help="No images or model inference")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.confirm_final_test:
        parser.error("Confirm frozen test analysis using --confirm-final-test")
    if min(args.correct_per_class, args.errors_per_class, args.seed) < 0:
        parser.error("Counts and seed must be nonnegative")
    if not args.roc_only and args.correct_per_class + args.errors_per_class == 0:
        parser.error("Request at least one image or use --roc-only")
    if args.roc_only and args.smoke:
        parser.error("Choose --roc-only or --smoke, not both")

    import torch
    from .data import load_manifest, manifest_digest, verify_files, MRIDataset, build_transform
    checkpoint = Path(args.checkpoint).resolve()
    evaluation = Path(args.evaluation_dir).resolve()
    info = json.loads((evaluation/"evaluation_info.json").read_text())
    predictions_file = evaluation/"predictions.csv"
    if info["split"] != args.split or [Path(p).resolve() for p in info["checkpoints"]] != [checkpoint]:
        raise ValueError("Evaluation must be from this exact checkpoint path and split (no ensemble)")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)  # trusted local checkpoint only
    if tuple(ck["classes"]) != CLASSES:
        raise ValueError("Checkpoint class order differs")
    cfg = copy.deepcopy(ck["config"])
    if cfg["model"]["name"] != "vit_convnext_fusion" or not cfg["model"]["hybrid"]["cbam"]:
        raise ValueError("This module targets the trained ViT + ConvNeXt + CBAM hybrid")
    digest = manifest_digest(args.manifest)
    if digest != ck["manifest_sha256"] or digest != info["manifest_sha256"]:
        raise ValueError("Manifest differs from frozen evaluation or checkpoint")
    subset = load_manifest(args.manifest)
    subset = subset[subset.split == args.split].copy()
    frame = pd.read_csv(predictions_file, keep_default_na=False, dtype={"path":str,"group_id":str})
    y, probs = checked_predictions(frame, subset)
    metrics = json.loads((evaluation/"metrics.json").read_text())
    if metrics["n"] != len(y) or abs(metrics["accuracy"] - float((probs.argmax(1)==y).mean())) > 1e-10:
        raise ValueError("Saved metrics and prediction CSV disagree")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)  # never silently overwrite reports
    run = {"status":"running", "split":args.split, "checkpoint":str(checkpoint),
           "checkpoint_sha256":sha256_file(checkpoint), "manifest_sha256":digest,
           "predictions_sha256":sha256_file(predictions_file), "evaluation_dir":str(evaluation),
           "evaluation_checkpoint_note":"Original evaluation records checkpoint path, not hash; assumes checkpoint has not been replaced since evaluation.",
           "checkpoint_epoch":int(ck["epoch"]), "images":len(y), "seed":args.seed,
           "correct_per_class":args.correct_per_class, "errors_per_class":args.errors_per_class,
           "roc_only":args.roc_only, "smoke":args.smoke,
           "selection_rule":"Fixed random sampling by true class and correct/error status; distinct manifest groups within each stratum.",
           "explanation_precision":"FP32, explicit unfused ViT attention, no AMP; may differ slightly from saved predictions",
           "gradcam_target":"Saved predicted class full fusion logit; layer head.cbam",
           "rollout":"Mean over heads, residual identity, row normalize, multiply in layer order; CLS to patches; class-agnostic",
           "cbam_spatial":"Actual sigmoid spatial gate; class-agnostic",
           "limitations":"Images, not independently patient-validated; explanation maps do not prove causal relevance or lesion localization.",
           "torch_version":str(torch.__version__)}
    write_json(out/"xai_run.json", run)
    summary = roc_outputs(y, probs, out)
    print(json.dumps({k:v for k,v in summary.items() if k!="per_class"}, indent=2), flush=True)
    if args.roc_only:
        run["status"]="complete"
        write_json(out/"xai_run.json", run)
        return

    import timm
    from .models import build_model
    from .train import resolve_device
    device = resolve_device(args.device)
    # Explicit FP32 for reproducible maps and to avoid reduced-precision gradients.
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cfg["data"]["root"] = args.root
    cfg["data"]["manifest"] = args.manifest
    chosen = select_examples(frame, args.correct_per_class, args.errors_per_class, args.seed)
    if args.smoke:
        chosen = chosen.head(1)
    if chosen.empty:
        raise ValueError("No images match requested correct/error strata")
    # Validate content of each explained image against the original manifest.
    chosen_subset = subset.set_index("path").loc[chosen.path.tolist()].reset_index()
    verify_files(args.root, chosen_subset)
    dataset = MRIDataset(args.root, chosen_subset, build_transform(cfg, training=False))
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["model"], strict=True)
    model = model.to(device).float().eval().requires_grad_(False)
    del ck
    for folder in ("panels","heatmaps"):
        (out/folder).mkdir()
    chosen.to_csv(out/"selected_examples.csv", index=False)
    records = []
    for i, row in enumerate(chosen.itertuples(index=False)):
        x, label, path = dataset[i]
        if label != row.true_label or path != row.path:
            raise RuntimeError("Selected image order differs")
        image = (x * model.vit_std.detach().cpu()[0] + model.vit_mean.detach().cpu()[0]).permute(1,2,0).numpy().clip(0,1)
        target = int(row.pred_label)
        cam, roll, spatial, prob, n_layers = explain_one(model, x.unsqueeze(0).to(device), target)
        case = f"case_{i+1:03d}"
        cam_scaled, roll_scaled, cam_constant, roll_constant = draw_case(
            image, cam, roll, spatial, row, prob, out/"panels"/f"{case}.png")
        np.savez_compressed(out/"heatmaps"/f"{case}.npz", model_input_rgb=image, gradcam_raw=cam,
                            gradcam_scaled=cam_scaled, vit_rollout_raw=roll, vit_rollout_scaled=roll_scaled,
                            cbam_spatial_gate=spatial, fp32_probabilities=prob)
        record = {"case":case,"path":path,"group_id":row.group_id,"true_class":row.true_class,
                  "saved_pred_class":row.pred_class,"saved_confidence":float(row.confidence),
                  "saved_correct":bool(label==target),"gradcam_target":CLASSES[target],
                  "fp32_pred_class":CLASSES[int(prob.argmax())],"fp32_target_probability":float(prob[target]),
                  "fp32_top1_matches_saved":bool(int(prob.argmax())==target),
                  "gradcam_constant":bool(cam_constant),"rollout_constant":bool(roll_constant),
                  "gradcam_grid":f"{cam.shape[0]}x{cam.shape[1]}", "rollout_grid":f"{roll.shape[0]}x{roll.shape[1]}",
                  "attention_layers":n_layers,"panel":f"panels/{case}.png","heatmap":f"heatmaps/{case}.npz"}
        records.append(record)
        pd.DataFrame(records).to_csv(out/"xai_index.csv", index=False)
        print(f"{case} [{i+1}/{len(chosen)}] {row.true_class} -> {row.pred_class}", flush=True)
    run.update(status="complete", timm_version=timm.__version__, device=str(device),
               explained=len(records), fp32_top1_mismatches=sum(not r["fp32_top1_matches_saved"] for r in records),
               constant_gradcam=sum(r["gradcam_constant"] for r in records),
               constant_rollout=sum(r["rollout_constant"] for r in records))
    write_json(out/"xai_run.json", run)
    print(f"Completed: {out}", flush=True)


if __name__ == "__main__":
    main()
