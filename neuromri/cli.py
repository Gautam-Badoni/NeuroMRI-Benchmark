"""CLI intentionally imports heavy ML dependencies only for training/evaluation."""
import argparse
import json
from pathlib import Path
import shutil
import stat
import zipfile


def extract_archive(archive, output):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Extract destination must be new or empty to avoid mixing dataset versions.")
    output.mkdir(parents=True, exist_ok=True)
    destination = output.resolve()
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            name = Path(entry.filename.replace("\\", "/"))
            target = (destination/name).resolve()
            if name.is_absolute() or not target.is_relative_to(destination) or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"Unsafe ZIP member: {entry.filename}")
        for entry in z.infolist():
            target = destination / entry.filename.replace("\\","/")
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(entry) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src,dst)
    print(f"Extracted into {destination}")


def config_arguments(parser):
    parser.add_argument("--config",default="configs/b200_mig_vit.yaml")
    parser.add_argument("--root")
    parser.add_argument("--manifest")
    parser.add_argument("--batch-size",type=int)
    parser.add_argument("--workers",type=int,help="DataLoader workers per rank")
    parser.add_argument("--accum-steps",type=int,help="Gradient accumulation; overrides YAML")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--device",default="auto")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="neuromri",description="Leakage-aware NeuroMRI transformer research")
    sub = parser.add_subparsers(dest="command",required=True)
    sub.add_parser("devices",help="Show CUDA devices, compute capability and BF16")
    smoke = sub.add_parser("smoke",help="Synthetic single/multi-GPU end-to-end training check")
    config_arguments(smoke)
    smoke.set_defaults(config="configs/b200_mig_vit.yaml",batch_size=2,workers=0)
    smoke.add_argument("--steps",type=int,default=2)
    ex = sub.add_parser("extract",help="Safely extract downloaded Brain Disease ZIP")
    ex.add_argument("--archive",required=True)
    ex.add_argument("--out",default="data/extracted")
    pre = sub.add_parser("prepare",help="Create immutable audited split manifest")
    pre.add_argument("--root",default="data/extracted")
    pre.add_argument("--out",default="data/manifest.csv")
    pre.add_argument("--variant",choices=["auto","original","resized_224","unknown"],default="auto")
    pre.add_argument("--seed",type=int,default=42)
    pre.add_argument("--val",type=float,default=.15)
    pre.add_argument("--test",type=float,default=.15)
    pre.add_argument("--hash-radius",type=int,default=5)
    pre.add_argument("--rotation-sweep",nargs="*",type=float,default=[],help="Optional extra small-angle duplicate hash sweep, e.g. 5 10 (slower)")
    pre.add_argument("--groups-csv",help="CSV with path,group_id; IDs must be globally unique by patient/source")
    pre.add_argument("--allow-partial-groups",action="store_true")
    pre.add_argument("--exact-only",action="store_true",help="Diagnostic only; less robust against leakage")
    tr = sub.add_parser("train",help="Fine-tune using train/val only")
    config_arguments(tr)
    tr.add_argument("--out",required=True)
    tr.add_argument("--resume",action="store_true")
    tu = sub.add_parser("tune",help="Optuna validation-only search")
    config_arguments(tu)
    tu.add_argument("--out",required=True)
    tu.add_argument("--trials",type=int,default=12)
    tu.add_argument("--epochs",type=int,default=20)
    ev = sub.add_parser("evaluate",help="Evaluate one or more locked checkpoints")
    ev.add_argument("--checkpoints",nargs="+",required=True)
    ev.add_argument("--out",required=True)
    ev.add_argument("--split",choices=["val","test"],default="val")
    ev.add_argument("--root")
    ev.add_argument("--manifest")
    ev.add_argument("--batch-size",type=int)
    ev.add_argument("--workers",type=int)
    ev.add_argument("--device",default="auto")
    ev.add_argument("--external",action="store_true",help="Use all external manifest rows; require original training manifest to screen exact overlaps")
    ev.add_argument("--confirm-final-test",action="store_true",help="Acknowledge all model choices are frozen")
    args = parser.parse_args(argv)
    import os
    if int(os.environ.get("WORLD_SIZE","1"))>1 and args.command not in {"train","smoke"}:
        parser.error("Only train and smoke may run with torchrun; prepare/evaluate/tune are single-process commands.")
    if args.command=="devices":
        from .dgx_smoke import show_devices
        show_devices()
    elif args.command=="smoke":
        from .config import load_config,validate
        from .dgx_smoke import smoke_test
        c=load_config(args.config,args.root,args.manifest,args.batch_size,args.workers,args.seed)
        if args.accum_steps is not None:
            c["train"]["accum_steps"]=args.accum_steps
        validate(c)
        smoke_test(c,args.device,args.steps)
    elif args.command=="extract":
        extract_archive(args.archive,args.out)
    elif args.command=="prepare":
        from .prepare import prepare
        prepare(args.root,args.out,args.variant,args.seed,args.val,args.test,args.hash_radius,
                args.groups_csv,args.allow_partial_groups,args.exact_only,args.rotation_sweep)
    elif args.command in ("train","tune"):
        from .config import load_config
        c = load_config(args.config,args.root,args.manifest,args.batch_size,args.workers,args.seed)
        if args.accum_steps is not None:
            c["train"]["accum_steps"]=args.accum_steps
            from .config import validate
            validate(c)
        if args.command=="train":
            from .ddp_train import fit
            result=fit(c,args.out,args.device,args.resume)
            if result is not None:
                print(json.dumps(result,indent=2))
        else:
            import os
            if int(os.environ.get("WORLD_SIZE","1"))>1:
                parser.error("Run tune as one process per trial (not torchrun); then retrain selected config with DDP.")
            from .tune import tune
            tune(c,args.out,args.trials,args.epochs,args.device)
    elif args.command=="evaluate":
        if (args.split=="test" or args.external) and not args.confirm_final_test:
            parser.error("Freeze model/ensemble choices first, then use --confirm-final-test.")
        if Path(args.out,"metrics.json").exists():
            parser.error("Evaluation output exists; use a fresh directory to preserve prior results.")
        from .evaluate import evaluate
        evaluate(args.checkpoints,args.out,args.split,args.root,args.manifest,args.device,args.batch_size,args.workers,args.external)

if __name__=="__main__":
    main()
