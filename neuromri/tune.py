"""Validation-only optional Optuna search; never reads test pixels."""
import copy
import json
from pathlib import Path
from .ddp_train import fit
from .data import manifest_digest

def tune(cfg, out, trials, epochs, device):
    try:
        import optuna
    except ImportError as e:
        raise RuntimeError("Install optional search dependencies: pip install -e '.[search]'") from e
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    protocol = json.dumps({"config":cfg,"trial_epochs":epochs,"device":device,"manifest_sha256":manifest_digest(cfg["data"]["manifest"])},sort_keys=True,indent=2)
    protocol_file = out/"protocol.json"
    if protocol_file.exists() and protocol_file.read_text() != protocol:
        raise ValueError("Tuning protocol changed; choose a new study directory.")
    protocol_file.write_text(protocol)
    if epochs < 4:
        raise ValueError("Use at least 4 epochs for tuning; 15–25 recommended.")
    def objective(trial):
        c = copy.deepcopy(cfg)
        t, m = c["train"],c["model"]
        t.update(epochs=epochs,min_epochs=min(epochs,10),warmup_epochs=min(3,epochs-1),
                 patience=epochs,clean_train_eval=False,
                 lr=trial.suggest_float("lr",1e-5,1.5e-4,log=True),
                 weight_decay=trial.suggest_float("weight_decay",.005,.12,log=True),
                 label_smoothing=trial.suggest_float("label_smoothing",0,.1),
                 head_lr_multiplier=trial.suggest_categorical("head_lr_multiplier",[2.,5.,8.]))
        m["drop_path_rate"]=trial.suggest_float("drop_path_rate",.02,.2)
        def callback(epoch,score):
            trial.report(score,epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return fit(c,out/f"trial_{trial.number:03d}",device,epoch_callback=callback)["best_score"]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["train"]["seed"]),
                                 pruner=optuna.pruners.MedianPruner(n_startup_trials=3,n_warmup_steps=5),
                                 storage=f"sqlite:///{(out/'study.sqlite3').resolve()}",study_name="neuromri",load_if_exists=True)
    study.optimize(objective,n_trials=trials)
    best = copy.deepcopy(cfg)
    for k,v in study.best_params.items():
        (best["model"] if k=="drop_path_rate" else best["train"])[k]=v
    import yaml
    (out/"best_config.yaml").write_text(yaml.safe_dump(best,sort_keys=False))
    (out/"best_trial.json").write_text(json.dumps({"score":study.best_value,"params":study.best_params},indent=2))
    study.trials_dataframe().to_csv(out/"trials.csv",index=False)
    print(f"Best validation score: {study.best_value:.4f}; retrain best_config.yaml on the locked split.")
