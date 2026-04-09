# run_experiments.py - Experiment orchestration for histopathology OOD classification
#
# Usage:
#   python run_experiments.py --phase priority    # run priority experiments
#   python run_experiments.py --phase ablation    # run ablation grid
#   python run_experiments.py --phase optuna      # Bayesian HP search
#   python run_experiments.py --phase final       # retrain best Optuna config
#   python run_experiments.py --phase all         # run everything
#
#   # filter by name substring:
#   python run_experiments.py --phase priority --exp dinov2_vitb14
#
# Workflow:
#   1. priority  - identify best architecture, write results/summary.csv
#   2. ablation  - cross losses x optimizers on best model
#   3. optuna    - Bayesian HP search on best model (SQLite-backed, resumable)
#   4. final     - retrain best Optuna config for full epochs -> submissions/final_best.csv

from __future__ import annotations

import argparse
import logging
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from pipeline import (
    HistoDataset,
    HistoClassifier,
    MacenkoNormalizer,
    PrecomputedDataset,
    ExperimentResult,
    Trainer,
    build_loss,
    build_model,
    build_optimizer,
    build_scheduler,
    build_transform,
    generate_submission,
    precompute_and_cache,
)

os.makedirs("results", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("results/run.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_model_cfg(cfg: dict, model_name: str) -> dict:
    for m in cfg["models"]:
        if m["name"] == model_name:
            return m
    raise ValueError(f"Model '{model_name}' not found in config")


def get_preprocessing_cfg(cfg: dict, prep_name: str) -> dict:
    for p in cfg["preprocessing"]:
        if p["name"] == prep_name:
            return p
    raise ValueError(f"Preprocessing '{prep_name}' not found in config")


def get_loss_cfg(cfg: dict, loss_name: str) -> dict:
    for l in cfg["losses"]:
        if l["name"] == loss_name:
            return l
    raise ValueError(f"Loss '{loss_name}' not found in config")


def get_optimizer_cfg(cfg: dict, opt_name: str) -> dict:
    for o in cfg["optimizers"]:
        if o["name"] == opt_name:
            return o
    raise ValueError(f"Optimizer '{opt_name}' not found in config")


def make_exp_name(model_name: str, prep_name: str, loss_name: str,
                  opt_name: str, suffix: str = "") -> str:
    name = f"{model_name}__{prep_name}__{loss_name}__{opt_name}"
    if suffix:
        name += f"__{suffix}"
    return name


# ---------------------------------------------------------------------------
# Macenko singleton (fit once per run)
# ---------------------------------------------------------------------------

_macenko_cache: dict[str, MacenkoNormalizer] = {}


def get_macenko(cfg: dict) -> MacenkoNormalizer:
    key = cfg["data"]["train_path"]
    if key not in _macenko_cache:
        _macenko_cache[key] = MacenkoNormalizer.from_training_sample(
            h5_path    = cfg["data"]["train_path"],
            n_samples  = 200,
            cache_path = cfg["experiment"]["macenko_cache"],
            resize     = 224,
        )
    return _macenko_cache[key]


# ---------------------------------------------------------------------------
# Setup one experiment
# ---------------------------------------------------------------------------

def setup_experiment(exp_dict: dict, cfg: dict, device: torch.device,
                     head_hidden_dim: int = None, dropout: float = None,
                     lr_override: float = None, wd_override: float = None,
                     n_unfreeze_override: int = None,
                     layer_lr_decay_override: float = None) -> dict:
    """
    Build all components for one experiment.
    Returns dict with keys: model, criterion, optimizer, scheduler,
    train_loader, val_loader, test_loader, test_ids, exp_name, training_cfg.
    """
    model_name  = exp_dict["model"]
    prep_name   = exp_dict["preprocessing"]
    loss_name   = exp_dict["loss"]
    opt_name    = exp_dict["optimizer"]
    bs_override = exp_dict.get("batch_size", None)

    model_cfg = get_model_cfg(cfg, model_name)
    prep_cfg  = get_preprocessing_cfg(cfg, prep_name)
    loss_cfg  = get_loss_cfg(cfg, loss_name)
    opt_cfg   = get_optimizer_cfg(cfg, opt_name).copy()
    train_cfg = cfg["training"].copy()

    # exp_dict overrides take lowest priority (function args override them)
    if lr_override is None:
        lr_override = exp_dict.get("lr", None)
    if wd_override is None:
        wd_override = exp_dict.get("weight_decay", None)

    if lr_override is not None:
        opt_cfg["lr"] = lr_override
    if wd_override is not None:
        opt_cfg["weight_decay"] = wd_override
    if n_unfreeze_override is not None:
        model_cfg = model_cfg.copy()
        model_cfg["unfreeze_last_n_blocks"] = n_unfreeze_override
    if layer_lr_decay_override is not None:
        model_cfg = model_cfg.copy()
        model_cfg["layer_lr_decay"] = layer_lr_decay_override

    batch_size = bs_override or train_cfg["batch_size"]
    exp_name   = make_exp_name(model_name, prep_name, loss_name, opt_name)

    # Macenko is fitted once here and passed to Trainer to run on GPU (not in DataLoader workers)
    macenko = None
    if prep_cfg.get("stain_norm", False):
        macenko = get_macenko(cfg)

    # Macenko is excluded from transforms here - it runs on GPU inside Trainer
    train_transform = build_transform(prep_cfg, train=True,  macenko=None)
    val_transform   = build_transform(prep_cfg, train=False, macenko=None)

    # ---- Data loading ----
    use_cache = model_cfg.get("use_feature_cache", False)

    if use_cache:
        # Frozen backbone: precompute features
        tmp_model, _ = build_model(model_cfg, head_hidden_dim=head_hidden_dim,
                                   dropout=dropout)
        backbone = tmp_model.backbone.eval()

        cache_key_train = f"{model_name}__{prep_name}__train"
        cache_key_val   = f"{model_name}__{prep_name}__val"
        cache_key_test  = f"{model_name}__{prep_name}__test"

        train_feats, train_labels = precompute_and_cache(
            backbone, cfg["data"]["train_path"], train_transform,
            cfg["experiment"]["cache_dir"], cache_key_train, device, batch_size=128)
        val_feats, val_labels = precompute_and_cache(
            backbone, cfg["data"]["val_path"], val_transform,
            cfg["experiment"]["cache_dir"], cache_key_val, device, batch_size=128)
        test_feats, test_labels = precompute_and_cache(
            backbone, cfg["data"]["test_path"], val_transform,
            cfg["experiment"]["cache_dir"], cache_key_test, device, batch_size=128)

        train_ds = PrecomputedDataset(train_feats, train_labels)
        val_ds   = PrecomputedDataset(val_feats,   val_labels)
        test_ds  = PrecomputedDataset(test_feats,  test_labels)

        # Get test IDs in order
        with __import__("h5py").File(cfg["data"]["test_path"], "r") as f:
            test_ids = sorted(f.keys(), key=lambda x: int(x))

        # For frozen mode, replace backbone with identity (features already extracted)
        model_cfg_head_only = model_cfg.copy()
        model_cfg_head_only["backbone"] = "_precomputed"  # signal to build_model
        # Build a head-only model
        embed_dim = model_cfg["embed_dim"]
        from pipeline import _mlp2_head, _linear_head, _custom_head
        head_type = model_cfg.get("head", "linear")
        hd = head_hidden_dim or 256
        dr = dropout or 0.3
        if head_type == "linear":
            head = _linear_head(embed_dim)
        elif head_type == "mlp2":
            head = _mlp2_head(embed_dim, hidden_dim=hd, dropout=dr)
        else:
            head = _custom_head(embed_dim, hidden_dim=hd, dropout=dr)
        model = HistoClassifier(torch.nn.Identity(), head)

    else:
        # Fine-tuned model: train end-to-end
        model, _ = build_model(model_cfg, head_hidden_dim=head_hidden_dim,
                                dropout=dropout)

        train_ds = HistoDataset(cfg["data"]["train_path"], train_transform, mode="train")
        val_ds   = HistoDataset(cfg["data"]["val_path"],   val_transform,  mode="val")
        test_ds  = HistoDataset(cfg["data"]["test_path"],  val_transform,  mode="test",
                                return_id=True)
        test_ids = None  # embedded in test_ds

    nw = cfg["data"].get("num_workers", 2)
    pm = cfg["data"].get("pin_memory", True) and (nw > 0)
    pw = nw > 0  # persistent_workers only valid when num_workers > 0

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=nw, pin_memory=pm, drop_last=True,
                              persistent_workers=pw)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size * 2, shuffle=False,
                              num_workers=nw, pin_memory=pm, persistent_workers=pw)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size * 2, shuffle=False,
                              num_workers=nw, pin_memory=pm, persistent_workers=pw)

    # ---- Loss / optimizer / scheduler ----
    criterion = build_loss(loss_cfg)
    param_groups = model.get_parameter_groups(
        base_lr=opt_cfg["lr"],
        layer_lr_decay=model_cfg.get("layer_lr_decay", 1.0)
    )
    optimizer  = build_optimizer(opt_cfg, param_groups)
    scheduler  = build_scheduler(optimizer, train_cfg, len(train_loader))

    # Stash metadata in training_cfg for ExperimentResult
    train_cfg["_model_name"]     = model_name
    train_cfg["_preprocessing"]  = prep_name
    train_cfg["_loss_name"]      = loss_name
    train_cfg["_optimizer_name"] = opt_name
    train_cfg["_lr"]             = opt_cfg["lr"]

    return dict(
        model        = model,
        criterion    = criterion,
        optimizer    = optimizer,
        scheduler    = scheduler,
        train_loader = train_loader,
        val_loader   = val_loader,
        test_loader  = test_loader,
        test_ids     = test_ids,
        exp_name     = exp_name,
        training_cfg = train_cfg,
        use_cache    = use_cache,
        macenko      = macenko,   # None if no stain norm; passed to Trainer as gpu_macenko
    )


# ---------------------------------------------------------------------------
# Summary CSV helpers
# ---------------------------------------------------------------------------

def update_summary_csv(results: list[ExperimentResult], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df = pd.DataFrame([r.to_dict() for r in results])
    df.sort_values("best_val_acc", ascending=False, inplace=True)
    df.to_csv(path, index=False)


def print_summary_table(results: list[ExperimentResult]) -> None:
    if not results:
        return
    sorted_res = sorted(results, key=lambda r: r.best_val_acc, reverse=True)
    header = f"{'exp_name':<60} {'val_acc':>8} {'train_acc':>10} {'epochs':>7}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in sorted_res:
        print(f"{r.exp_name:<60} {r.best_val_acc:8.4f} {r.train_acc_at_best:10.4f} {r.epochs_trained:7d}")
    print("=" * len(header))


# ---------------------------------------------------------------------------
# Phase runners
# ---------------------------------------------------------------------------

def run_phase_priority(cfg: dict, device: torch.device,
                       exp_filter: str = None) -> list[ExperimentResult]:
    results   = []
    summary   = os.path.join(cfg["experiment"]["output_dir"], "summary.csv")
    sub_dir   = cfg["experiment"]["submission_dir"]
    out_dir   = cfg["experiment"]["output_dir"]
    priority  = cfg["grid"]["priority_experiments"]

    for exp_dict in priority:
        exp_name = make_exp_name(exp_dict["model"], exp_dict["preprocessing"],
                                 exp_dict["loss"],  exp_dict["optimizer"])
        if exp_filter and exp_filter not in exp_name:
            continue

        ckpt_path = os.path.join(out_dir, f"{exp_name}_best.pth")
        sub_path  = os.path.join(sub_dir, f"{exp_name}.csv")
        if os.path.exists(ckpt_path) and os.path.exists(sub_path):
            logger.info(f"Skipping {exp_name} (already done)")
            # Try to reconstruct result from summary
            if os.path.exists(summary):
                df_existing = pd.read_csv(summary)
                row = df_existing[df_existing["exp_name"] == exp_name]
                if not row.empty:
                    r = row.iloc[0]
                    results.append(ExperimentResult(
                        exp_name          = r["exp_name"],
                        model_name        = r.get("model_name", ""),
                        preprocessing     = r.get("preprocessing", ""),
                        loss_name         = r.get("loss_name", ""),
                        optimizer_name    = r.get("optimizer_name", ""),
                        lr                = r.get("lr", 0.0),
                        best_val_acc      = r["best_val_acc"],
                        train_acc_at_best = r.get("train_acc_at_best", 0.0),
                        epochs_trained    = r.get("epochs_trained", 0),
                        checkpoint_path   = ckpt_path,
                        submission_path   = sub_path,
                    ))
                    continue

        logger.info(f"\n{'='*60}\nStarting: {exp_name}\n{'='*60}")
        try:
            components = setup_experiment(exp_dict, cfg, device)
            trainer    = Trainer(
                model        = components["model"],
                criterion    = components["criterion"],
                optimizer    = components["optimizer"],
                scheduler    = components["scheduler"],
                device       = device,
                training_cfg = components["training_cfg"],
                exp_name     = components["exp_name"],
                output_dir   = out_dir,
                gpu_macenko  = components["macenko"],
            )
            result = trainer.fit(components["train_loader"], components["val_loader"])
            trainer.load_best()

            # Generate submission
            os.makedirs(sub_dir, exist_ok=True)
            generate_submission(
                model        = components["model"],
                test_loader  = components["test_loader"],
                test_ids     = components["test_ids"],
                output_path  = sub_path,
                device       = device,
                use_amp      = cfg["training"].get("mixed_precision", True),
                gpu_macenko  = components["macenko"],
            )
            result.submission_path = sub_path
            results.append(result)
            update_summary_csv(results, summary)
            logger.info(f"Result: val_acc={result.best_val_acc:.4f}")

        except torch.cuda.OutOfMemoryError:
            logger.error(f"OOM on {exp_name}. Try reducing batch_size in config.yaml")
        except Exception as e:
            logger.exception(f"Error in {exp_name}: {e}")

    return results


def run_phase_ablation(cfg: dict, device: torch.device, best_model: str,
                       exp_filter: str = None) -> list[ExperimentResult]:
    """Cross losses x optimizers on best_model for each preprocessing variant."""
    results  = []
    summary  = os.path.join(cfg["experiment"]["output_dir"], "summary.csv")
    sub_dir  = cfg["experiment"]["submission_dir"]
    out_dir  = cfg["experiment"]["output_dir"]

    ablation_cfg = cfg["grid"]
    preprocessings = ablation_cfg.get("ablation_preprocessings", ["resize224_imagenet"])
    losses         = ablation_cfg.get("ablation_losses",  ["bce_logits"])
    optimizers     = ablation_cfg.get("ablation_optimizers", ["adamw"])

    for prep in preprocessings:
        for loss in losses:
            for opt in optimizers:
                exp_dict = {"model": best_model, "preprocessing": prep,
                            "loss": loss, "optimizer": opt}
                exp_name = make_exp_name(best_model, prep, loss, opt)
                if exp_filter and exp_filter not in exp_name:
                    continue

                ckpt_path = os.path.join(out_dir, f"{exp_name}_best.pth")
                if os.path.exists(ckpt_path):
                    logger.info(f"Skipping {exp_name} (already done)")
                    continue

                logger.info(f"\n{'='*60}\nAblation: {exp_name}\n{'='*60}")
                try:
                    components = setup_experiment(exp_dict, cfg, device)
                    trainer    = Trainer(
                        model        = components["model"],
                        criterion    = components["criterion"],
                        optimizer    = components["optimizer"],
                        scheduler    = components["scheduler"],
                        device       = device,
                        training_cfg = components["training_cfg"],
                        exp_name     = components["exp_name"],
                        output_dir   = out_dir,
                        gpu_macenko  = components["macenko"],
                    )
                    result = trainer.fit(components["train_loader"], components["val_loader"])
                    results.append(result)
                    update_summary_csv(results, summary)
                    logger.info(f"Result: val_acc={result.best_val_acc:.4f}")
                except torch.cuda.OutOfMemoryError:
                    logger.error(f"OOM on {exp_name}")
                except Exception as e:
                    logger.exception(f"Error in {exp_name}: {e}")

    return results


# ---------------------------------------------------------------------------
# Optuna phase
# ---------------------------------------------------------------------------

def run_phase_optuna(cfg: dict, device: torch.device,
                     best_model: str = None) -> tuple[dict, float]:
    """
    Run Optuna Bayesian hyperparameter search on best_model.
    Returns (best_params, best_val_acc).
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        logger.error("optuna not installed. Run: pip install optuna")
        return {}, 0.0

    optuna_cfg = cfg.get("optuna", {})
    if not optuna_cfg.get("enabled", True):
        logger.info("Optuna disabled in config")
        return {}, 0.0

    # Determine target model
    target_model = best_model or optuna_cfg.get("target_model") or "dinov2_vitb14_finetune_mlp"
    logger.info(f"Running Optuna on model: {target_model}")

    storage_path = optuna_cfg.get("storage", "sqlite:///optuna_studies/histo_ood.db")
    os.makedirs(os.path.dirname(storage_path.replace("sqlite:///", "")) or "optuna_studies", exist_ok=True)

    study = optuna.create_study(
        study_name     = optuna_cfg.get("study_name", "histo_ood"),
        direction      = "maximize",
        storage        = storage_path,
        load_if_exists = True,
        sampler        = optuna.samplers.TPESampler(
                             n_startup_trials=optuna_cfg.get("n_startup_trials", 10),
                             seed=cfg["experiment"].get("seed", 42)),
        pruner         = optuna.pruners.MedianPruner(
                             n_startup_trials=optuna_cfg.get("n_startup_trials", 10),
                             n_warmup_steps=optuna_cfg.get("pruning_warmup_steps", 5)),
    )

    n_done = len([t for t in study.trials
                  if t.state == optuna.trial.TrialState.COMPLETE])
    n_total = optuna_cfg.get("n_trials", 50)
    logger.info(f"Optuna: {n_done}/{n_total} trials already done. Resuming...")

    def objective(trial: optuna.Trial) -> float:
        # ---- Sample hyperparameters ----
        lr              = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        weight_decay    = trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True)
        layer_lr_decay  = trial.suggest_float("layer_lr_decay", 0.5, 0.9)
        head_hidden_dim = trial.suggest_int("head_hidden_dim", 128, 512, step=64)
        dropout         = trial.suggest_float("dropout", 0.1, 0.5)
        n_unfreeze      = trial.suggest_int("unfreeze_last_n_blocks", 1, 4)
        loss_name       = trial.suggest_categorical("loss", ["bce_logits", "focal", "bce_label_smoothing"])
        opt_name        = trial.suggest_categorical("optimizer", ["adamw", "sgd_momentum"])
        prep_name       = trial.suggest_categorical("preprocessing",
                              ["resize224_imagenet", "resize224_augment"])
        # loss-specific params stored in trial; loss_cfg is reconstructed manually below
        if loss_name == "focal":
            gamma = trial.suggest_float("focal_gamma", 1.0, 3.0)
        if loss_name == "bce_label_smoothing":
            eps = trial.suggest_float("label_smooth_eps", 0.05, 0.2)

        # ---- Reduced training cfg for Optuna (fewer epochs) ----
        trial_train_cfg = cfg["training"].copy()
        trial_train_cfg["num_epochs"]    = 30   # shorter for speed
        trial_train_cfg["patience"]      = 7
        trial_train_cfg["_model_name"]     = target_model
        trial_train_cfg["_preprocessing"]  = prep_name
        trial_train_cfg["_loss_name"]      = loss_name
        trial_train_cfg["_optimizer_name"] = opt_name
        trial_train_cfg["_lr"]             = lr

        # ---- Build loss_cfg ----
        loss_cfg_trial = get_loss_cfg(cfg, loss_name).copy()
        if loss_name == "focal":
            loss_cfg_trial["gamma"] = gamma
        if loss_name == "bce_label_smoothing":
            loss_cfg_trial["epsilon"] = eps

        exp_dict = {"model": target_model, "preprocessing": prep_name,
                    "loss": loss_name, "optimizer": opt_name}
        exp_name = make_exp_name(target_model, prep_name, loss_name, opt_name,
                                 suffix=f"trial{trial.number}")

        try:
            components = setup_experiment(
                exp_dict, cfg, device,
                head_hidden_dim       = head_hidden_dim,
                dropout               = dropout,
                lr_override           = lr,
                wd_override           = weight_decay,
                n_unfreeze_override   = n_unfreeze,
                layer_lr_decay_override = layer_lr_decay,
            )

            # Warm-start: load backbone weights from best checkpoint of target model
            # head weights are not loaded - Optuna varies head_hidden_dim so shapes differ
            warm_ckpt = os.path.join(
                cfg["experiment"]["output_dir"],
                f"{target_model}__resize224_imagenet__bce_logits__adamw_best.pth"
            )
            if os.path.exists(warm_ckpt):
                ckpt_state = torch.load(warm_ckpt, map_location=device)
                backbone_state = {k[len("backbone."):]: v
                                  for k, v in ckpt_state.items()
                                  if k.startswith("backbone.")}
                missing, unexpected = components["model"].backbone.load_state_dict(
                    backbone_state, strict=False)
                logger.info(f"Warm-start: loaded backbone from {warm_ckpt} "
                            f"(missing={len(missing)}, unexpected={len(unexpected)})")
            else:
                logger.info(f"Warm-start: no checkpoint found at {warm_ckpt}, "
                            f"starting from pretrained DINOv2 weights")

            # Override loss with trial-specific params
            components["criterion"] = build_loss(loss_cfg_trial).to(device)

            trainer = Trainer(
                model        = components["model"],
                criterion    = components["criterion"],
                optimizer    = components["optimizer"],
                scheduler    = components["scheduler"],
                device       = device,
                training_cfg = trial_train_cfg,
                exp_name     = exp_name,
                output_dir   = cfg["experiment"]["output_dir"],
                gpu_macenko  = components["macenko"],
            )
            result = trainer.fit(components["train_loader"], components["val_loader"],
                                 trial=trial)
            return result.best_val_acc

        except torch.cuda.OutOfMemoryError:
            logger.warning(f"OOM in trial {trial.number}")
            raise optuna.TrialPruned()
        except Exception as e:
            logger.warning(f"Trial {trial.number} failed: {e}")
            raise optuna.TrialPruned()

    study.optimize(objective, n_trials=n_total - n_done, show_progress_bar=False)

    best_params   = study.best_params
    best_val_acc  = study.best_value

    # Save best params
    best_params_path = os.path.join(cfg["experiment"]["output_dir"], "optuna_best.yaml")
    best_params["best_val_acc"]  = best_val_acc
    best_params["target_model"]  = target_model
    with open(best_params_path, "w") as f:
        yaml.dump(best_params, f)
    logger.info(f"Best Optuna params saved to {best_params_path}")
    logger.info(f"Best val acc from Optuna: {best_val_acc:.4f}")
    logger.info(f"Best params: {best_params}")

    # Print top-10 trials table
    import pandas as _pd
    trials_df = study.trials_dataframe()
    trials_df = trials_df.sort_values("value", ascending=False).head(10)
    logger.info("\nTop-10 Optuna trials:\n" + trials_df.to_string(index=False))

    return best_params, best_val_acc


# ---------------------------------------------------------------------------
# Final phase: retrain best Optuna config
# ---------------------------------------------------------------------------

def run_phase_final(cfg: dict, device: torch.device) -> ExperimentResult:
    """
    Load best Optuna params and retrain for full num_epochs.
    Generates submissions/final_best.csv.
    """
    best_params_path = os.path.join(cfg["experiment"]["output_dir"], "optuna_best.yaml")
    if not os.path.exists(best_params_path):
        logger.error(f"Optuna best params not found at {best_params_path}. "
                     f"Run --phase optuna first.")
        return None

    with open(best_params_path, "r") as f:
        best_params = yaml.safe_load(f)

    target_model = best_params.get("target_model", "dinov2_vitb14_finetune_mlp")
    prep_name    = best_params.get("preprocessing", "resize224_macenko")
    loss_name    = best_params.get("loss",          "bce_logits")
    opt_name     = best_params.get("optimizer",     "adamw")
    lr           = best_params.get("lr",            1e-4)
    weight_decay = best_params.get("weight_decay",  0.01)
    n_unfreeze   = best_params.get("unfreeze_last_n_blocks", 2)
    layer_lr_decay = best_params.get("layer_lr_decay", 0.65)
    head_hidden_dim = best_params.get("head_hidden_dim", 256)
    dropout      = best_params.get("dropout",       0.3)

    exp_dict = {"model": target_model, "preprocessing": prep_name,
                "loss": loss_name, "optimizer": opt_name}
    exp_name = "final_best"

    # Full training config
    final_train_cfg = cfg["training"].copy()
    final_train_cfg["patience"]         = 15   # more patience for final run
    final_train_cfg["_model_name"]      = target_model
    final_train_cfg["_preprocessing"]   = prep_name
    final_train_cfg["_loss_name"]       = loss_name
    final_train_cfg["_optimizer_name"]  = opt_name
    final_train_cfg["_lr"]              = lr

    loss_cfg_final = get_loss_cfg(cfg, loss_name).copy()
    if loss_name == "focal" and "focal_gamma" in best_params:
        loss_cfg_final["gamma"] = best_params["focal_gamma"]
    if loss_name == "bce_label_smoothing" and "label_smooth_eps" in best_params:
        loss_cfg_final["epsilon"] = best_params["label_smooth_eps"]

    logger.info(f"\n{'='*60}\nFinal training run: {exp_name}\n{'='*60}")
    components = setup_experiment(
        exp_dict, cfg, device,
        head_hidden_dim         = head_hidden_dim,
        dropout                 = dropout,
        lr_override             = lr,
        wd_override             = weight_decay,
        n_unfreeze_override     = n_unfreeze,
        layer_lr_decay_override = layer_lr_decay,
    )
    components["criterion"] = build_loss(loss_cfg_final).to(device)

    trainer = Trainer(
        model        = components["model"],
        criterion    = components["criterion"],
        optimizer    = components["optimizer"],
        scheduler    = components["scheduler"],
        device       = device,
        training_cfg = final_train_cfg,
        exp_name     = exp_name,
        output_dir   = cfg["experiment"]["output_dir"],
        gpu_macenko  = components["macenko"],
    )
    result = trainer.fit(components["train_loader"], components["val_loader"])
    trainer.load_best()

    sub_path = os.path.join(cfg["experiment"]["submission_dir"], "final_best.csv")
    os.makedirs(cfg["experiment"]["submission_dir"], exist_ok=True)
    generate_submission(
        model        = components["model"],
        test_loader  = components["test_loader"],
        test_ids     = components["test_ids"],
        output_path  = sub_path,
        device       = device,
        use_amp      = cfg["training"].get("mixed_precision", True),
        gpu_macenko  = components["macenko"],
    )
    result.submission_path = sub_path
    logger.info(f"Final best val_acc={result.best_val_acc:.4f}")
    logger.info(f"Submission saved to {sub_path}")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run histopathology OOD experiments")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--phase",  default="all",
                        choices=["priority", "ablation", "optuna", "final", "all"],
                        help="Which phase to run")
    parser.add_argument("--device", default="cuda",
                        help="Device: cuda or cpu")
    parser.add_argument("--exp",    default=None,
                        help="Filter: only run experiments whose name contains this string")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("submissions", exist_ok=True)
    os.makedirs("cache/features", exist_ok=True)
    os.makedirs("optuna_studies", exist_ok=True)

    cfg    = load_config(args.config)
    seed   = cfg["experiment"].get("seed", 42)
    set_seed(seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    all_results = []

    # ---- Priority ----
    if args.phase in ("priority", "all"):
        logger.info("\n" + "="*60 + "\nPHASE: Priority Experiments\n" + "="*60)
        results = run_phase_priority(cfg, device, exp_filter=args.exp)
        all_results.extend(results)
        if results:
            print_summary_table(results)

    # ---- Ablation ----
    if args.phase in ("ablation", "all"):
        logger.info("\n" + "="*60 + "\nPHASE: Ablation Grid\n" + "="*60)
        # Determine best model from summary
        summary_path = os.path.join(cfg["experiment"]["output_dir"], "summary.csv")
        best_model   = "dinov2_vitb14_finetune_mlp"   # default
        if os.path.exists(summary_path):
            df = pd.read_csv(summary_path)
            if not df.empty:
                best_model = df.sort_values("best_val_acc", ascending=False).iloc[0]["model_name"]
        logger.info(f"Ablation target model: {best_model}")
        results = run_phase_ablation(cfg, device, best_model, exp_filter=args.exp)
        all_results.extend(results)
        if results:
            print_summary_table(results)

    # ---- Optuna ----
    if args.phase in ("optuna", "all"):
        logger.info("\n" + "="*60 + "\nPHASE: Optuna Hyperparameter Search\n" + "="*60)
        # config target_model takes priority; only fall back to best val_acc if not set
        forced_model = cfg.get("optuna", {}).get("target_model")
        if forced_model:
            best_model = forced_model
        else:
            summary_path = os.path.join(cfg["experiment"]["output_dir"], "summary.csv")
            best_model   = "dinov2_vitb14_finetune_mlp"
            if os.path.exists(summary_path):
                df = pd.read_csv(summary_path)
                if not df.empty:
                    best_model = df.sort_values("best_val_acc", ascending=False).iloc[0]["model_name"]
        logger.info(f"Optuna target model: {best_model}")
        best_params, best_val = run_phase_optuna(cfg, device, best_model=best_model)
        if best_params:
            logger.info(f"Optuna complete. Best val acc: {best_val:.4f}")

    # ---- Final ----
    if args.phase in ("final", "all"):
        logger.info("\n" + "="*60 + "\nPHASE: Final Training (Best Optuna Config)\n" + "="*60)
        result = run_phase_final(cfg, device)
        if result:
            all_results.append(result)
            update_summary_csv(all_results,
                               os.path.join(cfg["experiment"]["output_dir"], "summary.csv"))

    if all_results:
        logger.info("\nFinal summary:")
        print_summary_table(all_results)


if __name__ == "__main__":
    main()
