# pipeline.py - Histopathology OOD Classification
#
# Classes and functions:
#   HistoDataset          - HDF5 dataset, opens file per __getitem__ (Windows-safe)
#   MacenkoNormalizer     - stain normalization in pure PyTorch
#   RandomRotation90      - random 90-degree rotation augmentation
#   build_transform       - builds a torchvision transform pipeline from config
#   HistoClassifier       - backbone + head wrapper, outputs raw logits
#   build_model           - builds a HistoClassifier from config dict
#   FocalLoss             - focal loss for binary classification
#   BCELabelSmoothing     - BCE with label smoothing
#   build_loss            - loss factory
#   build_optimizer       - optimizer factory
#   build_scheduler       - cosine LR scheduler with optional warmup
#   PrecomputedDataset    - wraps cached (features, labels) tensors
#   precompute_and_cache  - extracts and caches backbone features to disk
#   ExperimentResult      - dataclass holding one experiment's outcome
#   Trainer               - training loop: AMP, early stopping, checkpointing
#   generate_submission   - writes Kaggle CSV + probability file

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from typing import Optional

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from tqdm import tqdm
import sys

logger = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class HistoDataset(Dataset):
    """
    Reads histopathology patches from an HDF5 file.

    Each key in the HDF5 file contains:
        img   : CHW float16 tensor in [0, 1]
        label : scalar int (0 or 1), absent for test set

    Args:
        h5_path  : path to .h5 file
        transform: torchvision transform applied to the raw CHW float32 tensor
        mode     : "train" | "val" | "test"
        return_id: if True, __getitem__ returns (img, label, img_id_str)
    """

    def __init__(self, h5_path: str, transform, mode: str, return_id: bool = False):
        super().__init__()
        self.h5_path   = h5_path
        self.transform = transform
        self.mode      = mode
        self.return_id = return_id

        with h5py.File(self.h5_path, "r") as f:
            self.image_ids = sorted(f.keys(), key=lambda x: int(x))

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        # Open h5py file per call - avoids thread-local pickling errors on Windows
        with h5py.File(self.h5_path, "r") as hdf:
            entry  = hdf[img_id]
            img_np = np.array(entry["img"])
            label  = int(np.array(entry["label"])) if "label" in entry else -1

        img = torch.tensor(img_np).float()  # CHW float32 in [0, 1]

        if self.transform is not None:
            img = self.transform(img)

        label_t = torch.tensor(label, dtype=torch.float32)

        if self.return_id:
            return img, label_t, img_id
        return img, label_t


# ---------------------------------------------------------------------------
# Macenko Stain Normalizer
# ---------------------------------------------------------------------------

class MacenkoNormalizer(nn.Module):
    """
    Macenko stain normalization for CHW float32 tensors in [0, 1].
    Pure PyTorch - no external stain-norm libraries.

    A reference stain matrix is fitted from a training sample and cached.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("stain_matrix_target", torch.zeros(3, 2))
        self.register_buffer("maxC_target",          torch.zeros(2))
        self._fitted = False

    def fit(self, ref_img: torch.Tensor) -> None:
        """Fit stain matrix from a single reference CHW float32 image in [0, 1]."""
        HE, maxC = self._compute_stain_matrix(ref_img)
        self.stain_matrix_target.copy_(HE)
        self.maxC_target.copy_(maxC)
        self._fitted = True

    @staticmethod
    def _compute_stain_matrix(img: torch.Tensor, beta: float = 0.15,
                               alpha: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (HE: 3x2, maxC: 2) stain matrix and max concentrations.
        beta: OD threshold for background removal
        alpha: percentile for angular extremes (1 = 1st/99th percentile)
        """
        img = img.float().clamp(1e-6, 1.0)
        C, H, W = img.shape

        # Step 1: RGB to optical density
        OD      = -torch.log(img)         # (3, H, W)
        OD_flat = OD.reshape(3, -1).T     # (N, 3)

        # Step 2: remove background pixels (low OD = white/background)
        OD_norm = OD_flat.norm(dim=1)     # (N,)
        mask    = OD_norm > beta
        OD_fg   = OD_flat[mask]           # (N_fg, 3)

        if OD_fg.shape[0] < 20:
            # degenerate patch - return identity
            return torch.eye(3, 2), torch.ones(2)

        # Step 3: SVD on foreground OD to get top-2 right singular vectors
        try:
            _, _, Vt = torch.linalg.svd(OD_fg, full_matrices=False)
        except Exception:
            return torch.eye(3, 2), torch.ones(2)

        plane = Vt[:2].T  # (3, 2) stain-plane basis

        # Step 4: project onto plane, find angular extremes
        proj   = OD_fg @ plane
        angles = torch.atan2(proj[:, 1], proj[:, 0])

        lo = torch.quantile(angles, alpha / 100.0)
        hi = torch.quantile(angles, 1.0 - alpha / 100.0)

        # Step 5: build 3x2 stain matrix from extreme-angle vectors
        v1 = torch.stack([torch.cos(lo), torch.sin(lo)])
        v2 = torch.stack([torch.cos(hi), torch.sin(hi)])

        HE_plane = torch.stack([v1, v2], dim=1)  # (2, 2)
        HE       = plane @ HE_plane               # (3, 2)

        # hematoxylin column should have larger blue OD
        if HE[2, 0] > HE[2, 1]:
            HE = HE[:, [1, 0]]

        HE = F.normalize(HE, dim=0)

        # Step 6: max concentrations at 99th percentile
        # OD = C @ HE.T  =>  C = OD @ pinv(HE.T)
        HE_pinv = torch.linalg.pinv(HE.T)      # (3, 2)
        C_all   = OD_flat @ HE_pinv             # (N, 2)
        maxC    = torch.quantile(C_all, 0.99, dim=0).clamp(min=1e-6)

        return HE, maxC

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """Normalize a single CHW float32 image in [0, 1]."""
        if not self._fitted:
            return img

        img_in   = img.float().clamp(1e-6, 1.0)
        C, H, W  = img_in.shape
        device   = img_in.device

        HE   = self.stain_matrix_target.to(device)  # (3, 2)
        maxC = self.maxC_target.to(device)           # (2,)

        # compute source OD
        OD_flat = (-torch.log(img_in)).reshape(3, -1).T  # (N, 3)

        # source stain matrix and concentrations
        src_HE, src_maxC = self._compute_stain_matrix(img_in)
        src_HE   = src_HE.to(device)
        src_maxC = src_maxC.to(device)

        if src_maxC.min() < 1e-6:
            return img

        # solve for source concentrations and rescale to match target
        HE_pinv = torch.linalg.pinv(src_HE.T)           # (3, 2)
        C_src   = OD_flat @ HE_pinv                      # (N, 2)
        C_norm  = C_src * (maxC / src_maxC).unsqueeze(0)

        # reconstruct normalized image using target stain matrix
        OD_norm = C_norm @ HE.T                          # (N, 3)
        I_norm  = torch.exp(-OD_norm).T.reshape(C, H, W).clamp(0.0, 1.0)

        return I_norm

    def forward_batch(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Apply normalization to a batch of NCHW ImageNet-normalized images on GPU.
        Undoes ImageNet normalization, applies per-image Macenko, re-normalizes.
        Running on GPU avoids expensive CPU SVD in DataLoader workers.
        """
        if not self._fitted:
            return imgs
        device = imgs.device
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std  = torch.tensor(IMAGENET_STD,  device=device).view(1, 3, 1, 1)
        imgs_raw   = (imgs * std + mean).clamp(0.0, 1.0)
        normalized = torch.stack([self.forward(img) for img in imgs_raw])
        return (normalized - mean) / std

    @classmethod
    def from_training_sample(cls, h5_path: str, n_samples: int = 100,
                              cache_path: str = "macenko_ref.pt",
                              resize: int = 224) -> "MacenkoNormalizer":
        """
        Fit a MacenkoNormalizer from n_samples random training images.
        Saves reference to cache_path and reloads if it already exists.
        """
        normalizer = cls()
        if os.path.exists(cache_path):
            state = torch.load(cache_path, map_location="cpu", weights_only=True)
            normalizer.stain_matrix_target.copy_(state["stain_matrix"])
            normalizer.maxC_target.copy_(state["maxC"])
            normalizer._fitted = True
            logger.info(f"Loaded Macenko reference from {cache_path}")
            return normalizer

        logger.info(f"Computing Macenko reference from {n_samples} samples of {h5_path}...")
        resize_fn = transforms.Resize((resize, resize), antialias=True)

        with h5py.File(h5_path, "r") as f:
            all_ids    = list(f.keys())
            rng        = np.random.default_rng(42)
            sample_ids = rng.choice(all_ids, size=min(n_samples, len(all_ids)), replace=False)

            all_HE, all_maxC = [], []
            for sid in tqdm(sample_ids, desc="Fitting Macenko reference", leave=False):
                img = torch.tensor(np.array(f[sid]["img"])).float()
                img = resize_fn(img)
                HE, maxC = cls._compute_stain_matrix(img)
                if HE.shape == (3, 2):
                    all_HE.append(HE)
                    all_maxC.append(maxC)

        if not all_HE:
            normalizer._fitted = False
            return normalizer

        mean_HE   = F.normalize(torch.stack(all_HE).mean(dim=0), dim=0)
        mean_maxC = torch.stack(all_maxC).mean(dim=0)

        normalizer.stain_matrix_target.copy_(mean_HE)
        normalizer.maxC_target.copy_(mean_maxC)
        normalizer._fitted = True

        torch.save({"stain_matrix": mean_HE, "maxC": mean_maxC}, cache_path)
        logger.info(f"Macenko reference saved to {cache_path}")
        return normalizer


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

class RandomRotation90(nn.Module):
    """Randomly rotates a CHW tensor by 0, 90, 180, or 270 degrees."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = torch.randint(0, 4, ()).item()
        return torch.rot90(x, k, dims=[-2, -1])


# ---------------------------------------------------------------------------
# Preprocessing factory
# ---------------------------------------------------------------------------

def build_transform(cfg: dict, train: bool,
                    macenko: Optional[MacenkoNormalizer] = None) -> transforms.Compose:
    """
    Builds a transform pipeline from a preprocessing config dict.

    Expected keys in cfg:
        resize        : int (default 224)
        stain_norm    : bool
        augment       : bool
        augment_params: dict with color_jitter, hflip_prob, vflip_prob

    Note: Macenko is NOT applied here. It runs on GPU inside Trainer to avoid
    slow per-image SVD in CPU DataLoader workers (~1h45m/epoch vs ~5min on GPU).
    """
    resize = cfg.get("resize", 224)
    ops    = [transforms.Resize((resize, resize), antialias=True)]

    if train and cfg.get("augment", False):
        ap = cfg.get("augment_params", {})
        cj = ap.get("color_jitter", {})
        if cj:
            ops.append(transforms.ColorJitter(
                brightness=cj.get("brightness", 0.2),
                contrast  =cj.get("contrast",   0.2),
                saturation=cj.get("saturation",  0.2),
                hue       =cj.get("hue",         0.05),
            ))
        if ap.get("hflip_prob", 0.5) > 0:
            ops.append(transforms.RandomHorizontalFlip(ap.get("hflip_prob", 0.5)))
        if ap.get("vflip_prob", 0.5) > 0:
            ops.append(transforms.RandomVerticalFlip(ap.get("vflip_prob", 0.5)))
        ops.append(RandomRotation90())

    ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(ops)


# ---------------------------------------------------------------------------
# Classification heads
# ---------------------------------------------------------------------------

def _linear_head(embed_dim: int) -> nn.Module:
    return nn.Linear(embed_dim, 1)


def _mlp2_head(embed_dim: int, hidden_dim: int = 256, dropout: float = 0.3) -> nn.Module:
    return nn.Sequential(
        nn.Linear(embed_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


def _custom_head(embed_dim: int, hidden_dim: int = 512, dropout: float = 0.4) -> nn.Module:
    return nn.Sequential(
        nn.BatchNorm1d(embed_dim),
        nn.Linear(embed_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


# ---------------------------------------------------------------------------
# HistoClassifier
# ---------------------------------------------------------------------------

class HistoClassifier(nn.Module):
    """Backbone + classification head. Always outputs raw logits."""

    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head     = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def get_parameter_groups(self, base_lr: float,
                             layer_lr_decay: float = 1.0) -> list[dict]:
        """
        Returns parameter groups for the optimizer.
        If layer_lr_decay < 1.0 and backbone has ViT blocks, applies
        per-block learning rate decay (last block gets base_lr, earlier blocks
        get base_lr * decay^i).
        """
        if layer_lr_decay >= 1.0 or not hasattr(self.backbone, "blocks"):
            params = [p for p in self.parameters() if p.requires_grad]
            return [{"params": params, "lr": base_lr}]

        groups  = []
        blocks  = self.backbone.blocks

        head_params = [p for p in self.head.parameters() if p.requires_grad]
        if head_params:
            groups.append({"params": head_params, "lr": base_lr})

        if hasattr(self.backbone, "norm"):
            norm_params = [p for p in self.backbone.norm.parameters() if p.requires_grad]
            if norm_params:
                groups.append({"params": norm_params, "lr": base_lr})

        # blocks from last to first, each gets a decayed lr
        n_blocks = len(blocks)
        for i, block in enumerate(reversed(blocks)):
            lr_i         = base_lr * (layer_lr_decay ** i)
            block_params = [p for p in block.parameters() if p.requires_grad]
            if block_params:
                groups.append({"params": block_params, "lr": lr_i})

        # patch embed and positional embed (if unfrozen)
        other_params = [
            p for name, p in self.backbone.named_parameters()
            if p.requires_grad and "blocks" not in name and "norm" not in name
        ]
        if other_params:
            groups.append({"params": other_params,
                           "lr": base_lr * (layer_lr_decay ** n_blocks)})

        return groups


# ---------------------------------------------------------------------------
# Freeze helpers
# ---------------------------------------------------------------------------

def _freeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def _unfreeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = True


def _freeze_dinov2_except_last_n(backbone: nn.Module, n: int) -> None:
    _freeze_all(backbone)
    for block in backbone.blocks[-n:]:
        _unfreeze(block)
    if hasattr(backbone, "norm"):
        _unfreeze(backbone.norm)


def _freeze_efficientnet_except_last(model: nn.Module) -> None:
    """Freeze features[0..6], unfreeze features[7] onwards."""
    _freeze_all(model)
    for i in range(7, len(model.features)):
        _unfreeze(model.features[i])
    _unfreeze(model.classifier)


def _freeze_resnet_except_layer4(model: nn.Module) -> None:
    """Freeze stem + layer1-3, unfreeze layer4 + fc."""
    _freeze_all(model)
    _unfreeze(model.layer4)
    _unfreeze(model.fc)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(model_cfg: dict, head_hidden_dim: int = None,
                dropout: float = None) -> tuple[HistoClassifier, int]:
    """
    Builds a HistoClassifier from a config dict.
    Returns (classifier, embed_dim).

    model_cfg keys:
        backbone               : str, e.g. "dinov2_vits14"
        freeze_backbone        : bool
        unfreeze_last_n_blocks : int (ViT only)
        head                   : "linear" | "mlp2" | "custom"
        embed_dim              : int
        use_feature_cache      : bool
        layer_lr_decay         : float (optional)
    """
    backbone_name = model_cfg["backbone"]
    freeze        = model_cfg.get("freeze_backbone", True)
    n_unfreeze    = model_cfg.get("unfreeze_last_n_blocks", 2)
    head_type     = model_cfg.get("head", "linear")
    embed_dim     = model_cfg["embed_dim"]

    if backbone_name.startswith("dinov2"):
        backbone = torch.hub.load("facebookresearch/dinov2", backbone_name, verbose=False)
        # remove the hub model's built-in classification head
        if hasattr(backbone, "head"):
            backbone.head = nn.Identity()
        if freeze:
            _freeze_all(backbone)
            backbone.eval()
        else:
            _freeze_dinov2_except_last_n(backbone, n_unfreeze)

    elif backbone_name == "efficientnet_b2":
        backbone = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.IMAGENET1K_V1)
        backbone.classifier = nn.Identity()
        _freeze_efficientnet_except_last(backbone)

    elif backbone_name == "resnet50":
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        backbone.fc = nn.Identity()
        _freeze_resnet_except_layer4(backbone)

    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    hd = head_hidden_dim or (256 if head_type == "mlp2" else 512)
    dr = dropout or (0.3 if head_type == "mlp2" else 0.4)

    if head_type == "linear":
        head = _linear_head(embed_dim)
    elif head_type == "mlp2":
        head = _mlp2_head(embed_dim, hidden_dim=hd, dropout=dr)
    elif head_type == "custom":
        head = _custom_head(embed_dim, hidden_dim=hd, dropout=dr)
    else:
        raise ValueError(f"Unknown head type: {head_type}")

    return HistoClassifier(backbone, head), embed_dim


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Binary focal loss on raw logits."""

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits  = logits.view(-1)
        targets = targets.view(-1)
        bce     = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t     = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss    = alpha_t * (1 - p_t) ** self.gamma * bce
        return loss.mean()


class BCELabelSmoothing(nn.Module):
    """BCE with label smoothing on raw logits."""

    def __init__(self, epsilon: float = 0.1):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        smooth = targets * (1 - self.epsilon) + self.epsilon / 2
        return F.binary_cross_entropy_with_logits(logits.view(-1), smooth.view(-1))


def build_loss(loss_cfg: dict) -> nn.Module:
    loss_type = loss_cfg["type"]
    if loss_type == "BCEWithLogitsLoss":
        return nn.BCEWithLogitsLoss()
    elif loss_type == "FocalLoss":
        return FocalLoss(gamma=loss_cfg.get("gamma", 2.0),
                         alpha=loss_cfg.get("alpha", 0.25))
    elif loss_type == "BCELabelSmoothing":
        return BCELabelSmoothing(epsilon=loss_cfg.get("epsilon", 0.1))
    else:
        raise ValueError(f"Unknown loss: {loss_type}")


# ---------------------------------------------------------------------------
# Optimizer and scheduler
# ---------------------------------------------------------------------------

def build_optimizer(optimizer_cfg: dict, parameter_groups: list[dict]) -> torch.optim.Optimizer:
    opt_type = optimizer_cfg["type"]
    lr       = optimizer_cfg.get("lr", 1e-4)
    wd       = optimizer_cfg.get("weight_decay", 0.0)

    if opt_type == "AdamW":
        return torch.optim.AdamW(parameter_groups, lr=lr, weight_decay=wd)
    elif opt_type == "Adam":
        return torch.optim.Adam(parameter_groups, lr=lr, weight_decay=wd)
    elif opt_type == "SGD":
        return torch.optim.SGD(parameter_groups, lr=lr,
                               momentum=optimizer_cfg.get("momentum", 0.9),
                               weight_decay=wd)
    else:
        raise ValueError(f"Unknown optimizer: {opt_type}")


def build_scheduler(optimizer: torch.optim.Optimizer, training_cfg: dict,
                    steps_per_epoch: int):
    """
    Cosine annealing LR scheduler with optional linear warmup.
    Returns None if scheduler is disabled in config.
    """
    scheduler_type = training_cfg.get("scheduler", "cosine")
    if scheduler_type is None or scheduler_type == "none":
        return None

    num_epochs    = training_cfg.get("num_epochs", 50)
    warmup_epochs = training_cfg.get("warmup_epochs", 2)
    total_steps   = num_epochs * steps_per_epoch
    warmup_steps  = warmup_epochs * steps_per_epoch

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps - warmup_steps, eta_min=1e-7
    )

    if warmup_steps > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
        )
    return cosine


# ---------------------------------------------------------------------------
# Feature caching for frozen backbones
# ---------------------------------------------------------------------------

class PrecomputedDataset(Dataset):
    def __init__(self, features: torch.Tensor, labels: torch.Tensor):
        super().__init__()
        self.features = features
        self.labels   = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def precompute_and_cache(backbone: nn.Module, h5_path: str, transform,
                         cache_dir: str, cache_key: str, device: torch.device,
                         batch_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs the backbone over all images in h5_path and saves the embeddings.
    Reloads from disk on subsequent calls.
    Returns (features, labels) as float32 CPU tensors.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{cache_key}.pt")

    if os.path.exists(cache_path):
        logger.info(f"Loading cached features from {cache_path}")
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        return data["features"], data["labels"]

    logger.info(f"Precomputing features -> {cache_path}")
    dataset = HistoDataset(h5_path, transform, mode="train")
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=4, pin_memory=True)

    backbone.eval().to(device)
    all_feats, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Extracting features", leave=False):
            feats = backbone(imgs.to(device)).cpu()
            all_feats.append(feats)
            all_labels.append(labels)

    features = torch.cat(all_feats, dim=0)
    labels   = torch.cat(all_labels, dim=0)

    torch.save({"features": features, "labels": labels}, cache_path)
    logger.info(f"Cached {len(features)} embeddings to {cache_path}")
    return features, labels


# ---------------------------------------------------------------------------
# ExperimentResult
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    exp_name:          str
    model_name:        str
    preprocessing:     str
    loss_name:         str
    optimizer_name:    str
    lr:                float
    best_val_acc:      float
    train_acc_at_best: float
    epochs_trained:    int
    checkpoint_path:   str
    submission_path:   str = ""
    extra:             dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            "exp_name":          self.exp_name,
            "model_name":        self.model_name,
            "preprocessing":     self.preprocessing,
            "loss_name":         self.loss_name,
            "optimizer_name":    self.optimizer_name,
            "lr":                self.lr,
            "best_val_acc":      round(self.best_val_acc, 6),
            "train_acc_at_best": round(self.train_acc_at_best, 6),
            "epochs_trained":    self.epochs_trained,
            "checkpoint_path":   self.checkpoint_path,
            "submission_path":   self.submission_path,
        }
        d.update(self.extra)
        return d


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Training loop with mixed precision (AMP), early stopping, cosine LR
    scheduling, gradient clipping, and per-epoch CSV logging.
    """

    def __init__(self, model: HistoClassifier, criterion: nn.Module,
                 optimizer: torch.optim.Optimizer, scheduler,
                 device: torch.device, training_cfg: dict,
                 exp_name: str, output_dir: str,
                 gpu_macenko: Optional["MacenkoNormalizer"] = None):
        self.model       = model.to(device)
        self.criterion   = criterion.to(device)
        self.optimizer   = optimizer
        self.scheduler   = scheduler
        self.device      = device
        self.cfg         = training_cfg
        self.exp_name    = exp_name
        self.output_dir  = output_dir
        self.ckpt_path   = os.path.join(output_dir, f"{exp_name}_best.pth")
        self.log_path    = os.path.join(output_dir, f"{exp_name}_log.csv")
        self.use_amp     = training_cfg.get("mixed_precision", True) and device.type == "cuda"
        self.scaler      = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.grad_clip   = training_cfg.get("gradient_clip", 1.0)
        # Macenko runs on GPU after each batch is moved to device
        self.gpu_macenko = gpu_macenko.to(device) if gpu_macenko is not None else None
        os.makedirs(output_dir, exist_ok=True)

    def _accuracy(self, logits: torch.Tensor, targets: torch.Tensor) -> float:
        preds = (torch.sigmoid(logits.detach().view(-1)) > 0.5).long()
        tgt   = targets.view(-1).long()
        valid = tgt >= 0
        if valid.sum() == 0:
            return 0.0
        return (preds[valid] == tgt[valid]).float().mean().item()

    def train_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.train()
        total_loss = total_acc = n = 0

        for imgs, labels in loader:
            imgs   = imgs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            if self.gpu_macenko is not None:
                with torch.no_grad():
                    imgs = self.gpu_macenko.forward_batch(imgs)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(imgs)
                loss   = self.criterion(logits.view(-1), labels.view(-1))

            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler is not None:
                self.scheduler.step()

            bs          = imgs.size(0)
            total_loss += loss.item() * bs
            total_acc  += self._accuracy(logits, labels) * bs
            n          += bs

        return total_loss / max(n, 1), total_acc / max(n, 1)

    @torch.no_grad()
    def eval_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = total_acc = n = 0

        for imgs, labels in loader:
            imgs   = imgs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            if self.gpu_macenko is not None:
                imgs = self.gpu_macenko.forward_batch(imgs)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(imgs)
                loss   = self.criterion(logits.view(-1), labels.view(-1))

            bs          = imgs.size(0)
            total_loss += loss.item() * bs
            total_acc  += self._accuracy(logits, labels) * bs
            n          += bs

        return total_loss / max(n, 1), total_acc / max(n, 1)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            trial=None) -> ExperimentResult:
        """
        Runs the full training loop.
        trial: optional Optuna trial object for pruning support.
        """
        num_epochs     = self.cfg.get("num_epochs", 50)
        patience       = self.cfg.get("patience", 10)
        best_val_acc   = 0.0
        best_train_acc = 0.0
        epochs_no_imp  = 0
        best_epoch     = 0
        log_rows       = []

        for epoch in range(1, num_epochs + 1):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss,   val_acc   = self.eval_epoch(val_loader)

            log_rows.append({"epoch": epoch, "train_loss": train_loss,
                             "train_acc": train_acc, "val_loss": val_loss,
                             "val_acc": val_acc})

            logger.info(f"[{self.exp_name}] epoch {epoch:3d} | "
                        f"train acc {train_acc:.4f} | val acc {val_acc:.4f} | "
                        f"val loss {val_loss:.4f}")

            if val_acc > best_val_acc:
                best_val_acc   = val_acc
                best_train_acc = train_acc
                best_epoch     = epoch
                epochs_no_imp  = 0
                torch.save(self.model.state_dict(), self.ckpt_path)
            else:
                epochs_no_imp += 1

            if trial is not None:
                trial.report(val_acc, epoch)
                try:
                    import optuna
                    if trial.should_prune():
                        pd.DataFrame(log_rows).to_csv(self.log_path, index=False)
                        raise optuna.TrialPruned()
                except ImportError:
                    pass

            if epochs_no_imp >= patience:
                logger.info(f"[{self.exp_name}] Early stop at epoch {epoch} "
                            f"(best val acc {best_val_acc:.4f} @ epoch {best_epoch})")
                break

        pd.DataFrame(log_rows).to_csv(self.log_path, index=False)
        return ExperimentResult(
            exp_name          = self.exp_name,
            model_name        = self.cfg.get("_model_name", ""),
            preprocessing     = self.cfg.get("_preprocessing", ""),
            loss_name         = self.cfg.get("_loss_name", ""),
            optimizer_name    = self.cfg.get("_optimizer_name", ""),
            lr                = self.cfg.get("_lr", 0.0),
            best_val_acc      = best_val_acc,
            train_acc_at_best = best_train_acc,
            epochs_trained    = best_epoch,
            checkpoint_path   = self.ckpt_path,
        )

    def load_best(self) -> None:
        self.model.load_state_dict(
            torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
        )

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> np.ndarray:
        """Returns binary predictions (0/1) from the best saved checkpoint."""
        self.load_best()
        self.model.eval()
        preds = []
        for imgs, *_ in loader:
            imgs = imgs.to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(imgs)
            p = (torch.sigmoid(logits.view(-1)) > 0.5).long().cpu().numpy()
            preds.extend(p.tolist())
        return np.array(preds, dtype=int)


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------

def generate_submission(model: HistoClassifier, test_loader: DataLoader,
                        test_ids: list, output_path: str,
                        device: torch.device, use_amp: bool = True,
                        gpu_macenko=None) -> None:
    """
    Writes a Kaggle submission CSV and a _probs.csv with raw sigmoid scores.
    The probs file is useful for ensembling multiple models.
    """
    model.eval().to(device)
    probs   = []
    id_list = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Generating predictions", leave=False):
            if len(batch) == 3:
                imgs, _, ids = batch
                id_list.extend(ids)
            else:
                imgs, _ = batch
                id_list = None
            imgs = imgs.to(device, non_blocking=True)
            if gpu_macenko is not None:
                imgs = gpu_macenko.forward_batch(imgs)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(imgs)
            p = torch.sigmoid(logits.view(-1)).cpu().float().numpy()
            probs.extend(p.tolist())

    ids = id_list if id_list is not None else test_ids
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    df = pd.DataFrame({"ID": [int(i) for i in ids], "Pred": [int(p > 0.5) for p in probs]})
    df.set_index("ID").sort_index().to_csv(output_path)

    probs_path = output_path.replace(".csv", "_probs.csv")
    df_probs = pd.DataFrame({"ID": [int(i) for i in ids], "Prob": probs})
    df_probs.set_index("ID").sort_index().to_csv(probs_path)

    logger.info(f"Submission saved to {output_path} ({len(df)} rows)")


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test():
    """Quick forward-pass check for all 5 model configs."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy  = torch.randn(2, 3, 224, 224).to(device)

    model_cfgs = [
        {"backbone": "dinov2_vits14",   "freeze_backbone": True,  "unfreeze_last_n_blocks": 0, "head": "linear", "embed_dim": 384,  "use_feature_cache": True},
        {"backbone": "dinov2_vits14",   "freeze_backbone": False, "unfreeze_last_n_blocks": 2, "head": "mlp2",   "embed_dim": 384,  "use_feature_cache": False},
        {"backbone": "dinov2_vitb14",   "freeze_backbone": False, "unfreeze_last_n_blocks": 2, "head": "mlp2",   "embed_dim": 768,  "use_feature_cache": False},
        {"backbone": "efficientnet_b2", "freeze_backbone": False, "unfreeze_last_n_blocks": 0, "head": "custom", "embed_dim": 1408, "use_feature_cache": False},
        {"backbone": "resnet50",        "freeze_backbone": False, "unfreeze_last_n_blocks": 0, "head": "custom", "embed_dim": 2048, "use_feature_cache": False},
    ]

    for cfg in model_cfgs:
        try:
            model, embed_dim = build_model(cfg)
            model = model.to(device).eval()
            with torch.no_grad():
                out = model(dummy)
            assert out.shape == (2, 1), f"Expected (2,1) got {out.shape}"
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"OK   {cfg['backbone']:25s} head={cfg['head']:8s} "
                  f"embed={embed_dim} trainable={trainable:,}")
        except Exception as e:
            print(f"FAIL {cfg['backbone']}: {e}")


if __name__ == "__main__":
    _self_test()
