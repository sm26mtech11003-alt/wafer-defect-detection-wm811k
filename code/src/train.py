"""Training loops for the neural networks (supervised classifiers and the convolutional autoencoder).

Design choices
* Data are kept as uint8 tensors (value/255 = coverage) and, when they fit, pre-loaded on the GPU;
  augmentation runs on the GPU, so no CPU data-loader workers are needed (important on Windows).
* Mixed precision (bfloat16 autocast) - the RTX 3050 Ti delivers ~3x more throughput in 16-bit.
* AdamW + linear warm-up + cosine decay; early stopping on validation macro-F1 (classifiers) or
  validation reconstruction loss (autoencoder); the best checkpoint is restored and saved.
* Class imbalance: class-weighted cross-entropy with w_c proportional to n_c^{-1/2} (normalised so that the
  average weight per training sample is 1) - a compromise between no weighting (the 'none'
  class dominates) and inverse-frequency weighting (very noisy for 85-sample classes).
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from augmentation import supervised_augment, to_float
from evaluate import classification_metrics


def class_weight_vector(y: np.ndarray, n_classes: int, mode: str = "sqrt") -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if mode == "none":
        w = np.ones(n_classes)
    elif mode == "sqrt":
        w = 1.0 / np.sqrt(np.maximum(counts, 1))
    elif mode == "inv":
        w = 1.0 / np.maximum(counts, 1)
    else:
        raise ValueError(mode)
    w = w * counts.sum() / (w * counts).sum()  # mean per-sample weight = 1
    return torch.tensor(w, dtype=torch.float32)


def cosine_with_warmup(optimizer, total_steps: int, warmup_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        p = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


@torch.no_grad()
def predict(model, X: np.ndarray | torch.Tensor, device, batch_size: int = 1024, features: bool = True):
    """Return (logits, penultimate features) as float32 numpy arrays."""
    model.eval()
    logits, feats = [], []
    n = len(X)
    for i in range(0, n, batch_size):
        xb = X[i:i + batch_size]
        xb = torch.as_tensor(np.asarray(xb) if not torch.is_tensor(xb) else xb).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(to_float(xb), return_features=True)
        logits.append(out[0].float().cpu())
        feats.append(out[1].float().cpu())
    L = torch.cat(logits).numpy()
    return (L, torch.cat(feats).numpy()) if features else L


def train_classifier(model, X_tr: torch.Tensor, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
                     class_names, cfg: dict, device, log=None, ckpt_path=None):
    """Supervised training with early stopping on validation macro-F1.
    X_tr: uint8 tensor (N, 2, S, S) (ideally already on ``device``)."""
    n_classes = len(class_names)
    epochs, bs = cfg["epochs"], cfg["batch_size"]
    cl = cfg.get("channels_last", True) and device.type == "cuda"
    if cl:
        model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    # per-epoch random undersampling of the majority 'none' class (all wafers are used across epochs)
    none_frac = cfg.get("none_frac", 1.0)
    none_id = class_names.index("none") if "none" in class_names else -1
    all_idx = np.arange(len(y_tr))
    none_idx, other_idx = all_idx[y_tr == none_id], all_idx[y_tr != none_id]
    n_epoch = len(other_idx) + int(round(none_frac * len(none_idx)))
    # tiny training sets (label-efficiency runs): guarantee a minimum number of optimisation steps per epoch by
    # sampling the training set with replacement (0 = off, the default for all full-data runs)
    n_min = cfg.get("min_steps_per_epoch", 0) * bs
    pad = max(0, n_min - n_epoch)
    n_epoch += pad
    steps_per_epoch = math.ceil(n_epoch / bs)
    sched = cosine_with_warmup(opt, epochs * steps_per_epoch, cfg.get("warmup_epochs", 1) * steps_per_epoch)
    w = class_weight_vector(y_tr, n_classes, cfg.get("class_weighting", "sqrt")).to(device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    g = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    ema = None
    if cfg.get("ema"):
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg["ema"]), use_buffers=True)
    eval_model = ema.module if ema is not None else model
    hist, best, bad = [], (-1.0, None, -1), 0
    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        if none_frac < 1.0:
            ep_idx = np.r_[other_idx, rng.choice(none_idx, int(round(none_frac * len(none_idx))), replace=False)]
            if pad:
                ep_idx = np.r_[ep_idx, rng.choice(ep_idx, pad, replace=True)]
            perm = torch.as_tensor(ep_idx)[torch.randperm(len(ep_idx), generator=g)].to(device)
        elif pad:
            ep_idx = np.r_[all_idx, rng.choice(all_idx, pad, replace=True)]
            perm = torch.as_tensor(ep_idx)[torch.randperm(len(ep_idx), generator=g)].to(device)
        else:
            perm = torch.randperm(len(y_tr), generator=g).to(device)
        tot_loss, tot_correct, tot_n = 0.0, 0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            xb = to_float(X_tr[idx].to(device, non_blocking=True))
            if cfg.get("augment", True):
                xb = supervised_augment(xb, cfg.get("aug_mode", "rot"))
            if cl:
                xb = xb.contiguous(memory_format=torch.channels_last)
            yb = y_tr_t[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(xb)
            loss = F.cross_entropy(logits.float(), yb, weight=w, label_smoothing=cfg.get("label_smoothing", 0.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tot_loss += loss.item() * len(idx)
            tot_correct += (logits.argmax(1) == yb).sum().item()
            tot_n += len(idx)
        train_time = time.perf_counter() - t0
        Lva = predict(eval_model, X_va, device, features=False)
        va_loss = F.cross_entropy(torch.tensor(Lva), torch.tensor(y_va, dtype=torch.long)).item()
        m = classification_metrics(y_va, Lva.argmax(1), class_names)
        rec = {"epoch": ep, "train_loss": tot_loss / tot_n, "train_acc": tot_correct / tot_n, "val_loss": va_loss,
               "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"], "lr": sched.get_last_lr()[0],
               "epoch_seconds": train_time}
        hist.append(rec)
        if log:
            log.info(f"ep {ep:3d} | train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} | val loss "
                     f"{va_loss:.4f} acc {m['accuracy']:.4f} macroF1 {m['macro_f1']:.4f} | {train_time:.1f}s")
        if m["macro_f1"] > best[0]:
            best = (m["macro_f1"], copy.deepcopy(eval_model.state_dict()), ep)
            bad = 0
            if ckpt_path is not None:
                torch.save({"state_dict": best[1], "epoch": ep, "val_macro_f1": best[0], "cfg": cfg}, ckpt_path)
        else:
            bad += 1
            if bad >= cfg.get("patience", 8):
                if log:
                    log.info(f"early stopping at epoch {ep} (best epoch {best[2]})")
                break
    model.load_state_dict(best[1])
    return {"history": hist, "best_epoch": best[2], "best_val_macro_f1": best[0],
            "train_seconds": time.perf_counter() - t_start}


# --------------------------------------------------------------------------------------
# Convolutional autoencoder
# --------------------------------------------------------------------------------------
@torch.no_grad()
def reconstruction_errors(ae, X, device, batch_size: int = 1024) -> dict:
    """Per-wafer reconstruction errors (higher = less typical of the training distribution)."""
    ae.eval()
    out = {"mse_all": [], "mse_fail": [], "bce_all": [], "latent": []}
    for i in range(0, len(X), batch_size):
        xb = to_float(torch.as_tensor(np.asarray(X[i:i + batch_size])).to(device))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, z = ae(xb)
        logits = logits.float()
        rec = torch.sigmoid(logits)
        out["mse_all"].append(((rec - xb) ** 2).mean(dim=(1, 2, 3)).cpu())
        out["mse_fail"].append(((rec[:, 1] - xb[:, 1]) ** 2).mean(dim=(1, 2)).cpu())
        out["bce_all"].append(F.binary_cross_entropy_with_logits(logits, xb, reduction="none").mean(dim=(1, 2, 3)).cpu())
        out["latent"].append(z.float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def train_autoencoder(ae, X_tr: torch.Tensor, y_tr: np.ndarray | None, X_va: np.ndarray, cfg: dict, device,
                      log=None, ckpt_path=None):
    """Reconstruction training (BCE on both channels).  If ``y_tr`` is given, mini-batches are drawn
    with probability proportional to n_c^{-1/2} per sample (square-root class balancing) so that
    the rare known defect patterns are not swamped by 'none' wafers."""
    epochs, bs = cfg["epochs"], cfg["batch_size"]
    n = len(X_tr)
    steps = cfg.get("steps_per_epoch", math.ceil(n / bs))
    opt = torch.optim.AdamW(ae.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = cosine_with_warmup(opt, epochs * steps, steps)
    if y_tr is not None:
        counts = np.bincount(y_tr)
        p = 1.0 / np.sqrt(counts[y_tr])
        probs = torch.tensor(p / p.sum(), dtype=torch.float32)
    else:
        probs = None
    g = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    hist, best, bad = [], (float("inf"), None, -1), 0
    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        ae.train()
        t0 = time.perf_counter()
        tot, tn = 0.0, 0
        for _ in range(steps):
            if probs is not None:
                idx = torch.multinomial(probs, bs, replacement=True, generator=g)
            else:
                idx = torch.randint(0, n, (bs,), generator=g)
            xb = to_float(X_tr[idx.to(X_tr.device)].to(device, non_blocking=True))
            if cfg.get("augment", True):
                xb = supervised_augment(xb)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, _ = ae(xb)
            loss = F.binary_cross_entropy_with_logits(logits.float(), xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * bs
            tn += bs
        va = reconstruction_errors(ae, X_va, device)
        rec = {"epoch": ep, "train_loss": tot / tn, "val_loss": float(va["bce_all"].mean()),
               "val_mse": float(va["mse_all"].mean()), "epoch_seconds": time.perf_counter() - t0}
        hist.append(rec)
        if log:
            log.info(f"AE ep {ep:3d} | train BCE {rec['train_loss']:.5f} | val BCE {rec['val_loss']:.5f} "
                     f"MSE {rec['val_mse']:.5f} | {rec['epoch_seconds']:.1f}s")
        if rec["val_loss"] < best[0] - 1e-6:
            best = (rec["val_loss"], copy.deepcopy(ae.state_dict()), ep)
            bad = 0
            if ckpt_path is not None:
                torch.save({"state_dict": best[1], "epoch": ep, "val_loss": best[0], "cfg": cfg}, ckpt_path)
        else:
            bad += 1
            if bad >= cfg.get("patience", 6):
                break
    ae.load_state_dict(best[1])
    return {"history": hist, "best_epoch": best[2], "best_val_loss": best[0],
            "train_seconds": time.perf_counter() - t_start}
