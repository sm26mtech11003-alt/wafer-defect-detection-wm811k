"""Self-supervised representation learning (SimCLR) for wafer maps.

SimCLR (Chen et al., 2020): two stochastic, label-preserving views of the same wafer form a
positive pair; the other 2(N-1) views in the batch are negatives.  With projections
z_i = g(f(x_i)) normalised to unit length and temperature tau, the NT-Xent loss is

    l(i, j) = -log  exp(sim(z_i, z_j)/tau) / sum_{k != i} exp(sim(z_i, z_k)/tau)

averaged over all 2N anchors.  No class labels are used during pre-training; the schedule is
fixed in advance (no label-based checkpoint selection).  A kNN monitor on a small labelled
subset is *logged only* to document how the representation evolves.
"""
from __future__ import annotations

import math
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from augmentation import simclr_augment, to_float
from train import cosine_with_warmup


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.shape[0]
    sim = z @ z.t() / tau
    sim.fill_diagonal_(float("-inf"))
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


class _Prefetcher:
    """Background thread that gathers random uint8 batches from a CPU array into pinned memory."""

    def __init__(self, X: np.ndarray, batch_size: int, steps: int, seed: int, depth: int = 4):
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.X, self.bs, self.steps = X, batch_size, steps
        self.rng = np.random.default_rng(seed)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        n = len(self.X)
        perm = self.rng.permutation(n)
        for s in range(self.steps):
            idx = np.sort(perm[s * self.bs:(s + 1) * self.bs])
            self.q.put(torch.from_numpy(np.ascontiguousarray(self.X[idx])).pin_memory())
        self.q.put(None)

    def __iter__(self):
        while True:
            b = self.q.get()
            if b is None:
                return
            yield b


@torch.no_grad()
def encode(encoder, X, device, batch_size: int = 1024) -> np.ndarray:
    encoder.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = to_float(torch.as_tensor(np.asarray(X[i:i + batch_size])).to(device))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(encoder(xb).float().cpu())
    return torch.cat(out).numpy()


def knn_monitor(encoder, Xtr, ytr, Xva, yva, device, k: int = 20) -> float:
    """Cosine kNN macro-F1 (monitoring only)."""
    from sklearn.metrics import f1_score
    ftr = torch.tensor(encode(encoder, Xtr, device), device=device)
    fva = torch.tensor(encode(encoder, Xva, device), device=device)
    ftr, fva = F.normalize(ftr, dim=1), F.normalize(fva, dim=1)
    nn_idx = (fva @ ftr.t()).topk(k, dim=1).indices.cpu().numpy()
    votes = ytr[nn_idx]
    pred = np.array([np.bincount(v, minlength=ytr.max() + 1).argmax() for v in votes])
    return float(f1_score(yva, pred, average="macro"))


def pretrain_simclr(model, X_pool: np.ndarray, cfg: dict, device, log=None, ckpt_path=None, monitor=None):
    """model: SimCLR (encoder + projector).  X_pool: uint8 (N, 2, S, S) unlabelled wafers in RAM.
    Resumable: if ``ckpt_path`` holds a partial run, training continues from the next epoch."""
    bs, epochs, tau = cfg["batch_size"], cfg["epochs"], cfg["temperature"]
    steps = len(X_pool) // bs
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = cosine_with_warmup(opt, epochs * steps, cfg.get("warmup_epochs", 3) * steps)
    hist, start = [], 1
    if ckpt_path is not None and ckpt_path.exists():
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "optimizer" in st and st.get("epoch", 0) < epochs:
            model.load_state_dict(st["model_state_dict"])
            opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"])
            hist, start = st["history"], st["epoch"] + 1
            if log:
                log.info(f"resuming SimCLR from epoch {start}")
    t_start = time.perf_counter()
    for ep in range(start, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        tot, cnt, pos_sim = 0.0, 0, 0.0
        for xb in _Prefetcher(X_pool, bs, steps, seed=cfg["seed"] * 1000 + ep):
            xb = to_float(xb.to(device, non_blocking=True))
            v = torch.cat([simclr_augment(xb), simclr_augment(xb)]).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, z = model(v)
            z1, z2 = z[:bs], z[bs:]
            loss = nt_xent(z1, z2, tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            cnt += 1
            with torch.no_grad():
                pos_sim += F.cosine_similarity(z1.float(), z2.float()).mean().item()
        rec = {"epoch": ep, "loss": tot / cnt, "positive_cosine": pos_sim / cnt, "lr": sched.get_last_lr()[0],
               "epoch_seconds": time.perf_counter() - t0}
        if monitor is not None and (ep % cfg.get("monitor_every", 10) == 0 or ep == 1):
            rec["knn_monitor_macro_f1"] = knn_monitor(model.encoder, *monitor, device)
        hist.append(rec)
        if log:
            log.info(f"SimCLR ep {ep:3d} | NT-Xent {rec['loss']:.4f} | pos-cos {rec['positive_cosine']:.3f} | "
                     f"{rec['epoch_seconds']:.1f}s" + (f" | kNN-monitor F1 {rec['knn_monitor_macro_f1']:.4f}"
                                                        if "knn_monitor_macro_f1" in rec else ""))
        if ckpt_path is not None:
            torch.save({"model_state_dict": model.state_dict(), "encoder_state_dict": model.encoder.state_dict(),
                        "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "epoch": ep, "cfg": cfg, "history": hist}, ckpt_path)
    return {"history": hist, "train_seconds": time.perf_counter() - t_start}


def train_linear_probe(ftr, ytr, fva, yva, n_classes, device, class_names, epochs: int = 60, lr: float = 1e-3,
                       wd: float = 1e-4, cw: str = "sqrt", seed: int = 0):
    """Multinomial logistic regression on frozen (standardised) features; epoch chosen on val macro-F1."""
    from evaluate import classification_metrics
    from train import class_weight_vector
    torch.manual_seed(seed)
    mu, sd = ftr.mean(0, keepdims=True), ftr.std(0, keepdims=True) + 1e-6
    Xtr = torch.tensor((ftr - mu) / sd, device=device)
    Xva = torch.tensor((fva - mu) / sd, device=device)
    Ytr = torch.tensor(ytr, device=device)
    lin = torch.nn.Linear(Xtr.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    w = class_weight_vector(ytr, n_classes, cw).to(device)
    best = (-1, None, -1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(Ytr), generator=g).to(device)
        for i in range(0, len(perm), 1024):
            idx = perm[i:i + 1024]
            loss = F.cross_entropy(lin(Xtr[idx]), Ytr[idx], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            m = classification_metrics(yva, lin(Xva).argmax(1).cpu().numpy(), class_names)
        if m["macro_f1"] > best[0]:
            best = (m["macro_f1"], {k: v.clone() for k, v in lin.state_dict().items()}, ep + 1)
    lin.load_state_dict(best[1])
    return lin, (mu, sd), {"best_epoch": best[2], "best_val_macro_f1": best[0]}
