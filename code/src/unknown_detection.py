"""Unknown-defect (open-set / out-of-distribution) scoring functions.

Every score follows the convention *higher = more likely to be an unknown defect pattern*.

Output-space scores (from logits f(x) in R^K, softmax p = softmax(f)):
    MSP        s = 1 - max_k p_k                                    (Hendrycks & Gimpel, 2017)
    Entropy    s = -sum_k p_k log p_k
    Energy     s = -T log sum_k exp(f_k / T),  T = 1                (Liu et al., 2020)
    Max-logit  s = -max_k f_k                                       (Hendrycks et al., 2022)
Feature-space scores (penultimate features h(x)):
    Mahalanobis s = min_c (h - mu_c)^T Sigma^-1 (h - mu_c), class means + shared (Ledoit-Wolf)
                covariance estimated on known training wafers     (Lee et al., 2018)
    kNN         s = || h/||h|| - h_(k)/||h_(k)|| ||, distance to the k-th nearest known training
                wafer in the L2-normalised feature space, k = 10 (fixed a priori) (Sun et al., 2022)
Reconstruction score (autoencoder trained on known wafers only):
    AE error    s = (1/|x|) ||x - D(E(x))||^2
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.special import logsumexp, softmax


def msp(logits):
    return 1.0 - softmax(logits, axis=1).max(axis=1)


def entropy(logits):
    p = softmax(logits, axis=1)
    return -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=1)


def energy(logits, T: float = 1.0):
    return -T * logsumexp(logits / T, axis=1)


def max_logit(logits):
    return -logits.max(axis=1)


OUTPUT_SCORES = {"MSP": msp, "Entropy": entropy, "Energy": energy, "Max-logit": max_logit}


class MahalanobisDetector:
    def fit(self, feats: np.ndarray, y: np.ndarray):
        from sklearn.covariance import LedoitWolf
        feats = feats.astype(np.float64)
        self.classes = np.unique(y)
        self.mu = np.stack([feats[y == c].mean(0) for c in self.classes])
        centred = np.concatenate([feats[y == c] - self.mu[i] for i, c in enumerate(self.classes)])
        self.P = LedoitWolf().fit(centred).precision_
        return self

    def score(self, feats: np.ndarray, batch: int = 8192) -> np.ndarray:
        feats = feats.astype(np.float64)
        out = []
        for i in range(0, len(feats), batch):
            f = feats[i:i + batch]
            d = np.stack([np.einsum("ij,jk,ik->i", f - m, self.P, f - m) for m in self.mu], 1)
            out.append(d.min(1))
        return np.concatenate(out)


class KNNDetector:
    def __init__(self, k: int = 10, device=None):
        self.k = k
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, feats: np.ndarray):
        f = torch.tensor(feats, dtype=torch.float32, device=self.device)
        self.ref = torch.nn.functional.normalize(f, dim=1)
        return self

    @torch.no_grad()
    def score(self, feats: np.ndarray, batch: int = 4096, exclude_self: bool = False) -> np.ndarray:
        out = []
        k = self.k + (1 if exclude_self else 0)
        for i in range(0, len(feats), batch):
            q = torch.nn.functional.normalize(torch.tensor(feats[i:i + batch], dtype=torch.float32,
                                                           device=self.device), dim=1)
            sim = q @ self.ref.t()
            kth = sim.topk(k, dim=1).values[:, -1]
            out.append(torch.sqrt(torch.clamp(2 - 2 * kth, min=0)).cpu())
        return torch.cat(out).numpy()
