"""Model definitions: conventional estimators (scikit-learn) and neural networks (PyTorch)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================================
# Conventional machine-learning models and their hyper-parameter grids
# ======================================================================================
def conventional_grid(name: str, seed: int = 0):
    """Return a list of (config_dict, estimator) for a model family."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    out = []
    if name == "knn":
        for k in (1, 5, 15, 35):
            out.append(({"n_neighbors": k, "weights": "distance"},
                        KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=8)))
    elif name == "svm":
        for C in (1.0, 10.0, 100.0):
            out.append(({"C": C, "gamma": "scale", "kernel": "rbf", "class_weight": "balanced"},
                        SVC(C=C, gamma="scale", kernel="rbf", class_weight="balanced", cache_size=2000,
                            decision_function_shape="ovr", random_state=seed)))
    elif name == "dt":
        for d in (10, 20, None):
            for leaf in (1, 5):
                out.append(({"max_depth": d, "min_samples_leaf": leaf, "class_weight": "balanced"},
                            DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, class_weight="balanced",
                                                   random_state=seed)))
    elif name == "rf":
        for leaf in (1, 3):
            for cw in ("balanced_subsample", None):
                out.append(({"n_estimators": 300, "min_samples_leaf": leaf, "class_weight": cw,
                             "max_features": "sqrt"},
                            RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, class_weight=cw,
                                                   max_features="sqrt", n_jobs=10, random_state=seed)))
    elif name == "hgb":
        for lr in (0.05, 0.1):
            for leaves in (31, 63):
                out.append(({"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": 400,
                             "class_weight": "balanced", "early_stopping": True},
                            HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=400,
                                                           class_weight="balanced", early_stopping=True,
                                                           validation_fraction=0.1, n_iter_no_change=20,
                                                           random_state=seed)))
    elif name == "lr":
        for C in (0.1, 1.0, 10.0):
            out.append(({"C": C, "class_weight": "balanced"},
                        LogisticRegression(C=C, class_weight="balanced", max_iter=3000)))
    elif name == "mlp":
        for alpha in (1e-4, 1e-3):
            out.append(({"hidden_layer_sizes": (256, 128), "alpha": alpha, "early_stopping": True,
                         "sample_weight": "balanced"},
                        MLPClassifier(hidden_layer_sizes=(256, 128), alpha=alpha, learning_rate_init=1e-3,
                                      batch_size=256, max_iter=200, early_stopping=True, n_iter_no_change=10,
                                      validation_fraction=0.1, random_state=seed)))
    else:
        raise ValueError(name)
    return out


CONVENTIONAL_NAMES = {"knn": "K-Nearest Neighbours", "svm": "SVM (RBF)", "dt": "Decision Tree",
                      "rf": "Random Forest", "hgb": "Gradient Boosting (HGB)", "lr": "Logistic Regression",
                      "mlp": "MLP (sklearn)"}


# ======================================================================================
# Neural networks
# ======================================================================================
def conv_bn_relu(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class WaferEncoder(nn.Module):
    """VGG-style convolutional encoder: 4 stages of two 3x3 conv-BN-ReLU layers, 2x2 max-pooling
    between stages (64 -> 32 -> 16 -> 8), global average pooling -> ``out_dim`` features.
    Receptive field of the last layer (~68 px) covers the whole 64 x 64 wafer, so each final
    feature can relate a defect cluster to the wafer centre and edge (needed for Center vs Loc
    vs Edge-Loc), while global pooling makes the descriptor insensitive to rotation of the cluster."""

    def __init__(self, in_ch: int = 2, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, c = [], in_ch
        for i, w in enumerate(widths):
            layers += [conv_bn_relu(c, w), conv_bn_relu(w, w)]
            if i < len(widths) - 1:
                layers.append(nn.MaxPool2d(2))
            c = w
        self.features = nn.Sequential(*layers)
        self.out_dim = widths[-1]

    def forward(self, x):
        return F.adaptive_avg_pool2d(self.features(x), 1).flatten(1)


class WaferCNN(nn.Module):
    def __init__(self, n_classes: int, in_ch: int = 2, widths=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        self.encoder = WaferEncoder(in_ch, widths)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.out_dim, n_classes)

    def forward(self, x, return_features: bool = False):
        f = self.encoder(x)
        logits = self.head(self.dropout(f))
        return (logits, f) if return_features else logits


class WaferMLP(nn.Module):
    """Fully-connected network on the flattened 2 x 32 x 32 map (64x64 input is 2x2 average
    pooled inside the model, so all networks share the same stored representation)."""

    def __init__(self, n_classes: int, in_dim: int = 2 * 32 * 32, hidden=(512, 256), dropout: float = 0.3):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers[:-1])  # last dropout applied before the head only
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d, n_classes)
        self.out_dim = d

    def forward(self, x, return_features: bool = False):
        x = F.avg_pool2d(x, 2).flatten(1)
        f = self.body(x)
        logits = self.head(self.drop(f))
        return (logits, f) if return_features else logits


class ConvAutoencoder(nn.Module):
    """Convolutional autoencoder 2x64x64 -> 128-D code -> 2x64x64 (sigmoid outputs = coverages)."""

    def __init__(self, in_ch: int = 2, latent: int = 128):
        super().__init__()

        def down(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 4, stride=2, padding=1, bias=False), nn.BatchNorm2d(co),
                                 nn.LeakyReLU(0.1, inplace=True))

        def up(ci, co):
            return nn.Sequential(nn.ConvTranspose2d(ci, co, 4, stride=2, padding=1, bias=False), nn.BatchNorm2d(co),
                                 nn.LeakyReLU(0.1, inplace=True))
        self.enc = nn.Sequential(down(in_ch, 32), down(32, 64), down(64, 128), down(128, 128))  # 4x4
        self.fc_enc = nn.Linear(128 * 4 * 4, latent)
        self.fc_dec = nn.Linear(latent, 128 * 4 * 4)
        self.dec = nn.Sequential(up(128, 128), up(128, 64), up(64, 32),
                                 nn.ConvTranspose2d(32, in_ch, 4, stride=2, padding=1))
        self.out_dim = latent

    def encode(self, x):
        return self.fc_enc(self.enc(x).flatten(1))

    def decode_logits(self, z):
        return self.dec(self.fc_dec(z).view(-1, 128, 4, 4))

    def forward(self, x):
        """Returns (reconstruction LOGITS, latent code); reconstruction = sigmoid(logits)."""
        z = self.encode(x)
        return self.decode_logits(z), z


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 256, hidden: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


class SimCLR(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), proj_dim: int = 128):
        super().__init__()
        self.encoder = WaferEncoder(2, widths)
        self.projector = ProjectionHead(self.encoder.out_dim, 512, proj_dim)

    def forward(self, x):
        h = self.encoder(x)
        return h, self.projector(h)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
