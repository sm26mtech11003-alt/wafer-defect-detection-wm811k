# Trained models

| File | Model |
|---|---|
| `cnn_closed9_s0.pt` | CNN, 9 classes (seed 0, final recipe, epoch with the best validation macro-F1) |
| `cnn_open7_s0.pt` | CNN trained on the 7 known classes only (open-set protocol); its logits and features are used by the unknown-defect scores |
| `cnn_open7_s0_simclr_ft.pt` | the same CNN but initialised from the SimCLR encoder and then fine-tuned |
| `simclr_encoder.pt` | SimCLR encoder after 50 epochs of pre-training on 150,000 unlabelled wafers (no labels used) |
| `cae_known_open7_s0.pt` | convolutional autoencoder trained on the known classes (reconstruction-error score) |
| `conventional/closed9_<model>.joblib`, `conventional/open7_<model>.joblib` | the conventional models (rf, hgb, svm, knn, mlp, dt, lr) with their scaler / PCA, input chosen on validation; the `.json` next to each file has its hyperparameters |

Loading the CNN (run from inside `code/`):

```python
import sys, torch
sys.path.insert(0, "src")
from models import WaferCNN
from utils import CLASSES_ALL
ck = torch.load("../results/models/cnn_closed9_s0.pt", map_location="cpu", weights_only=False)
net = WaferCNN(len(CLASSES_ALL))
net.load_state_dict(ck["state_dict"])
net.eval()
# input: uint8 tensor (N, 2, 64, 64) from data/processed/labelled_64.npy, divided by 255
```

Loading a conventional model: `joblib.load("conventional/open7_rf.joblib")` returns a dict with
`model`, `rep` (input type), `scaler`, `pca` and `classes`. The open-set random forest
(`open7_rf.joblib`) is the model behind the best unknown-detection result (AUROC 0.944).
