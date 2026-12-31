# Results

All numbers are on the lot-grouped test split unless the file name says `val`. Deep models were run with
three seeds (0, 1, 2); conventional models once (seed 42).

| Folder / file | Contents |
|---|---|
| `tables/final_summary.md` | short summary of all main numbers (closed-set, unknown detection, SimCLR) |
| `tables/performance_comparison.csv` | 9-class results of every model: validation and test macro-F1, accuracy, weighted F1, balanced accuracy, training time, inference time, model size |
| `tables/per_class_f1_closed9.csv` | per-class test F1 of every model (9 classes) |
| `tables/conventional_closed9_summary.csv`, `tables/conventional_open7_summary.csv` | every conventional model with every input (handcrafted features, PCA, pixels) and its best hyperparameters |
| `tables/cnn_tuning_validation.csv` | the six CNN configurations compared on the validation set (config e was selected) |
| `tables/known_class_comparison_open7.csv` | 7-known-class results (open-set protocol), including SimCLR fine-tuned and frozen encoders |
| `tables/label_efficiency.csv` | runs with 1%, 5%, 20% and 100% of the labels, random vs SimCLR initialisation |
| `unknown_detection/osr_summary.csv` | every model × unknown score: AUROC, AUPR, FPR95, recall / precision / F1 at the threshold, false-rejection rate, per-class (Donut, Scratch) AUROC and detection rate, mean and std over seeds |
| `unknown_detection/osr_per_run.csv` | the same for every single run (seed) |
| `unknown_detection/known_false_rejection_by_class.csv` | which known classes are wrongly flagged at the threshold |
| `unknown_detection/unknown_assigned_known_class.csv` | which known class the unknown wafers are assigned to |
| `unknown_detection/ssl_vs_supervised_paired_bootstrap.csv` | paired bootstrap of SimCLR vs random initialisation (AUROC difference with 95% CI) |
| `unknown_detection/loco_conventional.csv` | leave-one-class-out run with the conventional pipeline (each class treated as unknown in turn) |
| `unknown_detection/conventional_feature_space_osr.csv` | kNN, Mahalanobis and Isolation Forest detectors on the handcrafted / PCA features |
| `unknown_detection/representation_nuisance_probe.csv` | ridge-regression probe: how well frozen features predict failure ratio and die count |
| `classification_reports/` | scikit-learn classification report (per-class precision, recall, F1) of every run |
| `confusion_matrices/` | confusion matrix (CSV) of every run |
| `eda/` | class counts, failure ratios, radial profiles, map sizes, split counts, dataset summary |
| `figures/` | all figures (EDA, preprocessing, method diagrams, results, error analysis, t-SNE, ROC/PR curves) |
| `figures/report_and_slide_figures/` | the figures used in the final report (PDF) and slides (PNG) |
| `experiments/configurations/` | hyperparameters and environment of every run |
| `experiments/logs/` | training logs and per-epoch history (CSV) of every run |
| `experiments/metrics/` | full metrics (JSON) of every run, validation and test |
| `experiments/conventional_*_grid.csv` | every grid-search configuration of the conventional models |
| `scores/osr_scores_<run>.npz` | unknown scores of every detector for every open-set run (keys like `MSP|test`, `kNN (k=10)|test_unk`) |
| `scores/conventional/` | predictions and confidence scores of the conventional models |
| `predictions/<run>_predictions.npz` | logits (or reconstruction errors for the autoencoders), row ids and labels for the validation and test wafers of every deep run; row ids refer to `dataset/splits/labelled_split.csv` |
| `models/` | trained final models (see `models/README.md`) |

Example, recomputing the CNN test macro-F1 of seed 0:

```python
import numpy as np
from sklearn.metrics import f1_score
d = np.load("results/predictions/cnn_closed9_s0_predictions.npz")
print(f1_score(d["test_y"], d["test_logits"].argmax(1), average="macro"))   # 0.8886
```
