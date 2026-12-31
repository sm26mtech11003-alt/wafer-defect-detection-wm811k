# Code

```
code/
├── src/         reusable modules
├── scripts/     the pipeline, numbered in the order it was run
├── notebooks/   five executed notebooks that load the saved outputs (no retraining)
└── requirements.txt
```

## `src/`

| Module | What it does |
|---|---|
| `utils.py` | paths, class lists (known / unknown classes), seeding, logging |
| `data_loader.py` | restricted unpickler for `LSWMD.pkl` and a memory-mapped store of the raw maps |
| `preprocessing.py` | de-duplication, lot components, stratified group split, 64×64 area resampling, the 90 handcrafted features |
| `augmentation.py` | label-preserving augmentation (rotation, flips) and the SimCLR augmentations, done on the GPU |
| `models.py` | conventional model grids, CNN, deep MLP, convolutional autoencoder, SimCLR encoder and projection head |
| `train.py` | training loops (AdamW, warm-up + cosine schedule, EMA, mixed precision, early stopping) |
| `self_supervised.py` | SimCLR pre-training (NT-Xent loss) and the linear probe |
| `unknown_detection.py` | unknown scores: MSP, entropy, energy, max-logit, Mahalanobis, kNN distance |
| `evaluate.py` | macro-F1 and per-class metrics; AUROC, AUPR, FPR95, threshold from known validation data |
| `visualization.py` | plotting helpers |

## Running everything

Create the environment (`pip install -r requirements.txt`, see the comments in the file for PyTorch), put
`LSWMD.pkl` into `code/data/raw/` (see `../dataset/README.md`) and run from inside `code/`:

| Step | Command | Output |
|---|---|---|
| 1. convert the pickle safely | `python scripts/01_convert_dataset.py --pkl data/raw/LSWMD.pkl` | `data/processed/` metadata and raw map archive |
| 2. split, tensors, features | `python scripts/02_preprocess.py` | `data/splits/`, 64×64 tensors, 90 features, SSL pool |
| 3. EDA | `python scripts/03_eda.py` | `figures/eda_*.png`, `results/eda/` |
| 4. conventional ML | `python scripts/04_conventional_ml.py --protocol closed9` and `--protocol open7` | `results/conventional_*_summary.csv`, models |
| 5. CNN tuning (validation only) | e.g. config e: `python scripts/05_train_deep.py --model cnn --protocol open7 --seed 0 --cw none --none-frac 0.35 --ema 0.998 --epochs 30 --patience 10 --tag-suffix tune_e` (settings of configs a to f are in `results/tables/cnn_tuning_validation.csv`), then `python scripts/select_config.py` | `results/cnn_tuning_validation.csv`, `experiments/configurations/final_supervised_config.json` |
| 6. all deep runs | `python scripts/run_queue.py --stages cnn_open,ae,ssl,ssl_ft,supervised,label_eff,ablation` | CNN/MLP (3 seeds, both protocols), autoencoders, SimCLR, fine-tuning, label-efficiency runs |
| 7. unknown detection | `python scripts/08_unknown_detection.py` and `python scripts/16_shortcut_probe.py` | `results/unknown_detection_results/` |
| 8. leave-one-class-out (conventional) | `python scripts/14_loco_conventional.py` | `results/unknown_detection_results/loco_conventional.csv` |
| 9. tables and figures | `python scripts/09_compare_and_figures.py`, `python scripts/10_diagrams.py`, `python scripts/11_augmentation_figure.py` | `results/*.csv`, `figures/` |
| 10. summary | `python scripts/15_final_summary.py` | `results/final_summary.md` |
| 11. report figures and tables | `python scripts/17_report_figures.py`, `python scripts/18_report_tables.py --out ../report/latex/tables` | `figures/report/`, LaTeX tables |
| 12. notebooks | `python scripts/12_make_notebooks.py` | executed `notebooks/*.ipynb` |

Every training script skips a run whose metrics file already exists (`--force` retrains), and
`run_queue.py` can be restarted after an interruption. The generated folders (`data/`, `experiments/`,
`models/`, `results/`, `figures/`) are created inside `code/`; the results I obtained are already in
`../results/`.

Approximate run times on my laptop (i7-12700H, RTX 3050 Ti with 4 GB): conversion and preprocessing a
few minutes, the conventional grid searches about one hour per protocol on the CPU, one CNN run about
7 minutes, SimCLR pre-training about 55 minutes; all deep-learning runs together about 4.5 hours of GPU time.

## Notes

- The unknown classes (Donut, Scratch) are removed from the training data of every open-set model and
  are never used for model selection or thresholds. The threshold is the 95th percentile of the score
  on the known validation wafers (`evaluate.threshold_from_known_val`).
- Seeds: split seed 2 (chosen only on class balance), global seed 42, training seeds 0, 1, 2.
- Hyperparameters of every run are saved in `experiments/configurations/` (copies in `../results/experiments/`).
