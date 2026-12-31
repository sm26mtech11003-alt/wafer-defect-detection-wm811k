"""Create and execute the five project notebooks (they load saved artefacts; nothing is retrained).

    python scripts/12_make_notebooks.py
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
pd.set_option('display.width', 160); pd.set_option('display.max_columns', 30)
def show(fig, width=900):
    display(Image(filename=str(ROOT / 'figures' / f'{fig}.png'), width=width))
def J(p):
    return json.loads((ROOT / p).read_text(encoding='utf-8'))"""

BOOKS = {
    "01_data_exploration": [
        ("md", "# 01 - Data exploration (WM-811K)\nLoads the converted metadata (`data/processed/metadata.csv.gz`, produced "
               "safely from `LSWMD.pkl` by `scripts/01_convert_dataset.py`) and the outputs of `scripts/03_eda.py`."),
        ("code", SETUP),
        ("code", "from data_loader import load_metadata\nmeta = load_metadata()\nprint(meta.shape)\n"
                 "meta[['wafer_id','lotName','waferIndex','dieSize','height','width','n_dies','n_fail','fail_ratio','failureType','trianTestLabel']].head()"),
        ("code", "print('labelled:', int(meta.labelled.sum()), ' unlabelled:', int((~meta.labelled).sum()))\n"
                 "meta['failureType'].value_counts(dropna=False)"),
        ("code", "E = J('results/eda/eda_summary.json')\n{k: E[k] for k in ['n_wafers','n_labelled','n_lots','n_distinct_dims','height_range','width_range','dieSize_equals_n_dies_pct','duplicates','original_split','waferIndex_vs_defective_chi2']}"),
        ("code", "pd.read_csv(ROOT/'results/eda/eda_class_counts.csv')"),
        ("code", "for f in ['eda_class_distribution','eda_examples_per_class','eda_dimensions','eda_fail_ratio','eda_mean_failure_maps','eda_radial_profiles','eda_defect_rate_by_slot']:\n    show(f)"),
        ("md", "**Observations.** 21.3 % of the wafers are labelled; 'none' dominates (989:1 vs Near-full). 632 map sizes "
               "require a size-independent representation. 18.2 % of all wafers belong to exact-duplicate groups, and the "
               "original train/test split has 3,158 test wafers with identical maps in training, so a new leakage-controlled "
               "split is used."),
    ],
    "02_preprocessing": [
        ("md", "# 02 - Preprocessing\nArea-resampled 2-channel 64x64 representation, handcrafted features, leakage-safe "
               "split and augmentation (`src/preprocessing.py`, `src/augmentation.py`, `scripts/02_preprocess.py`)."),
        ("code", SETUP),
        ("code", "from data_loader import RawWaferStore\nfrom preprocessing import wafer_to_channels, handcrafted_features, feature_names\n"
                 "store = RawWaferStore()\nsp = pd.read_csv(ROOT/'data/splits/labelled_split.csv')\n"
                 "wid = int(sp[sp.failureType=='Donut'].wafer_id.iloc[0]); wm = store.get(wid)\n"
                 "x = wafer_to_channels(wm)\nprint('raw', wm.shape, '-> tensor', x.shape, 'coverage range', x.min(), x.max())\n"
                 "print('failing dies raw:', int((wm==2).sum()), ' sum of fail coverage * (H*W/64^2):', round(float(x[1].sum()*wm.size/64**2),2))"),
        ("code", "f = handcrafted_features(wm)\npd.Series(f, index=feature_names()).head(30)"),
        ("code", "S = J('data/splits/split_summary.json')\n{k: S[k] for k in ['dedupe','split','leakage_checks','ssl_pool','n_labelled_after_dedupe']}"),
        ("code", "pd.read_csv(ROOT/'results/eda/split_class_counts.csv', index_col=0)"),
        ("code", "for f in ['preproc_representation','preproc_split_distribution','preproc_augmentation_examples']:\n    show(f)"),
    ],
    "03_baseline_models": [
        ("md", "# 03 - Conventional machine learning\nKNN, SVM, Decision Tree, Random Forest, Gradient Boosting, Logistic "
               "Regression and MLP on handcrafted / PCA / pixel inputs (`scripts/04_conventional_ml.py`)."),
        ("code", SETUP),
        ("code", "pd.read_csv(ROOT/'results/conventional_closed9_summary.csv').round(4)"),
        ("code", "pd.read_csv(ROOT/'results/conventional_open7_summary.csv').round(4)"),
        ("code", "pd.read_csv(ROOT/'results/unknown_detection_results/conventional_feature_space_osr.csv').round(4)"),
        ("code", "import joblib\nfrom sklearn.metrics import f1_score\n"
                 "bundle = joblib.load(ROOT/'models/final_models/conventional/closed9_hgb.joblib')\n"
                 "F = np.load(ROOT/'data/processed/features_handcrafted.npy', mmap_mode='r')\n"
                 "sp = pd.read_csv(ROOT/'data/splits/labelled_split.csv'); te = sp[sp.split=='test']\n"
                 "X = bundle['scaler'].transform(np.asarray(F[te.row.values])) if bundle['rep']=='hc' else None\n"
                 "y = te.failureType.map({c:i for i,c in enumerate(bundle['classes'])}).values\n"
                 "pred = bundle['model'].predict(X)\nprint('reloaded model:', type(bundle['model']).__name__, bundle['rep'], ' test macro-F1 =', round(f1_score(y, pred, average='macro'),4))"),
        ("code", "for f in ['results_model_comparison_closed9','results_representation_comparison','results_per_class_f1_closed9','results_confusion_closed9','results_efficiency']:\n    show(f)"),
    ],
    "04_deep_learning": [
        ("md", "# 04 - Deep learning\nMLP, CNN and convolutional autoencoders (`src/models.py`, `src/train.py`, "
               "`scripts/05_train_deep.py`, `scripts/06_autoencoder.py`). Hyper-parameters were selected on the validation "
               "set (`results/cnn_tuning_validation.csv`)."),
        ("code", SETUP),
        ("code", "pd.read_csv(ROOT/'results/cnn_tuning_validation.csv').round(4)"),
        ("code", "rows=[]\nfor f in sorted((ROOT/'experiments/metrics').glob('*.json')):\n    if f.stem.startswith(('cnn_','mlp_')) and 'tune' not in f.stem:\n"
                 "        m=J(f.relative_to(ROOT)); rows.append({'run':f.stem,'val_macro_f1':m['val']['macro_f1'],'test_macro_f1':m['test']['macro_f1'],'test_acc':m['test']['accuracy'],'best_epoch':m['best_epoch'],'train_s':m['train_seconds']})\n"
                 "pd.DataFrame(rows).round(4)"),
        ("code", "import torch\nfrom models import WaferCNN\nfrom train import predict\nfrom utils import KNOWN_CLASSES\n"
                 "ck = torch.load(ROOT/'models/checkpoints/cnn_open7_s0.pt', map_location='cpu', weights_only=False)\n"
                 "net = WaferCNN(len(KNOWN_CLASSES)); net.load_state_dict(ck['state_dict'])\n"
                 "d = np.load(ROOT/'experiments/results/cnn_open7_s0_outputs.npz')\n"
                 "X = np.load(ROOT/'data/processed/labelled_64.npy', mmap_mode='r')\nrows = d['test_rows'][:512]\n"
                 "L = predict(net, np.ascontiguousarray(X[rows]), torch.device('cpu'), batch_size=256, features=False)\n"
                 "S = d['test_logits'][:512]\nagree = (L.argmax(1) == S.argmax(1)).mean(); diff = np.abs(L - S)\n"
                 "print(f'prediction agreement with the saved outputs: {agree:.4f}')\n"
                 "print(f'|logit difference|: mean {diff.mean():.4f}, 99th percentile {np.percentile(diff, 99):.3f} '\n"
                 "      '(saved logits: bfloat16 on GPU; recomputed: float32 on CPU)')"),
        ("code", "for f in ['results_training_curves','results_training_curves_ae_ssl','ae_reconstructions','error_analysis_closed9_cnn']:\n    show(f)"),
    ],
    "05_unknown_detection": [
        ("md", "# 05 - Unknown-defect detection and self-supervised learning\nOpen-set protocol: known = 7 classes, "
               "unknown = Donut + Scratch (never used for training, model selection or thresholds). Thresholds = 95th "
               "percentile of known VALIDATION scores (`scripts/08_unknown_detection.py`)."),
        ("code", SETUP),
        ("code", "S = pd.read_csv(ROOT/'results/unknown_detection_results/osr_summary.csv')\n"
                 "S[['system','method','auroc_mean','auroc_std','fpr95_mean','unknown_f1_mean','known_false_rejection_mean','open_set_macro_f1_mean','n_seeds']].round(4)"),
        ("code", "from unknown_detection import msp, energy\nd = np.load(ROOT/'experiments/results/cnn_open7_s0_outputs.npz')\n"
                 "t = np.quantile(msp(d['val_logits']), 0.95)\nprint('MSP threshold from known validation data:', round(float(t),4))\n"
                 "print('unknown test wafers flagged:', float(np.mean(msp(d['test_unk_logits'])>t)).__round__(4), ' known test wafers flagged:', float(np.mean(msp(d['test_logits'])>t)).__round__(4))"),
        ("code", "for f in ['osr_auroc_heatmap','osr_roc_pr_curves','osr_score_distributions','osr_unknown_assignment','osr_tsne_features','ssl_vs_supervised_osr','ssl_label_efficiency','error_analysis_open_set']:\n"
                 "    p = ROOT/'figures'/f'{f}.png'\n    if p.exists(): show(f)"),
    ],
}


def main():
    wanted = sys.argv[1:] or list(BOOKS)
    for name, cells in BOOKS.items():
        if name not in wanted:
            continue
        nb = new_notebook(cells=[new_markdown_cell(c) if k == "md" else new_code_cell(c) for k, c in cells])
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB)}})
        client.execute()
        nbformat.write(nb, NB / f"{name}.ipynb")
        print("executed", name)


if __name__ == "__main__":
    main()
