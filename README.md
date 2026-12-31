# Semiconductor Wafer Defect Detection and Classification Using Machine Learning

Term project, Fundamentals of Machine Learning (FOML), IIT Hyderabad, 2026
Sameer Alam (SM26MTECH11003)

This repository has everything for my term project: the papers I used, the dataset, the code, all
results, the final report and the slides.

The project uses the WM-811K wafer map dataset (811,457 wafer maps from real fab data) and asks three questions:

1. How well can the nine labelled wafer-map patterns be classified, and how do conventional ML models
   (k-NN, SVM, decision tree, random forest, gradient boosting, logistic regression, MLP) compare with a CNN?
2. If two defect types (Donut and Scratch) are completely hidden during training, can the models flag
   them as *unknown* instead of silently giving them a wrong label?
3. Does self-supervised pre-training (SimCLR) on the unlabelled wafers make this unknown-defect
   detection better?

## Folder structure

| Folder | Contents |
|---|---|
| [`literature/`](literature) | Downloaded papers (PDF) and the full reference list of the report |
| [`dataset/`](dataset) | Original WM-811K archive from Kaggle (split into 7 parts because of GitHub's file size limit), the exact train/validation/test split used in all experiments, checksums |
| [`code/`](code) | Python source (`src/`), the scripts in the order they were run (`scripts/`), notebooks, requirements |
| [`results/`](results) | Result tables, figures, classification reports and confusion matrices of every model, unknown-detection results, configs and logs of every run, saved predictions/scores and the trained models |
| [`report/`](report) | Final report (PDF, IEEE conference format, 7 pages) and its LaTeX source |
| [`slides/`](slides) | Presentation (PPTX, 12 slides) and a PDF copy |

## Main results (test split)

Known-pattern classification, 9 classes (macro-F1 is the main metric because 85% of the wafers are Normal):

| Model | Test macro-F1 | Accuracy |
|---|---|---|
| CNN (mean of 3 seeds) | **0.890 ± 0.002** | 0.980 |
| Random forest, handcrafted features | 0.859 | 0.970 |
| Gradient boosting, handcrafted features | 0.853 | 0.962 |
| SVM (RBF), handcrafted features | 0.842 | 0.961 |

Unknown-defect detection (Donut + Scratch never seen in training; threshold set on known validation wafers only):

| Model and score | AUROC | Unknown wafers flagged at 5% false rejection |
|---|---|---|
| Random forest, 1 − max class probability | **0.944** | 63.5% |
| CNN, kNN distance in feature space | 0.885 ± 0.003 | 35.5% |
| CNN, maximum softmax probability | 0.861 ± 0.006 | 35.3% |
| Autoencoder reconstruction error | 0.456 | 7.2% |

SimCLR pre-training on 150,000 unlabelled wafers gave no consistent improvement: after fine-tuning the
known-class macro-F1 is 0.915 for both initialisations, the AUROC changes between −0.022 and +0.009
depending on the score, and there is no gain with only 1% of the labels either.

A detailed summary of all numbers is in [`results/tables/final_summary.md`](results/tables/final_summary.md),
and the discussion is in the report.

## Reproducing the results

1. Install Python 3.14 and the packages in [`code/requirements.txt`](code/requirements.txt)
   (PyTorch with CUDA; everything also runs on CPU, only slower).
2. Rebuild the dataset file and place it in `code/data/raw/`:
   `python dataset/raw_parts/join_parts.py --extract code/data/raw`
   (or download it again from https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map).
3. Run the scripts in `code/scripts/` in numerical order from inside `code/`; the exact commands are in
   [`code/README.md`](code/README.md).

On my laptop (Intel i7-12700H, 16 GB RAM, RTX 3050 Ti with 4 GB) the deep-learning runs took about
4.5 hours of GPU time in total and the conventional grid searches about one hour per protocol on the CPU.
Every script skips work whose results already exist, so an interrupted run can simply be started again.
Seeds are fixed (split seed 2, global seed 42, training seeds 0/1/2).
