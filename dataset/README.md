# Dataset: WM-811K

**Source:** Kaggle, https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map (file `LSWMD.pkl`).
The data were originally published with M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer map failure
pattern recognition and similarity ranking for large-scale data sets," IEEE Trans. Semicond. Manuf.,
vol. 28, no. 1, 2015. Please cite that paper if you use the data.

- 811,457 wafer maps from 46,293 lots, 632 different map sizes
- 172,950 labelled maps (21.3%) in 9 classes: none (Normal), Center, Donut, Edge-Loc, Edge-Ring,
  Loc, Near-full, Random, Scratch; the remaining 638,507 maps are unlabelled
- each map is a 2-D array per wafer: 0 = no die, 1 = passing die, 2 = failing die

## `raw_parts/`: the original download

GitHub does not accept single files this large, so the Kaggle archive `wm811k-wafer-map.zip`
(156,686,283 bytes) is stored as 7 parts of at most 24 MB. To get the original file back:

```
python raw_parts/join_parts.py                               # rebuilds wm811k-wafer-map.zip and checks it
python raw_parts/join_parts.py --extract ../code/data/raw    # also extracts LSWMD.pkl for the code
```

or on Windows `powershell -ExecutionPolicy Bypass -File raw_parts\join_parts.ps1`, or on Linux/macOS
`cat wm811k-wafer-map.zip.0* > wm811k-wafer-map.zip`.

SHA-256 of the archive: `0e4bd4316a110a04...` and of the extracted `LSWMD.pkl`: `1d04fccb3dd3176b...`
(full values and per-part hashes in `raw_parts/checksums.json`).

Note: the pickle was written with a very old pandas version and pickles can execute code when loaded,
so `code/scripts/01_convert_dataset.py` reads it with a restricted unpickler and converts it once into
plain NumPy arrays. It does not need an old pandas installation.

## `splits/`: the split used in every experiment

| File | Content |
|---|---|
| `labelled_split.csv` | one row per labelled wafer after de-duplication (169,684 rows): wafer id, lot, lot component, failure type, original train/test flag, split (train/val/test), map size, number of dies, failure ratio, map hash |
| `closed_{train,val,test}_idx.npy` | row indices of the 9-class (closed-set) split |
| `open_{train,val,test}_known_idx.npy`, `open_{...}_unknown_idx.npy` | the same split separated into the 7 known classes and the 2 held-out classes (Donut, Scratch) |
| `ssl_pool_wafer_ids.npy` | ids of the 150,000 unlabelled wafers used for SimCLR pre-training |
| `conventional_train_subset_rows_cap20000.npy` | training rows used for the conventional models (Normal capped at 20,000) |
| `split_summary.json` | class counts per split, de-duplication counts and leakage checks |

How the split was made (details in Section II-C of the report):
1. 28 labelled wafers whose identical maps carry different labels were removed, and of identical maps
   with the same label only one copy was kept (3,238 removed).
2. Lots that share an identical map (with at least 10 failing dies) were merged into lot components.
3. Whole components were assigned to train/val/test (60/20/20) with a stratified group split; out of
   30 seeds the one with the closest class proportions was used (seed 2).
4. Check: no lot, component or identical map is shared between the three parts.

The original `trianTestLabel` split of the dataset was not used because 3,158 of its test wafers have
an identical map in its training part.

## `processed_info/`

`conversion_summary.json` (what was found in the pickle) and `feature_names.json` (names of the 90
handcrafted features). The large processed arrays (64×64 tensors, features, about 4.4 GB) are not
uploaded; `code/scripts/01_convert_dataset.py` and `02_preprocess.py` recreate them from `LSWMD.pkl`
in a few minutes.
