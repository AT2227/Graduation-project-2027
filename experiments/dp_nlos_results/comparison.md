# Results: classical ML vs. deep learning (CNN) on the paper's NLOS data

Paper: Strohmayer & Kampel, ICVS 2023. Data: Zenodo record 8021099 (DP_NLOS).
Paper split = the dataset's own train/test label files (test = 38 images).

## Comparison 1 – same as the paper: 6 classes (nobody + room 1–5)

| Method | Evaluation | Runs | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| CNN (paper, Table 2) | paper split | 10 | 98.14 ± 1.6 | 97.72 ± 2.2 | 97.93 ± 1.9 | 97.89 ± 2.0 |
| CNN (our reproduction) | paper split | 10 | 96.05 ± 2.7 | 95.36 ± 3.7 | 95.17 ± 3.8 | 95.79 ± 3.2 |
| LogReg | paper split | 10 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 |
| SVM | paper split | 10 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 |
| RandomForest | paper split | 10 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 |
| LogReg | random 5-fold CV ×10 | 50 folds | 99.82 ± 0.4 | 99.82 ± 0.5 | 99.81 ± 0.5 | 99.82 ± 0.5 |
| SVM | random 5-fold CV ×10 | 50 folds | 99.88 ± 0.5 | 99.85 ± 0.7 | 99.85 ± 0.6 | 99.84 ± 0.7 |
| RandomForest | random 5-fold CV ×10 | 50 folds | 99.22 ± 1.1 | 99.17 ± 1.1 | 99.16 ± 1.2 | 99.17 ± 1.2 |
| LogReg | time-blocked 5-fold | 1 | 99.73 | 99.74 | 99.73 | 99.74 |
| SVM | time-blocked 5-fold | 1 | 99.77 | 99.74 | 99.75 | 99.74 |
| RandomForest | time-blocked 5-fold | 1 | 99.21 | 99.23 | 99.22 | 99.22 |

**Cross-scenario (trained on NLOS, tested on the LOS hallway data):**

| Method | Runs | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| CNN (paper, Table 2) | 10 | 15.71 ± 9.6 | 21.67 ± 4.5 | 17.29 ± 7.7 | 23.59 ± 5.6 |
| CNN (our reproduction) | 10 | 9.41 ± 8.2 | 18.17 ± 4.1 | 9.91 ± 4.5 | 22.82 ± 4.9 |

CNN best validation epoch: 20 ± 7  (paper reports peak validation at epoch 118 for NLOS)

CNN confusion matrix on the NLOS test set, summed over runs (rows = true, cols = predicted): `[[55, 0, 0, 5, 0, 0], [0, 46, 1, 0, 0, 3], [0, 1, 49, 0, 0, 0], [1, 0, 3, 56, 0, 0], [0, 0, 0, 0, 90, 0], [0, 2, 0, 0, 0, 68]]`

Sources: CNN ['results\\cnn\\DP_NLOS_multi_20261116-204002', 'results\\cnn\\DP_NLOS_multi_20261119-191235']; classical results\classical\DP_NLOS_multi_20261118-231415

## Comparison 2 – our task: 2 classes (nobody / somebody)

| Method | Evaluation | Runs | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| CNN (our reproduction) | paper split | 10 | 95.56 ± 3.3 | 98.23 ± 2.3 | 96.68 ± 2.2 | 98.16 ± 1.2 |
| Threshold rule | paper split | 10 | 87.50 ± 0.0 | 96.88 ± 0.0 | 91.24 ± 0.0 | 94.74 ± 0.0 |
| LogReg | paper split | 10 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 |
| SVM | paper split | 10 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 |
| RandomForest | paper split | 10 | 92.86 ± 0.0 | 98.44 ± 0.0 | 95.36 ± 0.0 | 97.37 ± 0.0 |
| Threshold rule | random 5-fold CV ×10 | 50 folds | 97.94 ± 2.5 | 99.29 ± 1.7 | 98.56 ± 1.9 | 99.12 ± 1.2 |
| LogReg | random 5-fold CV ×10 | 50 folds | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 |
| SVM | random 5-fold CV ×10 | 50 folds | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 | 100.00 ± 0.0 |
| RandomForest | random 5-fold CV ×10 | 50 folds | 99.64 ± 0.8 | 99.24 ± 1.4 | 99.42 ± 1.0 | 99.66 ± 0.6 |
| Threshold rule | time-blocked 5-fold | 1 | 97.95 | 99.52 | 98.71 | 99.22 |
| LogReg | time-blocked 5-fold | 1 | 100.00 | 100.00 | 100.00 | 100.00 |
| SVM | time-blocked 5-fold | 1 | 100.00 | 100.00 | 100.00 | 100.00 |
| RandomForest | time-blocked 5-fold | 1 | 99.13 | 99.13 | 99.13 | 99.48 |

CNN best validation epoch: 9 ± 4  (paper reports peak validation at epoch 118 for NLOS)

CNN confusion matrix on the NLOS test set, summed over runs (rows = true, cols = predicted): `[[59, 1], [6, 314]]`

Sources: CNN ['results\\cnn\\DP_NLOS_binary_20261118-232257', 'results\\cnn\\DP_NLOS_binary_20261119-170217']; classical results\classical\DP_NLOS_binary_20261118-231233
