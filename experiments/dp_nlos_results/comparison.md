# Results: CNN on the paper's NLOS data

Paper: Strohmayer & Kampel, ICVS 2023. Data: Zenodo record 8021099 (DP_NLOS).
Paper split = the dataset's own train/test label files (test = 38 images).

## Comparison 1 – same as the paper: 6 classes (nobody + room 1–5)

| Method | Evaluation | Runs | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| CNN (paper, Table 2) | paper split | 10 | 98.14 ± 1.6 | 97.72 ± 2.2 | 97.93 ± 1.9 | 97.89 ± 2.0 |
| CNN (our reproduction) | paper split | 10 | 96.05 ± 2.7 | 95.36 ± 3.7 | 95.17 ± 3.8 | 95.79 ± 3.2 |

**Cross-scenario (trained on NLOS, tested on the LOS hallway data):**

| Method | Runs | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| CNN (paper, Table 2) | 10 | 15.71 ± 9.6 | 21.67 ± 4.5 | 17.29 ± 7.7 | 23.59 ± 5.6 |
| CNN (our reproduction) | 10 | 9.41 ± 8.2 | 18.17 ± 4.1 | 9.91 ± 4.5 | 22.82 ± 4.9 |

CNN best validation epoch: 20 ± 7  (paper reports peak validation at epoch 118 for NLOS)

CNN confusion matrix on the NLOS test set, summed over runs (rows = true, cols = predicted): `[[55, 0, 0, 5, 0, 0], [0, 46, 1, 0, 0, 3], [0, 1, 49, 0, 0, 0], [1, 0, 3, 56, 0, 0], [0, 0, 0, 0, 90, 0], [0, 2, 0, 0, 0, 68]]`

Sources: CNN ['results\\cnn\\DP_NLOS_multi_20261116-204002', 'results\\cnn\\DP_NLOS_multi_20261119-191235']

## Comparison 2 – our task: 2 classes (nobody / somebody)

| Method | Evaluation | Runs | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| CNN (our reproduction) | paper split | 10 | 95.56 ± 3.3 | 98.23 ± 2.3 | 96.68 ± 2.2 | 98.16 ± 1.2 |

CNN best validation epoch: 9 ± 4  (paper reports peak validation at epoch 118 for NLOS)

CNN confusion matrix on the NLOS test set, summed over runs (rows = true, cols = predicted): `[[59, 1], [6, 314]]`

Sources: CNN ['results\\cnn\\DP_NLOS_binary_20261118-232257', 'results\\cnn\\DP_NLOS_binary_20261119-170217']
