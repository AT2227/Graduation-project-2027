# Is the paper's 6-class accuracy right?

Paper: Strohmayer & Kampel, ICVS 2023, Table 2 (p.47): accuracy 97.89 ± 2.0 % on DP_NLOS, 10 runs.
Our runs: 10 (from results\cnn\DP_NLOS_multi_20261116-204002, results\cnn\DP_NLOS_multi_20261119-191235).

## Summary

| Check | Result |
| --- | --- |
| 1 Numbers possible | PASS |
| 2 Our math correct | PASS |
| 3 Reproduced | PASS |
| 4 Test set fair | PASS |
| 5 Cross-test | PASS |

## 1. Are the paper's numbers possible?

- Test set = 38 images → one run can only score k/38, in steps of 2.63 %.
- Mean 97.89 % over 10 runs → 371.98 correct answers out of 380; nearest whole number 372 → mean 97.89 %.
- That means 8 wrong answers in total. Spreading 8 errors over 10 runs gives a std between 1.05 and 4.82 % (or 1.11–5.08 % with the sample formula).
- Paper std = 2.0 % → possible (1 way(s) of spreading the errors give std ≈ 2.0).

**PASS** – the paper's mean and std fit a 38-image test set.

## 2. Are our numbers computed correctly?

- Recomputed accuracy, precision, recall and F1 of all 10 runs from their confusion matrices.
- Largest difference to the stored values: 0.0000 points.

**PASS** – our metric code is correct.

## 3. Our reproduction vs. the paper (6 classes, NLOS test set)

| Metric | Paper (10 runs) | Ours | Difference | p-value (Welch t-test) | Ranges overlap? |
| --- | --- | --- | --- | --- | --- |
| accuracy | 97.89 ± 2.0 | 95.79 ± 3.2 | -2.10 | 0.108 | yes |
| precision | 98.14 ± 1.6 | 96.05 ± 2.7 | -2.09 | 0.066 | yes |
| recall | 97.72 ± 2.2 | 95.36 ± 3.7 | -2.36 | 0.120 | yes |
| f1 | 97.93 ± 1.9 | 95.17 ± 3.8 | -2.76 | 0.069 | yes |

- Our single runs: 100.0, 97.4, 92.1, 94.7, 94.7, 100.0, 94.7, 97.4, 97.4, 89.5 %.
- Wrong answers per run: [0, 1, 3, 2, 2, 0, 2, 1, 1, 4] → 16 of 380 in total; the paper's mean means ≈ 8 of 380.
- The difference is about 0.8 extra wrong image(s) per run.
- Rule used: p ≥ 0.05 or overlapping mean ± std ranges → not a real difference.
- ± shown as in the documentation (population std); the t-test uses the sample std.

**PASS** – our result is not significantly different from the paper: the paper accuracy is reproduced.

## 4. Is the paper's test set too easy?

- Each class is one continuous recording, cut into 4-s images; file numbers follow recording order.
- 36 of 38 test images (95 %) have the image recorded right before or after them in the training set → train and test are very similar clips.
- Fair test: cut each recording into 5 time blocks, train on 4, test on the unseen 5th (classical ML):

| Model | Paper split | Time-blocked |
| --- | --- | --- |
| LogReg | 100.00 % | 99.74 % |
| SVM | 100.00 % | 99.74 % |
| RandomForest | 100.00 % | 99.22 % |

- Accuracy drops by at most 0.78 points on unseen time blocks → the high accuracy is NOT only caused by neighbouring clips.
- Still not testable with this data: a new day or a new session (each class has only one session).

**PASS** – the split is optimistic but the result survives a time-blocked test.

## 5. Cross-test: trained through walls (NLOS), tested in the hallway (LOS)

- Paper 23.59 ± 5.6 %, ours 22.82 ± 4.9 % (p = 0.754); chance level for 6 classes ≈ 16.7 %.
- Both show the same thing: a model trained in one place almost fails in another.

**PASS** – the paper's cross-test is reproduced.
