# Dataset pipeline (dataset team)

Code used in `docs/Dataset_Documentation.pdf`. Results: `experiments/dp_nlos_results/`.

| Script | Purpose | Doc section |
| --- | --- | --- |
| `csv_to_images.py` | Our recordings (esp-csi CSV) → 400 × 52 images + label files + meanStd.csv | 5 |
| `analysis.py` | Data analysis of a dataset folder (statistics + figures); uses `classical.py` | 3, 10 |
| `train.py` | EfficientNetV2-S CNN as in the paper; `--task multi` (6 classes) or `--task binary` (2 classes) | 6–8 |
| `classical.py` | Classical ML comparison: threshold rule, Logistic Regression, SVM, Random Forest | 7 |
| `verify_paper.py` | Checks of the paper's 6-class accuracy | 8 |

Run from a folder that contains the data, for example:

```bash
python train.py --data DP_NLOS --task binary --out results/cnn
python classical.py --data DP_NLOS --task binary
python analysis.py --data DP_NLOS
```

Data: DP_NLOS from Zenodo record 8021099 (`datasets/DP_NLOS_RefDataset.zip` has no labels; use https://zenodo.org/records/8021099).
Recording tool: Espressif esp-csi, https://github.com/espressif/esp-csi.
Needs Python 3 with numpy, pillow, matplotlib, scikit-learn, scipy, torch, torchvision.
