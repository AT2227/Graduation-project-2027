# Dataset pipeline (dataset team)

Code used in `docs/Dataset_Documentation_Final.pdf`. Results: `experiments/dp_nlos_results/`.

| Script | Purpose | Doc section |
| --- | --- | --- |
| `csv_to_images.py` | Our recordings (esp-csi CSV) → 400 × 52 images + label files + meanStd.csv | 5 |
| `train.py` | EfficientNetV2-S CNN as in the paper; `--task multi` (6 classes) or `--task binary` (2 classes) | 6–8 |

## One script, two experiments

Both experiments use the same `train.py` (same model, same settings, same images). Only `--task` changes:

| Experiment | Command | Classes |
| --- | --- | --- |
| Six-class, as in the paper | `python train.py --data DP_NLOS --task multi --out results/cnn` | 6: no presence + room 1–5 |
| Binary (our addition, one-room goal) | `python train.py --data DP_NLOS --task binary --out results/cnn` | 2: no presence / presence |

The binary conversion is the `remap()` function in `train.py`: label 0 stays 0, labels 1–5 become 1.
The train/validation/test split does not change. (`--task room1`, no presence + room 1 only, is prepared for future work and has not been run yet.)

Data: DP_NLOS from Zenodo record 8021099 (`datasets/DP_NLOS_RefDataset.zip` has no labels; use https://zenodo.org/records/8021099).
Recording tool: Espressif esp-csi, https://github.com/espressif/esp-csi.
Needs Python 3 with numpy, pillow, torch, torchvision.
