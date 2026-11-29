# DP_NLOS results (dataset team)

Results reported in `docs/Dataset_Documentation_Final.pdf`, produced with `datasets/dataset_pipeline/`.

| File | Content |
| --- | --- |
| `comparison.md` | All result tables: 6 classes (paper vs. our CNN) and 2 classes |
| `cnn/` | CNN runs (`runs.json` = test results of each run, `config.json` = settings) |

## Why `cnn/` has 4 folders

Each task needs 10 runs, about 50 min each (about 8 h in total), so each task was run in two sessions.
Every folder is one `train.py` session, named `dataset_task_date-time`. `multi` = 6 classes, `binary` = 2 classes.

| Folder | Task | Runs |
| --- | --- | --- |
| `DP_NLOS_multi_20261116-204002` | 6 classes | 1–8 |
| `DP_NLOS_multi_20261119-191235` | 6 classes | 9–10 |
| `DP_NLOS_binary_20261118-232257` | 2 classes | 1–7 |
| `DP_NLOS_binary_20261119-170217` | 2 classes | 8–10 |

Inside the second folder of each pair the runs are numbered from 1 again. `comparison.md` combines each pair,
so the reported results (95.79% for 6 classes, 98.16% for 2 classes) are always over all 10 runs.
