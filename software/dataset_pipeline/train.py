"""
Reproduction of the presence-detection experiments from:
  Strohmayer & Kampel, "WiFi CSI-Based Long-Range Through-Wall Human Activity
  Recognition with the ESP32", ICVS 2023 (LNCS 14253, pp. 41-50).

The authors did not release code. This script follows every training detail
stated in the paper (Sec. 3.3 and 4.1):
  - torchvision EfficientNetV2-S, trained from scratch
  - Adam, lr = 1e-4, batch size 16, 1000 epochs
  - balanced sampler (inverse class frequency)
  - augmentation: random circular shift along the time axis
  - 8:1:1 train/val/test split (from the dataset's label files)
  - 10 independent runs, mean +- std of precision, recall, F1, accuracy

Details NOT stated in the paper (our choices, change if needed):
  - grayscale spectrogram is repeated to 3 channels (keeps the standard model)
  - the model with the best validation accuracy is used for testing
  - precision / recall / F1 are macro-averaged over classes

Tasks (--task):
  multi  : paper setting, 6 classes (0 = no presence, 1..5 = room number)
  binary : presence vs no presence (classes 1..5 merged into 1)
  room1  : only "no presence" and "presence in room 1" (closest to a 1-room setup)

Expected dataset folder (as in the Zenodo zips, record 8021099):
  <data>/0.png, 1.png, ...        400x52 spectrograms
  <data>/trainLabels.csv          lines "i c" (index, class)
  <data>/validationLabels.csv
  <data>/testLabels.csv
  <data>/meanStd.csv              optional; computed from train set if missing
The label files may be in <data> or one level above/below it; they are searched.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import efficientnet_v2_s

LABEL_FILES = {"train": "trainLabels.csv", "val": "validationLabels.csv", "test": "testLabels.csv"}


# ----------------------------------------------------------------------------- data
def find_file(data_dir: Path, name: str):
    for p in [data_dir / name, data_dir.parent / name, *data_dir.glob(f"*/{name}")]:
        if p.exists():
            return p
    return None


def read_labels(path: Path):
    """Read 'i c' pairs; tolerant to brackets, commas, spaces or tabs."""
    pairs = []
    for line in path.read_text().splitlines():
        nums = re.findall(r"-?\d+", line)
        if len(nums) >= 2:
            pairs.append((int(nums[0]), int(nums[1])))
    return pairs


def read_mean_std(path: Path):
    nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", path.read_text())
    return float(nums[0]), float(nums[1])


def remap(pairs, task):
    if task == "multi":
        return pairs
    if task == "binary":
        return [(i, int(c > 0)) for i, c in pairs]
    if task == "room1":
        return [(i, c) for i, c in pairs if c in (0, 1)]
    raise ValueError(task)


def load_image(path: Path):
    # float in [0,1], shape (H, W) = (52, 400): subcarriers x time
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


class SpectrogramDataset(Dataset):
    def __init__(self, img_dir, pairs, mean, std, augment=False):
        self.items = pairs
        self.mean, self.std, self.augment = mean, std, augment
        # Datasets are tiny (~400 images), so keep everything in memory.
        self.cache = {i: load_image(img_dir / f"{i}.png") for i, _ in pairs}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, c = self.items[k]
        x = self.cache[i]
        if self.augment:  # random circular shift along time axis (width)
            x = np.roll(x, np.random.randint(x.shape[1]), axis=1)
        x = (x - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).repeat(3, 1, 1)
        return x, c


def balanced_sampler(pairs):
    labels = np.array([c for _, c in pairs])
    counts = np.bincount(labels)
    weights = 1.0 / counts[labels]
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                 num_samples=len(labels), replacement=True)


def load_split(data_dir: Path, split: str, task: str):
    f = find_file(data_dir, LABEL_FILES[split])
    if f is None:
        raise FileNotFoundError(
            f"{LABEL_FILES[split]} not found near {data_dir}. Download the original zip "
            f"from https://zenodo.org/records/8021099 - it contains the label files.")
    return remap(read_labels(f), task)


def get_mean_std(data_dir: Path, train_pairs):
    f = find_file(data_dir, "meanStd.csv")
    if f is not None:
        m, s = read_mean_std(f)
        # meanStd.csv may be given on the 0..255 scale; we work on 0..1
        if m > 1.0:
            m, s = m / 255.0, s / 255.0
        return m, s, str(f)
    x = np.stack([load_image(data_dir / f"{i}.png") for i, _ in train_pairs])
    return float(x.mean()), float(x.std()), "computed from train split"


# ----------------------------------------------------------------------------- metrics
def confusion(y_true, y_pred, k):
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def metrics_from_cm(cm):
    tp = np.diag(cm).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.nan_to_num(tp / cm.sum(0))
        rec = np.nan_to_num(tp / cm.sum(1))
        f1 = np.nan_to_num(2 * prec * rec / (prec + rec))
    present = cm.sum(1) > 0  # average only over classes present in the test set
    return {
        "precision": 100 * prec[present].mean(),
        "recall": 100 * rec[present].mean(),
        "f1": 100 * f1[present].mean(),
        "accuracy": 100 * tp.sum() / cm.sum(),
    }


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


# ----------------------------------------------------------------------------- training
def run_once(args, run, num_classes, loaders, device, out_dir):
    torch.manual_seed(args.seed + run)
    np.random.seed(args.seed + run)
    model = efficientnet_v2_s(weights=None, num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        yv, pv = predict(model, loaders["val"], device)
        val_acc = 100 * (yv == pv).mean()
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % args.log_every == 0 or epoch == args.epochs:
            print(f"  run {run+1} epoch {epoch:4d}  val_acc {val_acc:6.2f}  "
                  f"(best {best_acc:6.2f} @ {best_epoch})", flush=True)

    model.load_state_dict(best_state)
    if args.save_models:  # ~80 MB per run, off by default
        torch.save(best_state, out_dir / f"model_run{run+1}.pt")
    results = {}
    for name, loader in loaders.items():
        if name.startswith("test"):
            yt, pt = predict(model, loader, device)
            cm = confusion(yt, pt, num_classes)
            results[name] = {**metrics_from_cm(cm), "confusion_matrix": cm.tolist()}
    return {"run": run + 1, "best_val_acc": best_acc, "best_epoch": best_epoch, "test": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder with the PNGs (e.g. DP_NLOS)")
    ap.add_argument("--extra-test", nargs="*", default=[],
                    help="other dataset folders to also test on (e.g. DP_LOS for cross-scenario)")
    ap.add_argument("--task", choices=["multi", "binary", "room1"], default="multi")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--out", default="results/cnn")
    ap.add_argument("--save-models", action="store_true", help="save best weights of each run (~80 MB each)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data)
    train_p, val_p, test_p = (load_split(data_dir, s, args.task) for s in ("train", "val", "test"))
    num_classes = {"multi": 6, "binary": 2, "room1": 2}[args.task]
    mean, std, ms_src = get_mean_std(data_dir, train_p)

    print(f"device={device}  task={args.task}  classes={num_classes}")
    print(f"train/val/test = {len(train_p)}/{len(val_p)}/{len(test_p)}  "
          f"train class counts = {np.bincount([c for _, c in train_p], minlength=num_classes).tolist()}")
    print(f"mean={mean:.4f} std={std:.4f} ({ms_src})")

    loaders = {
        "train": DataLoader(SpectrogramDataset(data_dir, train_p, mean, std, augment=True),
                            batch_size=args.batch_size, sampler=balanced_sampler(train_p),
                            num_workers=args.workers),
        "val": DataLoader(SpectrogramDataset(data_dir, val_p, mean, std), batch_size=64),
        f"test:{data_dir.name}": DataLoader(SpectrogramDataset(data_dir, test_p, mean, std), batch_size=64),
    }
    for extra in args.extra_test:  # cross-scenario test, normalised with the training stats
        ed = Path(extra)
        key = f"test:{ed.name}"
        while key in loaders:
            key += "'"
        loaders[key] = DataLoader(
            SpectrogramDataset(ed, load_split(ed, "test", args.task), mean, std), batch_size=64)

    out_dir = Path(args.out) / f"{data_dir.name}_{args.task}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "mean": mean, "std": std}, indent=2))

    all_runs = []
    for run in range(args.runs):
        t0 = time.time()
        r = run_once(args, run, num_classes, loaders, device, out_dir)
        all_runs.append(r)
        summary = "  ".join(f"{k}: acc {v['accuracy']:.2f} f1 {v['f1']:.2f}" for k, v in r["test"].items())
        print(f"run {run+1}/{args.runs} done in {time.time()-t0:.0f}s  best epoch {r['best_epoch']}  {summary}")
        (out_dir / "runs.json").write_text(json.dumps(all_runs, indent=2))

    # mean +- std over runs, in the same layout as Table 2 of the paper
    lines = [f"Task: {args.task}   Trained on: {data_dir.name}   Runs: {args.runs}   Epochs: {args.epochs}", "",
             f"{'Test dataset':<16}{'Precision':>16}{'Recall':>16}{'F1 Score':>16}{'ACC':>16}"]
    for name in all_runs[0]["test"]:
        cells = []
        for m in ("precision", "recall", "f1", "accuracy"):
            v = np.array([r["test"][name][m] for r in all_runs])
            cells.append(f"{v.mean():6.2f} +- {v.std():4.1f}")
        lines.append(f"{name.split(':', 1)[1]:<16}" + "".join(f"{c:>16}" for c in cells))
        cm = np.sum([r["test"][name]["confusion_matrix"] for r in all_runs], axis=0)
        lines += [f"  confusion matrix summed over runs (rows = true, cols = predicted):",
                  *[f"    {row.tolist()}" for row in cm]]
    ep = np.array([r["best_epoch"] for r in all_runs])
    lines += ["", f"Best validation epoch: {ep.mean():.0f} +- {ep.std():.0f}"]
    report = "\n".join(lines)
    (out_dir / "summary.txt").write_text(report)
    print("\n" + report + f"\n\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
