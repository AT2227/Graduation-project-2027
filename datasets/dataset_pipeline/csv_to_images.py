"""Convert ESP32 CSI recordings (esp-csi CSV) into 400 x 52 spectrogram images like the paper's dataset.

Input:  CSV files saved by esp-csi (examples/get-started/tools/csi_data_read_parse.py -s file.csv),
        or a raw serial log. Every packet is one line starting with "CSI_DATA", its last column
        is the CSI list [Q0, I0, Q1, I1, ...] (imaginary first, then real).
Output: a folder in the same format as the paper's DP_NLOS:
        0.png, 1.png, ...         grayscale, 400 (time) x 52 (subcarriers), values 0-255
        labels_all.csv            image,label,source file,first packet,seconds covered
        trainLabels.csv, validationLabels.csv, testLabels.csv   (with --split)
        meanStd.csv               mean / std, computed like the paper's file (with --split)

Steps (paper §3.3):
  1. read every packet's CSI          4. Hampel filter per subcarrier (spike removal)
  2. amplitude |H| = sqrt(I^2 + Q^2)  5. cut into windows of 400 packets (4 s at 100 Hz), no overlap
  3. keep the 52 L-LTF subcarriers    6. stretch each window to 0-255 and save as PNG

Examples (one CSV per recording part, each with its label: 0 = nobody, 1 = somebody):
  python datasets/dataset_pipeline/csv_to_images.py --csv day1_nobody.csv  --label 0 --out data/ours_day1
  python datasets/dataset_pipeline/csv_to_images.py --csv day1_walking.csv --label 1 --out data/ours_day1
  python datasets/dataset_pipeline/csv_to_images.py --out data/ours_day1 --split          # label files + meanStd.csv

Running it again with the same --out adds images after the existing ones.
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WINDOW = 400                 # packets per image (4 s at 100 packets/s)
HAMPEL_HALF = 3              # neighbours on each side (window of 7)
HAMPEL_K = 3.0               # threshold = k x 1.4826 x MAD
MAD_FLOOR = 1.0              # smallest MAD used (1 amplitude unit), see hampel()
# L-LTF buffer from the ESP32 (64 subcarriers, ESP-IDF order: 0..31, then -32..-1).
# The 52 used subcarriers are -26..-1 and 1..26 (DC 0 and the guard bands are left out).
SUBCARRIERS = list(range(-26, 0)) + list(range(1, 27))


def buffer_index(sc):
    """Position of subcarrier `sc` in the 64-subcarrier L-LTF buffer."""
    return sc if sc >= 0 else 64 + sc


def read_csi(path):
    """Return (amplitudes [packets x 64], timestamps in s or None) from an esp-csi CSV or serial log."""
    rows, stamps = [], []
    data_col = ts_col = None
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if not row:
                continue
            if "data" in row and data_col is None:          # header line of a saved CSV
                data_col = row.index("data")
                ts_col = row.index("local_timestamp") if "local_timestamp" in row else None
                continue
            if not row[0].strip().endswith("CSI_DATA"):
                continue
            raw = row[data_col] if data_col is not None and data_col < len(row) else row[-1]
            try:
                values = json.loads(raw)
            except ValueError:
                values = [int(v) for v in re.findall(r"-?\d+", raw)]
            if len(values) < 128:                            # need the full 64-subcarrier L-LTF part
                continue
            q = np.asarray(values[0:128:2], float)           # imaginary part first ...
            i = np.asarray(values[1:128:2], float)           # ... then real part
            rows.append(np.sqrt(i ** 2 + q ** 2))            # amplitude |H|
            if ts_col is not None and ts_col < len(row):
                try:
                    stamps.append(float(row[ts_col]) / 1e6)   # microseconds -> seconds
                except ValueError:
                    stamps.append(np.nan)
    if not rows:
        sys.exit(f"{path}: no usable CSI_DATA lines found")
    ts = np.asarray(stamps) if len(stamps) == len(rows) else None
    return np.vstack(rows), ts


def hampel(x, half=HAMPEL_HALF, k=HAMPEL_K):
    """Hampel filter along time (axis 0), for every column: spikes -> median of their neighbours."""
    pad = np.pad(x, ((half, half), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1, axis=0)   # packets x sc x window
    med = np.median(win, axis=-1)
    mad = np.median(np.abs(win - med[..., None]), axis=-1)
    # ESP32 values are whole numbers: when the neighbours are identical, MAD = 0 and every tiny
    # difference would count as a spike. So the typical distance is never taken below 1 unit.
    mad = np.maximum(mad, MAD_FLOOR)
    spike = np.abs(x - med) > k * 1.4826 * mad
    out = x.copy()
    out[spike] = med[spike]
    return out, int(spike.sum())


def to_image(window):
    """52 x 400 amplitudes -> uint8 picture stretched to 0-255 (as every picture in the paper's data)."""
    lo, hi = window.min(), window.max()
    scaled = (window - lo) / (hi - lo) if hi > lo else np.zeros_like(window)
    return Image.fromarray(np.round(scaled * 255).astype(np.uint8), mode="L")


def convert(csv_path, label, out):
    amp, ts = read_csi(csv_path)
    cols = [buffer_index(sc) for sc in SUBCARRIERS]
    amp = amp[:, cols]                                       # packets x 52, frequency order -26..26
    amp, spikes = hampel(amp)
    n_win = len(amp) // WINDOW
    out.mkdir(parents=True, exist_ok=True)
    existing = [int(p.stem) for p in out.glob("*.png") if p.stem.isdigit()]
    nxt = max(existing) + 1 if existing else 0
    log = out / "labels_all.csv"
    new_log = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["image", "label", "source", "first_packet", "seconds"])
        for k in range(n_win):
            win = amp[k * WINDOW:(k + 1) * WINDOW].T         # 52 rows (subcarriers) x 400 columns (time)
            to_image(win).save(out / f"{nxt}.png")
            secs = ""
            if ts is not None:
                seg = ts[k * WINDOW:(k + 1) * WINDOW]
                secs = f"{seg[-1] - seg[0]:.2f}" if np.isfinite(seg).all() else ""
            w.writerow([nxt, label, Path(csv_path).name, k * WINDOW, secs])
            nxt += 1
    left = len(amp) - n_win * WINDOW
    print(f"{csv_path}: {len(amp)} packets -> {n_win} images (label {label}), "
          f"{spikes} spikes replaced, {left} packets left over")
    if ts is not None and n_win:
        dur = (ts[n_win * WINDOW - 1] - ts[0]) / n_win
        if np.isfinite(dur) and abs(dur - 4.0) > 0.4:
            print(f"  warning: one image covers {dur:.2f} s on average, not 4 s -> check the packet rate (100/s)")


def split(out, seed=0):
    """Write train/validation/test label files (8:1:1 per label, like the paper) and meanStd.csv."""
    rows = list(csv.DictReader(open(out / "labels_all.csv")))
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(int(r["image"]))
    parts = {"trainLabels.csv": [], "validationLabels.csv": [], "testLabels.csv": []}
    rng = random.Random(seed)
    for label, ids in by_label.items():
        rng.shuffle(ids)
        n_val = n_test = max(1, round(len(ids) / 10))
        parts["testLabels.csv"] += [(i, label) for i in ids[:n_test]]
        parts["validationLabels.csv"] += [(i, label) for i in ids[n_test:n_test + n_val]]
        parts["trainLabels.csv"] += [(i, label) for i in ids[n_test + n_val:]]
    for name, items in parts.items():
        (out / name).write_text("".join(f"{i},{l}\n" for i, l in sorted(items)))
        print(f"{name}: {len(items)} images")
    imgs = [np.asarray(Image.open(out / f"{int(r['image'])}.png"), float) / 255 for r in rows]
    mean = float(np.mean([a.mean() for a in imgs]))           # average of per-image means
    std = float(np.mean([a.std() for a in imgs]))             # average of per-image stds (as the paper's file)
    (out / "meanStd.csv").write_text(f"{mean}\n{std}\n")
    print(f"meanStd.csv: mean {mean:.4f}, std {std:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="*", default=[], help="esp-csi CSV file(s) or serial log(s)")
    ap.add_argument("--label", type=int, help="label of these files (0 = nobody, 1 = somebody, ...)")
    ap.add_argument("--out", required=True, help="output folder, e.g. data/ours_day1")
    ap.add_argument("--split", action="store_true", help="write train/validation/test files and meanStd.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    if args.csv:
        if args.label is None:
            sys.exit("give --label for the CSV files (0 = nobody, 1 = somebody)")
        for c in args.csv:
            convert(c, args.label, out)
    if args.split:
        split(out, args.seed)
    if not args.csv and not args.split:
        ap.print_help()


if __name__ == "__main__":
    main()
