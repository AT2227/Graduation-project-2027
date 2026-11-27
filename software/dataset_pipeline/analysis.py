"""
Exploratory data analysis of a CSI spectrogram dataset (default: the paper's DP_NLOS).

Outputs (in --out, default analysis/):
  examples.png   one example image per class
  analysis.png   A) signal variation per class  B) mean amplitude per subcarrier
                 C) variation in recording (file) order  D) 2-D PCA of the 163 features
  stats.txt      class counts, unlabelled files, per-class statistics, class overlap

Works on any folder with i.png images + trainLabels/validationLabels/testLabels.csv,
so it can be re-run unchanged on our own recordings later.

Usage:  python code/analysis.py --data DP_NLOS
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from classical import LABEL_FILES, features, read_labels  # noqa: E402

from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Project palette: navy, plum, blush, sky, sage
NAVY, PLUM, BLUSH, SKY, SAGE = "#1f2a44", "#6b3f58", "#d1b4c4", "#dfe7ef", "#8b8d7c"
# class colours from the palette (deepened where needed so lines stay readable on white)
# nobody = navy, room 1 plum, room 2 sage, room 3 deep blush, room 4 deep sky, room 5 dark sage
COLORS = [NAVY, PLUM, SAGE, "#b07a96", "#6f8fb3", "#4f5144"]
CMAP = LinearSegmentedColormap.from_list("project", [NAVY, PLUM, BLUSH, SKY])
plt.rcParams.update({"axes.edgecolor": SAGE, "axes.labelcolor": NAVY, "axes.titlecolor": NAVY,
                     "axes.titleweight": "bold", "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": SKY, "grid.linewidth": 0.8,
                     "legend.frameon": False, "font.size": 10})
# distances of the activity zones from the receiver (paper Sec. 3.3)
PAPER_NAMES = ["nobody", "room 1 (1.8 m)", "room 2 (5.4 m)", "room 3 (9.4 m)",
               "room 4 (13.0 m)", "room 5 (16.6 m)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/DP_NLOS")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--names", nargs="*", help="class names (default: paper rooms)")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lab = {}
    for f in LABEL_FILES:
        lab.update(dict(read_labels(data / f)))
    idx = np.array(sorted(lab))                      # file number = recording order
    y = np.array([lab[i] for i in idx])
    classes = np.unique(y)
    names = args.names or [PAPER_NAMES[c] if c < 6 else f"class {c}" for c in range(classes.max() + 1)]
    imgs = np.stack([np.asarray(Image.open(data / f"{i}.png").convert("L")) for i in idx])
    I = imgs.astype(np.float32) / 255.0              # (N, subcarriers, time)
    all_png = {int(p.stem) for p in data.glob("*.png") if p.stem.isdigit()}

    var = I.std(2).mean(1)        # mean over subcarriers of the std over time
    level = I.mean((1, 2))

    # ---------------------------------------------------------------- stats.txt
    L = [f"Dataset: {data}", f"images: {len(all_png)}  labelled: {len(idx)}  "
         f"unlabelled: {sorted(all_png - set(lab))}", f"image size (subcarriers x time): {I.shape[1]} x {I.shape[2]}", ""]
    L.append(f"{'class':<18}{'n':>5}{'variation mean':>16}{'min':>8}{'max':>8}{'level mean':>12}{'+-':>7}")
    for c in classes:
        v, l = var[y == c], level[y == c]
        L.append(f"{names[c]:<18}{len(v):>5}{v.mean():>16.4f}{v.min():>8.4f}{v.max():>8.4f}{l.mean():>12.4f}{l.std():>7.4f}")
    v0, v1 = var[y == 0], var[y > 0]
    L += ["", "Overlap of 'signal variation' between nobody and presence:",
          f"  nobody max = {v0.max():.4f}, presence min = {v1.min():.4f}, "
          f"presence images below nobody max = {(v1 <= v0.max()).sum()} of {len(v1)}"]
    order = [int(y[0])] + [int(y[k]) for k in range(1, len(y)) if y[k] != y[k - 1]]
    L += ["", f"Recording order of class blocks (by file number): {order}",
          f"Number of continuous blocks: {len(order)} for {len(classes)} classes "
          f"({'one session per class' if len(order) == len(classes) else 'classes recorded in several sessions'})"]
    zero = (imgs == 0).mean((0, 2))
    L += ["", "Subcarriers with >1% zero pixels: "
          + (", ".join(f"{k} ({100*z:.1f}%)" for k, z in enumerate(zero) if z > 0.01) or "none")]
    (out / "stats.txt").write_text("\n".join(L))
    print("\n".join(L))

    # ---------------------------------------------------------------- examples.png
    fig, ax = plt.subplots(len(classes), 1, figsize=(10, 1.5 * len(classes)))
    for a, c in zip(np.atleast_1d(ax), classes):
        i = idx[y == c][0]
        a.imshow(imgs[idx == i][0], aspect="auto", cmap=CMAP)
        a.grid(False)
        a.set_title(f"{names[c]}   file {i}.png", fontsize=10, loc="left")
        a.set_ylabel("subcarrier", fontsize=8)
        a.set_xticks([0, 100, 200, 300, 399]); a.set_xticklabels([])
    np.atleast_1d(ax)[-1].set_xticklabels(["0 s", "1 s", "2 s", "3 s", "4 s"])
    np.atleast_1d(ax)[-1].set_xlabel("time (400 packets = 4 s at 100 Hz)")
    plt.tight_layout(); plt.savefig(out / "examples.png", dpi=110); plt.close()

    # ---------------------------------------------------------------- analysis.png
    Z = PCA(2).fit_transform(StandardScaler().fit_transform(np.stack([features(im) for im in imgs])))

    def panel_a(a):
        bp = a.boxplot([var[y == c] for c in classes], tick_labels=[names[c].split(" (")[0] for c in classes],
                       patch_artist=True, medianprops={"color": "white", "linewidth": 2},
                       flierprops={"markeredgecolor": SAGE})
        for box, c in zip(bp["boxes"], classes):
            box.set_facecolor(COLORS[c % 6]); box.set_edgecolor(COLORS[c % 6])
        for part in ("whiskers", "caps"):
            for line in bp[part]:
                line.set_color(SAGE)
        a.set_title("A. How much the signal varies over time (per image)"); a.set_ylabel("mean std over time")

    def panel_b(a):
        for c in classes:
            a.plot(I[y == c].mean((0, 2)), c=COLORS[c % 6], label=names[c])
        a.set_title("B. Average amplitude per subcarrier"); a.set_xlabel("subcarrier")
        a.set_ylabel("mean amplitude (0-1)"); a.legend(fontsize=8)

    def panel_c(a):
        for c in classes:
            a.scatter(idx[y == c], var[y == c], c=COLORS[c % 6], s=10, label=names[c])
        a.set_title("C. Variation in file order (= recording order)"); a.set_xlabel("file number")
        a.set_ylabel("mean std over time"); a.legend(fontsize=8, ncol=2, loc="lower right")

    def panel_d(a):
        for c in classes:
            a.scatter(Z[y == c, 0], Z[y == c, 1], c=COLORS[c % 6], s=12, label=names[c])
        a.set_title("D. All 163 features in 2-D (PCA)"); a.set_xlabel("PC1"); a.set_ylabel("PC2")
        a.legend(fontsize=8)

    panels = [("A_variation", panel_a), ("B_subcarrier_profile", panel_b),
              ("C_recording_order", panel_c), ("D_pca", panel_d)]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for a, (_, fn) in zip(ax.ravel(), panels):
        fn(a)
    plt.tight_layout(); plt.savefig(out / "analysis.png", dpi=100); plt.close()
    # variation ranges: class average (dot) and lowest-highest image (line), with the cut-off
    if len(classes) > 1 and 0 in classes:

        fig, a = plt.subplots(figsize=(10.34, 5))
        for k, c in enumerate(classes):
            v = var[y == c]
            col = NAVY if c == 0 else SAGE
            a.vlines(k, v.min(), v.max(), color=col, linewidth=4)
            a.plot(k, v.mean(), "o", color=col, markersize=11)
        a.axhline(0.061, color=PLUM, linestyle="--", linewidth=1.3)
        a.text(len(classes) - 0.6, 0.0615, "threshold-rule cut-off 0.061", color=PLUM, ha="right", va="bottom")
        a.annotate(f"highest nobody {v0.max():.3f}", (0, v0.max()), xytext=(10, 6),
                   textcoords="offset points", color=NAVY)
        a.set_xticks(range(len(classes)), [names[c].capitalize() for c in classes])
        a.set_ylabel("signal variation (std over time)")
        a.set_title(f"Nobody images vary less than the cut-off; only {(v1 <= v0.max()).sum()} of {len(v1)} "
                    "presence images do", loc="left")
        a.grid(axis="x", visible=False)
        plt.tight_layout(); plt.savefig(out / "variation_ranges.png", dpi=130); plt.close()


    for name, fn in panels:  # each panel also as its own image
        fig, a = plt.subplots(figsize=(8, 5))
        fn(a)
        plt.tight_layout(); plt.savefig(out / f"panel_{name}.png", dpi=110); plt.close()
    print(f"\nSaved examples.png, analysis.png, panel_*.png, stats.txt to {out}")


if __name__ == "__main__":
    main()
