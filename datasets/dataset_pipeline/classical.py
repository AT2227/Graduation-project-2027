"""
Classical machine-learning baselines on the paper's NLOS data, to compare with the CNN.

Tasks (--task):
  binary : no presence vs presence (rooms 1-5 merged)          -> our task
  multi  : 6 classes, no presence + room 1..5 (paper's task)    -> same as the paper

Three evaluations, all on DP_NLOS:
  1. paper split : the Zenodo train / test label files (same as train.py / the paper),
                   10 runs (only the Random Forest / SVM seeds change between runs)
  2. random CV   : 5-fold stratified cross-validation repeated 10 times over all 384 images
                   (the paper's test set is only 38 images, so this gives a steadier number)
  3. time-blocked: each class's recording is cut, in recording order, into 5 consecutive
                   blocks; train on 4 blocks, test on the 5th. Neighbouring 4-s windows from
                   the same moment can no longer sit in both train and test.

Models
  - Threshold rule : (binary only) one feature, mean signal variation over time, one cut-off
  - LogReg         : logistic regression
  - SVM            : support vector machine, RBF kernel
  - RandomForest   : 500 trees
All use class_weight="balanced" (counterpart of the CNN's balanced sampler) and default
hyper-parameters (no tuning).

Features (from each 52 x 400 image, values scaled to 0..1), 163 in total:
  per subcarrier (52 each): mean amplitude, std over time, mean |change| between packets
  global (7): mean, std, mean/median/max of per-subcarrier time-std,
              mean and 95th percentile of |change| between packets

Usage:  python code/classical.py --data DP_NLOS --task binary
        python code/classical.py --data DP_NLOS --task multi
"""

import argparse
import json
import pickle
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LABEL_FILES = ["trainLabels.csv", "validationLabels.csv", "testLabels.csv"]


def read_labels(path):
    out = []
    for line in Path(path).read_text().splitlines():
        n = re.findall(r"\d+", line)
        if len(n) >= 2:
            out.append((int(n[0]), int(n[1])))
    return out


def features(img):
    x = img.astype(np.float32) / 255.0          # (52 subcarriers, 400 time steps)
    d = np.abs(np.diff(x, axis=1))              # change between consecutive packets
    sc_mean, sc_std, sc_diff = x.mean(1), x.std(1), d.mean(1)
    glob = [x.mean(), x.std(), sc_std.mean(), np.median(sc_std), sc_std.max(),
            d.mean(), np.percentile(d, 95)]
    return np.concatenate([sc_mean, sc_std, sc_diff, glob])


FEATURE_NAMES = ([f"mean_sc{i}" for i in range(52)] + [f"timestd_sc{i}" for i in range(52)]
                 + [f"absdiff_sc{i}" for i in range(52)]
                 + ["mean", "std", "timestd_mean", "timestd_median", "timestd_max",
                    "absdiff_mean", "absdiff_p95"])
RULE_FEATURE = FEATURE_NAMES.index("timestd_mean")


class ThresholdRule:
    """Presence if mean signal variation over time is above a cut-off (picked on train)."""
    def fit(self, X, y):
        f = X[:, RULE_FEATURE]
        best = (-1, None, None)
        for t in np.unique(f):
            for sign in (1, -1):
                p = (sign * f >= sign * t).astype(int)
                bal = 0.5 * ((p[y == 1] == 1).mean() + (p[y == 0] == 0).mean())
                if bal > best[0]:
                    best = (bal, t, sign)
        _, self.t, self.sign = best
        return self

    def predict(self, X):
        return (self.sign * X[:, RULE_FEATURE] >= self.sign * self.t).astype(int)


def make_models(seed, task):
    m = {}
    if task == "binary":
        m["Threshold rule"] = ThresholdRule()
    m["LogReg"] = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
    m["SVM"] = make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=seed))
    m["RandomForest"] = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                               random_state=seed, n_jobs=-1)
    return m


def fresh(model):
    return ThresholdRule() if isinstance(model, ThresholdRule) else clone(model)


def metrics(y, p, k):
    cm = np.zeros((k, k), int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    tp = np.diag(cm).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.nan_to_num(tp / cm.sum(0)); rec = np.nan_to_num(tp / cm.sum(1))
        f1 = np.nan_to_num(2 * prec * rec / (prec + rec))
    present = cm.sum(1) > 0
    return {"precision": 100 * prec[present].mean(), "recall": 100 * rec[present].mean(),
            "f1": 100 * f1[present].mean(), "accuracy": 100 * tp.sum() / cm.sum(),
            "confusion_matrix": cm.tolist()}


def fmt(vals):
    v = np.asarray(vals)
    return f"{v.mean():6.2f} +- {v.std():4.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/DP_NLOS")
    ap.add_argument("--task", choices=["binary", "multi"], default="binary")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--out", default="results/classical")
    args = ap.parse_args()
    data = Path(args.data)
    K = 2 if args.task == "binary" else 6
    to_y = (lambda r: (r > 0).astype(int)) if args.task == "binary" else (lambda r: r)

    # load everything once
    split = {}
    for name, f in zip(["train", "val", "test"], LABEL_FILES):
        for i, c in read_labels(data / f):
            split[i] = (name, c)
    idx = np.array(sorted(split))                       # file index = recording order
    room = np.array([split[i][1] for i in idx])
    part = np.array([split[i][0] for i in idx])
    X = np.stack([features(np.asarray(Image.open(data / f"{i}.png").convert("L"))) for i in idx])
    y = to_y(room)
    print(f"task={args.task} classes={K} images={len(y)} features={X.shape[1]} "
          f"class counts={np.bincount(y).tolist()}")

    out = Path(args.out) / f"{data.name}_{args.task}_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    res = {}

    # 1. paper split
    tr, te = part == "train", part == "test"
    for run in range(args.runs):
        for name, model in make_models(run, args.task).items():
            t0 = time.perf_counter(); model.fit(X[tr], y[tr]); t_train = time.perf_counter() - t0
            t0 = time.perf_counter(); p = model.predict(X[te]); t_pred = time.perf_counter() - t0
            r = res.setdefault(name, {"paper_split": [], "random_cv": [], "blocked": None})
            r["paper_split"].append({**metrics(y[te], p, K), "train_seconds": t_train,
                                     "ms_per_image": 1000 * t_pred / te.sum()})
            if run == 0:
                fpath = out / f"{name.replace(' ', '_')}.pkl"
                with open(fpath, "wb") as fh:
                    pickle.dump(model, fh)
                r["model_kb"] = fpath.stat().st_size / 1024

    # 2. repeated stratified 5-fold CV
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
    for k, (a, b) in enumerate(cv.split(X, y)):
        for name, model in make_models(k, args.task).items():
            m = fresh(model).fit(X[a], y[a])
            res[name]["random_cv"].append(metrics(y[b], m.predict(X[b]), K))

    # 3. time-blocked CV (5 consecutive blocks per class, in recording order)
    block = np.zeros(len(y), int)
    for c in np.unique(room):
        j = np.where(room == c)[0]
        block[j] = np.minimum(np.arange(len(j)) * 5 // len(j), 4)
    for name, model in make_models(0, args.task).items():
        P = np.zeros_like(y)
        for k in range(5):
            m = fresh(model).fit(X[block != k], y[block != k])
            P[block == k] = m.predict(X[block == k])
        res[name]["blocked"] = metrics(y, P, K)
        res[name]["blocked"]["correct_by_room"] = {
            int(r_): [int((P[room == r_] == to_y(np.array([r_]))[0]).sum()), int((room == r_).sum())]
            for r_ in range(6)}

    hdr = f"{'Model':<16}{'Precision':>15}{'Recall':>15}{'F1':>15}{'ACC':>15}"
    L = [f"Classical ML, task={args.task} ({K} classes), {data.name}", "",
         f"1) Paper split (train {tr.sum()} / test {te.sum()}), {args.runs} runs", hdr + f"{'train s':>10}{'ms/img':>9}{'KB':>8}"]
    for name, r in res.items():
        rs = r["paper_split"]
        L.append(f"{name:<16}" + "".join(f"{fmt([e[m] for e in rs]):>15}" for m in ("precision", "recall", "f1", "accuracy"))
                 + f"{np.mean([e['train_seconds'] for e in rs]):>10.2f}{np.mean([e['ms_per_image'] for e in rs]):>9.3f}{r['model_kb']:>8.0f}")
    L += ["", "2) Random 5-fold CV x 10 repeats (all 384 images)", hdr]
    for name, r in res.items():
        rs = r["random_cv"]
        L.append(f"{name:<16}" + "".join(f"{fmt([e[m] for e in rs]):>15}" for m in ("precision", "recall", "f1", "accuracy")))
    L += ["", "3) Time-blocked 5-fold CV (train on earlier/later blocks, test on an unseen block)", hdr]
    for name, r in res.items():
        b = r["blocked"]
        L.append(f"{name:<16}" + "".join(f"{b[m]:>15.2f}" for m in ("precision", "recall", "f1", "accuracy")))
        L.append("    correct by room (0 = nobody): "
                 + "  ".join(f"{k}: {c}/{n}" for k, (c, n) in b["correct_by_room"].items()))
    report = "\n".join(L)
    (out / "summary.txt").write_text(report)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(report + f"\n\nSaved to {out}")


if __name__ == "__main__":
    main()
