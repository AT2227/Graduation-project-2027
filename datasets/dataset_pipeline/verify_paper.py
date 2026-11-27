"""Check the paper's 6-class accuracy (Strohmayer & Kampel, ICVS 2023, Table 2) step by step.

It answers 5 questions and writes the answers to results/paper_check.md:

  1. Are the paper's numbers even possible with a 38-image test set?
  2. Are our own reproduction numbers computed correctly? (recomputed from the confusion matrices)
  3. Is our reproduction statistically different from the paper?
  4. Does the paper's train/test split make the test too easy? (neighbouring 4-s clips)
  5. Does the hallway (LOS) cross-test agree with the paper?

Needs: the 10-run results of  `python code/train.py --data data/DP_NLOS --task multi --extra-test data/DP_LOS`
       (and optionally `python code/classical.py --task multi` for question 4).
Run:   python code/verify_paper.py
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

PAPER = {  # Table 2, p.47: mean, std over 10 runs
    "nlos": {"accuracy": (97.89, 2.0), "precision": (98.14, 1.6), "recall": (97.72, 2.2), "f1": (97.93, 1.9)},
    "los": {"accuracy": (23.59, 5.6), "precision": (15.71, 9.6), "recall": (21.67, 4.5), "f1": (17.29, 7.7)},
}
RUNS = 10
OK, NOTE = "PASS", "NOTE"


def read_labels(path):
    out = []
    for line in Path(path).read_text().splitlines():
        n = re.findall(r"\d+", line)
        if len(n) >= 2:
            out.append((int(n[0]), int(n[1])))
    return out


def metrics_from_cm(cm):
    """Accuracy and macro precision / recall / F1 (%) from a confusion matrix (rows = true)."""
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(cm.sum(0) > 0, tp / cm.sum(0), 0)
        rec = np.where(cm.sum(1) > 0, tp / cm.sum(1), 0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)
    present = cm.sum(1) > 0
    return {"accuracy": 100 * tp.sum() / cm.sum(), "precision": 100 * prec[present].mean(),
            "recall": 100 * rec[present].mean(), "f1": 100 * f1[present].mean()}


def find_runs(results):
    files = sorted(list(results.glob("cnn/DP_NLOS_multi_*/runs.json")) + list(results.glob("full*/DP_NLOS_multi_*/runs.json")))
    runs = []
    for f in files:
        runs += json.loads(f.read_text())
    return runs, files


# --------------------------------------------------------------------------- question 1
def check_paper_possible(n_test, lines):
    mean, std = PAPER["nlos"]["accuracy"]
    step = 100 / n_test
    total_correct = mean / 100 * n_test * RUNS
    k = round(total_correct)
    lines += [f"## 1. Are the paper's numbers possible?", "",
              f"- Test set = {n_test} images → one run can only score k/{n_test}, in steps of {step:.2f} %.",
              f"- Mean {mean} % over {RUNS} runs → {total_correct:.2f} correct answers out of {n_test * RUNS}; "
              f"nearest whole number {k} → mean {100 * k / (n_test * RUNS):.2f} %."]
    possible_mean = abs(100 * k / (n_test * RUNS) - mean) < 0.006
    # every way to spread the total errors over 10 runs (0..6 errors per run)
    errors = n_test * RUNS - k
    stds = set()
    for combo in itertools.combinations_with_replacement(range(7), RUNS):
        if sum(combo) == errors:
            acc = 100 * (n_test - np.array(combo)) / n_test
            stds.add((round(acc.std(), 2), round(acc.std(ddof=1), 2)))
    pop = sorted(s[0] for s in stds); smp = sorted(s[1] for s in stds)
    near = [s for s in stds if abs(s[0] - std) <= 0.05 or abs(s[1] - std) <= 0.05]
    lines += [f"- That means {errors} wrong answers in total. Spreading {errors} errors over {RUNS} runs gives a std between "
              f"{pop[0]:.2f} and {pop[-1]:.2f} % (or {smp[0]:.2f}–{smp[-1]:.2f} % with the sample formula).",
              f"- Paper std = {std} % → {'possible' if near else 'NOT possible'} "
              f"({len(near)} way(s) of spreading the errors give std ≈ {std}).", ""]
    verdict = OK if possible_mean and near else NOTE
    lines += [f"**{verdict}** – the paper's mean and std {'fit' if verdict == OK else 'do not fit'} a {n_test}-image test set.", ""]
    return verdict


# --------------------------------------------------------------------------- question 2
def check_our_math(runs, lines):
    worst = 0.0
    for r in runs:
        t = r["test"]["test:DP_NLOS"]
        re_ = metrics_from_cm(t["confusion_matrix"])
        worst = max(worst, *(abs(re_[m] - t[m]) for m in re_))
    verdict = OK if worst < 0.01 else NOTE
    lines += ["## 2. Are our numbers computed correctly?", "",
              f"- Recomputed accuracy, precision, recall and F1 of all {len(runs)} runs from their confusion matrices.",
              f"- Largest difference to the stored values: {worst:.4f} points.", "",
              f"**{verdict}** – our metric code is {'correct' if verdict == OK else 'INCONSISTENT, check train.py'}.", ""]
    return verdict


# --------------------------------------------------------------------------- question 3
def check_vs_paper(runs, lines):
    lines += ["## 3. Our reproduction vs. the paper (6 classes, NLOS test set)", "",
              "| Metric | Paper (10 runs) | Ours | Difference | p-value (Welch t-test) | Ranges overlap? |",
              "| --- | --- | --- | --- | --- | --- |"]
    verdicts = []
    for m, (pm, ps) in PAPER["nlos"].items():
        v = np.array([r["test"]["test:DP_NLOS"][m] for r in runs])
        om, os_ = v.mean(), v.std(ddof=1)
        p = stats.ttest_ind_from_stats(pm, ps, RUNS, om, os_, len(v), equal_var=False).pvalue
        overlap = (om - os_) <= (pm + ps) and (pm - ps) <= (om + os_)
        verdicts.append(p >= 0.05 or overlap)
        lines.append(f"| {m} | {pm:.2f} ± {ps:.1f} | {om:.2f} ± {v.std():.1f} | {om - pm:+.2f} | {p:.3f} | {'yes' if overlap else 'no'} |")
    acc = [r["test"]["test:DP_NLOS"]["accuracy"] for r in runs]
    n_test = int(np.asarray(runs[0]["test"]["test:DP_NLOS"]["confusion_matrix"]).sum())
    wrong = [round(n_test * (1 - a / 100)) for a in acc]
    paper_wrong = round(n_test * RUNS * (1 - PAPER["nlos"]["accuracy"][0] / 100))
    lines += ["", f"- Our single runs: {', '.join(f'{a:.1f}' for a in acc)} %.",
              f"- Wrong answers per run: {wrong} → {sum(wrong)} of {n_test * len(runs)} in total; "
              f"the paper's mean means ≈ {paper_wrong} of {n_test * RUNS}.",
              f"- The difference is about {(sum(wrong) - paper_wrong) / len(runs):.1f} extra wrong image(s) per run.",
              "- Rule used: p ≥ 0.05 or overlapping mean ± std ranges → not a real difference.",
              "- ± shown as in the documentation (population std); the t-test uses the sample std.", ""]
    verdict = OK if all(verdicts) else NOTE
    lines += [f"**{verdict}** – {'our result is not significantly different from the paper: the paper accuracy is reproduced.' if verdict == OK else 'a significant difference remains on at least one metric.'}", ""]
    return verdict


# --------------------------------------------------------------------------- question 4
def check_split(data, results, lines):
    split = {name: read_labels(data / f) for name, f in
             [("train", "trainLabels.csv"), ("val", "validationLabels.csv"), ("test", "testLabels.csv")]}
    train_ids = {i for i, _ in split["train"]}
    test_ids = [i for i, _ in split["test"]]
    near = sum((i - 1 in train_ids) or (i + 1 in train_ids) for i in test_ids)
    lines += ["## 4. Is the paper's test set too easy?", "",
              f"- Each class is one continuous recording, cut into 4-s images; file numbers follow recording order.",
              f"- {near} of {len(test_ids)} test images ({100 * near / len(test_ids):.0f} %) have the image recorded right before "
              f"or after them in the training set → train and test are very similar clips."]
    cl = sorted(list(results.glob("classical/DP_NLOS_multi_*/results.json")))
    verdict = NOTE if near / len(test_ids) > 0.5 else OK
    if cl:
        c = json.loads(cl[-1].read_text())
        lines += ["- Fair test: cut each recording into 5 time blocks, train on 4, test on the unseen 5th (classical ML):", "",
                  "| Model | Paper split | Time-blocked |", "| --- | --- | --- |"]
        drops = []
        for name, v in c.items():
            ps = np.mean([x["accuracy"] for x in v["paper_split"]]); bl = v["blocked"]["accuracy"]
            drops.append(ps - bl)
            lines.append(f"| {name} | {ps:.2f} % | {bl:.2f} % |")
        lines += ["", f"- Accuracy drops by at most {max(drops):.2f} points on unseen time blocks → the high accuracy "
                  f"{'is NOT only caused by neighbouring clips' if max(drops) < 3 else 'partly comes from neighbouring clips'}."]
        if max(drops) < 3:
            verdict = OK
    else:
        lines.append("- (Run `python code/classical.py --task multi` to add the time-blocked comparison.)")
    lines += ["- Still not testable with this data: a new day or a new session (each class has only one session).", "",
              f"**{verdict}** – {'the split is optimistic but the result survives a time-blocked test.' if verdict == OK else 'the paper split is optimistic; treat 97.89 % as an upper bound.'}", ""]
    return verdict


# --------------------------------------------------------------------------- question 5
def check_los(runs, lines):
    v = [r["test"].get("test:DP_LOS", {}).get("accuracy") for r in runs]
    v = np.array([x for x in v if x is not None])
    lines.append("## 5. Cross-test: trained through walls (NLOS), tested in the hallway (LOS)")
    lines.append("")
    if not len(v):
        lines += ["- No LOS results – run train.py with `--extra-test data/DP_LOS`.", ""]
        return NOTE
    pm, ps = PAPER["los"]["accuracy"]
    p = stats.ttest_ind_from_stats(pm, ps, RUNS, v.mean(), v.std(ddof=1), len(v), equal_var=False).pvalue
    verdict = OK if p >= 0.05 else NOTE
    lines += [f"- Paper {pm} ± {ps} %, ours {v.mean():.2f} ± {v.std():.1f} % (p = {p:.3f}); chance level for 6 classes ≈ 16.7 %.",
              "- Both show the same thing: a model trained in one place almost fails in another.", "",
              f"**{verdict}** – {'the paper' + chr(39) + 's cross-test is reproduced.' if verdict == OK else 'the cross-test differs.'}", ""]
    return verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/DP_NLOS")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/paper_check.md")
    args = ap.parse_args()
    data, results = Path(args.data), Path(args.results)
    if not (data / "testLabels.csv").exists() and Path("DP_NLOS/testLabels.csv").exists():
        data = Path("DP_NLOS")
    runs, files = find_runs(results)
    if not runs:
        raise SystemExit("No 6-class CNN results found. Run: python code/train.py --data data/DP_NLOS --task multi --extra-test data/DP_LOS")
    n_test = len(read_labels(data / "testLabels.csv"))

    lines = ["# Is the paper's 6-class accuracy right?", "",
             "Paper: Strohmayer & Kampel, ICVS 2023, Table 2 (p.47): accuracy 97.89 ± 2.0 % on DP_NLOS, 10 runs.",
             f"Our runs: {len(runs)} (from {', '.join(str(f.parent) for f in files)}).", ""]
    v = {"1 Numbers possible": check_paper_possible(n_test, lines),
         "2 Our math correct": check_our_math(runs, lines),
         "3 Reproduced": check_vs_paper(runs, lines),
         "4 Test set fair": check_split(data, results, lines),
         "5 Cross-test": check_los(runs, lines)}
    summary = ["## Summary", "", "| Check | Result |", "| --- | --- |"] + [f"| {k} | {r} |" for k, r in v.items()] + [""]
    lines[5:5] = summary
    text = "\n".join(lines)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
