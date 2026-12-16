"""Reproduces every number, table and figure in the paper.  Usage: python src/run_experiments.py"""
import argparse, csv, hashlib, html, platform
from pathlib import Path

import imblearn, matplotlib, numpy as np, pandas as pd, scipy, sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import LinearSVC
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED, K, R = 42, 5, 5
ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1", "ap"]
CONFIGS = {  # name: (classifier, class_weight, use_smote)
    "LR None": ("lr", None, False), "LR Weighted": ("lr", "balanced", False),
    "LR SMOTE": ("lr", None, True), "SVM None": ("svm", None, False),
    "SVM Weighted": ("svm", "balanced", False), "SVM SMOTE": ("svm", None, True)}


def load(path, strict=False):
    """strict=False reproduces the study's loader (pandas default quoting: 5,572 rows).
    strict=True keeps all 5,574 lines of the UCI file (sensitivity check)."""
    kw = {"quoting": csv.QUOTE_NONE} if strict else {}
    raw = pd.read_csv(path, sep="\t", names=["label", "text"], **kw)
    return raw, raw.drop_duplicates().reset_index(drop=True)


def build(kind, weight, smote):
    clf = (LogisticRegression(max_iter=1000, class_weight=weight, random_state=SEED)
           if kind == "lr" else LinearSVC(class_weight=weight, random_state=SEED))
    steps = [("tfidf", TfidfVectorizer())]
    if smote:  # imblearn resamples only during fit, i.e. training folds only
        steps.append(("smote", SMOTE(random_state=SEED)))
    return Pipeline(steps + [("clf", clf)])


def evaluate(df):
    X, y = df.text.to_numpy(), (df.label == "spam").to_numpy().astype(int)
    splits = list(RepeatedStratifiedKFold(n_splits=K, n_repeats=R, random_state=SEED).split(X, y))
    rows, preds = [], {n: np.zeros((R, len(y)), int) for n in CONFIGS}
    for name, cfg in CONFIGS.items():
        for i, (tr, te) in enumerate(splits):
            m = build(*cfg).fit(X[tr], y[tr])
            p = m.predict(X[te])
            s = m.decision_function(X[te])
            preds[name][i // K, te] = p
            rows.append(dict(config=name, repeat=i // K + 1, fold=i % K + 1,
                             accuracy=accuracy_score(y[te], p), precision=precision_score(y[te], p),
                             recall=recall_score(y[te], p), f1=f1_score(y[te], p),
                             macro_f1=f1_score(y[te], p, average="macro"),
                             ap=average_precision_score(y[te], s)))
    return X, y, pd.DataFrame(rows), preds


def corrected_t(diff):
    """Nadeau-Bengio corrected resampled t-test; test/train size ratio = 1/(K-1)."""
    n = len(diff)
    t = diff.mean() / np.sqrt((1 / n + 1 / (K - 1)) * diff.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * np.asarray(p)[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def tests(folds):
    get = lambda c, m: folds[folds.config == c][m].to_numpy()
    out = []
    families = {"primary": [("Weighted", "None")],
                "secondary": [("SMOTE", "None"), ("SMOTE", "Weighted")]}
    for fam, pairs in families.items():
        rows = []
        for a, b in pairs:
            for metric in ["recall", "f1"]:
                for clf in ["LR", "SVM"]:
                    d = get(f"{clf} {a}", metric) - get(f"{clf} {b}", metric)
                    t, p = corrected_t(d)
                    rows.append(dict(family=fam, classifier=clf, comparison=f"{a} - {b}",
                                     metric=metric, diff=d.mean(), t=t, p_raw=p))
        for r, p in zip(rows, holm([r["p_raw"] for r in rows])):
            r["p_holm"] = p
        out += rows
    return pd.DataFrame(out)


LENGTH_BINS = [("Short (1-50)", 1, 50), ("Medium (51-100)", 51, 100), ("Long (101+)", 101, 10**6)]


def error_analysis(X, y, preds):
    length = np.array([len(t) for t in X])
    err, by_len, often = [], [], np.zeros(len(y), bool)
    for name, p in preds.items():
        fn, fp = (y == 1) & (p == 0), (y == 0) & (p == 1)
        err.append(dict(config=name, avg_fn=fn.sum(1).mean(), avg_fp=fp.sum(1).mean(),
                        unique_spam_missed=fn.any(0).sum(), unique_ham_flagged=fp.any(0).sum(),
                        avg_tn=((y == 0) & (p == 0)).sum(1).mean(),
                        avg_tp=((y == 1) & (p == 1)).sum(1).mean()))
        often |= (p != y).sum(0) >= 3
        for label, lo, hi in LENGTH_BINS:
            b = (length >= lo) & (length <= hi)
            by_len.append(dict(config=name, length=label, n_ham=(b & (y == 0)).sum(),
                               n_spam=(b & (y == 1)).sum(),
                               error_rate=(p[:, b] != y[b]).mean() * 100,
                               fnr=(p[:, b & (y == 1)] == 0).mean() * 100,
                               fpr=(p[:, b & (y == 0)] == 1).mean() * 100))
    # count "repeatedly misclassified" over the four original configurations
    original = [n for n in preds if "SMOTE" not in n]
    repeated = np.any([(preds[n] != y).sum(0) >= 3 for n in original], axis=0)
    hard = pd.DataFrame({"label": np.where(y == 1, "spam", "ham"), "text": X,
                         **{n: (preds[n] != y).sum(0) for n in preds}})[repeated]
    return pd.DataFrame(err), pd.DataFrame(by_len), hard


# ---------- figures (Okabe-Ito colours, safe for colour-blind readers) ----------
C_NONE, C_WEIGHT, C_SMOTE = "#0072B2", "#E69F00", "#009E73"
STRAT = [("None", C_NONE, "o"), ("Weighted", C_WEIGHT, "s"), ("SMOTE", C_SMOTE, "^")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "legend.frameon": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)


def figures(df, folds, err, by_len):
    ham, spam = df[df.label == "ham"].text, df[df.label == "spam"].text
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    bars = ax[0].bar(["Ham", "Spam"], [len(ham), len(spam)], color=["#777777", "#CC79A7"], width=.6)
    ax[0].bar_label(bars, fmt="%d")
    ax[0].set(ylabel="Messages", title="(a) Class distribution")
    ax[1].boxplot([ham.str.len(), spam.str.len()], tick_labels=["Ham", "Spam"],
                  flierprops=dict(markersize=2))
    ax[1].set(ylabel="Characters", title="(b) Message length")
    save(fig, "fig1_dataset.pdf")

    from sklearn.feature_extraction.text import CountVectorizer
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
    for a, txt, c, title in [(ax[0], ham, "#777777", "(a) Ham"), (ax[1], spam, "#CC79A7", "(b) Spam")]:
        v = CountVectorizer(stop_words="english")
        n = np.asarray(v.fit_transform(txt.map(html.unescape)).sum(0)).ravel()  # &lt; &gt; -> < >
        top = pd.Series(n, index=v.get_feature_names_out()).sort_values(ascending=False, kind="stable").head(15)[::-1]
        a.barh(top.index, top.values, color=c)
        a.set(title=title, xlabel="Occurrences")
    save(fig, "fig2_words.pdf")

    names = {"precision": "Spam precision", "recall": "Spam recall", "f1": "Spam F1"}
    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(3)
    for ci, clf in enumerate(["LR", "SVM"]):
        for j, (s, c, mk) in enumerate(STRAT):
            v = folds[folds.config == f"{clf} {s}"][list(names)] * 100
            ax.errorbar(x + (ci - .5) * .36 + (j - 1) * .1, v.mean(), v.std(ddof=0), fmt=mk, color=c,
                        mfc=c if clf == "SVM" else "white", capsize=2,
                        label=f"{clf} {s}")
    ax.set_xticks(x, names.values())
    ax.set(ylabel="Percent (mean ± SD, 25 folds)")
    ax.grid(axis="y", alpha=.3)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.22), fontsize=8)
    save(fig, "fig3_metrics.pdf")

    fig, ax = plt.subplots(2, 3, figsize=(7, 4.4))
    for a, name in zip(ax.ravel(), CONFIGS):
        e = err[err.config == name].iloc[0]
        m = np.array([[e.avg_tn, e.avg_fp], [e.avg_fn, e.avg_tp]])
        share = m / m.sum(1, keepdims=True)
        a.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center",
                       color="white" if share[i, j] > .5 else "black")
        a.set_xticks([0, 1], ["Ham", "Spam"])
        a.set_yticks([0, 1], ["Ham", "Spam"])
        a.set(title=name, xlabel="Predicted", ylabel="Actual")
    save(fig, "fig4_confusion.pdf")

    fig, ax = plt.subplots(1, 3, figsize=(7, 2.9))
    for a, (col, title) in zip(ax, [("error_rate", "(a) Overall error"), ("fnr", "(b) False negative"),
                                    ("fpr", "(c) False positive")]):
        for clf, ls in [("LR", "--"), ("SVM", "-")]:
            for s, c, mk in STRAT:
                d = by_len[by_len.config == f"{clf} {s}"]
                a.plot(["Short", "Medium", "Long"], d[col], ls=ls, color=c, marker=mk, ms=4,
                       label=f"{clf} {s}")
        a.set(title=title, ylabel="Rate (%)", xlabel="Message length")
        a.set_ylim(bottom=0)
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=6, loc="upper center", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(FIG / "fig5_length.pdf")
    plt.close(fig)


def summarise(folds):
    g = folds.groupby("config", sort=False)[METRICS]
    mean, sd = g.mean() * 100, g.std(ddof=0) * 100  # population SD over the 25 folds
    return mean.map("{:.2f}".format) + " ± " + sd.map("{:.2f}".format)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "sms.tsv", type=Path)
    args = ap.parse_args()
    RES.mkdir(exist_ok=True), FIG.mkdir(exist_ok=True)
    print("python", platform.python_version(), "| sklearn", sklearn.__version__, "| imblearn",
          imblearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__,
          "| scipy", scipy.__version__, "| matplotlib", matplotlib.__version__)
    print("data sha256", hashlib.sha256(args.data.read_bytes()).hexdigest())
    for tag, strict in [("", False), ("_all_lines", True)]:
        raw, df = load(args.data, strict)
        print(f"\n=== {'strict loader' if strict else 'main loader'}: {len(raw)} rows, "
              f"{len(df)} unique, {dict(df.label.value_counts())}")
        X, y, folds, preds = evaluate(df)
        table, sig = summarise(folds), tests(folds)
        folds.to_csv(RES / f"fold_metrics{tag}.csv", index=False)
        table.to_csv(RES / f"summary{tag}.csv")
        sig.to_csv(RES / f"statistical_tests{tag}.csv", index=False)
        print(table.to_string())
        print(sig.to_string(index=False))
        if not strict:
            err, by_len, hard = error_analysis(X, y, preds)
            err.to_csv(RES / "errors.csv", index=False)
            by_len.to_csv(RES / "errors_by_length.csv", index=False)
            hard.to_csv(RES / "hard_messages.csv", index=False)
            print(err.to_string(index=False))
            print(by_len.to_string(index=False))
            print("messages misclassified in >=3 of 5 repeats (4 original configs):", len(hard),
                  dict(hard.label.value_counts()))
            print(df.text.str.len().groupby(df.label).mean().round(2).to_dict())
            figures(df, folds, err, by_len)


if __name__ == "__main__":
    main()
