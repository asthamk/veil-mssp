#!/usr/bin/env python3
"""
Check the headline claim of
  A. Rosay, K. Riou, F. Carlier, P. Leroux, "Multi-layer perceptron for network intrusion
  detection: From a study on two recent data sets to deployment on automotive processor",
  Annals of Telecommunications 77, 371-394 (2022), doi:10.1007/s12243-021-00852-0  (Springer)

CLAIM (from the abstract): on CIC-IDS2017 a multi-layer perceptron reaches accuracy > 99% and a
false positive rate < 0.5%, and beats traditional machine-learning algorithms.

WHAT I COULD NOT VERIFY: the paper is paywalled and I read only the abstract. The architecture,
preprocessing, train/test split and tuning below are NOT taken from the paper. Defaults are:
two hidden layers of 256 ReLU units, Adam, standardised features, stratified 80/20 split
(I saw a 2x256 architecture reported in a search result; unverified). The paper's reference list
cites Adam, random-search hyperparameter optimisation, SMOTE, the Matthews correlation
coefficient and self-normalising networks, which suggests (does not confirm) they were used here;
this script offers random search (--random-search) and MCC, and does not use SMOTE.
So a result above or below the claim tells you about THIS setup, not about the paper's exact one.

Data: the 'MachineLearningCVE' CSV files of CIC-IDS2017 (Canadian Institute for Cybersecurity,
free download). This is a CPU-only script (scikit-learn), no GPU needed.

Usage:
    pip install scikit-learn pandas numpy
    python 3_rosay_mlp_cicids2017.py --data-dir /content/MachineLearningCVE
    python 3_rosay_mlp_cicids2017.py --data-dir ... --max-rows 0           # use every row (slow)
    python 3_rosay_mlp_cicids2017.py --data-dir ... --random-search 8      # small hyperparameter search
    python 3_rosay_mlp_cicids2017.py --data-dir ... --task multiclass

STATUS: tested end to end on synthetic CIC-IDS2017-shaped CSVs only, never on the real files.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

NON_FEATURES = {"Flow ID", "Source IP", "Destination IP", "Timestamp", "Source Port", "SimillarHTTP"}


def say(*a):
    print(*a, flush=True)


def load_cic(data_dir, task, min_class):
    import pandas as pd
    files = sorted(Path(data_dir).rglob("*.csv"))
    if not files:
        sys.exit(f"no CSV files found under {data_dir}")
    frames = []
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    del frames
    label = df["Label"].astype(str).str.strip()
    feats = df.drop(columns=["Label"] + [c for c in NON_FEATURES if c in df.columns])
    feats = feats.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    ok = feats.notna().all(axis=1).to_numpy()
    feats, label = feats[ok], label[ok]
    dup = feats.assign(_y=label.to_numpy()).duplicated().to_numpy()
    feats, label = feats[~dup], label[~dup]
    nun = feats.nunique()
    feats = feats.drop(columns=nun[nun <= 1].index)
    if task == "binary":
        y, classes = (label.to_numpy() != "BENIGN").astype(np.int64), ["BENIGN", "ATTACK"]
    else:
        vc = label.value_counts()
        keep = label.isin(vc[vc >= min_class].index).to_numpy()
        feats, label = feats[keep], label[keep]
        classes = sorted(label.unique())
        y = label.map({c: i for i, c in enumerate(classes)}).to_numpy().astype(np.int64)
    say(f"usable rows: {len(feats):,} | features: {feats.shape[1]} | classes: {len(classes)}")
    return feats.to_numpy(dtype=np.float32), y, classes


def metrics(y_true, y_pred, n_classes):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score
    avg = "binary" if n_classes == 2 else "macro"
    m = {"accuracy": accuracy_score(y_true, y_pred),
         "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
         "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
         "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
         "mcc": matthews_corrcoef(y_true, y_pred)}
    if n_classes == 2:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        m["fpr"] = fp / max(fp + tn, 1)
    return {k: float(v) for k, v in m.items()}


def make_mlp(hidden, alpha, lr, max_iter, seed):
    from sklearn.neural_network import MLPClassifier
    return MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=alpha,
                         learning_rate_init=lr, batch_size=256, max_iter=max_iter, early_stopping=True,
                         validation_fraction=0.1, n_iter_no_change=5, random_state=seed)


def random_search(Xtr, ytr, n_trials, max_iter, seed, n_classes):
    """Small random search, scored by MCC on a held-out validation slice of the TRAINING data."""
    from sklearn.model_selection import train_test_split
    rng = np.random.default_rng(seed)
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=seed)
    if len(Xa) > 50000:  # keep the search cheap
        keep = rng.choice(len(Xa), 50000, replace=False)
        Xa, ya = Xa[keep], ya[keep]
    layouts = [(128, 128), (256, 256), (256, 128), (512, 256), (256, 256, 128)]
    best, best_cfg = -2.0, None
    for t in range(n_trials):
        cfg = {"hidden": layouts[rng.integers(len(layouts))], "alpha": float(10 ** rng.uniform(-6, -3)),
               "lr": float(10 ** rng.uniform(-4, -2.5))}
        m = make_mlp(cfg["hidden"], cfg["alpha"], cfg["lr"], max_iter, seed).fit(Xa, ya)
        mcc = metrics(yv, m.predict(Xv), n_classes)["mcc"]
        say(f"  search {t + 1}/{n_trials}: {cfg} -> validation MCC {mcc:.4f}")
        if mcc > best:
            best, best_cfg = mcc, cfg
    say(f"  best config: {best_cfg}")
    return best_cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--task", choices=["binary", "multiclass"], default="binary",
                    help="binary = benign vs attack (the false positive rate is defined for this)")
    ap.add_argument("--max-rows", type=int, default=300000, help="stratified subsample; 0 = use all rows")
    ap.add_argument("--hidden", default="256,256", help="hidden layer sizes, e.g. 256,256")
    ap.add_argument("--alpha", type=float, default=1e-4, help="L2 penalty")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-iter", type=int, default=50)
    ap.add_argument("--random-search", type=int, default=0, help="number of random-search trials (0 = off)")
    ap.add_argument("--classical", nargs="+", default=["rf", "dt", "nb"], choices=["rf", "dt", "nb", "knn"])
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--min-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    X, y, classes = load_cic(a.data_dir, a.task, a.min_class)
    n_classes = len(classes)
    if a.max_rows and len(X) > a.max_rows:
        X, _, y, _ = train_test_split(X, y, train_size=a.max_rows, stratify=y, random_state=a.seed)
        say(f"subsampled to {len(X):,} rows (use --max-rows 0 for all)")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=a.test_frac, stratify=y, random_state=a.seed)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    say(f"train {len(Xtr):,} | test {len(Xte):,}")

    results = {}
    hidden, alpha, lr = tuple(int(h) for h in a.hidden.split(",")), a.alpha, a.lr
    if a.random_search:
        say("random search:")
        cfg = random_search(Xtr, ytr, a.random_search, a.max_iter, a.seed, n_classes)
        hidden, alpha, lr = cfg["hidden"], cfg["alpha"], cfg["lr"]

    t0 = time.time()
    mlp = make_mlp(hidden, alpha, lr, a.max_iter, a.seed).fit(Xtr, ytr)
    results["MLP"] = {**metrics(yte, mlp.predict(Xte), n_classes), "seconds": round(time.time() - t0, 1),
                      "epochs": int(mlp.n_iter_), "hidden": list(hidden)}

    makers = {"rf": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=a.seed),
              "dt": lambda: DecisionTreeClassifier(random_state=a.seed),
              "nb": lambda: GaussianNB(),
              "knn": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1)}
    for name in a.classical:
        t0 = time.time()
        m = makers[name]().fit(Xtr, ytr)
        results[name.upper()] = {**metrics(yte, m.predict(Xte), n_classes), "seconds": round(time.time() - t0, 1)}

    cols = ["accuracy", "precision", "recall", "f1", "mcc"] + (["fpr"] if n_classes == 2 else [])
    say("\n" + f"{'model':6s} " + " ".join(f"{c:>9s}" for c in cols))
    for name, r in results.items():
        say(f"{name:6s} " + " ".join(f"{r[c]:9.4f}" for c in cols))

    r = results["MLP"]
    say("\nclaim check (paper's abstract, binary detection on CIC-IDS2017):")
    say(f"  accuracy > 99%   : {'yes' if r['accuracy'] > 0.99 else 'NO'} ({100 * r['accuracy']:.2f}%)")
    if n_classes == 2:
        say(f"  FPR < 0.5%       : {'yes' if r['fpr'] < 0.005 else 'NO'} ({100 * r['fpr']:.3f}%)")
    best_classical = max((k for k in results if k != "MLP"), key=lambda k: results[k]["accuracy"], default=None)
    if best_classical:
        say(f"  MLP beats classical: {'yes' if r['accuracy'] > results[best_classical]['accuracy'] else 'NO'} "
            f"(best classical here: {best_classical} at {100 * results[best_classical]['accuracy']:.2f}%)")
    Path("rosay_results.json").write_text(json.dumps(results, indent=1))
    say("saved rosay_results.json")


if __name__ == "__main__":
    main()
