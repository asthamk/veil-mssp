#!/usr/bin/env python3
"""
MSSP shared threat-detection model: DP-SGD as a defense against membership inference.
Dataset: CIC-IDS2017 (the 'MachineLearningCVE' CSV files from the Canadian Institute for Cybersecurity).

One file, one subcommand per project phase:
  prep      Phase 2   clean the CSVs, build member / non-member / test splits
  baseline  Phase 2-3 non-private MLP + KNN/DT/NB baselines + loss-threshold membership inference
  dpsgd     Phase 4-5 DP-SGD sweep over epsilon; --clipping flat | per_layer | dc_p | dc_e; MIA after each run
  serve     Phase 7   FastAPI prediction API with privacy-aware request logging
  blackbox  Phase 8   membership inference using only API queries
  monitor   Phase 9   flag API keys whose query pattern looks like an attack

Install:   pip install torch opacus scikit-learn pandas numpy fastapi uvicorn requests
Colab run order:
  python 1_mssp_dpsgd_project.py prep     --csv-dir /content/MachineLearningCVE
  python 1_mssp_dpsgd_project.py baseline
  python 1_mssp_dpsgd_project.py dpsgd --clipping flat
  python 1_mssp_dpsgd_project.py dpsgd --clipping per_layer
  python 1_mssp_dpsgd_project.py dpsgd --clipping dc_e          # DC-SGD-E (no extra hyperparameter)
  python 1_mssp_dpsgd_project.py dpsgd --clipping dc_p          # DC-SGD-P (percentile --dc-p, default 0.5)
  python 1_mssp_dpsgd_project.py dpsgd --clipping flat --engine manual   # sanity check, see CAVEATS
  python 1_mssp_dpsgd_project.py serve --model models/dp_per_layer_eps4_s0.pt
  python 1_mssp_dpsgd_project.py blackbox --url http://localhost:8000/predict
  python 1_mssp_dpsgd_project.py monitor

STATUS: prep, baseline --classical-only, monitor and the numpy part of DC-SGD were tested on synthetic data.
The PyTorch / Opacus / FastAPI parts were NOT run when this file was written.
Read the CAVEATS section at the bottom of this docstring before trusting any number.

CAVEATS
- The member / non-member design: members = the training set, non-members = an equally
  sized set never used in training. If the baseline model generalizes well (test accuracy
  about equal to train accuracy) the attack AUC will sit near 0.5 and there is nothing for
  DP-SGD to fix. Shrink --train-size and/or raise --epochs until the baseline AUC is
  clearly above 0.5 before reading anything into the DP-SGD comparison.
- Opacus ships its own per-layer clipping (clipping="per_layer"). This file uses it. The
  project's contribution is therefore the EVALUATION of per-layer vs flat clipping on this
  dataset under a membership-inference attack, not a new clipping algorithm.
- Per-layer thresholds are split so their 2-norm equals --max-grad-norm, which keeps the
  sensitivity (and so the noise scale) equal to flat clipping at the same value. This
  relies on Opacus using the 2-norm of the thresholds for noise; the script prints the
  effective norm Opacus reports so you can check it.
- DC-SGD (dc_p, dc_e) is MY implementation of Algorithms 1-4 of Wei et al. (IEEE TIFS 2025); the authors
  released no code. It runs on a hand-written DP-SGD loop (Poisson sampling, per-example gradients from
  Opacus' GradSampleModule, Opacus' RDP accountant), not on PrivacyEngine, because the clipping threshold
  changes every step. To check that loop, run `dpsgd --clipping flat --engine manual` and compare it with
  `--clipping flat`: at the same epsilon the accuracy and attack AUC should be close. If they are not, do not
  trust the dc_p / dc_e numbers.
- DC-SGD on this data needed a fix (diagnosed with a numpy proxy, see the study notes, section 7). Most flows are
  easy, so the typical gradient norm shrinks by 4-5 orders of magnitude during training and C (which follows it) shrinks
  with it. Adam's second-moment memory (beta2=0.999) then lags the shrinking gradient scale and the updates stall: the
  model predicts "benign" for everything (accuracy = benign share, F1 = 0). The default is therefore my modification:
  the noisy gradient is divided by the current C before Adam sees it. C comes from earlier private releases, so this
  is post-processing and costs no privacy. `--no-normalize-by-c` gives the paper-faithful version for comparison
  (results go to dpsgd_dc_*_nonorm.json). In the proxy this recovers most of the loss but stays a little below flat
  clipping, so do not expect DC-SGD to win here. Numerical floors keep C and the histogram range from underflowing to 0.
- Privacy for DC-SGD: the accountant is charged the TOTAL noise multiplier sigma; training noise is
  sigma_T = (sigma^-2 - sigma_H^-2)^(-1/2) (Theorem 2) and the histogram gets sigma_H (5, or 8 / 12 for large
  sigma, as in the paper). The privacy cost of tuning hyperparameters is not modelled, as in the paper's
  Tables IV-V. The percentile p for dc_p must be tuned (the paper's grid is in its supplement, which I have
  not seen); dc_e needs no tuning. Algorithm 2 in the paper prints max(n-1, ...) where min(b-1, ...) is meant.
- CIC-IDS2017 contains many near-duplicate flows. Only exact duplicates are removed, so
  non-members can sit very close to members, which makes membership inference harder.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

DATA, MODELS, RESULTS = Path("data"), Path("models"), Path("results")
NON_FEATURES = {"Flow ID", "Source IP", "Destination IP", "Timestamp", "Source Port", "SimillarHTTP"}


def say(*a):
    print(*a, flush=True)


# =============================================================== metrics (numpy / sklearn only)
def clf_metrics(y_true, y_pred, n_classes):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
    out = {"accuracy": float(accuracy_score(y_true, y_pred))}
    avg = "binary" if n_classes == 2 else "macro"
    out["precision"] = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
    out["f1"] = float(f1_score(y_true, y_pred, average=avg, zero_division=0))
    if n_classes == 2:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["fpr"] = float(fp / max(fp + tn, 1))
    return out


def mia_from_losses(loss_members, loss_nonmembers):
    """Loss-threshold attack: a LOWER loss means 'more likely a training member'."""
    from sklearn.metrics import roc_auc_score, roc_curve
    labels = np.r_[np.ones(len(loss_members)), np.zeros(len(loss_nonmembers))]
    scores = -np.r_[loss_members, loss_nonmembers]
    fpr, tpr, _ = roc_curve(labels, scores)
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "balanced_acc": float(np.max((tpr + 1 - fpr) / 2)),
        "tpr_at_1pct_fpr": float(np.interp(0.01, fpr, tpr)),
    }


def run_classical(d, names, n_classes):
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    makers = {"knn": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
              "dt": lambda: DecisionTreeClassifier(random_state=0),
              "nb": lambda: GaussianNB()}
    out = {}
    for n in names:
        t0 = time.time()
        m = makers[n]().fit(d["X_tr"], d["y_tr"])
        out[n] = clf_metrics(d["y_te"], m.predict(d["X_te"]), n_classes)
        out[n]["seconds"] = round(time.time() - t0, 1)
        say(f"  {n.upper():4s} " + " ".join(f"{k}={v:.4f}" for k, v in out[n].items() if k != "seconds"))
    return out


# =============================================================== Phase 2: data
def read_cic_clean(csv_dir, dedupe):
    """Memory-light loader: every CSV is converted to float32 as it is read. Drops rows with NaN/Infinity,
    the duplicated header-length column, ID columns and constant features; optionally drops exact duplicate
    rows (same features and label), found with row hashes instead of a full-table comparison."""
    import pandas as pd
    files = sorted(Path(csv_dir).rglob("*.csv"))
    if not files:
        sys.exit(f"no CSV files found under {csv_dir}")
    parts, labs, hashes, names = [], [], [], None
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]  # CIC headers have leading spaces
        if "Label" not in df.columns:
            sys.exit(f"no 'Label' column in {f.name}")
        lab = df["Label"].astype(str).str.strip()
        drop = ["Label"] + [c for c in NON_FEATURES if c in df.columns] + [c for c in df.columns if c.endswith(".1")]
        X = df.drop(columns=drop).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        ok = (X.notna().all(axis=1) & (lab.str.lower() != "nan")).to_numpy()
        X, lab = X[ok], lab[ok]
        if names is None:
            names = list(X.columns)
        elif list(X.columns) != names:
            X = X[names]
        if dedupe:
            hashes.append(pd.util.hash_pandas_object(X, index=False).to_numpy()
                          ^ pd.util.hash_pandas_object(lab, index=False).to_numpy())
        parts.append(X.to_numpy(dtype=np.float32))
        labs.append(lab.to_numpy())
        say(f"read {f.name}: {len(df):,} rows, {len(lab):,} kept")
        del df, X
    X, lab = np.concatenate(parts), np.concatenate(labs)
    del parts, labs
    say(f"after removing NaN/Infinity/empty rows: {len(X):,}")
    if dedupe:
        h = np.concatenate(hashes)
        _, first = np.unique(h, return_index=True)
        keep = np.zeros(len(h), dtype=bool)
        keep[first] = True
        X, lab = X[keep], lab[keep]
        say(f"after removing exact duplicates: {len(X):,}")
    lo, hi = X.min(axis=0), X.max(axis=0)
    const = [n for n, l, h_ in zip(names, lo, hi) if l == h_]
    X = X[:, lo != hi]
    names = [n for n in names if n not in set(const)]
    return X, lab, names, const


def cmd_prep(a):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, label, names, const = read_cic_clean(a.csv_dir, dedupe=True)  # duplicates would blur members vs non-members
    say(f"constant features dropped: {len(const)} | features kept: {len(names)}")
    if a.task == "binary":
        classes = ["BENIGN", "ATTACK"]
        y = (label != "BENIGN").astype(np.int64)
    else:
        cls, cnt = np.unique(label, return_counts=True)
        keep = np.isin(label, cls[cnt >= a.min_class])
        X, label = X[keep], label[keep]
        classes, y = np.unique(label, return_inverse=True)
        classes, y = [str(c) for c in classes], y.astype(np.int64)
        say(f"classes kept ({len(classes)}): {classes}")
    need = 2 * a.train_size + 1000
    if len(X) < need:
        sys.exit(f"only {len(X):,} usable rows, need at least {need:,}; lower --train-size")

    idx = np.arange(len(X))
    i_tr, rest = train_test_split(idx, train_size=a.train_size, stratify=y, random_state=a.seed)
    i_non, rest = train_test_split(rest, train_size=a.train_size, stratify=y[rest], random_state=a.seed)
    if len(rest) > a.test_size:
        rest = train_test_split(rest, train_size=a.test_size, stratify=y[rest], random_state=a.seed)[0]
    i_te = rest

    scaler = StandardScaler().fit(X[i_tr])  # fit on the training members only
    sc = lambda ix: scaler.transform(X[ix]).astype(np.float32)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "split.npz", X_tr=sc(i_tr), y_tr=y[i_tr], X_non=sc(i_non), y_non=y[i_non],
                        X_te=sc(i_te), y_te=y[i_te])
    meta = {"task": a.task, "classes": classes, "features": names,
            "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "train_size": a.train_size}
    (DATA / "meta.json").write_text(json.dumps(meta, indent=1))
    say(f"saved data/split.npz: members {len(i_tr):,} | non-members {len(i_non):,} | test {len(i_te):,}")
    say(f"class balance in members: {np.bincount(y[i_tr]).tolist()}")


def load_split():
    if not (DATA / "split.npz").exists():
        sys.exit("run the 'prep' step first")
    d = dict(np.load(DATA / "split.npz"))
    meta = json.loads((DATA / "meta.json").read_text())
    return d, meta


# =============================================================== torch helpers
def make_mlp(in_dim, n_out, hidden=(128, 64), dropout=0.3):
    import torch.nn as nn
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers += [nn.Dropout(dropout), nn.Linear(prev, n_out)]  # no BatchNorm: Opacus cannot use it
    return nn.Sequential(*layers)


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_logits(model, X, dev, chunk=8192):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            out.append(model(torch.from_numpy(X[i:i + chunk]).to(dev)).cpu())
    return torch.cat(out)


def per_sample_loss(model, X, y, dev):
    import torch
    import torch.nn.functional as F
    return F.cross_entropy(predict_logits(model, X, dev), torch.from_numpy(y), reduction="none").numpy()


def eval_and_attack(model, d, n_classes, dev, mia_n):
    pred = predict_logits(model, d["X_te"], dev).argmax(1).numpy()
    m = clf_metrics(d["y_te"], pred, n_classes)
    n = min(mia_n, len(d["X_tr"]), len(d["X_non"]))
    mia = mia_from_losses(per_sample_loss(model, d["X_tr"][:n], d["y_tr"][:n], dev),
                          per_sample_loss(model, d["X_non"][:n], d["y_non"][:n], dev))
    train_acc = float((predict_logits(model, d["X_tr"][:n], dev).argmax(1).numpy() == d["y_tr"][:n]).mean())
    return {**m, "train_acc": train_acc, **{f"mia_{k}": v for k, v in mia.items()}}


def save_ckpt(path, model, meta, extra):
    import torch
    MODELS.mkdir(exist_ok=True)
    under = getattr(model, "_module", model)  # unwrap Opacus' GradSampleModule
    first = next(m for m in under if hasattr(m, "in_features"))
    torch.save({"state_dict": under.state_dict(), "in_dim": first.in_features,
                "n_out": len(meta["classes"]), "hidden": [128, 64], **extra}, path)


# =============================================================== Phase 2-3: baseline + MIA
def cmd_baseline(a):
    d, meta = load_split()
    n_classes = len(meta["classes"])
    RESULTS.mkdir(exist_ok=True)
    res = {"classical": {}}
    say("classical baselines (same split):")
    res["classical"] = run_classical(d, a.classical, n_classes)
    if not a.classical_only:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
        torch.manual_seed(a.seed)
        dev = device()
        model = make_mlp(d["X_tr"].shape[1], n_classes).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        loader = DataLoader(TensorDataset(torch.from_numpy(d["X_tr"]), torch.from_numpy(d["y_tr"])),
                            batch_size=a.batch, shuffle=True)
        for ep in range(a.epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                F.cross_entropy(model(xb), yb).backward()
                opt.step()
        r = eval_and_attack(model, d, n_classes, dev, a.mia_n)
        res["mlp_nonprivate"] = r
        save_ckpt(MODELS / "baseline.pt", model, meta, {"epsilon": None})
        say("non-private MLP: " + " ".join(f"{k}={v:.4f}" for k, v in r.items()))
        if r["mia_auc"] < 0.55:
            say("NOTE: baseline attack AUC < 0.55. This model barely leaks, so DP-SGD has little to fix.\n"
                "      Try: prep --train-size 2000 and baseline --epochs 100, then re-run.")
    (RESULTS / "baseline.json").write_text(json.dumps(res, indent=1))
    say("saved results/baseline.json")


# =============================================================== Phase 4-5: DP-SGD
def allocate_clip(model, C, mode):
    """Per-tensor thresholds whose 2-norm equals C (same sensitivity as flat clipping at C)."""
    sizes = np.array([p.numel() for p in model.parameters() if p.requires_grad], dtype=float)
    w = np.ones(len(sizes)) if mode == "equal" else np.sqrt(sizes)
    w = w / np.linalg.norm(w)
    return [float(C * x) for x in w]


# ---- DC-SGD: Wei et al., "DC-SGD: Differentially Private SGD with Dynamic Clipping through Gradient Norm
# ---- Distribution Estimation", IEEE TIFS 20 (2025). My implementation of its Algorithms 1-4 (no code released).
# ---- numpy only, so the logic can be tested without PyTorch.
C_FLOOR = 1e-10  # numerical floor for the dynamic threshold


def default_sigma_h(sigma):
    """Histogram noise multiplier: the paper's default 5, raised to 8 / 12 when sigma is large (Sec. V-A)."""
    return 12.0 if sigma > 3 else 8.0 if sigma >= 2 else 5.0


def dc_histogram(norms, R, b, sigma_h, rng):
    """Algorithm 2. b bins over [0, R]; outliers go to the last bin; Gaussian noise on every bin.
    (The paper prints max(n-1, floor(bG/R)); its text says outliers go to the last bin, so min(b-1, ...).)"""
    idx = np.minimum(np.floor(b * np.asarray(norms) / R).astype(np.int64), b - 1)
    return np.bincount(idx, minlength=b).astype(np.float64) + rng.normal(0.0, sigma_h, size=b)


def adapt_percentile(Hn, C, R, b, p):
    """Algorithm 3 (DC-SGD-P): the new C is the midpoint of the bin where the cumulative count first reaches
    p of the total; the next range is 2C."""
    total = Hn.sum()
    if total <= 0:  # histogram swamped by noise: keep the current values
        return C, R
    s, c_new = 0.0, C
    for i in range(b):
        s += Hn[i]
        c_new = (i + 0.5) * R / b
        if s >= p * total:
            break
    c_new = max(float(c_new), C_FLOOR)  # never let C (and so R = 2C) underflow to 0
    return c_new, 2.0 * c_new


def adapt_expected_error(Hn, C, R, b, sigma_t, dim, B, max_rounds=60):
    """Algorithm 4 (DC-SGD-E): among 20 candidates 0.1C ... 2C pick the one minimising Eq. (4),
    variance sigma_T^2 C'^2 d / B^2 + bias (1/|B|) sum max(norm - C', 0)^2, with the bias estimated from bin
    midpoints. If the best candidate is at either end, repeat from it. Then update the range."""
    total = Hn.sum()
    if total <= 0:
        return C, R
    mids = (np.arange(b) + 0.5) * R / b
    for _ in range(max_rounds):
        cands = np.arange(1, 21) * C / 10.0
        bias = np.array([(Hn * np.maximum(mids - c, 0.0) ** 2).sum() / total for c in cands])
        err = sigma_t ** 2 * cands ** 2 * dim / B ** 2 + bias
        k = int(np.argmin(err))
        C = max(float(cands[k]), C_FLOOR)
        if k not in (0, 19):
            break
    if Hn[b - 1] >= 0.5 * total:  # range too narrow
        R = 2.0 * R
    elif Hn[b // 2:].sum() <= total / b:  # range too wide
        R = 0.5 * R
    return C, max(R, 2.0 * C_FLOOR)


def train_opacus(d, n_classes, eps, delta, a, seed, dev):
    """Static clipping through Opacus' PrivacyEngine: flat or per_layer."""
    import torch
    import torch.nn.functional as F
    from opacus import PrivacyEngine
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_mlp(d["X_tr"].shape[1], n_classes).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loader = DataLoader(TensorDataset(torch.from_numpy(d["X_tr"]), torch.from_numpy(d["y_tr"])),
                        batch_size=a.batch, shuffle=True)
    clip = allocate_clip(model, a.max_grad_norm, a.alloc) if a.clipping == "per_layer" else a.max_grad_norm
    engine = PrivacyEngine(accountant="rdp")
    try:
        model, opt, loader = engine.make_private_with_epsilon(
            module=model, optimizer=opt, data_loader=loader, target_epsilon=eps, target_delta=delta,
            epochs=a.epochs, max_grad_norm=clip, clipping=a.clipping)
    except (TypeError, ValueError) as e:
        sys.exit(f"Opacus rejected the settings ({e}). Per-layer clipping needs a recent Opacus: "
                 f"pip install -U 'opacus>=1.4'")
    eff = getattr(opt, "max_grad_norm", None)
    for _ in range(a.epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
    return model, engine.get_epsilon(delta), {"effective_clip_norm": None if eff is None else float(eff)}


def train_manual(d, n_classes, eps, delta, a, seed, dev):
    """DP-SGD written out by hand (Poisson sampling, per-sample gradients from Opacus' GradSampleModule,
    Opacus' RDP accountant). Needed for DC-SGD, whose clipping threshold changes during training.
    clipping = flat (static C, to validate this loop against Opacus) | dc_p | dc_e (Algorithm 1)."""
    import torch
    import torch.nn.functional as F
    from opacus import GradSampleModule
    from opacus.accountants import RDPAccountant
    from opacus.accountants.utils import get_noise_multiplier

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, y = torch.from_numpy(d["X_tr"]).to(dev), torch.from_numpy(d["y_tr"]).to(dev)
    N = len(X)
    q = a.batch / N
    steps = int(a.epochs / q)
    sigma = get_noise_multiplier(target_epsilon=eps, target_delta=delta, sample_rate=q, epochs=a.epochs,
                                 accountant="rdp")
    dynamic = a.clipping in ("dc_p", "dc_e")
    use_norm = dynamic and not a.no_normalize_by_c  # see CAVEATS: Adam-input rescaling by the current C
    if dynamic:  # Theorem 2: sigma_T = (sigma^-2 - sigma_H^-2)^(-1/2), so the whole thing costs as DP-SGD with sigma
        sigma_h = a.sigma_h or default_sigma_h(sigma)
        if sigma_h <= sigma:
            sys.exit(f"sigma_H ({sigma_h}) must exceed the total noise multiplier ({sigma:.2f}); raise --sigma-h")
        sigma_t = (sigma ** -2 - sigma_h ** -2) ** -0.5
    else:
        sigma_h, sigma_t = None, sigma

    model = make_mlp(d["X_tr"].shape[1], n_classes).to(dev)
    gsm = GradSampleModule(model, loss_reduction="sum")  # "sum": grad_sample is the true per-example gradient
    params = [p for p in model.parameters() if p.requires_grad]
    dim = sum(p.numel() for p in params)
    opt = torch.optim.Adam(params, lr=a.lr)  # paper: Adam defaults
    C = float(a.max_grad_norm)  # paper: C0 = 1
    R = 1.0 if a.clipping == "dc_p" else float(a.bins)  # paper: R0 = 1 (DC-SGD-P), R0 = b (DC-SGD-E)
    B = q * N  # expected batch size
    acct, trace = RDPAccountant(), []
    gsm.train()
    for _ in range(steps):
        acct.step(noise_multiplier=sigma, sample_rate=q)
        idx = (torch.rand(N, device=dev) < q).nonzero(as_tuple=True)[0]  # Poisson sampling
        if len(idx) == 0:
            continue
        for p in params:
            p.grad_sample = None
        F.cross_entropy(gsm(X[idx]), y[idx], reduction="sum").backward()
        n = len(idx)
        gs = [p.grad_sample.reshape(n, -1) for p in params]
        norms = torch.cat(gs, dim=1).norm(2, dim=1)
        factor = torch.clamp(C / (norms + 1e-6), max=1.0)
        # C is public (built from earlier private releases), so dividing by it is post-processing: no privacy cost.
        # It keeps Adam's input on a steady scale while C shrinks by orders of magnitude (see CAVEATS).
        scale = (1.0 / C if use_norm else 1.0) / B
        for p, g in zip(params, gs):
            summed = (g * factor[:, None]).sum(0).reshape(p.shape)
            p.grad = (summed + torch.randn_like(summed) * (sigma_t * C)) * scale
        opt.step()
        for p in params:
            p.grad_sample = None
        if dynamic:  # histogram of this step's norms -> threshold used from the NEXT step on
            Hn = dc_histogram(norms.detach().cpu().numpy(), R, a.bins, sigma_h, rng)
            if a.clipping == "dc_p":
                C, R = adapt_percentile(Hn, C, R, a.bins, a.dc_p)
            else:
                C, R = adapt_expected_error(Hn, C, R, a.bins, sigma_t, dim, B)
            trace.append(C)
    tail = trace[-max(1, len(trace) // 10):] if trace else [C]
    if dynamic and trace and min(trace) < 1e-3 * float(a.max_grad_norm):
        say(f"  note: the dynamic threshold fell from {a.max_grad_norm:g} to {min(trace):.2g}. That is expected when most "
            f"examples are easy (tiny gradients); {'Adam input is rescaled by C' if use_norm else 'WITHOUT rescaling Adam may stall'}.")
    return model, acct.get_epsilon(delta), {"sigma_total": float(sigma), "sigma_T": float(sigma_t),
                                            "sigma_H": sigma_h, "final_clip": float(C),
                                            "mean_clip_last10pct": float(np.mean(tail)),
                                            "min_clip": float(min(trace)) if trace else None,
                                            "max_clip": float(max(trace)) if trace else None,
                                            "normalized_by_c": bool(use_norm)}


def cmd_dpsgd(a):
    d, meta = load_split()
    n_classes, dev, delta = len(meta["classes"]), device(), 1.0 / len(d["X_tr"])
    manual = a.clipping in ("dc_p", "dc_e") or a.engine == "manual"
    if manual and a.clipping == "per_layer":
        sys.exit("per_layer clipping runs on the Opacus engine: drop --engine manual")
    tag = (a.clipping + ("_manual" if manual and a.clipping == "flat" else "")
           + ("_nonorm" if a.clipping in ("dc_p", "dc_e") and a.no_normalize_by_c else ""))
    rows = []
    RESULTS.mkdir(exist_ok=True)
    for eps in a.epsilons:
        for seed in range(a.seeds):
            model, spent, extra = (train_manual if manual else train_opacus)(d, n_classes, eps, delta, a, seed, dev)
            under = getattr(model, "_module", model)
            r = eval_and_attack(under, d, n_classes, dev, a.mia_n)
            r.update({"clipping": tag, "target_eps": eps, "spent_eps": float(spent), "seed": seed, **extra})
            rows.append(r)
            save_ckpt(MODELS / f"dp_{tag}_eps{eps:g}_s{seed}.pt", under, meta, {"epsilon": eps})
            say(f"eps={eps:g} seed={seed} {tag}: acc={r['accuracy']:.4f} f1={r['f1']:.4f} "
                f"MIA auc={r['mia_auc']:.3f} tpr@1%fpr={r['mia_tpr_at_1pct_fpr']:.3f} | spent eps {spent:.2f} | "
                + " ".join(f"{k}={v:.3g}" for k, v in extra.items() if v is not None))
    (RESULTS / f"dpsgd_{tag}.json").write_text(json.dumps(rows, indent=1))
    say(f"\nepsilon | accuracy | MIA AUC   ({tag}, mean over seeds)")
    for eps in a.epsilons:
        sel = [r for r in rows if r["target_eps"] == eps]
        say(f"{eps:>7g} | {np.mean([r['accuracy'] for r in sel]):.4f} | {np.mean([r['mia_auc'] for r in sel]):.3f}")


# =============================================================== Phase 7: API
def cmd_serve(a):
    import torch
    import uvicorn
    from fastapi import FastAPI, Header, HTTPException
    from pydantic import BaseModel

    meta = json.loads(Path(a.meta).read_text())
    ck = torch.load(a.model, map_location="cpu")
    model = make_mlp(ck["in_dim"], ck["n_out"], tuple(ck["hidden"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    mean, scale = np.array(meta["mean"], dtype=np.float32), np.array(meta["scale"], dtype=np.float32)
    classes = meta["classes"]
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)

    class Query(BaseModel):
        features: list[float]

    app = FastAPI(title="MSSP threat detection (DP-trained)")

    @app.get("/health")
    def health():
        return {"status": "ok", "epsilon": ck.get("epsilon"), "n_features": int(ck["in_dim"])}

    @app.post("/predict")
    def predict(q: Query, x_api_key: str = Header(default="anonymous")):
        if len(q.features) != ck["in_dim"]:
            raise HTTPException(422, f"expected {ck['in_dim']} features, got {len(q.features)}")
        x = (np.array(q.features, dtype=np.float32) - mean) / scale
        with torch.no_grad():
            p = torch.softmax(model(torch.from_numpy(x)[None]), dim=1)[0].numpy()
        k = int(p.argmax())
        with open(a.log, "a") as f:  # log a hash, never the raw features
            f.write(json.dumps({"ts": time.time(), "key": x_api_key, "max_prob": float(p[k]),
                                "qhash": hashlib.sha1(np.round(x, 4).tobytes()).hexdigest()[:16]}) + "\n")
        if a.labels_only:  # cheap API-level mitigation: hide the confidence scores
            return {"label": classes[k]}
        return {"label": classes[k], "probabilities": [round(float(v), a.round) for v in p]}

    uvicorn.run(app, host=a.host, port=a.port)


# =============================================================== Phase 8: black-box attack
def cmd_blackbox(a):
    import requests
    d, meta = load_split()
    mean, scale = np.array(meta["mean"], dtype=np.float32), np.array(meta["scale"], dtype=np.float32)
    n = min(a.n, len(d["X_tr"]), len(d["X_non"]))
    headers = {"x-api-key": a.api_key}

    def losses(X, y):
        out = []
        for i in range(n):
            raw = (X[i] * scale + mean).tolist()  # the API expects raw (unscaled) features
            r = requests.post(a.url, json={"features": raw}, headers=headers, timeout=30)
            r.raise_for_status()
            body = r.json()
            if "probabilities" not in body:
                sys.exit("API returns labels only: a confidence-based attack is not possible here")
            out.append(-np.log(max(body["probabilities"][int(y[i])], 1e-6)))
            if a.delay:
                time.sleep(a.delay)
        return np.array(out)

    say(f"querying {2 * n} records through {a.url} ...")
    r = mia_from_losses(losses(d["X_tr"], d["y_tr"]), losses(d["X_non"], d["y_non"]))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "blackbox.json").write_text(json.dumps(r, indent=1))
    say("black-box MIA: " + " ".join(f"{k}={v:.4f}" for k, v in r.items()))


# =============================================================== Phase 9: monitor
def max_in_window(ts, window):
    ts, best, j = sorted(ts), 0, 0
    for i in range(len(ts)):
        while ts[i] - ts[j] > window:
            j += 1
        best = max(best, i - j + 1)
    return best


def cmd_monitor(a):
    if not Path(a.log).exists():
        sys.exit(f"no log at {a.log}")
    per = {}
    for line in Path(a.log).read_text().splitlines():
        r = json.loads(line)
        per.setdefault(r["key"], []).append(r)
    flags = []
    say(f"{'key':20s} {'queries':>8s} {'max/min':>8s} {'unique%':>8s}  verdict")
    for key, rs in per.items():
        ts = [r["ts"] for r in rs]
        qpm = max_in_window(ts, 60.0)
        uniq = len({r["qhash"] for r in rs}) / len(rs)
        reasons = []
        if qpm > a.max_qpm:
            reasons.append(f"burst {qpm}/min > {a.max_qpm}")
        if len(rs) > a.max_total:
            reasons.append(f"volume {len(rs)} > {a.max_total}")
        verdict = "FLAG: " + "; ".join(reasons) if reasons else "ok"
        say(f"{key:20s} {len(rs):8d} {qpm:8d} {100 * uniq:7.1f}%  {verdict}")
        if reasons:
            flags.append({"key": key, "queries": len(rs), "max_per_min": qpm, "reasons": reasons})
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "monitor_flags.json").write_text(json.dumps(flags, indent=1))


# =============================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawTextHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("prep")
    p.add_argument("--csv-dir", required=True)
    p.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    p.add_argument("--train-size", type=int, default=20000)
    p.add_argument("--test-size", type=int, default=50000)
    p.add_argument("--min-class", type=int, default=200, help="multiclass: drop labels with fewer rows")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_prep)

    p = sp.add_parser("baseline")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--mia-n", type=int, default=10000)
    p.add_argument("--classical", nargs="+", default=["knn", "dt", "nb"], choices=["knn", "dt", "nb"])
    p.add_argument("--classical-only", action="store_true", help="skip the PyTorch MLP")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_baseline)

    p = sp.add_parser("dpsgd")
    p.add_argument("--clipping", choices=["flat", "per_layer", "dc_p", "dc_e"], default="flat",
                   help="flat / per_layer: static (Opacus). dc_p / dc_e: DC-SGD dynamic clipping (manual loop)")
    p.add_argument("--engine", choices=["opacus", "manual"], default="opacus",
                   help="'manual' with --clipping flat validates the hand-written loop against Opacus")
    p.add_argument("--bins", type=int, default=20, help="DC-SGD histogram bins b (paper: 20)")
    p.add_argument("--dc-p", type=float, default=0.9,
                   help="DC-SGD-P percentile p (the paper tunes it). 0.9 default: 0.5 tracks the easy majority's tiny gradients")
    p.add_argument("--no-normalize-by-c", action="store_true",
                   help="paper-faithful Adam input (not divided by C). Collapses on this data; kept for comparison")
    p.add_argument("--sigma-h", type=float, default=None, help="DC-SGD histogram noise (default: paper's rule)")
    p.add_argument("--alloc", choices=["equal", "by_size"], default="equal", help="per_layer threshold split")
    p.add_argument("--epsilons", type=float, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--mia-n", type=int, default=10000)
    p.set_defaults(fn=cmd_dpsgd)

    p = sp.add_parser("serve")
    p.add_argument("--model", required=True)
    p.add_argument("--meta", default=str(DATA / "meta.json"))
    p.add_argument("--log", default="logs/requests.jsonl")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--labels-only", action="store_true", help="return the label only, no confidences")
    p.add_argument("--round", type=int, default=6, help="decimals kept in returned probabilities")
    p.set_defaults(fn=cmd_serve)

    p = sp.add_parser("blackbox")
    p.add_argument("--url", required=True)
    p.add_argument("--api-key", default="attacker-1")
    p.add_argument("--n", type=int, default=1000, help="records queried per group (members, non-members)")
    p.add_argument("--delay", type=float, default=0.0)
    p.set_defaults(fn=cmd_blackbox)

    p = sp.add_parser("monitor")
    p.add_argument("--log", default="logs/requests.jsonl")
    p.add_argument("--max-qpm", type=int, default=120, help="flag more than this many queries in any 60 s")
    p.add_argument("--max-total", type=int, default=5000)
    p.set_defaults(fn=cmd_monitor)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
