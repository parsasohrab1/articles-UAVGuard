"""Split-protocol audit for propeller-fault diagnosis under domain shift."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .data import list_recordings, load_recording, window_signal, DOI, URL
from .features import window_features


def build_table(win=400, hop=400, data_dir=None):
    X, y_det, y_type, y_sev, groups, meta = [], [], [], [], [], []
    for rec in list_recordings(data_dir):
        sig = load_recording(rec["path"])
        wins = window_signal(sig, win=win, hop=hop)
        feats = window_features(wins)
        for i in range(len(feats)):
            X.append(feats[i])
            y_det.append(rec["faulty"])
            y_type.append(rec["fault"] if rec["faulty"] else -1)
            y_sev.append(rec["severity"] if rec["faulty"] else -1)
            groups.append(rec["recording"])
            meta.append(rec)
    return {
        "X": np.asarray(X),
        "y_det": np.asarray(y_det),
        "y_type": np.asarray(y_type),
        "y_sev": np.asarray(y_sev),
        "groups": np.asarray(groups),
        "doi": DOI,
        "url": URL,
        "n_recordings": len(list_recordings(data_dir)),
    }


def _rf():
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=0, n_jobs=-1
    )


def _lr():
    return Pipeline(
        [
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )


def bal_acc(y_true, y_pred):
    return float(balanced_accuracy_score(y_true, y_pred))


def cv_random(X, y, model_factory, n_splits=5, seed=0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.zeros_like(y)
    fold_scores = []
    for tr, te in skf.split(X, y):
        m = model_factory()
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        preds[te] = p
        fold_scores.append(bal_acc(y[te], p))
    return {"pooled": bal_acc(y, preds), "min_fold": float(min(fold_scores))}


def cv_group(X, y, groups, model_factory, n_splits=5):
    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    preds = np.zeros_like(y)
    fold_scores = []
    for tr, te in gkf.split(X, y, groups):
        m = model_factory()
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        preds[te] = p
        fold_scores.append(bal_acc(y[te], p))
    return {"pooled": bal_acc(y, preds), "min_fold": float(min(fold_scores))}


def leave_severity_out(X, y, severity, model_factory):
    scores = []
    for s in sorted(set(severity) - {-1}):
        te = severity == s
        tr = ~te
        if y[tr].min() == y[tr].max() or te.sum() == 0:
            continue
        m = model_factory()
        m.fit(X[tr], y[tr])
        scores.append(bal_acc(y[te], m.predict(X[te])))
    return {"mean": float(np.mean(scores)) if scores else None, "per": scores}


def healthy_only_detector(X, y, groups, target_far=0.1, n_rep=20, seed=0):
    """kNN distance conformal threshold on healthy windows/recordings."""
    rng = np.random.default_rng(seed)
    healthy_groups = np.unique(groups[y == 0])
    rows = []
    h_idx = np.where(y == 0)[0]
    f_idx = np.where(y == 1)[0]

    def _eval(tr, ca, te_h, te_f):
        if min(len(tr), len(ca), len(te_h), len(te_f)) < 3:
            return None
        sc = StandardScaler().fit(X[tr])
        Ztr, Zca = sc.transform(X[tr]), sc.transform(X[ca])
        nn = NearestNeighbors(n_neighbors=min(5, len(Ztr))).fit(Ztr)

        def score(Z):
            d, _ = nn.kneighbors(Z)
            return d.mean(1)

        thr = float(np.quantile(score(Zca), 1 - target_far))
        far = float((score(sc.transform(X[te_h])) > thr).mean())
        tpr = float((score(sc.transform(X[te_f])) > thr).mean())
        return {"far": far, "tpr": tpr}

    # Prefer recording holdout when >=2 healthy recordings exist.
    if len(healthy_groups) >= 2:
        for r in range(n_rep):
            hg = rng.permutation(healthy_groups)
            te_g = {hg[0]}
            rest = list(hg[1:])
            mid = max(1, len(rest) // 2)
            tr_g, ca_g = set(rest[:mid]), set(rest[mid:] or rest[:1])
            tr = np.array([g in tr_g for g in groups]) & (y == 0)
            ca = np.array([g in ca_g for g in groups]) & (y == 0)
            te_h = np.array([g in te_g for g in groups]) & (y == 0)
            row = _eval(np.where(tr)[0], np.where(ca)[0], np.where(te_h)[0], f_idx)
            if row:
                rows.append(row)
    # Fallback: random healthy-window split (still reports shift vs faulty).
    if not rows:
        for r in range(n_rep):
            perm = rng.permutation(h_idx)
            a, b = int(0.4 * len(perm)), int(0.7 * len(perm))
            row = _eval(perm[:a], perm[a:b], perm[b:], f_idx)
            if row:
                rows.append(row)
    return {
        "mean_far": float(np.nanmean([r["far"] for r in rows])) if rows else None,
        "mean_tpr": float(np.nanmean([r["tpr"] for r in rows])) if rows else None,
        "n_rep": len(rows),
        "target_far": target_far,
    }


def run_audit(data_dir=None):
    tab = build_table(data_dir=data_dir)
    X, y = tab["X"], tab["y_det"]
    groups = tab["groups"]
    out = {
        "dataset": {"doi": tab["doi"], "url": tab["url"], "n_windows": int(len(X)), "n_recordings": tab["n_recordings"]},
        "detection": {},
        "fault_type": {},
        "severity": {},
        "healthy_only": {},
    }
    out["detection"]["random"] = cv_random(X, y, _rf)
    out["detection"]["recording"] = cv_group(X, y, groups, _rf)
    # severity holdout as operating-condition proxy
    sev_all = tab["y_sev"].copy()
    # for detection, severity of healthy is 0; use recording severity labels for faulty and 0 for healthy
    sev_proxy = np.array([m["severity"] if False else 0 for m in [0]])
    # rebuild severity for all windows from groups via mapping
    rec_sev = {}
    from .data import list_recordings
    for r in list_recordings(data_dir):
        rec_sev[r["recording"]] = r["severity"] if r["faulty"] else 0
    sev = np.array([rec_sev[g] for g in groups])
    out["detection"]["leave_severity"] = leave_severity_out(X, y, sev, _rf)
    out["detection"]["logistic_random"] = cv_random(X, y, _lr)

    mask = y == 1
    Xt, yt, gt = X[mask], tab["y_type"][mask], groups[mask]
    out["fault_type"]["random"] = cv_random(Xt, yt, _rf)
    out["fault_type"]["recording"] = cv_group(Xt, yt, gt, _rf, n_splits=min(5, len(np.unique(gt))))
    ys = tab["y_sev"][mask]
    out["severity"]["random"] = cv_random(Xt, ys, _rf)
    out["severity"]["recording"] = cv_group(Xt, ys, gt, _rf, n_splits=min(5, len(np.unique(gt))))
    out["healthy_only"] = healthy_only_detector(X, y, groups)
    return out
