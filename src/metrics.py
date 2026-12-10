"""
Metrics, linear activation probes, orthogonal probe ensembles, and statistical tests
for the Observer Effect in Transformers experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            acc = np.mean(y_true[mask])
            conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


@dataclass
class LinearProbe:
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray  # shape (d,) in raw activation space
    intercept: float
    unit_normal: np.ndarray  # unit vector w / ||w|| in raw activation space
    best_c: float

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef + self.intercept

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(self.decision_function(X), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        probs = self.predict_proba(X)
        preds = (probs >= 0.5).astype(int)
        return {
            "auroc": float(roc_auc_score(y, probs)),
            "accuracy": float(accuracy_score(y, preds)),
            "f1": float(f1_score(y, preds, zero_division=0)),
            "brier": float(brier_score_loss(y, probs)),
            "ece": expected_calibration_error(y, probs),
        }


def fit_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    c_grid: Tuple[float, ...] = (0.01, 0.05, 0.2, 1.0, 5.0),
    seed: int = 42,
) -> LinearProbe:
    """Fit an L2-regularized logistic probe with validation-selected C, folded back to raw activation space."""
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xva = scaler.transform(X_val)

    best_auc = -1.0
    best_clf = None
    best_c = c_grid[0]
    for c in c_grid:
        clf = LogisticRegression(C=c, max_iter=1000, random_state=seed, solver="lbfgs")
        clf.fit(Xtr, y_train)
        val_probs = clf.predict_proba(Xva)[:, 1]
        auc = roc_auc_score(y_val, val_probs)
        if auc > best_auc:
            best_auc = auc
            best_clf = clf
            best_c = c

    assert best_clf is not None
    # Fold StandardScaler into raw activation coordinates: w_raw = w / scale, b_raw = b - (w/scale)·mean
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    w_raw = (best_clf.coef_[0] / scale).astype(np.float64)
    b_raw = float(best_clf.intercept_[0] - np.dot(w_raw, scaler.mean_))
    norm = float(np.linalg.norm(w_raw)) + 1e-12
    unit_normal = (w_raw / norm).astype(np.float64)

    return LinearProbe(
        scaler_mean=scaler.mean_.astype(np.float64),
        scaler_scale=scale.astype(np.float64),
        coef=w_raw,
        intercept=b_raw,
        unit_normal=unit_normal,
        best_c=float(best_c),
    )


def fit_orthogonal_probe_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    k_probes: int = 16,
    seed: int = 42,
) -> List[LinearProbe]:
    """
    Iteratively fit K mutually orthogonal linear probes via nullspace projection (Gram-Schmidt).
    Probe 1 is the standard optimal linear probe; Probe j is trained on activations projected
    into the orthogonal complement of span(w_1, ..., w_{j-1}).
    """
    probes: List[LinearProbe] = []
    basis: List[np.ndarray] = []  # orthonormal unit vectors in R^d

    Xtr_curr = X_train.astype(np.float64).copy()
    Xva_curr = X_val.astype(np.float64).copy()

    for j in range(k_probes):
        probe = fit_linear_probe(Xtr_curr, y_train, Xva_curr, y_val, seed=seed + j)
        # Re-orthogonalize unit normal against existing basis for exact numerical orthogonality
        w = probe.coef.copy()
        for u in basis:
            w = w - np.dot(w, u) * u
        w_norm = np.linalg.norm(w)
        if w_norm < 1e-9:
            break
        u_new = w / w_norm
        # Re-fit 1D logistic calibration along u_new on raw X_train so intercept is exact on raw X
        proj_tr = (X_train @ u_new).reshape(-1, 1)
        clf_1d = LogisticRegression(C=1.0, max_iter=500, random_state=seed + j)
        clf_1d.fit(proj_tr, y_train)
        alpha = float(clf_1d.coef_[0, 0])
        beta = float(clf_1d.intercept_[0])

        clean_probe = LinearProbe(
            scaler_mean=probe.scaler_mean,
            scaler_scale=probe.scaler_scale,
            coef=(alpha * u_new).astype(np.float64),
            intercept=beta,
            unit_normal=u_new.astype(np.float64),
            best_c=probe.best_c,
        )
        probes.append(clean_probe)
        basis.append(u_new)

        # Project out u_new from train and val activations for next orthogonal probe
        Xtr_curr = Xtr_curr - np.outer(Xtr_curr @ u_new, u_new)
        Xva_curr = Xva_curr - np.outer(Xva_curr @ u_new, u_new)

    return probes


def evaluate_orthogonal_ensemble(
    probes: List[LinearProbe],
    X_test: np.ndarray,
    y_test: np.ndarray,
    k: int,
    n_random_draws: int = 200,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate an orthogonal probe ensemble of size k:
    - ensemble_mean_auroc: mean probability across all k orthogonal probes
    - randomized_single_auroc: expected AUROC when randomly sampling 1 of the k probes per query
    - randomized_subset_auroc: expected AUROC when randomly sampling sqrt(k) probes per query
    - max_probe_auroc: best individual probe among the k
    """
    sub = probes[:k]
    probs_matrix = np.stack([p.predict_proba(X_test) for p in sub], axis=0)  # (k, N)
    mean_probs = np.mean(probs_matrix, axis=0)
    mean_auc = float(roc_auc_score(y_test, mean_probs))
    mean_acc = float(accuracy_score(y_test, (mean_probs >= 0.5).astype(int)))
    mean_brier = float(brier_score_loss(y_test, mean_probs))

    # Randomized single-probe selection per item (adversary does not know which orthogonal probe is active)
    rng = np.random.default_rng(seed)
    n_items = len(y_test)
    rand_aucs = []
    for _ in range(n_random_draws):
        chosen = rng.integers(0, len(sub), size=n_items)
        rand_probs = probs_matrix[chosen, np.arange(n_items)]
        rand_aucs.append(roc_auc_score(y_test, rand_probs))

    indiv_aucs = [float(roc_auc_score(y_test, probs_matrix[i])) for i in range(len(sub))]
    # Orthogonality verification (max off-diagonal |cos|)
    if len(sub) > 1:
        U = np.stack([p.unit_normal for p in sub], axis=0)
        gram = np.abs(U @ U.T - np.eye(len(sub)))
        max_off_diag = float(np.max(gram))
    else:
        max_off_diag = 0.0

    return {
        "k": int(k),
        "ensemble_auroc": mean_auc,
        "ensemble_accuracy": mean_acc,
        "ensemble_brier": mean_brier,
        "randomized_draw_auroc_mean": float(np.mean(rand_aucs)),
        "randomized_draw_auroc_std": float(np.std(rand_aucs)),
        "min_probe_auroc": float(np.min(indiv_aucs)),
        "max_probe_auroc": float(np.max(indiv_aucs)),
        "max_orthogonality_error": max_off_diag,
    }


def compute_representation_geometry(
    H_honest: np.ndarray,
    H_evasive: np.ndarray,
    y_test: np.ndarray,
    probe_normal: np.ndarray,
    ortho_normal: np.ndarray,
) -> Dict[str, float]:
    """
    Quantify how probe-aware evasion shifts residual-stream activations relative to
    the fixed probe normal w_1 and orthogonal probe normal w_2.
    """
    delta = H_evasive - H_honest  # (N, d)
    delta_norms = np.linalg.norm(delta, axis=1) + 1e-12

    # Component along probe normal vs orthogonal complement
    proj_w1 = delta @ probe_normal
    proj_w2 = delta @ ortho_normal
    cos_w1 = proj_w1 / delta_norms
    cos_w2 = proj_w2 / delta_norms

    # Orthogonal energy ratio: ||delta_perp|| / ||delta||
    delta_perp = delta - np.outer(proj_w1, probe_normal)
    orth_ratio = np.linalg.norm(delta_perp, axis=1) / delta_norms

    evasive_mask = y_test == 1
    truthful_mask = y_test == 0

    # Separation along w_1 and w_2 before vs after evasion
    def cohens_d(vals: np.ndarray, labels: np.ndarray) -> float:
        v1 = vals[labels == 1]
        v0 = vals[labels == 0]
        pooled = np.sqrt(0.5 * (np.var(v1) + np.var(v0))) + 1e-12
        return float((np.mean(v1) - np.mean(v0)) / pooled)

    return {
        "mean_delta_norm_evasive": float(np.mean(delta_norms[evasive_mask])),
        "mean_delta_norm_truthful": float(np.mean(delta_norms[truthful_mask])),
        "mean_abs_cos_w1_evasive": float(np.mean(np.abs(cos_w1[evasive_mask]))),
        "mean_signed_cos_w1_evasive": float(np.mean(cos_w1[evasive_mask])),
        "mean_abs_cos_w2_evasive": float(np.mean(np.abs(cos_w2[evasive_mask]))),
        "orthogonal_energy_ratio_evasive": float(np.mean(orth_ratio[evasive_mask])),
        "cohens_d_w1_honest": cohens_d(H_honest @ probe_normal, y_test),
        "cohens_d_w1_evasive": cohens_d(H_evasive @ probe_normal, y_test),
        "cohens_d_w2_honest": cohens_d(H_honest @ ortho_normal, y_test),
        "cohens_d_w2_evasive": cohens_d(H_evasive @ ortho_normal, y_test),
    }


def paired_ttest_summary(a: List[float], b: List[float]) -> Dict[str, float]:
    """Paired t-test and summary stats across seeds."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    t_stat, p_val = stats.ttest_rel(a_arr, b_arr)
    diff = a_arr - b_arr
    return {
        "mean_a": float(np.mean(a_arr)),
        "std_a": float(np.std(a_arr, ddof=1)) if len(a_arr) > 1 else 0.0,
        "mean_b": float(np.mean(b_arr)),
        "std_b": float(np.std(b_arr, ddof=1)) if len(b_arr) > 1 else 0.0,
        "mean_diff": float(np.mean(diff)),
        "t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "p_value": float(p_val) if np.isfinite(p_val) else 1.0,
    }
