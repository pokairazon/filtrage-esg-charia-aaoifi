"""
Évaluation : métriques de classification, intervalles de confiance, accord entre annotateurs,
analyse des erreurs.

Rappel important : les CLUSTERS (Abdellah Karrouchi) ne sont PAS des labels d'exclusion. Les seules
références admises ici sont (1) les annotations humaines (labels.csv) et (2) la vérité synthétique
(scénario A uniquement, impossible sur données réelles).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def metriques(y_true, y_pred, score=None, nom="") -> dict:
    """Accuracy, précision, rappel, F1 (classe positive = 1), AUC si un score continu est fourni
    et que les deux classes sont présentes."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = np.nan
    if score is not None and len(np.unique(y_true)) == 2:
        s = np.asarray(score, dtype=float)
        ok = ~np.isnan(s)
        if len(np.unique(y_true[ok])) == 2:
            auc = roc_auc_score(y_true[ok], s[ok])
    return {"evaluation": nom, "n": len(y_true), "positifs": int(y_true.sum()),
            "VP": int(tp), "FP": int(fp), "FN": int(fn), "VN": int(tn),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "rappel": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0), "AUC": auc}


def ic_bootstrap(y_true, y_pred, metrique=f1_score, n=2000, seed=0, alpha=0.05):
    """Intervalle de confiance bootstrap percentile (utile avec 80 annotations)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        vals.append(metrique(y_true[i], y_pred[i], zero_division=0))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def resume_cv(df: pd.DataFrame, nom: str) -> dict:
    out = {"methode": nom, "n_plis": len(df)}
    for c in ["precision", "rappel", "F1", "AUC"]:
        out[c] = f"{df[c].mean():.3f} ± {df[c].std():.3f}" if c in df and df[c].notna().any() else "—"
    return out


# --------------------------------------------------------------------------------------------
# Accord entre annotateurs
# --------------------------------------------------------------------------------------------
def kappa_fleiss(mat: np.ndarray) -> float:
    """mat : (n_sujets, n_annotateurs) de labels 0/1 (ou catégoriels).

    kappa = (P_bar - P_e) / (1 - P_e)
      P_i   = (sum_j n_ij^2 - m) / (m (m - 1))  accord observé sur le sujet i (m annotateurs)
      P_e   = sum_j p_j^2                        accord attendu par hasard (p_j = part de la catégorie j)
    Si P_e = 1 (tout le monde donne toujours la même catégorie), kappa n'est pas défini : on renvoie NaN."""
    mat = np.asarray(mat)
    cats = np.unique(mat)
    m = mat.shape[1]
    n_ij = np.stack([(mat == c).sum(axis=1) for c in cats], axis=1)
    P_i = ((n_ij ** 2).sum(axis=1) - m) / (m * (m - 1))
    p_j = n_ij.sum(axis=0) / n_ij.sum()
    P_e = (p_j ** 2).sum()
    return float("nan") if np.isclose(P_e, 1) else float((P_i.mean() - P_e) / (1 - P_e))


def accord_annotateurs(mat: pd.DataFrame) -> pd.DataFrame:
    """mat : index = sujet, colonnes = annotateurs. Kappas de Cohen par paire + Fleiss + accord brut."""
    rows = []
    cols = list(mat.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = mat[cols[i]], mat[cols[j]]
            k = cohen_kappa_score(a, b) if (a.nunique() > 1 or b.nunique() > 1) else np.nan
            rows.append({"mesure": f"Cohen {cols[i]}-{cols[j]}", "valeur": k, "accord_brut": (a == b).mean()})
    rows.append({"mesure": "Fleiss (tous)", "valeur": kappa_fleiss(mat.to_numpy()),
                 "accord_brut": (mat.nunique(axis=1) == 1).mean()})
    return pd.DataFrame(rows)


def echelle_landis_koch(k: float) -> str:
    if np.isnan(k):
        return "non défini"
    for borne, txt in [(0, "pire que le hasard"), (0.20, "léger"), (0.40, "passable"), (0.60, "modéré"),
                       (0.80, "substantiel"), (1.01, "presque parfait")]:
        if k < borne:
            return txt
    return "presque parfait"


# --------------------------------------------------------------------------------------------
# Analyse des erreurs
# --------------------------------------------------------------------------------------------
def type_erreur(y_true, y_pred) -> pd.Series:
    y_true, y_pred = pd.Series(y_true).astype(int), pd.Series(y_pred).astype(int)
    return pd.Series(np.select([(y_true == 1) & (y_pred == 1), (y_true == 0) & (y_pred == 1),
                                (y_true == 1) & (y_pred == 0)], ["VP", "FP", "FN"], "VN"), index=y_true.index)


def taux_par_groupe(pred: pd.Series, groupe: pd.Series) -> pd.DataFrame:
    """Part d'entreprises signalées par groupe (ex. type d'entreprise de la vérité synthétique)."""
    return (pd.DataFrame({"groupe": groupe, "signale": pred}).groupby("groupe")["signale"]
            .agg(n="size", signalees="sum", taux="mean").round(3))
