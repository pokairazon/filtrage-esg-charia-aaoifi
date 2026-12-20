"""Graphiques d'évaluation (PNG statiques, fond clair, palette validée pour daltoniens)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "font.size": 9, "legend.frameon": False, "lines.linewidth": 2,
})


def _fin(fig, chemin=None, note=None):
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    if chemin:
        fig.savefig(chemin, bbox_inches="tight")
    return fig


def matrice_confusion(m: dict, titre: str, ax=None, etiquettes=("non exclue", "exclue")):
    """m : dictionnaire produit par evaluation.metriques."""
    M = np.array([[m["VN"], m["FP"]], [m["FN"], m["VP"]]])
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.imshow(M, cmap=matplotlib.colors.ListedColormap(SEQ[:5]), vmin=0, vmax=max(M.max(), 1))
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                color="#ffffff" if v > M.max() * 0.55 else INK)
    ax.set_xticks([0, 1], [f"prédit {e}" for e in etiquettes])
    ax.set_yticks([0, 1], [f"vrai {e}" for e in etiquettes])
    ax.grid(False)
    ax.set_title(f"{titre}\nF1={m['F1']:.3f}  précision={m['precision']:.3f}  rappel={m['rappel']:.3f}", fontsize=9)
    return ax


def courbes_roc_pr(y, scores: dict, titre: str, chemin=None, note=None):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for c, (nom, s) in zip(SERIES, scores.items()):
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        from sklearn.metrics import auc
        axes[0].plot(fpr, tpr, color=c, label=f"{nom} (AUC={auc(fpr, tpr):.3f})")
        axes[1].plot(r, p, color=c, label=nom)
    axes[0].plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    axes[0].set(xlabel="taux de faux positifs", ylabel="taux de vrais positifs (rappel)", title="Courbe ROC")
    axes[1].set(xlabel="rappel", ylabel="précision", title="Courbe précision-rappel")
    axes[0].legend(loc="lower right")
    axes[1].legend(loc="lower left")
    fig.suptitle(titre, color=INK, fontsize=11)
    return _fin(fig, chemin, note)


def f1_selon_seuil(score: pd.Series, y: pd.Series, seuil_retenu: float, titre: str, chemin=None, note=None):
    from sklearn.metrics import f1_score, precision_score, recall_score
    ts = np.linspace(score.min(), score.max(), 200)
    P = [precision_score(y, score >= t, zero_division=0) for t in ts]
    R = [recall_score(y, score >= t, zero_division=0) for t in ts]
    F = [f1_score(y, score >= t, zero_division=0) for t in ts]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for c, v, n in zip(SERIES, [P, R, F], ["précision", "rappel", "F1"]):
        ax.plot(ts, v, color=c, label=n)
    ax.axvline(seuil_retenu, color=INK2, lw=1, ls="--")
    ax.text(seuil_retenu, 0.03, f" seuil = {seuil_retenu:.2f}", color=INK2, fontsize=8)
    ax.set(xlabel="seuil sur le score global z_max", ylabel="valeur", ylim=(0, 1.05), title=titre)
    ax.legend(loc="lower left", ncol=3)
    return _fin(fig, chemin, note)


def distributions_scores(z: pd.DataFrame, y_cat: pd.DataFrame, seuils: dict, chemin=None, note=None):
    """Une vignette par catégorie : z des entreprises qui relèvent / ne relèvent pas de la catégorie."""
    cats = list(z.columns)
    fig, axes = plt.subplots(1, len(cats), figsize=(2.6 * len(cats), 2.8), sharey=True)
    for ax, k in zip(axes, cats):
        pos = z.loc[y_cat[k] == 1, k]
        neg = z.loc[y_cat[k] == 0, k]
        bins = np.linspace(z[k].min(), z[k].max(), 30)
        ax.hist(neg, bins=bins, color="#b3b3b3", label="ne relève pas", edgecolor="white", linewidth=0.5)
        ax.hist(pos, bins=bins, color=SERIES[1], label="relève", edgecolor="white", linewidth=0.5)
        if k in seuils:
            ax.axvline(seuils[k], color=INK, lw=1, ls="--")
        ax.set_title(k.replace("_", " "), fontsize=9)
        ax.set_xlabel("z-score")
    axes[0].set_ylabel("entreprises")
    axes[0].legend(loc="upper right", fontsize=7)
    return _fin(fig, chemin, note)


def barres_metriques(df: pd.DataFrame, col_nom: str, titre: str, chemin=None, metriques=("precision", "rappel", "F1"), note=None):
    fig, ax = plt.subplots(figsize=(max(7.2, 1.45 * len(df)), 3.6))
    x = np.arange(len(df))
    w = 0.8 / len(metriques)
    for i, (m, c) in enumerate(zip(metriques, SERIES)):
        b = ax.bar(x + (i - (len(metriques) - 1) / 2) * w, df[m], width=w - 0.02, color=c, label=m)
        ax.bar_label(b, fmt="%.2f", fontsize=7, color=INK2, padding=1)
    ax.set_xticks(x, df[col_nom], fontsize=8)
    ax.set(ylim=(0, 1.12), title=titre)
    ax.legend(ncol=len(metriques), loc="upper left")
    ax.grid(axis="x", visible=False)
    return _fin(fig, chemin, note)


def distribution_ratios(res: pd.DataFrame, seuils: dict, titre: str, chemin=None, note=None):
    crit = [k for k in ("r1", "r2", "r3") if seuils.get(k) is not None]
    fig, axes = plt.subplots(1, len(crit), figsize=(3.3 * len(crit), 2.9))
    noms = {"r1": "R1 dette / D", "r2": "R2 trésorerie / D", "r3": "R3 revenus non permis / CA"}
    for ax, k in zip(np.atleast_1d(axes), crit):
        plafond = 1.0 if k != "r3" else 0.25          # au-delà : regroupé dans la dernière barre
        v = res[k].dropna().clip(upper=plafond)
        ax.hist(v, bins=np.linspace(0, plafond, 31), color=SERIES[0], edgecolor="white", linewidth=0.5)
        n_plus = int((res[k] > plafond).sum())
        ax.set_xlabel(f"dernière barre : {n_plus} valeurs ≥ {plafond:.0%}", fontsize=7.5)
        ax.axvline(seuils[k], color=SERIES[7], lw=1.5, ls="--")
        ax.text(seuils[k], ax.get_ylim()[1] * 0.92, f" seuil {seuils[k]:.0%}", color=INK, fontsize=8)
        ax.set_title(f"{noms[k]}  (n={res[k].notna().sum()}, NA={res[k].isna().sum()})", fontsize=8.5)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle(titre, color=INK, fontsize=10.5)
    return _fin(fig, chemin, note)


def barres_situations(t: pd.DataFrame, titre: str, chemin=None, note=None):
    couleurs = {"CONFORME": SERIES[5], "EXCLUE": SERIES[7], "À VÉRIFIER": SERIES[3]}
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(t) + 1.2))
    y = np.arange(len(t))[::-1]
    b = ax.barh(y, t["n"], color=[couleurs[d] for d in t["decision"]], height=0.65)
    ax.bar_label(b, labels=[f"{n}  ({p:.0%})" for n, p in zip(t.n, t.part)], padding=3, fontsize=8, color=INK)
    ax.set_yticks(y, [f"{s} · {d}" for s, d in zip(t.situation, t.decision)], fontsize=8)
    ax.set(xlabel="entreprises", title=titre)
    ax.set_xlim(0, t.n.max() * 1.25)
    ax.grid(axis="y", visible=False)
    return _fin(fig, chemin, note)
