"""Figures statiques (PNG) pour le rapport. Palette catégorielle validée, ordre fixe."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# couleur fixe par TYPE d'entreprise (la couleur suit l'entité, pas le rang)
TYPE_COLORS = {"exclue": SERIES[1], "mixte_significative": SERIES[3], "mixte_marginale": SERIES[6],
               "jeux_video": SERIES[2], "neutre": SERIES[0]}


def _style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def umap_types_and_clusters(Z2, types, labels, path):
    """Gauche : type d'entreprise (vérité). Droite : clusters HDBSCAN, numérotés au centre."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    for t, col in TYPE_COLORS.items():
        m = np.asarray(types) == t
        if m.any():
            ax.scatter(Z2[m, 0], Z2[m, 1], s=16, c=col, label=f"{t} ({m.sum()})", edgecolors="white", linewidths=0.5)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="best")
    _style(ax, "Projection UMAP 2D – type d'entreprise (vérité)")
    ax = axes[1]
    labels = np.asarray(labels)
    noise = labels == -1
    ax.scatter(Z2[noise, 0], Z2[noise, 1], s=14, c="#bbbbbb", marker="x", linewidths=0.8, label="bruit (-1)")
    ax.scatter(Z2[~noise, 0], Z2[~noise, 1], s=16, c=SERIES[0], alpha=0.55, edgecolors="white", linewidths=0.5)
    for c in sorted(set(labels[~noise])):
        cx, cy = np.median(Z2[labels == c], axis=0)
        ax.annotate(f"C{c}", (cx, cy), xytext=(0, 9), textcoords="offset points", fontsize=8, color=INK,
                    ha="center", va="bottom", weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID))
    if noise.any():
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    _style(ax, f"Clusters HDBSCAN ({len(set(labels[~noise]))} clusters, {noise.mean():.0%} bruit)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ari_vs_noise(df, path):
    """df : colonnes r, method, ARI_mean, ARI_std."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (meth, sub) in enumerate(df.groupby("method", sort=False)):
        ax.errorbar(sub.r, sub.ARI_mean, yerr=sub.ARI_std, color=SERIES[i], lw=2, marker="o", ms=6,
                    capsize=3, label=meth)
    ax.set_xlabel("niveau de bruit r (norme du bruit / norme du centre)", color=INK2)
    ax.set_ylabel("ARI (1 = structure retrouvée)", color=INK2)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    _style(ax, "Embeddings gaussiens (8 clusters, dim 768) : ARI selon le bruit")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
