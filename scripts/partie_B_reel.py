"""
Partie B (Abdellah Karrouchi) sur les DONNÉES RÉELLES : embeddings entreprise, UMAP + HDBSCAN, baseline
PCA + K-means, mots-clés c-TF-IDF, BERTopic (optionnel) et classifieurs de B (si annotations réelles).

Réutilise le code de B tel quel (src/partie_B/embed.py, cluster.py, classify.py) et les passages
de Mohamed Choukri : AUCUN re-découpage, l'alignement se fait par la clé (cik, chunk_id).

Pré-requis (sur le PC) : les embeddings E5 des passages de A, produits une seule fois par
    python run_pipeline.py reel --encoder
(ou déposés par B dans data/reel/embeddings_e5/ : chunk_embeddings.npy + chunks.csv).

Utilisation :
    python scripts/partie_B_reel.py                       # clustering + topics
    python scripts/partie_B_reel.py --bertopic            # + BERTopic sur les passages (pip install bertopic)
    python scripts/partie_B_reel.py --labels data/reel/labels.csv   # + classifieurs de B (CV imbriquée)

Sur données réelles il n'y a pas de vérité terrain pour le clustering : on rapporte les métriques
internes (silhouette, Davies-Bouldin, part de bruit) et on DÉCRIT les clusters avec le groupe SIC de A1,
qui n'est pas un label d'exclusion (rappel : cluster != label).
"""
import argparse
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "src" / "partie_B"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import cluster as CU  # noqa: E402  (code d'Abdellah Karrouchi, inchangé)
import embed as EB  # noqa: E402
from esg_charia import config  # noqa: E402
from esg_charia.io_validation import (RapportValidation, charger_chunk_embeddings, charger_metadonnees_A1,  # noqa: E402
                                      charger_textes)
from esg_charia.pipeline import charger_labels  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GRIS = "#b4b4b4"


def choisir_config(grille: pd.DataFrame) -> pd.Series:
    """Règle de B sur données réelles (sans vérité) : des clusters nommables. On garde les réglages
    avec au moins 4 clusters et au plus 30 % de bruit, puis la meilleure silhouette."""
    ok = grille[(grille.n_clusters >= 4) & (grille.noise_share <= 0.30)]
    return (ok if len(ok) else grille).sort_values("silhouette", ascending=False).iloc[0]


def figure_umap(Z2, groupes, labels, chemin):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    autre = groupes.isna().to_numpy()
    ax.scatter(Z2[autre, 0], Z2[autre, 1], s=12, c=GRIS, label=f"autre secteur ({autre.sum()})", edgecolors="none")
    for k, col in zip(config.CATEGORIES, SERIES):
        m = groupes.eq(k).to_numpy()
        if m.any():
            ax.scatter(Z2[m, 0], Z2[m, 1], s=22, c=col, label=f"{k} ({m.sum()})", edgecolors="white", linewidths=0.5)
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.set_title("UMAP 2D - groupe SIC de A1 (proxy, pas un label)", loc="left", fontsize=11)
    ax = axes[1]
    lab = np.asarray(labels)
    bruit = lab == -1
    ax.scatter(Z2[bruit, 0], Z2[bruit, 1], s=12, c=GRIS, marker="x", linewidths=0.8, label="bruit (-1)")
    ax.scatter(Z2[~bruit, 0], Z2[~bruit, 1], s=16, c=SERIES[0], alpha=0.55, edgecolors="white", linewidths=0.5)
    for c in sorted(set(lab[~bruit])):
        cx, cy = np.median(Z2[lab == c], axis=0)
        ax.annotate(f"C{c}", (cx, cy), fontsize=8, ha="center", weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#e6e6e6"))
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"HDBSCAN : {len(set(lab[~bruit]))} clusters, {bruit.mean():.0%} de bruit", loc="left", fontsize=11)
    # Quelques points isolés écrasent la vue : on cadre sur 1 %-99 % (les points hors cadre restent comptés)
    lo, hi = np.quantile(Z2, 0.01, axis=0), np.quantile(Z2, 0.99, axis=0)
    marge = 0.08 * (hi - lo)
    for a in axes:
        a.set_xlim(lo[0] - marge[0], hi[0] + marge[0]), a.set_ylim(lo[1] - marge[1], hi[1] + marge[1])
        a.set_xticks([]), a.set_yticks([])
        for s in ["top", "right"]:
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", default=str(config.REEL_EMBEDDINGS))
    p.add_argument("--textes", default=str(config.REEL_TEXTES))
    p.add_argument("--labels")
    p.add_argument("--bertopic", action="store_true")
    p.add_argument("--sortie", default=str(config.OUTPUTS / "scenario_B_reel" / "partie_B"))
    a = p.parse_args()
    out = Path(a.sortie)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Chargement et alignement ---------------------------------------------------------------
    R = RapportValidation()
    companies, chunks_A = charger_textes(a.textes, R)
    if not (Path(a.embeddings) / "chunk_embeddings.npy").exists():
        raise SystemExit(f"Pas d'embeddings dans {a.embeddings} : lancer d'abord `python run_pipeline.py reel --encoder`.")
    E_ch, ch = charger_chunk_embeddings(a.embeddings, R)
    m = ch.merge(chunks_A, on=["cik", "chunk_id"], how="left", suffixes=("_B", "_A"), indicator=True)
    R.ajouter("Passages embeddés = passages de A (cik, chunk_id)", (m._merge == "both").all(), "")
    meta = charger_metadonnees_A1(config.REEL_META_A1, R) if config.REEL_META_A1.exists() else None
    R.tableau().to_csv(out / "validation.csv", index=False)
    R.lever_si_erreur()

    # 2. Embeddings entreprise (moyenne normalisée des passages, fonction de B) ------------------
    ordre = sorted(companies["cik"])
    E = EB.aggregate(E_ch, ch["cik"], ordre)
    np.save(out / "embeddings.npy", E)
    pd.DataFrame({"cik": ordre}).to_csv(out / "ids.csv", index=False)          # ligne i <-> CIK i
    groupes = meta["categorie_SIC"].reindex(ordre) if meta is not None else pd.Series(np.nan, index=ordre)

    # 3. Baseline PCA + K-means, puis grille UMAP + HDBSCAN ----------------------------------------
    Zp = CU.reduce_pca(E, 50)
    lab_km, k = CU.cluster_kmeans_best_k(Zp)
    grille = CU.hdbscan_grid(E)
    grille.to_csv(out / "hdbscan_grille.csv", index=False)
    best = choisir_config(grille)
    Z = CU.reduce_umap(E, 5, int(best.n_neighbors))
    lab = CU.cluster_hdbscan(Z, int(best.min_cluster_size), 3)
    comp = pd.DataFrame([dict(methode=f"PCA(50) + K-means (k={k}, silhouette)", **CU.clustering_metrics(lab_km, Zp)),
                         dict(methode=f"UMAP(5, nn={int(best.n_neighbors)}) + HDBSCAN (mcs={int(best.min_cluster_size)})",
                              **CU.clustering_metrics(lab, Z))])
    comp.to_csv(out / "clustering_comparaison.csv", index=False)

    # 4. Mots-clés c-TF-IDF et description par groupe SIC --------------------------------------
    textes = companies.set_index("cik").loc[ordre, "item1_text"].tolist()
    kw = CU.ctfidf_keywords(textes, lab)
    meta_desc = pd.DataFrame({"groupe_SIC": groupes.fillna("autre").to_numpy()})
    desc = CU.describe_clusters(lab, meta_desc, kw, group_col="groupe_SIC")
    desc.to_csv(out / "clusters_topics.csv", index=False)
    pd.DataFrame({"cik": ordre, "cluster": lab, "cluster_kmeans": lab_km,
                  "groupe_SIC_A1": groupes.to_numpy()}).to_csv(out / "clusters.csv", index=False)
    coh = CU.topic_coherence(kw, textes).assign(source="c-TF-IDF clusters")
    coh.to_csv(out / "coherence.csv", index=False)
    figure_umap(CU.reduce_umap(E, 2, int(best.n_neighbors)), groupes, lab, out / "fig_umap_2d.png")

    # 5. BERTopic sur les passages (optionnel : package bertopic) ------------------------------
    if a.bertopic:
        tm, ctop = CU.run_bertopic(ch["text"].tolist(), E_ch, min_cluster_size=15)
        pd.DataFrame([{"topic": t, "mots": ", ".join(w)} for t, w in CU.bertopic_keywords(tm).items()]).to_csv(
            out / "bertopic_topics.csv", index=False)

    # 6. Classifieurs de B (uniquement avec de VRAIES annotations) -----------------------------
    if a.labels:
        import classify as CL
        lab_df = charger_labels(a.labels, R)
        idx = [ordre.index(c) for c in lab_df.index if c in set(ordre)]
        y = lab_df.loc[[ordre[i] for i in idx], "label_exclu"].to_numpy()
        inputs = {"emb": E[idx], "text": [textes[i] for i in idx]}
        cv = CL.nested_cv(CL.model_zoo(), inputs, y)
        cv.to_csv(out / "classif_cv_imbriquee.csv", index=False)
        CL.summarize_cv(cv).to_csv(out / "classif_cv_resume.csv")

    info = {"entreprises": len(ordre), "passages": int(len(ch)), "config_hdbscan": best.to_dict(),
            "kmeans_k": int(k), "labels": bool(a.labels), "bertopic": bool(a.bertopic)}
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    print(comp.round(3).to_string(index=False))
    print(desc.to_string(index=False))


if __name__ == "__main__":
    main()
