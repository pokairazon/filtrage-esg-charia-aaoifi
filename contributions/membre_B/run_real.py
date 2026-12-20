"""
Partie B — même chaîne sur les VRAIES données (10-K SEC), une fois companies.parquet livré par A.

  python run_real.py --companies data/interim/companies.parquet --encoders e5 minilm tfidf_svd
  python run_real.py ... --labels data/processed/labels.csv     # quand C a livré les annotations

Hypothèses sur companies.parquet (à confirmer avec A) : colonnes `cik`, `name`, `item1`
(texte de l'Item 1 nettoyé), et si possible `sic` (code sectoriel, sert à décrire les clusters).
Hypothèse sur labels.csv (annexe C du rapport) : cik, label_exclu (0/1), categorie, annotateur, remarque.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
import classify as CL  # noqa: E402
import cluster as CU  # noqa: E402
import embed as EM  # noqa: E402
import plots as PL  # noqa: E402

warnings.filterwarnings("ignore")


def read_table(path):
    """Lit .parquet, .csv (et les .csv renommés .xls par erreur, ce sont des CSV)."""
    p = str(path)
    df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, dtype={"cik": str})
    df["cik"] = df["cik"].astype(str)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--companies", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--encoders", nargs="+", default=["e5", "minilm", "tfidf_svd"])
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--min-cluster-size", type=int, default=10)
    ap.add_argument("--truth", default=None,
                    help="CSV de vérité (données synthétiques) : cik, secteur_vrai, type_entreprise, exclue_vraie")
    a = ap.parse_args()

    comp = read_table(a.companies)
    if "item1" not in comp.columns and "item1_text" in comp.columns:
        comp = comp.rename(columns={"item1_text": "item1"})
    comp = comp.dropna(subset=["item1"]).reset_index(drop=True)
    group_col = "sic" if "sic" in comp.columns else "name"
    truth = None
    if a.truth:  # vérité connue -> ARI, échantillon annoté simulé (100), test sur le reste
        truth = read_table(a.truth).set_index("cik").loc[comp.cik]
        comp["secteur_vrai"] = truth.secteur_vrai.values
        comp["type"] = truth.type_entreprise.values
        group_col = "secteur_vrai"
    print(f"{len(comp)} entreprises ; mots par Item 1 :",
          comp.item1.str.split().str.len().describe().round(0).to_dict())

    labels = None
    if a.labels:
        lab = pd.read_csv(a.labels, dtype={"cik": str})
        lab = lab[lab.label_exclu.isin([0, 1])]  # les « à revoir » sont écartés
        labels = lab.groupby("cik").label_exclu.agg(lambda s: int(s.mean() >= 0.5))  # vote majoritaire

    summary = []
    for enc in a.encoders:
        out = Path(a.out) / enc
        res = EM.build_embeddings(comp, enc, a.out)
        E, E_chunks, chunks = res["E"], res["E_chunks"], res["chunks"]

        Z5 = CU.reduce_umap(E, 5, 15)
        lab_h = CU.cluster_hdbscan(Z5, a.min_cluster_size, 3)
        P = CU.reduce_pca(E, 50)
        lab_k, k = CU.cluster_kmeans_best_k(P, range(6, 31))
        yv = comp.secteur_vrai if truth is not None else None
        cmp_ = pd.DataFrame([dict(methode="UMAP5 + HDBSCAN", **CU.clustering_metrics(lab_h, Z5, yv)),
                             dict(methode=f"PCA50 + K-means (k={k})", **CU.clustering_metrics(lab_k, P, yv))]).round(3)
        cmp_.to_csv(out / "clustering_comparaison.csv", index=False)
        CU.hdbscan_grid(E, yv, mcs_list=(8, 10, 15)).round(3).to_csv(out / "hdbscan_grille.csv", index=False)
        kw = CU.ctfidf_keywords(comp.item1.tolist(), lab_h)
        CU.describe_clusters(lab_h, comp, kw, group_col).to_csv(out / "clusters_topics.csv", index=False)
        pd.DataFrame({"cik": comp.cik, "cluster": lab_h}).to_csv(out / "clusters.csv", index=False)
        Z2 = CU.reduce_umap(E, 2, 15, min_dist=0.5)
        types = list(comp["type"]) if truth is not None else ["neutre"] * len(comp)  # pas de vérité : on colore tout pareil (ou par label si dispo)
        if labels is not None and truth is None:
            types = ["exclue" if labels.get(c, -1) == 1 else "neutre" for c in comp.cik]
        PL.umap_types_and_clusters(Z2, types, lab_h, out / "fig_umap_2d.png")

        tm, ctop = CU.run_bertopic(chunks.text.tolist(), E_chunks, min_cluster_size=15)
        bkw = CU.bertopic_keywords(tm)
        tm.get_topic_info().to_csv(out / "bertopic_topics.csv", index=False)
        kw_c = CU.topic_coherence(kw, chunks.text.tolist()).assign(source="c-TF-IDF clusters")
        kw_b = CU.topic_coherence(bkw, chunks.text.tolist()).assign(source="BERTopic chunks")
        pd.concat([kw_c, kw_b]).round(3).to_csv(out / "coherence.csv", index=False)
        row = dict(encoder=enc, n_clusters=cmp_.n_clusters[0], noise=cmp_.noise_share[0],
                   silhouette=cmp_.get("silhouette", pd.Series([np.nan]))[0], bertopic_topics=len(bkw),
                   cv_ctfidf=kw_c.c_v.iloc[0], cv_bertopic=kw_b.c_v.iloc[0])
        if truth is not None:
            row.update(ARI_hdbscan=cmp_.ARI[0], ARI_kmeans=cmp_.ARI[1])
            y = truth.exclue_vraie.astype(int).values
            ann = CL.stratified_annotation_sample(comp.assign(type=comp["type"].replace(
                {"mixte_significatif": "mixte_significative", "mixte_marginal": "mixte_marginale"})), 100)
            rest = np.setdiff1d(np.arange(len(comp)), ann)
            texts = comp.item1.tolist()
            inp = lambda ix: {"emb": E[ix], "text": [texts[i] for i in ix]}  # noqa: E731
            models = CL.model_zoo()
            CL.summarize_cv(CL.nested_cv(models, inp(ann), y[ann])).to_csv(out / "classif_cv_imbriquee.csv")
            hold, fit = CL.evaluate_holdout(models, inp(ann), y[ann], inp(rest), y[rest])
            hold.to_csv(out / "classif_hors_echantillon.csv", index=False)
            CL.error_rates_by_type(comp["type"].values[rest], fit["preds"]).to_csv(out / "classif_erreurs_par_type.csv")
            CL.tfidf_top_words(fit["models"]["logreg_tfidf"]).to_csv(out / "interpretabilite_mots_tfidf.csv", index=False)
            final = fit["models"]["logreg_emb"].best_estimator_
            joblib.dump(dict(model=final, encoder=enc, trained_on=comp.cik.values[ann].tolist()),
                        out / "classifier_logreg_emb.joblib")
            pd.DataFrame({"cik": comp.cik.values[ann]}).to_csv(out / "echantillon_annote_simule.csv", index=False)
            row.update({f"F1_holdout_{r.model}": r.f1 for r in hold.itertuples()})

        if labels is not None and truth is None:
            idx = np.array([i for i, c in enumerate(comp.cik) if c in labels.index])
            y = labels.loc[comp.cik.values[idx]].values
            inp = {"emb": E[idx], "text": comp.item1.values[idx].tolist()}
            cv = CL.nested_cv(CL.model_zoo(), inp, y, n_repeats=10)
            CL.summarize_cv(cv).to_csv(out / "classif_cv_imbriquee.csv")
            row.update({f"F1_{m}": cv[cv.model == m].f1.mean() for m in cv.model.unique()})
            final = CL.model_zoo()["logreg_emb"][0].fit(E[idx], y).best_estimator_
            joblib.dump(dict(model=final, encoder=enc), out / "classifier_logreg_emb.joblib")
        summary.append(row)
    pd.DataFrame(summary).round(3).to_csv(Path(a.out) / "comparaison_encodeurs.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
