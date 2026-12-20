"""
Partie B — exécution de bout en bout sur DONNÉES SYNTHÉTIQUES (vérité connue).

  python run_synthetic.py                          # encodeur TF-IDF+SVD (aucun téléchargement)
  python run_synthetic.py --encoders tfidf_svd e5 minilm   # + encodeurs neuronaux (internet requis au 1er lancement)
  python run_synthetic.py --fast                   # moins de répétitions (test rapide)

Résultats dans outputs/synthetic/ : tableaux CSV, figures PNG, embeddings, modèle entraîné.
"""
from __future__ import annotations

import argparse
import json
import warnings
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
import classify as CL  # noqa: E402
import cluster as CU  # noqa: E402
import embed as EM  # noqa: E402
import plots as PL  # noqa: E402
import synth as SY  # noqa: E402

warnings.filterwarnings("ignore")  # messages internes UMAP/sklearn sans impact
pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 90)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------
# Test 1 : UMAP + HDBSCAN sur embeddings gaussiens (mécanisme parfaitement maîtrisé)
# ---------------------------------------------------------------------------

def gaussian_tests(out: Path, seeds, r_values=(2, 4, 5, 6, 8), mixed=(0.0, 0.1, 0.2, 0.3)):
    rows = []
    for r in r_values:
        for s in seeds:
            X, y, _ = SY.make_gaussian_embeddings(n=400, k=8, r=r, seed=s)
            Z = CU.reduce_umap(X, 5, 15, seed=s)
            lab = CU.cluster_hdbscan(Z, 8, 3)
            rows.append(dict(r=r, seed=s, method="UMAP + HDBSCAN", **CU.clustering_metrics(lab, Z, y)))
            P = CU.reduce_pca(X, 50, seed=s)
            labk, k = CU.cluster_kmeans_best_k(P, range(4, 13), seed=s)
            rows.append(dict(r=r, seed=s, method="PCA + K-means (baseline)", **CU.clustering_metrics(labk, P, y)))
    df = pd.DataFrame(rows)
    agg = (df.groupby(["method", "r"], sort=False)
           .agg(ARI_mean=("ARI", "mean"), ARI_std=("ARI", "std"), noise=("noise_share", "mean"),
                clusters=("n_clusters", "mean")).reset_index().round(3))
    agg.to_csv(out / "gauss_ari_vs_noise.csv", index=False)
    PL.ari_vs_noise(agg, out / "fig_gauss_ari_vs_noise.png")

    rows = []
    for ms in mixed:
        for s in seeds:
            X, y, info = SY.make_gaussian_embeddings(n=400, k=8, r=4, mixed_share=ms, seed=s)
            Z = CU.reduce_umap(X, 5, 15, seed=s)
            lab = CU.cluster_hdbscan(Z, 8, 3)
            pure = ~info.mixed.values  # l'ARI se calcule sur les entreprises « pures »
            m = CU.clustering_metrics(lab[pure], Z[pure], y[pure])
            rows.append(dict(mixed_share=ms, seed=s, ARI_pures=m["ARI"],
                             noise_mixtes=float((lab[~pure] == -1).mean()) if (~pure).any() else np.nan,
                             noise_total=float((lab == -1).mean())))
    mix = pd.DataFrame(rows).groupby("mixed_share").mean(numeric_only=True).drop(columns="seed").round(3)
    mix.to_csv(out / "gauss_mixed.csv")
    return agg, mix


# ---------------------------------------------------------------------------
# Test 2 : corpus textuel synthétique, pour un encodeur donné
# ---------------------------------------------------------------------------

def text_pipeline(corpus: pd.DataFrame, enc_key: str, out_root: Path, n_repeats: int):
    out = out_root / enc_key
    log(f"[{enc_key}] embeddings")
    res = EM.build_embeddings(corpus, enc_key, out_root)
    E, E_chunks, chunks = res["E"], res["E_chunks"], res["chunks"]
    summary = dict(encoder=enc_key, dim=int(E.shape[1]), n_chunks=len(chunks))

    # --- Clustering entreprises : UMAP+HDBSCAN vs baseline PCA+K-means
    log(f"[{enc_key}] clustering")
    Z5 = CU.reduce_umap(E, 5, 15)
    lab = CU.cluster_hdbscan(Z5, 8, 3)
    m_h = CU.clustering_metrics(lab, Z5, corpus.sector)
    P = CU.reduce_pca(E, 50)
    labk, k = CU.cluster_kmeans_best_k(P, range(6, 21))
    m_k = CU.clustering_metrics(labk, P, corpus.sector)
    comp = pd.DataFrame([dict(methode="UMAP5 + HDBSCAN", **m_h), dict(methode=f"PCA50 + K-means (k={k})", **m_k)]).round(3)
    comp.to_csv(out / "clustering_comparaison.csv", index=False)
    summary.update(ARI_hdbscan=m_h["ARI"], ARI_kmeans=m_k["ARI"], n_clusters=m_h["n_clusters"],
                   noise=m_h["noise_share"])

    grid = CU.hdbscan_grid(E, corpus.sector).round(3)
    grid.to_csv(out / "hdbscan_grille.csv", index=False)

    kw = CU.ctfidf_keywords(corpus.item1.tolist(), lab)
    desc = CU.describe_clusters(lab, corpus, kw, "sector")
    desc.to_csv(out / "clusters_topics.csv", index=False)
    pd.DataFrame({"cik": corpus.cik, "cluster": lab}).to_csv(out / "clusters.csv", index=False)
    Z2 = CU.reduce_umap(E, 2, 15, min_dist=0.5)
    PL.umap_types_and_clusters(Z2, corpus.type, lab, out / "fig_umap_2d.png")

    # --- BERTopic sur les chunks + cohérence
    log(f"[{enc_key}] BERTopic + cohérence")
    tm, ctop = CU.run_bertopic(chunks.text.tolist(), E_chunks, min_cluster_size=15)
    bkw = CU.bertopic_keywords(tm)
    comp_topic = CU.company_topic(chunks, ctop, corpus.cik.tolist())
    pd.DataFrame([dict(topic=t, n_chunks=int((ctop == t).sum()), mots=", ".join(w[:8])) for t, w in bkw.items()]) \
        .to_csv(out / "bertopic_topics.csv", index=False)
    coh = CU.topic_coherence(kw, chunks.text.tolist())
    coh.insert(0, "source", "c-TF-IDF clusters entreprises")
    coh_b = CU.topic_coherence(bkw, chunks.text.tolist())
    coh_b.insert(0, "source", "BERTopic chunks")
    coh = pd.concat([coh, coh_b]).round(3)
    coh.to_csv(out / "coherence.csv", index=False)
    summary.update(bertopic_topics=len(bkw), bertopic_noise=float((ctop == -1).mean()),
                   ARI_bertopic_entreprise=float(CU.adjusted_rand_score(corpus.sector, comp_topic)),
                   cv_ctfidf=float(coh.iloc[0].c_v), cv_bertopic=float(coh_b.iloc[0].c_v))

    # --- Classifieur : échantillon annoté stratifié (100) -> CV imbriquée -> test sur les 290 autres
    log(f"[{enc_key}] classifieur (CV imbriquée)")
    y = corpus.excluded.values
    ann = CL.stratified_annotation_sample(corpus, 100)
    rest = np.setdiff1d(np.arange(len(corpus)), ann)
    texts = corpus.item1.tolist()
    inp = lambda idx: {"emb": E[idx], "text": [texts[i] for i in idx]}  # noqa: E731
    models = CL.model_zoo()
    cv = CL.nested_cv(models, inp(ann), y[ann], n_repeats=n_repeats)
    cv_sum = CL.summarize_cv(cv)
    cv_sum.to_csv(out / "classif_cv_imbriquee.csv")
    hold, fit = CL.evaluate_holdout(models, inp(ann), y[ann], inp(rest), y[rest])
    hold.to_csv(out / "classif_hors_echantillon.csv", index=False)
    err = CL.error_rates_by_type(corpus.type.values[rest], fit["preds"])
    err.to_csv(out / "classif_erreurs_par_type.csv")
    words = CL.tfidf_top_words(fit["models"]["logreg_tfidf"])
    words.to_csv(out / "interpretabilite_mots_tfidf.csv", index=False)

    # modèle final (régression logistique sur embeddings) + exemple d'explication locale
    final = fit["models"]["logreg_emb"].best_estimator_
    joblib.dump(dict(model=final, encoder=enc_key, trained_on=corpus.cik.values[ann].tolist()),
                out / "classifier_logreg_emb.joblib")
    ex_cik = corpus.cik[(corpus.type == "mixte_significative")].iloc[0]
    expl = CL.explain_by_nearest_chunks(E_chunks, chunks, final, ex_cik)
    expl.to_csv(out / "explication_exemple_mixte.csv", index=False)
    summary.update({f"F1_holdout_{r.model}": r.f1 for r in hold.itertuples()})
    return summary, dict(comp=comp, desc=desc, coh=coh, cv=cv_sum, hold=hold, err=err, words=words, expl=expl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["tfidf_svd"])
    ap.add_argument("--out", default="outputs/synthetic")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    log("Test 1 : embeddings gaussiens")
    seeds = [0, 1] if a.fast else [0, 1, 2, 3, 4]
    agg, mix = gaussian_tests(out, seeds)
    print(agg.to_string(index=False)); print(mix)

    log("Test 2 : corpus textuel synthétique")
    corpus = SY.make_text_corpus(seed=42)
    corpus.to_parquet(out / "companies_synth.parquet", index=False)
    print(corpus.type.value_counts().to_string())

    summaries = []
    for enc in a.encoders:
        s, r = text_pipeline(corpus, enc, out, n_repeats=3 if a.fast else 10)
        summaries.append(s)
        for k, v in r.items():
            print(f"\n--- [{enc}] {k}\n{v.to_string() if hasattr(v, 'to_string') else v}")
    comp = pd.DataFrame(summaries).round(3)
    comp.to_csv(out / "comparaison_encodeurs.csv", index=False)
    print("\n=== Comparaison des encodeurs\n", comp.T.to_string())
    (out / "run_info.json").write_text(json.dumps(dict(encoders=a.encoders, fast=a.fast, seeds=seeds), indent=2))
    log("terminé")


if __name__ == "__main__":
    main()
