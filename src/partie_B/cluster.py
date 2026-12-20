"""
Non supervisé : réduction de dimension, clustering, topics, cohérence.

Pourquoi réduire avant de clusteriser ?
  En 768 dimensions, toutes les distances se ressemblent (« fléau de la dimension ») et un
  algorithme par densité comme HDBSCAN ne voit plus de zones denses. On projette donc :
    - UMAP 5D pour le clustering (préserve les voisinages locaux),
    - UMAP 2D uniquement pour l'affichage.
  Baseline demandée par le cours : PCA + K-means (k choisi par l'indice de silhouette).

HDBSCAN vs K-means :
  K-means impose k et range chaque point dans un groupe ; HDBSCAN trouve seul le nombre de
  clusters et peut dire « bruit » (-1) pour une entreprise atypique ou diversifiée.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)

SEED = 42


def reduce_umap(X, n_components=5, n_neighbors=15, min_dist=0.0, seed=SEED):
    import umap
    return umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist,
                     metric="cosine", random_state=seed).fit_transform(X)


def reduce_pca(X, n_components=50, seed=SEED):
    n_components = min(n_components, X.shape[0] - 1, X.shape[1])
    return PCA(n_components, random_state=seed).fit_transform(X)


def cluster_hdbscan(Z, min_cluster_size=8, min_samples=3):
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                   cluster_selection_method="eom").fit_predict(Z)


def cluster_kmeans_best_k(Z, k_range=range(4, 21), seed=SEED):
    """Baseline : K-means avec k choisi par la silhouette (méthode vue en cours)."""
    best = None
    for k in k_range:
        lab = KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
        s = silhouette_score(Z, lab)
        if best is None or s > best[1]:
            best = (k, s, lab)
    return best[2], best[0]


def clustering_metrics(labels, Z, y_true=None) -> dict:
    """Métriques internes (sans vérité) + externes (ARI/NMI, uniquement si vérité connue)."""
    labels = np.asarray(labels)
    m = labels != -1
    k = len(set(labels[m]))
    res = dict(n_clusters=k, noise_share=float((~m).mean()))
    if k >= 2 and m.sum() > k:
        res.update(silhouette=float(silhouette_score(Z[m], labels[m])),
                   davies_bouldin=float(davies_bouldin_score(Z[m], labels[m])),
                   calinski_harabasz=float(calinski_harabasz_score(Z[m], labels[m])))
    if y_true is not None:
        y_true = np.asarray(y_true)
        # ARI sur toutes les entreprises : le bruit compte comme un « cluster » -> pénalisé
        res.update(ARI=float(adjusted_rand_score(y_true, labels)),
                   NMI=float(normalized_mutual_info_score(y_true, labels)))
    return res


def hdbscan_grid(X, y_true=None, n_neighbors_list=(10, 15, 30), mcs_list=(5, 8, 15), min_samples=3):
    """Sensibilité aux hyperparamètres. Sur données réelles (sans vérité), on choisit par
    INTERPRÉTABILITÉ : clusters assez gros pour être nommés, bruit limité, silhouette correcte."""
    rows = []
    for nn in n_neighbors_list:
        Z = reduce_umap(X, 5, nn)
        for mcs in mcs_list:
            lab = cluster_hdbscan(Z, mcs, min_samples)
            rows.append(dict(n_neighbors=nn, min_cluster_size=mcs, **clustering_metrics(lab, Z, y_true)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Topics : c-TF-IDF (le cœur de BERTopic) et BERTopic complet
# ---------------------------------------------------------------------------

def ctfidf_keywords(texts, labels, top_n=10, stop_words="english"):
    """c-TF-IDF : on concatène les textes d'un cluster en un seul « document », puis
       W(t, c) = tf(t, c) × log(1 + A / f(t))
    tf(t,c) = fréquence du mot dans le cluster (normalisée), f(t) = fréquence totale du mot,
    A = nombre moyen de mots par cluster. Un mot présent partout (« company ») est écrasé."""
    labels = np.asarray(labels)
    clusters = sorted(c for c in set(labels) if c != -1)
    docs = [" ".join(np.asarray(texts, dtype=object)[labels == c]) for c in clusters]
    cv = CountVectorizer(stop_words=stop_words, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b", min_df=1)
    tf = cv.fit_transform(docs).toarray().astype(float)
    vocab = np.array(cv.get_feature_names_out())
    tf_norm = tf / tf.sum(1, keepdims=True)
    A = tf.sum(1).mean()
    f = tf.sum(0)
    W = tf_norm * np.log(1 + A / f)
    return {c: vocab[np.argsort(-W[i])[:top_n]].tolist() for i, c in enumerate(clusters)}


def run_bertopic(chunk_texts, chunk_emb, n_neighbors=15, min_cluster_size=15, min_samples=3, seed=SEED):
    """BERTopic sur les CHUNKS avec des embeddings DÉJÀ calculés (encodeur gelé, pas de recalcul).
    On passe nos propres UMAP/HDBSCAN pour garder les mêmes réglages que le reste du projet."""
    import umap
    from bertopic import BERTopic
    tm = BERTopic(
        embedding_model=None,
        umap_model=umap.UMAP(n_neighbors=n_neighbors, n_components=5, min_dist=0.0, metric="cosine",
                             random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples),
        vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2),
        calculate_probabilities=False, verbose=False)
    topics, _ = tm.fit_transform(list(chunk_texts), embeddings=np.asarray(chunk_emb))
    return tm, np.asarray(topics)


def bertopic_keywords(tm, top_n=10):
    info = tm.get_topic_info()
    return {int(t): [w for w, _ in tm.get_topic(t)[:top_n]] for t in info.Topic if t != -1}


def company_topic(chunks: pd.DataFrame, chunk_topics, order):
    """Topic majoritaire (hors bruit) des chunks de chaque entreprise -> une étiquette par entreprise."""
    df = chunks.assign(topic=chunk_topics)
    maj = df[df.topic != -1].groupby("cik")["topic"].agg(lambda s: Counter(s).most_common(1)[0][0])
    return np.array([maj.get(c, -1) for c in order])


# ---------------------------------------------------------------------------
# Cohérence des topics (c_v, NPMI) comparée à des topics aléatoires
# ---------------------------------------------------------------------------

def tokenize(text):
    return re.findall(r"[a-z][a-z\-]+", text.lower())


def topic_coherence(topic_words: dict, texts, n_random=20, seed=SEED) -> pd.DataFrame:
    """Score de cohérence (demandé par l'énoncé). Un nombre seul ne veut rien dire : on le compare
    à des topics de même taille tirés au hasard dans le vocabulaire."""
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel
    tok = [tokenize(t) for t in texts]
    dic = Dictionary(tok)
    # gensim ne gère que les unigrammes : on découpe les bigrammes éventuels
    tw = []
    for ws in topic_words.values():
        flat = [u for w in ws for u in w.split() if u in dic.token2id]
        tw.append(list(dict.fromkeys(flat))[:10])
    tw = [t for t in tw if len(t) >= 2]
    rng = np.random.default_rng(seed)
    vocab = [w for w, _ in Counter(w for d in tok for w in d).most_common(2000)]
    rand = [list(rng.choice(vocab, len(tw[0]), replace=False)) for _ in range(n_random)]
    rows = []
    for name, topics in [("pipeline", tw), ("aleatoire", rand)]:
        r = dict(topics=name)
        for meas in ["c_v", "c_npmi"]:
            r[meas] = CoherenceModel(topics=topics, texts=tok, dictionary=dic, coherence=meas,
                                     processes=1).get_coherence()
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Description d'un clustering avec la vérité (synthétique) ou des métadonnées (réel : SIC)
# ---------------------------------------------------------------------------

def describe_clusters(labels, meta: pd.DataFrame, keywords: dict, group_col="sector") -> pd.DataFrame:
    rows = []
    for c in sorted(set(labels)):
        sub = meta[np.asarray(labels) == c]
        top = sub[group_col].value_counts()
        rows.append(dict(cluster=c, taille=len(sub), groupe_dominant=top.index[0],
                         purete=round(top.iloc[0] / len(sub), 3),
                         mots_cles=", ".join(keywords.get(c, [])[:8]) if c != -1 else "(bruit)"))
    return pd.DataFrame(rows)
