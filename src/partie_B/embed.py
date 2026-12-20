"""
Embeddings : découpage en chunks, encodage, agrégation par entreprise.

Trois encodeurs comparables (consigne : « comparer au moins deux encodeurs ») :
  - "tfidf_svd"  : baseline lexicale (TF-IDF 1-2 grammes + SVD), aucun réseau de neurones.
  - "e5"         : intfloat/multilingual-e5-base (768 dim, 512 tokens, préfixes query:/passage:).
  - "minilm"     : sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384 dim, 128 tokens).

Les encodeurs neuronaux sont GELÉS (on ne les ré-entraîne pas) : on calcule les vecteurs
une fois, on les sauvegarde (embeddings.npy) et toutes les étapes suivantes les relisent.

Sorties (contrat d'interface avec les membres A et C) :
  embeddings.npy        (n_entreprises, d)  moyenne normalisée des chunks, une ligne par entreprise
  ids.csv               cik dans le même ordre que embeddings.npy
  chunk_embeddings.npy  (n_chunks, d)       un vecteur par chunk (pour la similarité « max » du membre C)
  chunks.csv            cik, chunk_id, text  dans le même ordre que chunk_embeddings.npy
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {
    "e5": dict(name="intfloat/multilingual-e5-base", query_prefix="query: ", passage_prefix="passage: ",
               chunk_words=200, overlap=40),
    "minilm": dict(name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", query_prefix="",
                   passage_prefix="", chunk_words=80, overlap=15),  # entrée max 128 tokens -> chunks courts
}


# ---------------------------------------------------------------------------
# Découpage
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def chunk_text(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Chunks d'environ `size` mots, coupés aux frontières de phrases, avec ~`overlap` mots repris
    du chunk précédent (pour ne pas couper en deux une phrase décisive)."""
    out, cur, n = [], [], 0
    for s in split_sentences(text):
        w = len(s.split())
        if n + w > size and cur:
            out.append(" ".join(cur))
            tail = " ".join(" ".join(cur).split()[-overlap:]) if overlap else ""
            cur, n = ([tail], len(tail.split())) if tail else ([], 0)
        cur.append(s)
        n += w
    if cur:
        out.append(" ".join(cur))
    return out


def make_chunks(companies: pd.DataFrame, size: int, overlap: int, text_col: str = "item1") -> pd.DataFrame:
    rows = []
    for cik, txt in zip(companies["cik"], companies[text_col]):
        for j, c in enumerate(chunk_text(txt, size, overlap)):
            rows.append((str(cik), j, c))
    return pd.DataFrame(rows, columns=["cik", "chunk_id", "text"])


# ---------------------------------------------------------------------------
# Encodeurs
# ---------------------------------------------------------------------------

def _normalize(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


class TfidfSvdEncoder:
    """Baseline lexicale : ne comprend pas les synonymes, mais ne demande ni GPU ni téléchargement."""

    def __init__(self, dim: int = 100, seed: int = 42):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
        self.svd = TruncatedSVD(dim, random_state=seed)
        self.name = f"tfidf_svd{dim}"

    def fit(self, texts):
        self.svd.fit(self.vec.fit_transform(texts))
        return self

    def encode_passages(self, texts):
        return _normalize(self.svd.transform(self.vec.transform(texts)))

    encode_queries = encode_passages


class SentenceEncoder:
    """Encodeur neuronal gelé (sentence-transformers). Nécessite internet au 1er lancement
    (téléchargement depuis Hugging Face), ensuite le modèle est en cache."""

    def __init__(self, key: str = "e5", batch_size: int = 32, device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.cfg = MODELS[key]
        self.model = SentenceTransformer(self.cfg["name"], device=device)
        self.batch_size = batch_size
        self.name = key

    def fit(self, texts):  # rien à apprendre : le modèle est gelé
        return self

    def encode_passages(self, texts):
        texts = [self.cfg["passage_prefix"] + t for t in texts]
        return _normalize(self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                            show_progress_bar=True))

    def encode_queries(self, texts):
        texts = [self.cfg["query_prefix"] + t for t in texts]
        return _normalize(self.model.encode(texts, normalize_embeddings=True))


def get_encoder(key: str):
    if key.startswith("tfidf"):
        return TfidfSvdEncoder()
    return SentenceEncoder(key)


def chunk_params(key: str) -> tuple[int, int]:
    if key in MODELS:
        return MODELS[key]["chunk_words"], MODELS[key]["overlap"]
    return 60, 10  # TF-IDF : pas de limite de longueur ; chunks courts comme sur le corpus synthétique


# ---------------------------------------------------------------------------
# Agrégation par entreprise
# ---------------------------------------------------------------------------

def aggregate(chunk_emb: np.ndarray, chunk_ciks: pd.Series, order: list[str]) -> np.ndarray:
    """Moyenne des chunks de chaque entreprise, re-normalisée (norme 1 -> produit scalaire = cosinus).
    Remarque pédagogique : la moyenne « dilue » une activité minoritaire ; c'est pour cela qu'on
    garde aussi les vecteurs de chunks (le membre C prend le MAX de similarité sur les chunks)."""
    df = pd.DataFrame({"cik": chunk_ciks.values, "i": np.arange(len(chunk_ciks))})
    groups = df.groupby("cik")["i"].apply(list)
    M = np.stack([chunk_emb[groups[c]].mean(0) for c in order])
    return _normalize(M)


def build_embeddings(companies: pd.DataFrame, encoder_key: str, out_dir: str | Path,
                     text_col: str = "item1") -> dict:
    """Pipeline complet pour un encodeur : chunks -> vecteurs -> agrégation -> fichiers."""
    out = Path(out_dir) / encoder_key
    out.mkdir(parents=True, exist_ok=True)
    size, overlap = chunk_params(encoder_key)
    chunks = make_chunks(companies, size, overlap, text_col)
    enc = get_encoder(encoder_key).fit(chunks["text"].tolist())
    E_chunks = enc.encode_passages(chunks["text"].tolist())
    order = companies["cik"].astype(str).tolist()
    E = aggregate(E_chunks, chunks["cik"], order)
    np.save(out / "embeddings.npy", E)
    pd.DataFrame({"cik": order}).to_csv(out / "ids.csv", index=False)
    np.save(out / "chunk_embeddings.npy", E_chunks)
    chunks.to_csv(out / "chunks.csv", index=False)
    return dict(E=E, E_chunks=E_chunks, chunks=chunks, encoder=enc, dir=out)


def load_embeddings(dir_: str | Path):
    d = Path(dir_)
    E = np.load(d / "embeddings.npy")
    ids = pd.read_csv(d / "ids.csv", dtype={"cik": str})["cik"].tolist()
    assert len(ids) == len(E), "embeddings.npy et ids.csv n'ont pas le même nombre de lignes"
    return E, ids
