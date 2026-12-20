"""
Filtre sémantique (faible supervision) : requêtes d'exclusion, similarité cosinus, normalisation,
agrégation, seuils de décision, et classifieur léger de comparaison.

Score d'une entreprise i pour une catégorie k (rapport, section 3.2) :

    s(i, k) = max_j [ (1/r) * sum_l cos(c_j, q_l) ]

c_j : embeddings des chunks de i (norme 1), q_l : embeddings des r requêtes de k (norme 1)
-> produit scalaire = cosinus. On moyenne sur les requêtes (stabilité vis-à-vis de la formulation)
puis on prend le maximum sur les chunks (une activité accessoire n'apparaît que dans un passage).

Normalisation : z-score PAR CATÉGORIE, calculé sur tout le corpus, SANS label (pas de fuite) :
    z(i, k) = (s(i, k) - moyenne_k) / écart-type_k
car les lignes de base diffèrent (armement ~0,777 contre tabac ~0,796 avec E5).
Score global d'exclusion : z_max(i) = max_k z(i, k).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config


# --------------------------------------------------------------------------------------------
# Requêtes et encodage
# --------------------------------------------------------------------------------------------
def charger_requetes(chemin, langue="en") -> dict:
    q = pd.read_csv(chemin, encoding="utf-8-sig")
    q = q[q.langue == langue]
    return q.groupby("categorie")["requete_avec_prefixe_e5"].apply(list).to_dict()


def encoder_requetes(requetes: dict, modele=config.ENCODEUR) -> dict:
    """Encode les requêtes (préfixe « query: » déjà présent). Nécessite sentence-transformers :
    à lancer sur le PC (le modèle se télécharge au premier lancement)."""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(modele)
    return {k: m.encode(v, normalize_embeddings=True) for k, v in requetes.items()}


def encoder_chunks(textes, modele=config.ENCODEUR, batch_size=32):
    """Encode des passages avec le préfixe « passage: » attendu par E5."""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(modele)
    return m.encode(["passage: " + t for t in textes], normalize_embeddings=True,
                    batch_size=batch_size, show_progress_bar=True).astype(np.float32)


# --------------------------------------------------------------------------------------------
# Similarités
# --------------------------------------------------------------------------------------------
def scores_cosinus(chunk_emb: np.ndarray, chunk_cik, requetes_emb: dict, agregation: str = config.AGREGATION_CHUNKS,
                   ordre_cik=None) -> pd.DataFrame:
    """Matrice entreprises x catégories des scores s(i, k).

    chunk_cik[j] = CIK du chunk j (même ordre que chunk_emb). Résultat indexé par CIK (trié, ou
    dans `ordre_cik` si fourni)."""
    groupes = pd.Series(np.arange(len(chunk_cik))).groupby(np.asarray(chunk_cik)).indices
    ids = list(ordre_cik) if ordre_cik is not None else sorted(groupes)
    out = {}
    for k, Q in requetes_emb.items():
        sim = chunk_emb @ np.asarray(Q).T            # (n_chunks, r) cosinus
        m = sim.mean(axis=1)                         # moyenne sur les requêtes
        agg = np.max if agregation == "max" else np.mean
        out[k] = [agg(m[groupes[c]]) if c in groupes else np.nan for c in ids]
    return pd.DataFrame(out, index=pd.Index(ids, name="cik"))


def normaliser(scores: pd.DataFrame, methode: str = config.NORMALISATION) -> pd.DataFrame:
    """Normalisation par catégorie, statistiques calculées sur le corpus entier (sans label)."""
    if methode == "zscore":
        return (scores - scores.mean()) / scores.std()
    if methode == "minmax":
        return (scores - scores.min()) / (scores.max() - scores.min())
    if methode == "rang":
        return scores.rank(pct=True)
    if methode == "brut":
        return scores.copy()
    raise ValueError(methode)


def score_global(z: pd.DataFrame) -> pd.Series:
    return z.max(axis=1).rename("z_max")


# --------------------------------------------------------------------------------------------
# Seuils
# --------------------------------------------------------------------------------------------
def seuil_f1(score: pd.Series, y: pd.Series) -> float:
    """Seuil qui maximise le F1 (candidats = milieux entre valeurs consécutives).
    En cas d'égalité, on garde le seuil le plus BAS (on privilégie le rappel : laisser passer une
    entreprise exclue est plus grave que d'en écarter une à tort)."""
    v = np.sort(np.unique(score.to_numpy()))
    cands = np.r_[v[0] - 1e-9, (v[:-1] + v[1:]) / 2, v[-1] + 1e-9]
    f1 = [f1_score(y, (score >= t).astype(int), zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f1))])


def apprendre_seuils(z: pd.DataFrame, labels: pd.DataFrame, par_categorie: bool = True) -> dict:
    """Seuils appris sur des entreprises annotées.

    labels : index CIK, colonnes label_exclu (0/1) et categorie (« alcool », « armement;tabac »...).
    par_categorie=True : un seuil tau_k par catégorie (F1 sur « relève de k ») ;
    sinon un seul seuil sur z_max."""
    zl = z.loc[labels.index]
    if not par_categorie:
        return {"global": seuil_f1(zl.max(axis=1), labels.label_exclu)}
    seuils = {}
    cat = labels.categorie.fillna("")
    for k in z.columns:
        yk = cat.str.contains(k).astype(int)
        seuils[k] = seuil_f1(zl[k], yk) if yk.sum() > 0 else float(zl[k].max() + 1e-9)
    return seuils


def appliquer_seuils(z: pd.DataFrame, seuils: dict) -> pd.DataFrame:
    """Retourne exclu_<k> (0/1) par catégorie, Q_exclu (au moins une catégorie) et categories_detectees."""
    if "global" in seuils:
        q = (z.max(axis=1) >= seuils["global"]).astype(int)
        det = z.idxmax(axis=1).where(q == 1, "")
        return pd.DataFrame({"Q_exclu": q, "categories_detectees": det})
    flags = pd.DataFrame({f"exclu_{k}": (z[k] >= t).astype(int) for k, t in seuils.items()})
    out = flags.copy()
    out["Q_exclu"] = flags.max(axis=1)
    out["categories_detectees"] = flags.apply(lambda r: ";".join(k[6:] for k, v in r.items() if v), axis=1)
    return out


def score_marge(z: pd.DataFrame, seuils: dict) -> pd.Series:
    """Score continu pour l'AUC : max_k (z_k - tau_k). > 0 <=> exclue par le filtre."""
    if "global" in seuils:
        return (z.max(axis=1) - seuils["global"]).rename("marge_Q")
    return pd.DataFrame({k: z[k] - t for k, t in seuils.items()}).max(axis=1).rename("marge_Q")


# --------------------------------------------------------------------------------------------
# Évaluation sans fuite (seuils appris DANS les plis d'entraînement)
# --------------------------------------------------------------------------------------------
def cv_seuils(z: pd.DataFrame, labels: pd.DataFrame, par_categorie=True,
              n_splits=config.CV_PLIS, n_repeats=config.CV_REPETITIONS, seed=config.SEED) -> pd.DataFrame:
    """Validation croisée stratifiée répétée. Retourne une ligne par pli (précision, rappel, F1, AUC)."""
    from sklearn.metrics import precision_score, recall_score
    y = labels.label_exclu
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for i, (tr, te) in enumerate(cv.split(labels, y)):
        s = apprendre_seuils(z, labels.iloc[tr], par_categorie)
        zt = z.loc[labels.index[te]]
        pred = appliquer_seuils(zt, s)["Q_exclu"]
        yt = y.iloc[te]
        rows.append({"pli": i, "precision": precision_score(yt, pred, zero_division=0),
                     "rappel": recall_score(yt, pred, zero_division=0), "F1": f1_score(yt, pred, zero_division=0),
                     "AUC": roc_auc_score(yt, score_marge(zt, s)) if yt.nunique() == 2 else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Classifieur léger (méthodologie d'Abdellah Karrouchi) : comparaison au filtre par seuils
# --------------------------------------------------------------------------------------------
def _logreg():
    return GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
                        {"logisticregression__C": [0.01, 0.1, 1, 10]}, scoring="f1",
                        cv=StratifiedKFold(3, shuffle=True, random_state=0))


def cv_classifieur(X: pd.DataFrame, labels: pd.DataFrame, n_splits=config.CV_PLIS, n_repeats=config.CV_REPETITIONS,
                   seed=config.SEED) -> pd.DataFrame:
    """CV imbriquée : boucle interne (GridSearchCV) choisit C, boucle externe mesure. Pas de fuite."""
    from sklearn.metrics import precision_score, recall_score
    y = labels.label_exclu
    Xl = X.loc[labels.index]
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for i, (tr, te) in enumerate(cv.split(Xl, y)):
        m = _logreg().fit(Xl.iloc[tr], y.iloc[tr])
        p = m.predict_proba(Xl.iloc[te])[:, 1]
        yt, pred = y.iloc[te], (p >= 0.5).astype(int)
        rows.append({"pli": i, "precision": precision_score(yt, pred, zero_division=0),
                     "rappel": recall_score(yt, pred, zero_division=0), "F1": f1_score(yt, pred, zero_division=0),
                     "AUC": roc_auc_score(yt, p) if yt.nunique() == 2 else np.nan})
    return pd.DataFrame(rows)


def entrainer_classifieur(X: pd.DataFrame, labels: pd.DataFrame):
    """Entraîne sur toutes les annotées ; retourne (modèle, probabilité pour toutes les entreprises)."""
    m = _logreg().fit(X.loc[labels.index], labels.label_exclu)
    return m, pd.Series(m.predict_proba(X)[:, 1], index=X.index, name="proba_exclu")
