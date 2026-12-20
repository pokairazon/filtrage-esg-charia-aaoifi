"""
Classifieur léger sur les embeddings (étape 4 de l'énoncé, évalué avec le membre C).

Consigne du cours : « toujours comparer au moins une baseline simple à deux modèles plus
avancés, avec une validation adaptée (stratifiée) ». On compare donc :
  - dummy            : prédit au hasard selon les proportions -> plancher à battre
  - logreg_tfidf     : baseline NLP classique (sac de mots), interprétable mot par mot
  - logreg_emb       : régression logistique L2 sur l'embedding moyen de l'entreprise
  - svm_emb          : SVM à noyau RBF sur l'embedding (frontière non linéaire)

Validation : validation croisée IMBRIQUÉE (nested CV, vue en cours) :
  - boucle externe 5 plis stratifiés × 10 répétitions -> estime la performance ;
  - boucle interne 3 plis -> choisit l'hyperparamètre C (force de régularisation) ;
  -> aucun pli de test n'a servi à choisir C : pas de fuite de données.
  Le TF-IDF est appris DANS chaque pli d'entraînement (il est dans le Pipeline).
Classes pondérées (class_weight="balanced") : les entreprises exclues sont minoritaires.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

SEED = 42
C_GRID = [0.01, 0.1, 1, 10, 100]


def model_zoo(seed=SEED) -> dict:
    """nom -> (estimateur, type d'entrée : 'emb' ou 'text')."""
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    lr = LogisticRegression(class_weight="balanced", max_iter=5000)
    return {
        "dummy": (DummyClassifier(strategy="stratified", random_state=seed), "emb"),
        "logreg_tfidf": (GridSearchCV(
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                                stop_words="english")),
                      ("clf", clone(lr))]),
            {"clf__C": C_GRID}, cv=inner, scoring="f1"), "text"),
        "logreg_emb": (GridSearchCV(clone(lr), {"C": C_GRID}, cv=inner, scoring="f1"), "emb"),
        "svm_emb": (GridSearchCV(SVC(kernel="rbf", class_weight="balanced"),
                                 {"C": [0.1, 1, 10, 100], "gamma": ["scale"]}, cv=inner, scoring="f1"), "emb"),
    }


def _take(X, idx):
    return [X[i] for i in idx] if isinstance(X, list) else X[idx]


def nested_cv(models: dict, inputs: dict, y, n_splits=5, n_repeats=10, seed=SEED) -> pd.DataFrame:
    """inputs = {'emb': matrice (n, d), 'text': liste de n textes}. Retourne une ligne par pli et modèle."""
    y = np.asarray(y)
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for fold, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y)):
        for name, (est, kind) in models.items():
            X = inputs[kind]
            m = clone(est).fit(_take(X, tr), y[tr])
            p = m.predict(_take(X, te))
            rows.append(dict(model=name, fold=fold, precision=precision_score(y[te], p, zero_division=0),
                             recall=recall_score(y[te], p, zero_division=0), f1=f1_score(y[te], p, zero_division=0)))
    return pd.DataFrame(rows)


def summarize_cv(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("model")[["precision", "recall", "f1"]]
    s = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    return s.loc[sorted(s.index, key=lambda n: df[df.model == n].f1.mean())]


def evaluate_holdout(models: dict, inputs_tr: dict, y_tr, inputs_te: dict, y_te) -> tuple[pd.DataFrame, dict]:
    """Entraîne sur l'échantillon annoté, teste sur le reste. Possible UNIQUEMENT en synthétique
    (vérité connue partout) : permet de voir si la CV sur 100 entreprises était optimiste ou pessimiste."""
    rows, fitted, preds = [], {}, {}
    for name, (est, kind) in models.items():
        m = clone(est).fit(inputs_tr[kind], y_tr)
        p = m.predict(inputs_te[kind])
        tn, fp, fn, tp = confusion_matrix(y_te, p, labels=[0, 1]).ravel()
        best_c = getattr(m, "best_params_", {})
        rows.append(dict(model=name, precision=precision_score(y_te, p, zero_division=0),
                         recall=recall_score(y_te, p, zero_division=0), f1=f1_score(y_te, p, zero_division=0),
                         VP=tp, FP=fp, FN=fn, VN=tn, hyperparams=str(best_c)))
        fitted[name], preds[name] = m, p
    return pd.DataFrame(rows).round(3), dict(models=fitted, preds=preds)


# ---------------------------------------------------------------------------
# Interprétabilité (obligatoire)
# ---------------------------------------------------------------------------

def tfidf_top_words(fitted_gs, top_n=15) -> pd.DataFrame:
    """Mots qui poussent le plus vers « exclue » (coefficients > 0) et vers « non exclue »."""
    pipe = fitted_gs.best_estimator_
    vocab = pipe.named_steps["tfidf"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_[0]
    o = np.argsort(coef)
    return pd.DataFrame({"vers_exclue": vocab[o[::-1][:top_n]], "coef+": coef[o[::-1][:top_n]].round(2),
                         "vers_non_exclue": vocab[o[:top_n]], "coef-": coef[o[:top_n]].round(2)})


def error_rates_by_type(types, preds: dict) -> pd.DataFrame:
    """Analyse d'erreurs : part d'entreprises signalées « exclues » selon leur type.
    Attendu : 100 % pour exclue / mixte_significative, 0 % pour les autres."""
    df = pd.DataFrame({"type": np.asarray(types), **{k: v for k, v in preds.items()}})
    out = df.groupby("type").mean().mul(100).round(1)
    out.insert(0, "effectif", df.groupby("type").size())
    return out


def explain_by_nearest_chunks(E_chunks, chunks: pd.DataFrame, clf_lr, cik, top_k=3):
    """Explication locale pour la régression logistique sur embeddings : comme le modèle est
    linéaire, le score d'un chunk = w·e_chunk. On montre les chunks de l'entreprise qui « tirent »
    le plus vers « exclue » -> l'utilisateur lit les phrases responsables de la décision."""
    w = clf_lr.coef_[0]
    m = (chunks["cik"] == str(cik)).values
    sc = E_chunks[m] @ w
    sub = chunks[m].assign(score=sc).sort_values("score", ascending=False)
    return sub.head(top_k)[["chunk_id", "score", "text"]]


def stratified_annotation_sample(meta: pd.DataFrame, n=100, seed=SEED, by="type") -> np.ndarray:
    """Plan d'annotation stratifié (plan B du rapport) : on force la présence des cas difficiles.
    Sur données réelles on ne connaît pas le « type » : on stratifie alors par cluster HDBSCAN et
    par tranche de score de similarité (fournis par le membre C)."""
    rng = np.random.default_rng(seed)
    groups = meta.groupby(by).indices
    per = {g: max(1, round(n * len(ix) / len(meta))) for g, ix in groups.items()}
    # sur-représente les cas difficiles quand ils existent
    for hard in ["mixte_significative", "mixte_marginale", "jeux_video"]:
        if hard in per:
            per[hard] = min(len(groups[hard]), max(per[hard], 12))
    total = sum(per.values())
    if total > n:  # on retire l'excédent dans le groupe le plus gros
        big = max(per, key=per.get)
        per[big] -= total - n
    idx = np.concatenate([rng.choice(groups[g], k, replace=False) for g, k in per.items()])
    return np.sort(idx)
