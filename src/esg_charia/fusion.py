"""
Fusion du filtre sémantique (Q) et du filtre quantitatif (F).

Règle principale (stricte, rapport section 5.4) : une entreprise est CONFORME si et seulement si
    - le filtre sémantique ne détecte aucune activité exclue (Q_exclu = 0), ET
    - le filtre financier la juge conforme (statut_financier = "conforme").

Une entreprise est EXCLUE dès qu'UN filtre l'exclut avec certitude. Un filtre qui ne peut pas se
prononcer (données manquantes) ne vaut JAMAIS « conforme » : l'entreprise est « À VÉRIFIER ».

Les situations possibles :

| Q (activité)          | F (ratios)     | Décision    | Situation                                   |
|-----------------------|----------------|-------------|---------------------------------------------|
| aucune activité exclue| conforme       | CONFORME    | S1                                          |
| activité exclue       | conforme       | EXCLUE      | S2 exclue par le seul filtre sémantique     |
| aucune activité exclue| non conforme   | EXCLUE      | S3 exclue par le seul filtre financier      |
| activité exclue       | non conforme   | EXCLUE      | S4 exclue par les deux filtres              |
| aucune activité exclue| indéterminé    | À VÉRIFIER  | S5 données financières incomplètes          |
| activité exclue       | indéterminé    | EXCLUE      | S6 exclue (activité), ratios incomplets     |
| texte manquant        | quelconque     | À VÉRIFIER / EXCLUE (si F non conforme) | S7 |
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SITUATIONS = {
    "S1": ("CONFORME", "aucune activité exclue et ratios conformes"),
    "S2": ("EXCLUE", "activité exclue détectée, ratios conformes : exclue par le seul filtre sémantique"),
    "S3": ("EXCLUE", "aucune activité exclue, ratios non conformes : exclue par le seul filtre financier"),
    "S4": ("EXCLUE", "activité exclue et ratios non conformes : exclue par les deux filtres"),
    "S5": ("À VÉRIFIER", "aucune activité exclue, données financières incomplètes"),
    "S6": ("EXCLUE", "activité exclue détectée, données financières incomplètes"),
    "S7": ("À VÉRIFIER", "texte manquant : filtre sémantique impossible"),
    "S7b": ("EXCLUE", "texte manquant mais ratios non conformes"),
    "S8": ("À VÉRIFIER", "score sémantique dans la zone grise (proche du seuil), ratios conformes"),
}


def fusionner(Q: pd.DataFrame, F: pd.DataFrame, zone_grise: float | None = None) -> pd.DataFrame:
    """Q : index CIK, colonnes Q_exclu (0/1 ou NA), categories_detectees, marge_Q (optionnelle).
    F : index CIK, colonnes statut_financier, motif, r3_borne_basse (optionnelle).
    zone_grise : si fourni, une entreprise non exclue dont marge_Q >= -zone_grise est « À VÉRIFIER »
    au lieu de CONFORME (relecture manuelle des cas limites)."""
    idx = Q.index.union(F.index)
    d = pd.DataFrame(index=idx)
    d["Q_exclu"] = Q["Q_exclu"].reindex(idx)
    d["categories_detectees"] = Q.get("categories_detectees", pd.Series("", index=Q.index)).reindex(idx).fillna("")
    d["marge_Q"] = Q.get("marge_Q", pd.Series(np.nan, index=Q.index)).reindex(idx)
    d["statut_financier"] = F["statut_financier"].reindex(idx).fillna("indetermine")
    d["motif_financier"] = F.get("motif", pd.Series("", index=F.index)).reindex(idx).fillna("")
    r3bb = F.get("r3_borne_basse", pd.Series(False, index=F.index)).reindex(idx).fillna(False).astype(bool)

    q, f = d["Q_exclu"], d["statut_financier"]
    sit = np.select(
        [q.isna() & f.eq("non_conforme"), q.isna(),
         q.eq(0) & f.eq("conforme"), q.eq(1) & f.eq("conforme"),
         q.eq(0) & f.eq("non_conforme"), q.eq(1) & f.eq("non_conforme"),
         q.eq(0) & f.eq("indetermine"), q.eq(1) & f.eq("indetermine")],
        ["S7b", "S7", "S1", "S2", "S3", "S4", "S5", "S6"], "S7")
    d["situation"] = sit
    if zone_grise is not None:
        gris = d["situation"].eq("S1") & d["marge_Q"].ge(-zone_grise)
        d.loc[gris, "situation"] = "S8"
    d["decision"] = d["situation"].map(lambda s: SITUATIONS[s][0])
    d["explication"] = d["situation"].map(lambda s: SITUATIONS[s][1])
    d["exclue_par_semantique"] = d["Q_exclu"].eq(1).fillna(False)
    d["exclue_par_financier"] = f.eq("non_conforme")
    d["reserve_R3"] = d["decision"].eq("CONFORME") & r3bb       # conforme, R3 = intérêts seuls (le texte couvre le reste)
    return d


def tableau_situations(d: pd.DataFrame) -> pd.DataFrame:
    vc = d["situation"].value_counts()
    rows = [{"situation": s, "decision": dec, "description": txt, "n": int(vc.get(s, 0))}
            for s, (dec, txt) in SITUATIONS.items()]
    t = pd.DataFrame(rows)
    t["part"] = (t.n / len(d)).round(3)
    return t[t.n > 0].reset_index(drop=True)


def regle_lache(d: pd.DataFrame) -> pd.Series:
    """Règle de comparaison (peu pertinente pour un filtre d'exclusion) : conforme si Q OU F conforme."""
    return (d["Q_exclu"].eq(0) | d["statut_financier"].eq("conforme")).astype(int)
