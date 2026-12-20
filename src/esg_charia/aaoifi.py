"""
Filtre quantitatif : ratios financiers selon la norme charia AAOIFI n°21 (et variantes d'indices).

Formules (variante principale AAOIFI_SS21, D = capitalisation boursière) :

    R1 = dette portant intérêt / D                                   < 30 %
    R2 = (trésorerie + placements portant intérêt) / D               < 30 %
    R3 = (revenus d'intérêts + revenus d'activités interdites) / CA  < 5 %
    D  = nombre d'actions x cours de clôture

Règles de gestion des données manquantes (identiques au code a4_2_ratios.py de Mohamed Choukri) :
  * un ratio n'est calculé que si le numérateur est présent et le dénominateur > 0 ;
  * un critère non calculable vaut <NA>, JAMAIS « conforme » ;
  * statut = "non_conforme" si AU MOINS un critère échoue (même si d'autres sont <NA>),
             "conforme"     si TOUS les critères appliqués passent,
             "indetermine"  sinon (données incomplètes -> à vérifier, jamais conforme par défaut).
  * R3 : les revenus d'activités interdites (impure_income_est) ne figurent pas dans les états
    financiers ; s'ils manquent, R3 ne compte que les intérêts. C'est une BORNE BASSE : un échec est
    certain, un succès ne l'est pas. On le signale (flag "r3_borne_basse") et c'est le filtre
    sémantique qui couvre les activités interdites lors de la fusion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """num / den uniquement si num présent et den > 0 ; sinon NaN (jamais 0 par défaut)."""
    return (num / den).where(num.notna() & den.notna() & (den > 0))


def passe(r: pd.Series, seuil: float, inegalite: str = "<") -> pd.Series:
    """True / False / <NA> selon le ratio et le seuil."""
    out = pd.Series(pd.NA, index=r.index, dtype="boolean")
    ok = r.notna()
    out[ok] = (r[ok] < seuil) if inegalite == "<" else (r[ok] <= seuil)
    return out


def calculer_ratios(fin: pd.DataFrame, variante: str = config.VARIANTE_PRINCIPALE) -> pd.DataFrame:
    """Calcule R1, R2, R3, les tests, le statut et l'indicateur de conformité quantitative.

    `fin` doit contenir les colonnes standard (cik, debt, cash_inv, interest_income,
    impure_income_est, revenue, market_cap, total_assets). Retourne une ligne par entreprise."""
    v = config.VARIANTES_AAOIFI[variante]
    den = fin[v["denominateur"]]
    s, ineg = v["seuils"], v["inegalite"]

    out = pd.DataFrame({"cik": fin["cik"].values}, index=fin.index)
    out["variante"] = variante
    out["denominateur"] = v["denominateur"]
    out["r1"] = ratio(fin["debt"], den)
    out["r2"] = ratio(fin["cash_inv"], den)
    impure = fin[["interest_income", "impure_income_est"]].sum(axis=1, min_count=1)
    out["r3"] = ratio(impure, fin["revenue"])
    out["r3_borne_basse"] = out["r3"].notna() & (fin["impure_income_est"].isna() | fin["interest_income"].isna())

    criteres = [k for k in ("r1", "r2", "r3") if s[k] is not None]
    for k in ("r1", "r2", "r3"):
        out[f"pass_{k}"] = passe(out[k], s[k], ineg) if s[k] is not None else pd.Series(pd.NA, index=out.index, dtype="boolean")

    P = out[[f"pass_{k}" for k in criteres]]
    echec = P.eq(False).fillna(False).any(axis=1)
    tous = P.eq(True).fillna(False).all(axis=1)
    out["statut_financier"] = np.select([echec, tous], ["non_conforme", "conforme"], "indetermine")

    # Indicateur de conformité quantitative
    out["n_criteres"] = len(criteres)
    out["n_evalues"] = P.notna().sum(axis=1)
    out["n_respectes"] = P.eq(True).fillna(False).sum(axis=1)
    out["completude"] = out["n_evalues"] / len(criteres)
    out["ICQ"] = out["n_respectes"] / len(criteres)            # 1 <=> conforme ; NA compté comme non respecté
    marges = pd.DataFrame({k: (s[k] - out[k]) / s[k] for k in criteres})
    out["marge_min"] = marges.min(axis=1, skipna=True)         # > 0 : tous les critères évalués passent
    M = marges.to_numpy(dtype=float)
    lim = np.full(len(M), None, dtype=object)
    ok = ~np.isnan(M).all(axis=1)
    lim[ok] = np.array(criteres, dtype=object)[np.nanargmin(M[ok], axis=1)]
    out["critere_limitant"] = lim                              # critère le plus proche (ou au-delà) du seuil

    # Motif lisible
    def motif(i):
        m = [f"{k.upper()}={out.at[i, k]:.1%}≥{s[k]:.0%}" for k in criteres if out.at[i, f"pass_{k}"] is False]
        m += [f"{k.upper()} non calculable" for k in criteres if pd.isna(out.at[i, f"pass_{k}"])]
        if out.at[i, "r3_borne_basse"]:
            m.append("R3 = borne basse (intérêts seuls)")
        return " ; ".join(m)
    out["motif"] = [motif(i) for i in out.index]
    return out


def comparer_variantes(fin: pd.DataFrame, variantes=None) -> pd.DataFrame:
    """Statut financier de chaque entreprise sous chaque variante (une colonne par variante)."""
    variantes = variantes or list(config.VARIANTES_AAOIFI)
    return pd.DataFrame({v: calculer_ratios(fin, v)["statut_financier"].values for v in variantes},
                        index=pd.Index(fin["cik"].values, name="cik"))


def resume_variantes(statuts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in statuts.columns:
        vc = statuts[v].value_counts()
        rows.append({"variante": v, "libelle": config.VARIANTES_AAOIFI[v]["libelle"],
                     "conforme": int(vc.get("conforme", 0)), "non_conforme": int(vc.get("non_conforme", 0)),
                     "indetermine": int(vc.get("indetermine", 0))})
    return pd.DataFrame(rows)


def tableau_detaille(fin: pd.DataFrame, res: pd.DataFrame, noms: pd.Series | None = None) -> pd.DataFrame:
    """Tableau par entreprise : variables, ratios, tests, statut, indicateur, motif."""
    t = fin[["cik"] + [c for c in config.COLONNES_FINANCIERES if c in fin]].copy()
    if noms is not None:
        t.insert(1, "name", t["cik"].map(noms))
    cols = ["r1", "r2", "r3", "pass_r1", "pass_r2", "pass_r3", "r3_borne_basse", "statut_financier",
            "ICQ", "completude", "marge_min", "critere_limitant", "motif"]
    return pd.concat([t.reset_index(drop=True), res[cols].reset_index(drop=True)], axis=1)


def ratios_groupe_vers_statut(r: pd.DataFrame, seuils=(0.30, 0.30, 0.05)) -> pd.Series:
    """Verdict sur le fichier ratios.csv du groupe (ratios déjà rapportés aux actifs)."""
    ok = (r["dette_actifs"] < seuils[0]) & (r["liquidites_actifs"] < seuils[1]) & (r["rev_non_conformes"] < seuils[2])
    return ok.map({True: "conforme", False: "non_conforme"})


# --------------------------------------------------------------------------------------------
# Tests unitaires des formules (exécutés dans le notebook et par tests/test_aaoifi.py)
# --------------------------------------------------------------------------------------------
def verifier_formules() -> pd.DataFrame:
    """Cas construits à la main : on connaît la bonne réponse, on vérifie que le code la donne."""
    cas = pd.DataFrame([
        # cik, debt, cash, int, impure, rev, cap, TA, attendu (AAOIFI_SS21), description
        (1, 20, 10, 1, 0, 100, 100, 200, "conforme", "tous les ratios sous les seuils"),
        (2, 30, 10, 1, 0, 100, 100, 200, "non_conforme", "R1 = 30 % exactement : échoue (inégalité stricte)"),
        (3, 20, 10, 4, 2, 100, 100, 200, "non_conforme", "R3 = 6 % (intérêts 4 + activités 2)"),
        (4, np.nan, 10, 1, 0, 100, 100, 200, "indetermine", "dette manquante : jamais conforme par défaut"),
        (5, np.nan, 40, 1, 0, 100, 100, 200, "non_conforme", "dette manquante mais R2 = 40 % : échec certain"),
        (6, 20, 10, 1, 0, 100, 0, 200, "indetermine", "capitalisation nulle : ratio non calculable"),
        (7, 20, 10, 1, np.nan, 100, 100, 200, "conforme", "R3 borne basse (1 %) : passe, mais signalé"),
        (8, 20, 10, 6, np.nan, 100, 100, 200, "non_conforme", "R3 borne basse 6 % : échec certain"),
    ], columns=["cik", "debt", "cash_inv", "interest_income", "impure_income_est", "revenue",
                "market_cap", "total_assets", "attendu", "description"])
    res = calculer_ratios(cas, "AAOIFI_SS21")
    cas["obtenu"] = res["statut_financier"].values
    cas["r3_borne_basse"] = res["r3_borne_basse"].values
    cas["test"] = np.where(cas["attendu"] == cas["obtenu"], "OK", "ÉCHEC")
    return cas[["cik", "description", "attendu", "obtenu", "r3_borne_basse", "test"]]
