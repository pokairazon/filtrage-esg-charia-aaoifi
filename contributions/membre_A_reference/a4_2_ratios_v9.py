"""
A4.2 - Calcul des ratios AAOIFI (standard charia n° 21), schéma de ratios.parquet du guide de l'axe A.

  R1 = dette portant intérêt / capitalisation boursière                      < 30 %
  R2 = (trésorerie + placements portant intérêt) / capitalisation boursière  < 30 %
  R3 = revenus non permis / chiffre d'affaires total                         < 5 %
  capitalisation boursière = nombre d'actions x cours (31/12/2025)

L'entreprise passe le filtre financier si les TROIS conditions sont vraies (pass_all).
Décision d'équipe (19/12/2026) : R1 et R2 sont AUSSI calculés sur le total des actifs (r1_assets,
r2_assets), base comptable 100 % SEC, pour l'analyse de sensibilité.

Règles :
  - une donnée absente n'est JAMAIS remplacée par 0 : le ratio reste vide et pass_rX vaut <NA> ;
  - pass_all = True si les trois passent, False si au moins un échoue, <NA> sinon (« données incomplètes ») ;
  - revenus non permis = revenus d'intérêts (XBRL) + revenus d'activités interdites (impure_income_est).
    Ce second terme n'est pas publié dans les états financiers : il viendra du texte (axes B et C).
    Tant qu'il est vide, r3_impure ne compte QUE les intérêts : c'est une borne basse, signalée dans
    missing_flags (« r3_interets_seuls ») ;
  - missing_flags liste, pour chaque entreprise, ce qui manque (traçabilité).

Usage   : python a4_2_ratios.py        (après a3_2_extraire_financier.py et a4_1_cours.py)
Sorties : data_a4/ratios.parquet, data_a4/ratios.csv, data_a4/synthese_A4.txt
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEUILS = {"r1": 0.30, "r2": 0.30, "r3": 0.05}      # paramètres de travail (AAOIFI)
DATE_REF = "2025-12-31"
# Entreprises dont le BILAN ne contient AUCUNE ligne de dette (statut_dette = aucune_ligne_de_dette_au_bilan).
#   "indetermine" (défaut, règle du projet) : la dette reste vide -> R1 et pass_all indéterminés ;
#   "zero"        : on retient une dette de 0, en le signalant (debt_zero_bilan_sans_dette dans missing_flags).
# C'est une DÉCISION D'ÉQUIPE à justifier : un bilan complet sans aucune ligne de dette est une information,
# pas une donnée manquante ; mais le guide demande de ne jamais remplacer un manquant par 0.
DETTE_SANS_LIGNE_AU_BILAN = "zero"   # décision du 19/12/2026 : bilan complet sans aucune ligne de dette -> dette = 0 (flag debt_zero_bilan_sans_dette)
OUT = Path("data_a4")


def ratio(num, den):
    """Ratio seulement si numérateur présent et dénominateur > 0 ; sinon NaN."""
    return (num / den).where(num.notna() & den.notna() & (den > 0))


def passe(r, seuil):
    """True / False / <NA> (ratio non calculable)."""
    out = pd.Series(pd.NA, index=r.index, dtype="boolean")
    out[r.notna()] = r[r.notna()] < seuil
    return out


def tous(*cols):
    df = pd.concat(cols, axis=1)
    out = pd.Series(pd.NA, index=df.index, dtype="boolean")
    out[df.eq(True).fillna(False).all(axis=1)] = True
    out[df.eq(False).fillna(False).any(axis=1)] = False
    return out


def main():
    fin = pd.read_parquet("data_a3/financial_data.parquet")
    cours_path, map_path = OUT / f"cours_{DATE_REF}.csv", OUT / "tickers_a_verifier.csv"
    if not cours_path.exists():
        raise SystemExit("Lance d'abord a4_1_cours.py.")
    cours = pd.read_csv(cours_path, dtype={"ticker_cours": str})
    mp = pd.read_csv(map_path, dtype=str).fillna("") if map_path.exists() else pd.DataFrame(columns=["ticker", "ticker_ordinaire"])
    suspects = dict(zip(mp.ticker, mp.ticker_ordinaire))
    fin["ticker_cours"] = [suspects.get(t, t) if t in suspects else t for t in fin.ticker]
    fin.loc[fin.ticker_cours.eq(""), "ticker_cours"] = pd.NA
    df = fin.merge(cours, on="ticker_cours", how="left")
    years = pd.read_parquet("data_a2/companies.parquet", columns=["cik", "year"]).drop_duplicates("cik")
    df = df.merge(years, on="cik", how="left").reset_index(drop=True)

    # --- Variables au schéma du guide -------------------------------------------------------------
    r = pd.DataFrame({"cik": df.cik, "ticker": df.ticker, "year": df.year, "company_name": df.company_name})
    r["debt"] = df.dette_portant_interet
    r["debt_status"] = df.statut_dette
    if DETTE_SANS_LIGNE_AU_BILAN == "zero":
        r.loc[r.debt.isna() & r.debt_status.eq("aucune_ligne_de_dette_au_bilan"), "debt"] = 0.0
    r["cash_inv"] = df.tresorerie_et_placements
    r["interest_income"] = df.revenus_interets
    r["impure_income_est"] = np.nan                     # à estimer par le texte (axes B/C), jamais inventé
    r["revenue"] = df.chiffre_affaires
    r["shares"] = df.actions
    r["shares_source"] = df.source_actions
    ok_cours = df.statut_cours.eq("ok")
    r["price"] = df.cours_cloture.where(ok_cours)
    r["price_date"] = df.date_cours.where(ok_cours)
    r["price_ticker"] = df.ticker_cours
    r["market_cap"] = r.shares * r.price
    r["total_assets"] = df.total_actifs

    # --- Ratios ---------------------------------------------------------------------------------
    r["r1_debt"] = ratio(r.debt, r.market_cap)
    r["r2_cash"] = ratio(r.cash_inv, r.market_cap)
    impure = r[["interest_income", "impure_income_est"]].sum(axis=1, min_count=1)
    r["r3_impure"] = ratio(impure, r.revenue)
    r["pass_r1"] = passe(r.r1_debt, SEUILS["r1"])
    r["pass_r2"] = passe(r.r2_cash, SEUILS["r2"])
    r["pass_r3"] = passe(r.r3_impure, SEUILS["r3"])
    r["pass_all"] = tous(r.pass_r1, r.pass_r2, r.pass_r3)
    r["purification_pct"] = r.r3_impure.where(r.pass_r3.eq(True).fillna(False))   # part des dividendes à reverser
    # Base actifs (décision d'équipe, analyse de sensibilité)
    r["r1_assets"] = ratio(r.debt, r.total_assets)
    r["r2_assets"] = ratio(r.cash_inv, r.total_assets)

    # --- Traçabilité : tags utilisés et données manquantes ---------------------------------------
    for v, t in [("tag_debt_lt", "tag_dette_lt_totale"), ("tag_revenue", "tag_chiffre_affaires"),
                 ("tag_cash", "tag_tresorerie"), ("tag_interest_income", "tag_revenus_interets"),
                 ("tag_total_assets", "tag_total_actifs")]:
        r[v] = df[t] if t in df else pd.NA
    r["debt_lt_source"] = df.dette_lt_source
    flags = []
    for i in r.index:
        f = []
        if df.at[i, "statut_fsds"] != "ok":
            f.append("depot_absent_fsds")
        for col in ["debt", "cash_inv", "revenue", "interest_income", "shares", "price", "total_assets"]:
            if pd.isna(r.at[i, col]):
                f.append(f"{col}_manquant")
        if r.at[i, "debt_status"] == "aucune_ligne_de_dette_au_bilan":
            f.append("debt_zero_bilan_sans_dette" if r.at[i, "debt"] == 0 else "bilan_sans_ligne_de_dette")
        elif r.at[i, "debt_status"] == "ligne_de_dette_sans_valeur_exercice":
            f.append("ligne_dette_sans_valeur")
        elif r.at[i, "debt_status"] == "calculee_somme_bilan":
            f.append("debt_somme_lignes_bilan")
        if r.at[i, "shares_source"] == "moyenne_ponderee_exercice":
            f.append("shares_moyenne_ponderee")
        if pd.isna(r.at[i, "price_ticker"]):
            f.append("ticker_non_ordinaire")
        if pd.notna(r.at[i, "r3_impure"]) and pd.isna(r.at[i, "impure_income_est"]):
            f.append("r3_interets_seuls")
        flags.append(";".join(f))
    r["missing_flags"] = flags

    r.to_parquet(OUT / "ratios.parquet", index=False)
    r.to_csv(OUT / "ratios.csv", index=False, encoding="utf-8-sig")

    # --- Synthèse -------------------------------------------------------------------------------
    def vc(s):
        return {"passe": int(s.eq(True).sum()), "echoue": int(s.eq(False).sum()), "NA": int(s.isna().sum())}
    L = [f"Entreprises : {len(r)} | seuils : R1 {SEUILS['r1']:.0%}, R2 {SEUILS['r2']:.0%}, R3 {SEUILS['r3']:.0%} "
         f"| cours au {DATE_REF}",
         f"Capitalisation calculable : {r.market_cap.notna().sum()} ; total des actifs : {r.total_assets.notna().sum()}",
         f"Source du nombre d'actions : {r.shares_source.value_counts().to_dict()}",
         f"Règle « bilan sans ligne de dette » : {DETTE_SANS_LIGNE_AU_BILAN} "
         f"({int(r.debt_status.eq('aucune_ligne_de_dette_au_bilan').sum())} entreprises concernées)", "",
         f"pass_r1  : {vc(r.pass_r1)}", f"pass_r2  : {vc(r.pass_r2)}", f"pass_r3  : {vc(r.pass_r3)}",
         f"pass_all : {vc(r.pass_all)}   (NA = données incomplètes, jamais conforme par défaut)", "",
         "Médianes (valeurs calculables) :"]
    for c in ["r1_debt", "r2_cash", "r3_impure", "r1_assets", "r2_assets"]:
        L.append(f"  {c:10s} {r[c].median():.1%}  (n={r[c].notna().sum()})")
    manques = pd.Series([x for f in r.missing_flags for x in f.split(";") if x])
    L += ["", "Données manquantes les plus fréquentes :",
          manques.value_counts().to_string() if len(manques) else "  aucune",
          "", "Contrôles qualité (guide A6) :",
          f"  ratios négatifs : {int((r[['r1_debt', 'r2_cash', 'r3_impure']] < 0).sum().sum())}",
          f"  ratios > 10 (à relire) : {int((r[['r1_debt', 'r2_cash', 'r3_impure']] > 10).sum().sum())}",
          f"  capitalisation nulle ou négative : {int((r.market_cap <= 0).sum())}"]
    (OUT / "synthese_A4.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
