"""
A4.2 — Calcul des ratios financiers inspirés de la méthodologie AAOIFI.

Entrée principale :
    data_a4/cours_par_entreprise.csv
    Ce fichier est produit par a4_1_cours.py et contient les données de
    financial_clean.parquet conservées + cours + capitalisation.

Ratios :
    R1 = dette portant intérêt / capitalisation boursière < 30 %
    R2 = trésorerie et placements / capitalisation boursière < 30 %
    R3 = (revenus d'intérêts + revenus non permis estimés) / chiffre d'affaires < 5 %

R1 et R2 sur total des actifs sont également fournis comme analyse de sensibilité.

Règles :
    - aucune donnée manquante n'est remplacée par zéro, sauf la règle explicite
      DETTE_SANS_LIGNE_AU_BILAN = "zero" pour un bilan sans ligne de dette ;
    - R3 est une borne basse tant que impure_income_est n'est pas renseigné ;
    - pass_all vaut NA si les données nécessaires manquent et qu'aucun ratio
      disponible n'a déjà échoué ;
    - les seuils sont les paramètres du projet, à présenter comme une méthode
      inspirée de l'AAOIFI et non comme une certification officielle.

Sorties :
    data_a4/ratios.parquet
    data_a4/ratios.csv
    data_a4/synthese_A4.txt

Utilisation :
    python a4_2_ratios.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATE_REF = "2025-12-31"
SEUILS = {"r1": 0.30, "r2": 0.30, "r3": 0.05}
OUT = Path("data_a4")
ENTREE = OUT / "cours_par_entreprise.csv"

# Choix d'équipe à documenter :
# "zero" = bilan complet sans aucune ligne de dette => dette retenue à 0.
# "indetermine" = dette laissée manquante.
DETTE_SANS_LIGNE_AU_BILAN = "zero"


def premiere_colonne(df, noms, obligatoire=False):
    """Retourne la première colonne disponible parmi plusieurs noms possibles."""
    for nom in noms:
        if nom in df.columns:
            return df[nom]
    if obligatoire:
        raise SystemExit(
            "Aucune des colonnes attendues n'existe : " + ", ".join(noms)
        )
    return pd.Series(np.nan, index=df.index)


def numerique(serie):
    return pd.to_numeric(serie, errors="coerce")


def ratio(num, den):
    num = numerique(num)
    den = numerique(den)
    resultat = num / den
    return resultat.where(num.notna() & den.notna() & (den > 0))


def passe(serie, seuil):
    resultat = pd.Series(pd.NA, index=serie.index, dtype="boolean")
    masque = serie.notna()
    resultat.loc[masque] = serie.loc[masque] < seuil
    return resultat


def tous_les_filtres(*series):
    matrice = pd.concat(series, axis=1)
    resultat = pd.Series(pd.NA, index=matrice.index, dtype="boolean")
    resultat.loc[matrice.eq(False).fillna(False).any(axis=1)] = False
    toutes_vraies = matrice.eq(True).fillna(False).all(axis=1)
    resultat.loc[toutes_vraies] = True
    return resultat


def compter_etats(serie):
    return {
        "passe": int(serie.eq(True).sum()),
        "echoue": int(serie.eq(False).sum()),
        "indetermine": int(serie.isna().sum())
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    if not ENTREE.exists():
        raise SystemExit(
            f"Fichier introuvable : {ENTREE}. Lance d'abord a4_1_cours.py."
        )

    df = pd.read_csv(ENTREE, dtype={"cik": str, "ticker": str, "ticker_cours": str})

    # Vérifier l'identifiant et l'unicité : un doublon rendrait les statistiques trompeuses.
    for col in ["cik", "ticker", "company_name"]:
        if col not in df.columns:
            raise SystemExit(f"Colonne obligatoire absente de {ENTREE} : {col}")

    df["cik"] = df["cik"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
    doublons = df[df["cik"].duplicated(keep=False)]
    if not doublons.empty:
        doublons[["cik", "ticker", "company_name"]].to_csv(
            OUT / "doublons_cik_A4.csv", index=False, encoding="utf-8-sig"
        )
        raise SystemExit(
            f"{len(doublons)} lignes ont un CIK dupliqué. "
            f"Voir {OUT / 'doublons_cik_A4.csv'} ; corrige avant de calculer les ratios."
        )

    # Normaliser les champs attendus, en acceptant les deux conventions de nommage.
    r = pd.DataFrame(index=df.index)
    r["cik"] = df["cik"]
    r["ticker"] = df["ticker"]
    r["year"] = numerique(premiere_colonne(df, ["year", "annee"])).fillna(2025).astype(int)
    r["company_name"] = df["company_name"]

    r["debt"] = numerique(premiere_colonne(
        df, ["dette_finale", "dette_portant_interet", "debt"]
    ))
    r["debt_status"] = premiere_colonne(
        df, ["statut_dette", "debt_status"]
    ).astype("string")

    if DETTE_SANS_LIGNE_AU_BILAN == "zero":
        masque_zero = (
            r["debt"].isna()
            & r["debt_status"].eq("aucune_ligne_de_dette_au_bilan").fillna(False)
        )
        r.loc[masque_zero, "debt"] = 0.0

    r["cash_inv"] = numerique(premiere_colonne(
        df, ["tresorerie_et_placements", "cash_inv", "cash_and_investments"]
    ))
    r["interest_income"] = numerique(premiere_colonne(
        df, ["revenus_interets", "interest_income", "interest_revenue"]
    ))
    # À renseigner uniquement avec une estimation documentée issue de l'analyse textuelle.
    r["impure_income_est"] = numerique(premiere_colonne(
        df, ["impure_income_est"]
    ))
    r["revenue"] = numerique(premiere_colonne(
        df, ["chiffre_affaires", "revenue", "revenus"]
    ))
    r["shares"] = numerique(premiere_colonne(df, ["actions", "shares"]))
    r["shares_source"] = premiere_colonne(df, ["source_actions", "shares_source"]).astype("string")
    r["price"] = numerique(premiere_colonne(df, ["cours_cloture", "price"]))
    r["price_date"] = premiere_colonne(df, ["date_cours", "price_date"])
    r["price_ticker"] = premiere_colonne(df, ["ticker_cours", "price_ticker"]).astype("string")
    r["market_cap"] = numerique(premiere_colonne(df, ["capitalisation", "market_cap"]))
    # Recalcul de contrôle si le champ capitalisation n'est pas fourni.
    cap_recalculee = r["shares"] * r["price"]
    r["market_cap"] = r["market_cap"].where(r["market_cap"].notna(), cap_recalculee)
    r["total_assets"] = numerique(premiere_colonne(
        df, ["total_actifs", "total_assets"]
    ))

    # Ratios
    r["r1_debt"] = ratio(r["debt"], r["market_cap"])
    r["r2_cash"] = ratio(r["cash_inv"], r["market_cap"])

    # Somme avec min_count=1 : si les deux composantes sont absentes, le résultat reste NA.
    revenus_non_permis = pd.concat(
        [r["interest_income"], r["impure_income_est"]], axis=1
    ).sum(axis=1, min_count=1)
    r["impure_income_total_est"] = revenus_non_permis
    r["r3_impure"] = ratio(revenus_non_permis, r["revenue"])

    r["pass_r1"] = passe(r["r1_debt"], SEUILS["r1"])
    r["pass_r2"] = passe(r["r2_cash"], SEUILS["r2"])
    r["pass_r3"] = passe(r["r3_impure"], SEUILS["r3"])
    r["pass_all"] = tous_les_filtres(r["pass_r1"], r["pass_r2"], r["pass_r3"])

    # Ratios de sensibilité sur total des actifs.
    r["r1_assets"] = ratio(r["debt"], r["total_assets"])
    r["r2_assets"] = ratio(r["cash_inv"], r["total_assets"])

    # Traçabilité des données.
    for sortie, candidates in {
        "tag_debt": ["tag_dette_lt_totale", "tag_debt_lt"],
        "tag_revenue": ["tag_chiffre_affaires", "tag_revenue"],
        "tag_cash": ["tag_tresorerie", "tag_cash"],
        "tag_interest_income": ["tag_revenus_interets", "tag_interest_income"],
        "tag_total_assets": ["tag_total_actifs", "tag_total_assets"],
        "debt_lt_source": ["dette_lt_source", "debt_lt_source"],
        "statut_fsds": ["statut_fsds"]
    }.items():
        r[sortie] = premiere_colonne(df, candidates)

    flags = []
    for i in r.index:
        f = []
        statut_fsds = r.at[i, "statut_fsds"]
        if pd.notna(statut_fsds) and statut_fsds != "ok":
            f.append("depot_absent_ou_non_valide_fsds")

        for col in [
            "debt", "cash_inv", "interest_income", "revenue",
            "shares", "price", "total_assets"
        ]:
            if pd.isna(r.at[i, col]):
                f.append(f"{col}_manquant")

        if r.at[i, "debt_status"] == "aucune_ligne_de_dette_au_bilan":
            f.append(
                "debt_zero_bilan_sans_dette"
                if r.at[i, "debt"] == 0
                else "bilan_sans_ligne_de_dette"
            )
        elif r.at[i, "debt_status"] == "ligne_de_dette_sans_valeur_exercice":
            f.append("ligne_dette_sans_valeur")
        elif r.at[i, "debt_status"] == "calculee_somme_bilan":
            f.append("debt_somme_lignes_bilan")

        if r.at[i, "shares_source"] == "moyenne_ponderee_exercice":
            f.append("shares_moyenne_ponderee_approximation")
        if pd.isna(r.at[i, "price_ticker"]) or str(r.at[i, "price_ticker"]).strip() == "":
            f.append("ticker_cours_manquant")
        if pd.notna(r.at[i, "r3_impure"]) and pd.isna(r.at[i, "impure_income_est"]):
            f.append("r3_interets_seuls_borne_basse")

        if pd.isna(r.at[i, "impure_income_est"]):
            f.append("revenus_activites_interdites_non_estimes")
        flags.append(";".join(f))

    r["missing_flags"] = flags

    # Enregistrer
    parquet_path = OUT / "ratios.parquet"
    csv_path = OUT / "ratios.csv"
    r.to_parquet(parquet_path, index=False)
    r.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Synthèse
    lignes = [
        f"Entreprises : {len(r)} | année : 2025 | cours de référence : {DATE_REF}",
        f"Seuils de travail : R1 < {SEUILS['r1']:.0%}, R2 < {SEUILS['r2']:.0%}, R3 < {SEUILS['r3']:.0%}",
        f"Capitalisations disponibles : {int(r['market_cap'].notna().sum())}/{len(r)}",
        f"Total des actifs disponibles : {int(r['total_assets'].notna().sum())}/{len(r)}",
        f"Règle dette sans ligne au bilan : {DETTE_SANS_LIGNE_AU_BILAN}",
        "",
        f"pass_r1 : {compter_etats(r['pass_r1'])}",
        f"pass_r2 : {compter_etats(r['pass_r2'])}",
        f"pass_r3 : {compter_etats(r['pass_r3'])}",
        f"pass_all : {compter_etats(r['pass_all'])}",
        "",
        "Médianes des ratios calculables :"
    ]

    for col in ["r1_debt", "r2_cash", "r3_impure", "r1_assets", "r2_assets"]:
        mediane = r[col].median()
        texte = f"{mediane:.2%}" if pd.notna(mediane) else "non calculable"
        lignes.append(f"  {col}: {texte} (n={int(r[col].notna().sum())})")

    lignes += [
        "",
        "Contrôles qualité :",
        f"  ratios négatifs : {int((r[['r1_debt', 'r2_cash', 'r3_impure']] < 0).sum().sum())}",
        f"  ratios supérieurs à 10 : {int((r[['r1_debt', 'r2_cash', 'r3_impure']] > 10).sum().sum())}",
        f"  capitalisations nulles ou négatives : {int((r['market_cap'] <= 0).sum())}",
        f"  entreprises avec revenus non permis non estimés : {int(r['impure_income_est'].isna().sum())}",
        "",
        "IMPORTANT : R3 ne comprend que les revenus d'intérêts lorsque impure_income_est est manquant.",
        "Il s'agit alors d'une borne basse, pas d'une validation complète du filtre charia."
    ]

    synthese = "\n".join(lignes)
    (OUT / "synthese_A4.txt").write_text(synthese, encoding="utf-8")
    print(synthese)
    print(f"\nFichiers créés : {parquet_path}, {csv_path}, {OUT / 'synthese_A4.txt'}")


if __name__ == "__main__":
    main()
