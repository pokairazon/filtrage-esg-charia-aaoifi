"""
Scénario A : données synthétiques.

Le corpus du groupe (390 entreprises fictives « Societe_XXXX », 13 secteurs, textes Item 1, vérité
connue) est RÉUTILISÉ tel quel : ses textes ont déjà été encodés par E5 (Ranya Chebani) et classés par
Abdellah Karrouchi. Il lui manque seulement des variables financières BRUTES : ratios.csv ne donne que des
ratios déjà rapportés aux actifs, ce qui ne permet ni de tester les formules ni le dénominateur
« capitalisation boursière » de la norme.

Ce module fabrique donc, de façon reproductible (graine), des états financiers fictifs COHÉRENTS
avec ces ratios : dette = dette_actifs x actifs, etc. Ainsi les ratios sur actifs recalculés par
notre code doivent redonner exactement ceux du groupe (contrôle de non-régression), et l'on peut
ensuite tester la variante « capitalisation » et la gestion des données manquantes.

TOUT CE QUI SORT DE CE MODULE EST SIMULÉ et doit être présenté comme tel.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# Rotation de l'actif (CA / actifs) médiane par secteur : ordres de grandeur plausibles.
ROTATION_ACTIF = {"banking": 0.07, "reit": 0.12, "retail": 1.8, "restaurants": 1.2, "software": 0.6,
                  "biotech": 0.3, "industrial": 0.8, "energy": 0.6, "alcohol": 0.6, "tobacco": 0.7,
                  "defense": 0.9, "gambling": 0.5, "videogames": 0.6}
# Capitalisation / actifs médiane : les banques valent environ 10 % de leur bilan, l'immobilier coté
# moins que ses actifs, les autres secteurs au-dessus (rapport, section 5.2.1 : médiane 1,5, dispersion 0,7).
CAP_SUR_ACTIFS = {"banking": 0.12, "reit": 0.8}


def generer_financiers(ratios_groupe: pd.DataFrame, verite: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """États financiers complets (la « vérité financière »), au schéma de ratios.parquet de Mohamed Choukri."""
    rng = np.random.default_rng(seed)
    df = ratios_groupe.merge(verite[["cik", "secteur_vrai"]], on="cik", how="left", validate="1:1")
    n = len(df)
    ta = np.exp(rng.normal(np.log(2e9), 1.2, n)).round(-3)                       # total des actifs (USD)
    rot = np.array([ROTATION_ACTIF.get(s, 0.8) for s in df.secteur_vrai]) * np.exp(rng.normal(0, 0.3, n))
    revenue = (ta * rot).round(-3)
    impur_total = df.rev_non_conformes.to_numpy() * revenue
    part_interets = np.where(df.secteur_vrai.eq("banking"), 1.0, rng.uniform(0.3, 1.0, n))
    cap_med = np.array([CAP_SUR_ACTIFS.get(s, 1.5) for s in df.secteur_vrai])
    market_cap = (ta * cap_med * np.exp(rng.normal(0, 0.7, n))).round(-3)
    price = np.exp(rng.normal(np.log(40), 0.8, n)).round(2)

    fin = pd.DataFrame({
        "cik": df.cik,
        "debt": (df.dette_actifs.to_numpy() * ta).round(0),
        "cash_inv": (df.liquidites_actifs.to_numpy() * ta).round(0),
        "interest_income": (impur_total * part_interets).round(0),
        "impure_income_est": (impur_total * (1 - part_interets)).round(0),
        "revenue": revenue,
        "shares": (market_cap / price).round(0),
        "price": price,
        "total_assets": ta,
    })
    fin["market_cap"] = fin.shares * fin.price
    return fin


def observer(fin_complet: pd.DataFrame, seed: int = config.SEED, impure_disponible: bool = False,
             taux=None) -> pd.DataFrame:
    """Version « observée » : on retire des valeurs comme dans les vraies données de Mohamed Choukri.

    - impure_income_est vide (comme dans ratios.parquet : il n'est pas publié) sauf si impure_disponible ;
    - cours absent (ticker non ordinaire)  -> price et market_cap vides ;
    - ligne de dette sans valeur           -> debt vide ;
    - revenus d'intérêts non trouvés        -> interest_income vide ;
    - chiffre d'affaires non trouvé         -> revenue vide.
    Une colonne `flags_simules` trace ce qui a été retiré."""
    taux = taux or {"price": 0.05, "debt": 0.03, "interest_income": 0.04, "revenue": 0.02}
    rng = np.random.default_rng(seed + 1)
    obs = fin_complet.copy()
    flags = [[] for _ in range(len(obs))]
    if not impure_disponible:
        obs["impure_income_est"] = np.nan
    for col, t in taux.items():
        m = rng.random(len(obs)) < t
        obs.loc[m, col] = np.nan
        if col == "price":
            obs.loc[m, "market_cap"] = np.nan
        for i in np.flatnonzero(m):
            flags[i].append(f"{col}_manquant")
    obs["flags_simules"] = [";".join(f) for f in flags]
    return obs


def simuler_annotateurs(verite: pd.DataFrame, n_communs: int = 15, n_mixtes: int = 7,
                        p_clair: float = 0.02, p_difficile: float = 0.25, seed: int = config.SEED) -> pd.DataFrame:
    """Trois annotateurs SIMULÉS sur un sous-ensemble commun contenant des cas difficiles.

    Sert uniquement à illustrer le comportement des kappas quand l'échantillon commun n'est pas
    « facile » (rapport, section 4.2). Ne remplace jamais les annotations humaines réelles."""
    rng = np.random.default_rng(seed + 2)
    v = verite.set_index("cik")
    difficiles = v.index[v.type_entreprise.isin(["mixte_marginal", "mixte_significatif", "jeux_video"])]
    faciles = v.index.difference(difficiles)
    pick = list(rng.choice(difficiles, n_mixtes, replace=False)) + list(rng.choice(faciles, n_communs - n_mixtes, replace=False))
    y = v.loc[pick, "exclue_vraie"].to_numpy()
    p = np.where(np.isin(pick, difficiles), p_difficile, p_clair)
    out = pd.DataFrame({"cik": pick, "vrai": y, "difficile": np.isin(pick, difficiles)})
    for a in "ABC":
        err = rng.random(len(pick)) < p
        out[a] = np.where(err, 1 - y, y)
    return out


def exporter_format_reel(companies: pd.DataFrame, chunks: pd.DataFrame, fin_obs: pd.DataFrame, dossier) -> dict:
    """Écrit le corpus synthétique AU FORMAT DES LIVRABLES DU MEMBRE A (CSV), pour tester le
    scénario B de bout en bout avant l'arrivée des vraies données. Ce n'est PAS une donnée réelle."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    noms = companies.set_index("cik")["name"]
    ch = chunks[["cik", "chunk_id", "text"]].copy()
    ch.insert(1, "ticker", "SYN" + ch["cik"].astype(str).str[-4:])
    ch.insert(2, "company_name", ch["cik"].map(noms))
    ch.insert(3, "year", 2025)
    ch.insert(4, "section", "item_1")
    ch["n_tokens"] = ch["text"].str.split().str.len()
    f_txt = dossier / "companies.csv"
    ch.to_csv(f_txt, index=False, encoding="utf-8-sig")
    r = fin_obs.drop(columns=["flags_simules"], errors="ignore").copy()
    r.insert(1, "company_name", r["cik"].map(noms))
    f_fin = dossier / "ratios.csv"
    r.to_csv(f_fin, index=False, encoding="utf-8-sig")
    return {"textes": f_txt, "financiers": f_fin}
