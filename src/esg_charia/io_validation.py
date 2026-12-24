"""
Chargement et VALIDATION des fichiers échangés entre les trois membres.

Principe : aucune étape de calcul ne démarre tant que les interfaces n'ont pas été vérifiées.
Chaque contrôle est enregistré dans un `RapportValidation` (OK / ALERTE / ERREUR) qui est
affiché dans le notebook et sauvegardé avec les résultats.

Formats acceptés
----------------
Textes (Mohamed Choukri) :
  - format « entreprise »   : cik, name, item1_text              (corpus du groupe)
  - format « chunks A2 »    : cik, section, chunk_id, text [, company_name, ticker, year]
                              (companies.parquet du guide de l'axe A, exporté en CSV ou parquet)
  - format « A1 »           : cik, company_name, item1_text, ... (data/item1_entreprises.csv)
Finances (Mohamed Choukri) :
  - format « ratios A4 »    : debt, cash_inv, interest_income, revenue, shares, price,
                              market_cap, total_assets, ... (ratios.parquet du guide)
  - format « A3 »           : dette_portant_interet, tresorerie_et_placements, ... (financial_data)
  - format « ratios groupe »: dette_actifs, liquidites_actifs, rev_non_conformes (ratios seuls)
Embeddings (Abdellah Karrouchi) : embeddings.npy + ids.csv ; chunk_embeddings.npy + chunks.csv
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------------------------
# Rapport de validation
# --------------------------------------------------------------------------------------------
@dataclass
class RapportValidation:
    lignes: list = field(default_factory=list)

    def ajouter(self, controle: str, ok: bool, detail: str = "", bloquant: bool = True):
        statut = "OK" if ok else ("ERREUR" if bloquant else "ALERTE")
        self.lignes.append({"controle": controle, "statut": statut, "detail": detail})
        return ok

    @property
    def erreurs(self):
        return [l for l in self.lignes if l["statut"] == "ERREUR"]

    def tableau(self) -> pd.DataFrame:
        return pd.DataFrame(self.lignes, columns=["controle", "statut", "detail"])

    def lever_si_erreur(self):
        if self.erreurs:
            raise ValueError("Validation échouée :\n" + self.tableau().query("statut == 'ERREUR'").to_string())


# --------------------------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------------------------
def lire_table(chemin) -> pd.DataFrame:
    """Lit un CSV (UTF-8 avec ou sans BOM) ou un parquet."""
    chemin = Path(chemin)
    if chemin.suffix.lower() == ".parquet":
        return pd.read_parquet(chemin)
    return pd.read_csv(chemin, encoding="utf-8-sig")


def normaliser_cik(s: pd.Series) -> pd.Series:
    """CIK -> entier int64 (Mohamed Choukri lit les CIK en texte, Ranya Chebani en entier).

    '0000071829', '71829', 71829.0 deviennent tous 71829. Une valeur non convertible lève une erreur :
    on ne devine jamais un identifiant."""
    t = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    if not t.str.fullmatch(r"\d+").all():
        mauvais = t[~t.str.fullmatch(r"\d+")].unique()[:5]
        raise ValueError(f"CIK non numériques : {list(mauvais)}")
    return t.astype("int64")


def _controles_ids(rapport, nom, ids: pd.Series):
    rapport.ajouter(f"{nom} : CIK présents", ids.notna().all(), f"{int(ids.isna().sum())} CIK vides")
    dup = ids[ids.duplicated()].unique()
    rapport.ajouter(f"{nom} : CIK uniques", len(dup) == 0, f"doublons : {list(dup[:5])}" if len(dup) else "")


# --------------------------------------------------------------------------------------------
# Textes
# --------------------------------------------------------------------------------------------
def charger_textes(chemin, rapport: RapportValidation, section: str | None = "item_1"):
    """Retourne (companies, chunks).

    companies : une ligne par entreprise (cik, name, item1_text)
    chunks    : une ligne par passage (cik, chunk_id, text) si le fichier est au format chunks, sinon None.
    """
    df = lire_table(chemin)
    cols = set(df.columns)
    if {"cik", "chunk_id", "text"} <= cols:                       # format chunks A2
        fmt = "chunks A2"
        if "section" in cols and section is not None:
            n0 = len(df)
            df = df[df["section"] == section].copy()
            rapport.ajouter("Textes : filtre de section", len(df) > 0,
                            f"section={section} : {len(df)}/{n0} passages", bloquant=True)
        df["cik"] = normaliser_cik(df["cik"])
        cle = ["cik", "section", "chunk_id"] if "section" in df else ["cik", "chunk_id"]
        rapport.ajouter("Textes : clé (cik, section, chunk_id) unique", not df.duplicated(cle).any(),
                        f"{int(df.duplicated(cle).sum())} doublons de clé")
        df = df.sort_values(cle).reset_index(drop=True)
        name_col = "company_name" if "company_name" in df else ("name" if "name" in df else None)
        companies = (df.groupby("cik", sort=True)
                     .agg(name=(name_col, "first") if name_col else ("cik", "first"),
                          item1_text=("text", " ".join))
                     .reset_index())
        chunks = df[["cik", "chunk_id", "text"]].copy()
    elif {"cik", "item1_text"} <= cols:                            # format entreprise / A1
        fmt = "entreprise"
        if "name" not in cols:
            df = df.rename(columns={"company_name": "name"})
        df["cik"] = normaliser_cik(df["cik"])
        companies = df[["cik", "name", "item1_text"]].copy()
        chunks = None
    else:
        rapport.ajouter("Textes : format reconnu", False, f"colonnes trouvées : {sorted(cols)}")
        return None, None

    rapport.ajouter("Textes : format reconnu", True, f"{fmt} ({Path(chemin).name})")
    _controles_ids(rapport, "Textes", companies["cik"])
    vides = companies["item1_text"].fillna("").str.strip().eq("")
    rapport.ajouter("Textes : aucun Item 1 vide", not vides.any(),
                    f"{int(vides.sum())} entreprises sans texte (écartées du filtre sémantique)", bloquant=False)
    longueur = companies["item1_text"].fillna("").str.split().str.len()
    rapport.ajouter("Textes : longueur médiane (mots)", True, f"{int(longueur.median())} mots"
                    + (" (passages concaténés, chevauchements compris)" if chunks is not None else ""), bloquant=False)
    return companies, chunks


# --------------------------------------------------------------------------------------------
# Finances
# --------------------------------------------------------------------------------------------
def charger_financiers(chemin, rapport: RapportValidation) -> tuple[pd.DataFrame, str]:
    """Retourne (finances au schéma standard, type de format).

    type = "brut" si les variables financières sont présentes (on recalcule les ratios),
           "ratios_seuls" si seuls des ratios déjà calculés sont fournis (corpus du groupe)."""
    df = lire_table(chemin).rename(columns=config.RENOMMAGE_A3)
    df["cik"] = normaliser_cik(df["cik"])
    _controles_ids(rapport, "Finances", df["cik"])

    if "statut_dette" in df.columns:                                  # schéma réel A3 (financial_data / financial_clean)
        df = preparer_financiers_A3(df, rapport)
    elif "debt_status" in df.columns:                                 # schéma réel A4 (ratios.parquet)
        df = preparer_ratios_A4(df, rapport)

    if {"dette_actifs", "liquidites_actifs", "rev_non_conformes"} <= set(df.columns):
        rapport.ajouter("Finances : format reconnu", True, "ratios seuls (sur actifs) : pas de variables brutes")
        return df, "ratios_seuls"

    requis = ["debt", "cash_inv", "revenue", "total_assets"]
    manquantes = [c for c in requis if c not in df.columns]
    if not rapport.ajouter("Finances : colonnes requises", not manquantes, f"manquantes : {manquantes}"):
        return df, "inconnu"
    for c in config.COLONNES_FINANCIERES:
        if c not in df.columns:
            df[c] = np.nan
    if df["market_cap"].isna().all() and df[["shares", "price"]].notna().any().any():
        df["market_cap"] = df["shares"] * df["price"]
    for c in config.COLONNES_FINANCIERES:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Taux de remplissage, valeurs impossibles
    remp = df[config.COLONNES_FINANCIERES].notna().mean().round(3).to_dict()
    rapport.ajouter("Finances : taux de remplissage", True, str(remp), bloquant=False)
    negatifs = int((df[["debt", "cash_inv", "revenue", "total_assets", "market_cap"]] < 0).sum().sum())
    rapport.ajouter("Finances : aucune valeur négative", negatifs == 0, f"{negatifs} valeurs < 0", bloquant=False)
    rapport.ajouter("Finances : capitalisation disponible", df["market_cap"].notna().any(),
                    "sans capitalisation, seule la base actifs est calculable", bloquant=False)
    return df, "brut"


# --------------------------------------------------------------------------------------------
# Embeddings d'Abdellah Karrouchi (ou de Ranya Chebani)
# --------------------------------------------------------------------------------------------
def charger_chunk_embeddings(dossier, rapport: RapportValidation, dim_attendue=config.DIM_ENCODEUR,
                             fichier_emb="chunk_embeddings.npy", fichier_chunks="chunks.csv"):
    """Charge chunk_embeddings.npy + chunks.csv (ligne i du .npy <-> ligne i du .csv)."""
    dossier = Path(dossier)
    E = np.load(dossier / fichier_emb)
    ch = lire_table(dossier / fichier_chunks)
    ch["cik"] = normaliser_cik(ch["cik"])
    rapport.ajouter("Embeddings chunks : même nombre de lignes que chunks.csv", len(E) == len(ch),
                    f"{len(E)} vecteurs / {len(ch)} passages")
    rapport.ajouter("Embeddings chunks : dimension", E.shape[1] == dim_attendue,
                    f"dim={E.shape[1]} (attendu {dim_attendue} pour {config.ENCODEUR})")
    normes = np.linalg.norm(E, axis=1)
    rapport.ajouter("Embeddings chunks : normés (norme 1)", np.allclose(normes, 1, atol=1e-3),
                    f"normes dans [{normes.min():.4f}, {normes.max():.4f}]", bloquant=False)
    rapport.ajouter("Embeddings chunks : aucune valeur manquante", np.isfinite(E).all(), "")
    if "chunk_id" in ch:
        rapport.ajouter("Embeddings chunks : clé (cik, chunk_id) unique", not ch.duplicated(["cik", "chunk_id"]).any(), "")
    return E.astype(np.float32), ch


def charger_embeddings_entreprises(dossier, rapport: RapportValidation):
    """embeddings.npy + ids.csv -> DataFrame indexé par CIK (alignement PAR CIK, jamais par position)."""
    dossier = Path(dossier)
    E = np.load(dossier / "embeddings.npy")
    ids = normaliser_cik(pd.read_csv(dossier / "ids.csv", encoding="utf-8-sig")["cik"])
    rapport.ajouter("Embeddings entreprises : une ligne par CIK de ids.csv", len(E) == len(ids),
                    f"{len(E)} vecteurs / {len(ids)} CIK")
    _controles_ids(rapport, "ids.csv", ids)
    return pd.DataFrame(E, index=pd.Index(ids, name="cik"))


def verifier_couverture(rapport: RapportValidation, reference: pd.Index, autres: dict, bloquant=False):
    """Compare l'ensemble des CIK de référence aux CIK de chaque autre fichier."""
    ref = set(reference)
    for nom, ids in autres.items():
        s = set(ids)
        manquants, en_trop = ref - s, s - ref
        rapport.ajouter(f"Couverture CIK : {nom}", not manquants and not en_trop,
                        f"{len(manquants)} CIK de référence absents, {len(en_trop)} CIK inconnus"
                        + (f" (ex. absents : {sorted(manquants)[:5]})" if manquants else ""),
                        bloquant=bloquant)


def verifier_ordre(rapport: RapportValidation, nom_a, ids_a, nom_b, ids_b):
    """Signale (sans bloquer) deux fichiers dont les CIK sont identiques mais dans un ordre différent :
    c'est le piège qui a donné une AUC de 0,46 dans la première version du notebook de Ranya Chebani."""
    a, b = list(ids_a), list(ids_b)
    if set(a) == set(b):
        rapport.ajouter(f"Ordre des lignes : {nom_a} vs {nom_b}", a == b,
                        "ordres différents : tout alignement doit se faire PAR CIK" if a != b else "même ordre",
                        bloquant=False)


def preparer_financiers_A3(df: pd.DataFrame, rapport: RapportValidation, politique=None) -> pd.DataFrame:
    """Adapte financial_data / financial_clean (A3 de Mohamed Choukri) au schéma standard.

    - debt : dette_portant_interet (somme des lignes du bilan) ; si le bilan n'en donne pas, on applique
      config.POLITIQUE_DETTE_A3 selon statut_dette (jamais de 0 silencieux : colonne `regle_dette_C`) ;
    - debt_selon_A : dette_finale de A, gardée pour l'analyse de sensibilité ;
    - cash_inv = tresorerie_et_placements ; interest_income = revenus_interets ; revenue = chiffre_affaires ;
      shares = actions ; total_assets = total_actifs ;
    - market_cap : vide tant que les cours (étape A4.1) ne sont pas fournis."""
    politique = politique or config.POLITIQUE_DETTE_A3
    d = df.copy()
    if "debt" not in d:                       # RENOMMAGE_A3 a déjà transformé dette_portant_interet en debt
        d["debt"] = d.get("dette_portant_interet", np.nan)
    d["debt_selon_A"] = d["dette_finale"] if "dette_finale" in d else np.nan
    d["regle_dette_C"] = np.where(d["debt"].notna(), "dette_mesuree", "")
    for statut, regle in politique.items():
        m = d["debt"].isna() & d["statut_dette"].eq(statut)
        if regle == "zero":
            d.loc[m, "debt"] = 0.0
        d.loc[m, "regle_dette_C"] = f"{regle}:{statut}"
    reste = d["debt"].isna() & d["regle_dette_C"].eq("")
    d.loc[reste, "regle_dette_C"] = "indeterminee:" + d.loc[reste, "statut_dette"].astype(str)
    if "motif_exclusion" in d:
        excl = d["motif_exclusion"].fillna("").ne("")
        rapport.ajouter("Finances A3 : lignes marquées exclues par A", not excl.any(),
                        f"{int(excl.sum())} lignes avec motif_exclusion (gardées, signalées)", bloquant=False)
    n_ecart = int(((d["debt_selon_A"].fillna(-1) != d["debt"].fillna(-1))).sum()) if "dette_finale" in df else 0
    rapport.ajouter("Finances A3 : règle de dette", True,
                    f"{d.regle_dette_C.value_counts().to_dict()} ; {n_ecart} écarts avec dette_finale de A", bloquant=False)
    if "statut_fsds" in d:
        rapport.ajouter("Finances A3 : dépôt trouvé dans les FSDS", d.statut_fsds.eq("ok").all(),
                        f"{int(d.statut_fsds.ne('ok').sum())} dépôts absents", bloquant=False)
    return d


def preparer_ratios_A4(df: pd.DataFrame, rapport: RapportValidation, politique=None) -> pd.DataFrame:
    """Adapte ratios.parquet (A4 de Mohamed Choukri) : variables déjà au schéma standard, cours inclus.

    On NE reprend PAS ses tests pass_* : les ratios sont recalculés par aaoifi.calculer_ratios, avec les mêmes
    formules, puis comparés aux siens (pipeline.comparer_avec_A4). Seules adaptations :
    - dette : config.POLITIQUE_DETTE_A3 appliquée à debt_status (A met 0 pour « ligne sans valeur » ; on garde
      indéterminé), la valeur de A est conservée dans debt_selon_A ;
    - impure_income_est : vide chez A (non publié) ; impure_income_total_est = intérêts seuls, non utilisé
      (calculer_ratios fait déjà la somme intérêts + activités interdites) ;
    - contrôles : capitalisation = actions x cours, sources d'actions hors FSDS, cours manquants."""
    politique = politique or config.POLITIQUE_DETTE_A3
    d = df.copy()
    d["debt_selon_A"] = d["debt"]
    d["statut_dette"] = d["debt_status"].astype(str)
    d["regle_dette_C"] = "dette_mesuree"
    for statut, regle in politique.items():
        m = d["statut_dette"].eq(statut)
        d.loc[m, "debt"] = 0.0 if regle == "zero" else np.nan
        d.loc[m, "regle_dette_C"] = f"{regle}:{statut}"
    n_ecart = int((d["debt_selon_A"].fillna(-1) != d["debt"].fillna(-1)).sum())
    rapport.ajouter("Finances A4 : règle de dette", True,
                    f"{d.regle_dette_C.value_counts().to_dict()} ; {n_ecart} dettes de A repassées en indéterminées",
                    bloquant=False)
    if {"shares", "price", "market_cap"} <= set(d.columns):
        calc = d["shares"] * d["price"]
        ecart = ((d["market_cap"] - calc).abs() / d["market_cap"]).gt(1e-6) & d["market_cap"].notna()
        d["capitalisation_incoherente"] = ecart
        rapport.ajouter("Finances A4 : capitalisation = actions x cours", not ecart.any(),
                        f"{int(ecart.sum())} écarts : {d.loc[ecart, 'ticker'].tolist()} (capitalisation de A gardée, signalée)",
                        bloquant=False)
    if "shares_source" in d:
        hors = d["shares_source"].astype(str).isin(config.SOURCES_ACTIONS_HORS_FSDS)
        d["actions_hors_FSDS"] = hors
        rapport.ajouter("Finances A4 : nombre d'actions issu des FSDS", not hors.any(),
                        f"{int(hors.sum())} hors FSDS : {d.loc[hors, 'shares_source'].value_counts().to_dict()}",
                        bloquant=False)
    if "price" in d:
        sans = d["price"].isna()
        rapport.ajouter("Finances A4 : cours au 31/12/2025", not sans.any(),
                        f"{int((~sans).sum())}/{len(d)} ; sans cours : {d.loc[sans, 'ticker'].tolist()}", bloquant=False)
    if "price_ticker" in d:
        autre = d["price_ticker"].notna() & d["price_ticker"].ne(d["ticker"])
        rapport.ajouter("Finances A4 : cours pris sur une autre ligne de cotation", True,
                        f"{int(autre.sum())} (actions privilégiées, warrants... -> action ordinaire) : "
                        + ", ".join(f"{a}->{b}" for a, b in d.loc[autre, ["ticker", "price_ticker"]].itertuples(index=False)),
                        bloquant=False)
    return d


def ajouter_cours(fin: pd.DataFrame, chemin_cours, rapport: RapportValidation) -> pd.DataFrame:
    """Fusionne les cours de l'étape A4.1 (colonnes ticker_cours, cours_cloture, statut_cours) et calcule
    market_cap = actions x cours. Un cours absent ou en erreur laisse market_cap vide."""
    c = lire_table(chemin_cours)
    c = c[c.get("statut_cours", pd.Series("ok", index=c.index)).eq("ok")]
    cle = "ticker_cours" if "ticker_cours" in fin else "ticker"
    f = fin.drop(columns=["price"], errors="ignore").merge(
        c[["ticker_cours", "cours_cloture"]].rename(columns={"ticker_cours": cle, "cours_cloture": "price"}),
        on=cle, how="left")
    f["market_cap"] = f["shares"] * f["price"]
    rapport.ajouter("Cours A4.1 : capitalisation calculable", f.market_cap.notna().any(),
                    f"{int(f.market_cap.notna().sum())}/{len(f)} entreprises", bloquant=False)
    return f


def charger_metadonnees_A1(chemin, rapport: RapportValidation) -> pd.DataFrame:
    """Métadonnées de A1 (une ligne par entreprise) : cik, ticker, sic, sens_group.

    sens_group est le groupe « sensible » attribué par A d'après le code SIC pour construire
    l'échantillon. Ce n'est PAS un label d'exclusion : il ne sert qu'au contrôle de cohérence."""
    cols = ["cik", "ticker", "sic", "sens_group", "is_reserve"]
    df = pd.read_csv(chemin, usecols=lambda c: c in cols)
    df["cik"] = normaliser_cik(df["cik"])
    df = df.drop_duplicates("cik")
    df["categorie_SIC"] = df["sens_group"].map(config.SENS_GROUP_VERS_CATEGORIE)
    rapport.ajouter("Métadonnées A1 : groupes SIC reconnus", df["sens_group"].dropna().isin(
        list(config.SENS_GROUP_VERS_CATEGORIE)).all(), f"{df['sens_group'].value_counts().to_dict()}", bloquant=False)
    return df.set_index("cik")
