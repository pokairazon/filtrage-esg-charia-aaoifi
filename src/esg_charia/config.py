"""
Paramètres centraux du projet (une seule source de vérité).

Tout ce qui est un CHOIX méthodologique (catégories, seuils, variantes de la norme, graines)
est déclaré ici, pour qu'on puisse le retrouver, le justifier dans le rapport et le modifier
sans toucher au reste du code.
"""
from pathlib import Path

# --------------------------------------------------------------------------------------------
# Chemins (relatifs à la racine du projet)
# --------------------------------------------------------------------------------------------
RACINE = Path(__file__).resolve().parents[2]
DATA = RACINE / "data"
DATA_SYNTH = DATA / "synthetique"
DATA_REEL = DATA / "reel"
OUTPUTS = RACINE / "outputs"

# Données réelles livrées par Mohamed Choukri (voir data/reel/README.md)
REEL_TEXTES = DATA_REEL / "A2_textes" / "companies.parquet"          # A2 : 29 396 passages E5, 396 entreprises
REEL_FINANCES_A3 = DATA_REEL / "A3_financier" / "financial_clean.parquet" # A3 : 355 entreprises (sans cours)
REEL_RATIOS_A4 = DATA_REEL / "A4_ratios" / "ratios.parquet"            # A4 : mêmes 355 + cours au 31/12/2025 (24/12/2026)
# Source financière par défaut : ratios.parquet de A4 (il contient les variables de A3 ET la capitalisation).
REEL_FINANCES = REEL_RATIOS_A4 if REEL_RATIOS_A4.exists() else REEL_FINANCES_A3
REEL_EXCLUSIONS = DATA_REEL / "A3_financier" / "exclusions.csv"
REEL_META_A1 = DATA_REEL / "A1_item1_entreprises_PROVISOIRE.csv"       # A1 : SIC + groupe sensible (plan d'échantillonnage)
REEL_EMBEDDINGS = DATA_REEL / "embeddings_e5"                          # produit sur le PC (encodage E5 des passages de A)

SEED = 42

# --------------------------------------------------------------------------------------------
# Catégories d'activités exclues (filtre sémantique)
#   nom interne (requêtes, labels.csv)  ->  nom du secteur dans la vérité synthétique
# --------------------------------------------------------------------------------------------
CATEGORIES = ["alcool", "armement", "finance_a_interet", "jeux_de_hasard", "tabac"]
# Groupe « sensible » attribué par Mohamed Choukri d'après le code SIC (plan d'échantillonnage A1).
# Ce N'EST PAS une annotation : un code SIC décrit l'activité principale déclarée, pas une activité
# secondaire. Il sert seulement de contrôle de cohérence (proxy) et à décrire les clusters.
SENS_GROUP_VERS_CATEGORIE = {
    "alcool": "alcool",
    "armement": "armement",
    "finance_conventionnelle": "finance_a_interet",
    "jeux_casinos": "jeux_de_hasard",
    "tabac": "tabac",
}
CAT_VERS_SECTEUR = {
    "alcool": "alcohol",
    "armement": "defense",
    "finance_a_interet": "banking",
    "jeux_de_hasard": "gambling",
    "tabac": "tobacco",
}

# --------------------------------------------------------------------------------------------
# Filtre quantitatif : variantes de la norme et des méthodologies d'indices
#
# Seule "AAOIFI_SS21" est la norme AAOIFI n°21 au sens strict. Les autres variantes sont des
# INTERPRÉTATIONS / IMPLÉMENTATIONS utilisées par des fournisseurs d'indices ou par l'équipe :
# elles servent à l'analyse de sensibilité, jamais à remplacer la variante principale.
#
#   denominateur : colonne utilisée au dénominateur de R1 et R2
#   seuils       : r1 (dette portant intérêt), r2 (trésorerie + placements portant intérêt),
#                  r3 (revenus non permis / chiffre d'affaires) ; None = critère non appliqué
#   inegalite    : "<" (strict, convention de Mohamed Choukri) ou "<=" (« ne dépasse pas »)
# Sources : voir docs/METHODOLOGIE.md, section 5 (table comparative et références).
# --------------------------------------------------------------------------------------------
VARIANTES_AAOIFI = {
    "AAOIFI_SS21": {
        "libelle": "AAOIFI SS n°21 - capitalisation boursière, 30 % / 30 % / 5 % (variante principale)",
        "denominateur": "market_cap",
        "seuils": {"r1": 0.30, "r2": 0.30, "r3": 0.05},
        "inegalite": "<",
    },
    "AAOIFI_actifs": {
        "libelle": "Seuils AAOIFI, dénominateur = total des actifs (décision d'équipe, sensibilité)",
        "denominateur": "total_assets",
        "seuils": {"r1": 0.30, "r2": 0.30, "r3": 0.05},
        "inegalite": "<",
    },
    "MSCI_FTSE_actifs": {
        "libelle": "Type MSCI / FTSE - total des actifs, 33,33 % / 33,33 % / 5 % (interprétation d'indice)",
        "denominateur": "total_assets",
        "seuils": {"r1": 1 / 3, "r2": 1 / 3, "r3": 0.05},
        "inegalite": "<",
    },
    "DJIM_SP_cap": {
        "libelle": "Type DJIM / S&P (depuis 2023) - capitalisation, dette 33 %, pas de critère trésorerie, 5 %",
        "denominateur": "market_cap",
        "seuils": {"r1": 0.33, "r2": None, "r3": 0.05},
        "inegalite": "<",
    },
}
VARIANTE_PRINCIPALE = "AAOIFI_SS21"

# Colonnes financières standard (schéma ratios.parquet du guide de l'axe A)
COLONNES_FINANCIERES = ["debt", "cash_inv", "interest_income", "impure_income_est",
                        "revenue", "shares", "price", "market_cap", "total_assets"]

# Politique pour la dette quand le bilan ne permet pas de la mesurer (schéma réel de A3, colonne statut_dette).
#   "zero"        : dette = 0, signalée (flag) ;   "indeterminee" : dette vide -> R1 non calculable.
# - aucune ligne de dette au bilan : décision d'équipe de A (19/12/2026) = 0 présumé (un bilan complet sans
#   dette est une information, pas un manquant) ;
# - ligne de dette présente mais SANS valeur pour l'exercice : la décision du 19/12 la laissait indéterminée,
#   mais financial_clean (colonne dette_finale) la met à 0. On garde la règle prudente (indéterminée) et on
#   publie la version de A en sensibilité : un manquant ne doit jamais rendre une entreprise conforme.
# Le même choix s'applique à ratios.parquet (A4, colonne debt_status) : A y met debt = 0 pour les 13 « lignes sans
# valeur » ; on les repasse en indéterminées et on garde la valeur de A dans debt_selon_A (sensibilité).
POLITIQUE_DETTE_A3 = {"aucune_ligne_de_dette_au_bilan": "zero",
                      "ligne_de_dette_sans_valeur_exercice": "indeterminee"}

# Sources du nombre d'actions qui ne viennent PAS des FSDS de la SEC (ratios.parquet, colonne shares_source) :
# gardées, mais signalées dans la validation et dans le tableau détaillé.
SOURCES_ACTIONS_HORS_FSDS = ["saisie_manuelle_10K", "yahoo_get_shares_full", "moyenne_ponderee_exercice"]

# Correspondance des noms français de A3 (financial_data) vers le schéma standard
RENOMMAGE_A3 = {
    "dette_portant_interet": "debt",
    "tresorerie_et_placements": "cash_inv",
    "revenus_interets": "interest_income",
    "chiffre_affaires": "revenue",
    "actions": "shares",
    "cours_cloture": "price",
    "total_actifs": "total_assets",
    "company_name": "name",
}

# --------------------------------------------------------------------------------------------
# Filtre sémantique
# --------------------------------------------------------------------------------------------
ENCODEUR = "intfloat/multilingual-e5-base"   # même encodeur pour chunks ET requêtes (obligatoire)
DIM_ENCODEUR = 768
AGREGATION_CHUNKS = "max"       # s(i,k) = max_j mean_l cos(c_j, q_l)   (rapport, section 3.2)
NORMALISATION = "zscore"        # z-score par catégorie, statistiques sur tout le corpus (sans label)
# Règle de seuil retenue : "global" (un seuil sur z_max) ou "par_categorie" (un seuil tau_k par catégorie).
# Choix fait sur la validation croisée des 80 annotations (notebook, section 6.2) : à performance égale,
# la règle la plus simple (1 paramètre au lieu de 5, ~7 positifs seulement par catégorie) est retenue.
MODE_SEUIL = "global"
CV_REPETITIONS = 10             # validation croisée stratifiée 5 plis x 10 répétitions
CV_PLIS = 5
