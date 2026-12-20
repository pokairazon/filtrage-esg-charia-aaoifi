# Filtrage ESG et conformité à la charia par embeddings (10-K, SEC EDGAR)

Projet EMI, filière Génie MIS. Ce dossier couvre les étapes **A1 à A4** : collecte, préparation des textes, données financières et ratios.
Le périmètre s'arrête à A4.

## État au 19/12/2026
| Étape | État |
|---|---|
| A1 : collecte, échantillon de 400 entreprises, extraction de l'Item 1 | terminée |
| A2 : nettoyage et découpage en chunks (v4, schéma du guide) | v3 validée (396 entreprises, 29 396 chunks) ; **relancer la v4** (mêmes passages, nouvelles colonnes) |
| A3 : Financial Statement Data Sets | scripts prêts, **à lancer sur ton PC** |
| A4 : ratios (actifs ET capitalisation, cours au 31/12/2025) | scripts prêts, à lancer après A3 |

## Installation (PowerShell, dans VS Code)
```
pip install -r requirements.txt
$env:SEC_USER_AGENT = "Prenom Nom votre.email@exemple.com"   # obligatoire pour les scripts qui appellent la SEC
```

## Ordre d'exécution
### A1 : déjà fait, NE PAS relancer (les sorties sont dans data/)
1. `fichiercsv.py` : liste des entreprises et des 10-K de 2025 (`entreprises_sec.csv`, `entreprises_10K_2025.csv`)
2. `a1_get_sic.py` : ajoute le code SIC (`entreprises_10K_2025_sic.csv`, cache `sic_cache.csv`)
3. `a1_select.py` : filtres et tirage stratifié avec seed 42 (`data/echantillon_selectionne.csv`, `data/exclusions_log.csv`)
4. `a1_download_extract.py` (utilise `item1_extract.py`) : téléchargement avec cache dans `data/raw_10k/` et extraction de l'Item 1 (`data/item1_entreprises.csv`, `data/echecs_extraction.csv`)
5. Contrôles : `a1_validate.py`, `a1_suspects.py`, `a1_inspect.py`, `a1_diag.py`

> Le dossier `data/raw_10k/` (les 10-K bruts, 75 Mo) n'est pas dans ce zip. Garde celui que tu as déjà :
> c'est le cache qui évite de retélécharger les fichiers depuis la SEC.

### A2 : à lancer
```
python a2_prepare.py
python -X utf8 a2_audit.py > audit_A2.txt
```
Ce que tu dois obtenir : 396 entreprises, une ligne « Item 1A coupé : 7 entreprises », environ 29 300 chunks,
et des tokens par chunk entre 50 et 512.

### A3 : à lancer (après A2)
```
python a3_1_telecharger_fsds.py      # télécharge 2025q1..2026q3 dans data/fsds_zip/ (cache) + inventaire
python a3_2_extraire_financier.py    # extrait les postes de NOTRE 10-K -> data_a3/financial_data.parquet
```
Sorties de A3, dans `data_a3/` : `financial_data.parquet` et `.csv`, `dictionnaire_variables.csv`, `couverture.txt`,
`conflits.csv`, `valeurs_brutes.csv`, `inventaire_fsds.csv` et `depots_absents_fsds.csv`.

### A4 : à lancer (après A3)
```
pip install yfinance
python a4_1_cours.py     # crée data_a4/tickers_a_verifier.csv, puis télécharge les cours (cache)
#   -> remplis la colonne ticker_ordinaire de tickers_a_verifier.csv, puis relance a4_1_cours.py
python a4_2_ratios.py    # R1, R2, R3 (schéma du guide) + base actifs -> data_a4/ratios.parquet, synthese_A4.txt
```

## Correspondance avec le guide de l'axe A
| Guide | Ce dossier | Écart et justification |
|---|---|---|
| A1 : Items 1, 1A et 7 | Item 1 seulement | Décision d'équipe, présentée comme une limite : l'activité (Item 1) suffit au filtre d'activité. Les Items 1A et 7 enrichiraient les signaux ESG et les revenus d'intérêts. |
| A2 : `companies.parquet` (cik, ticker, year, section, chunk_id, text, n_tokens) | identique (+ company_name, accession, n_tokens_chevauchement) | La clé d'un passage est (cik, section, chunk_id). |
| A2 : environ 200 tokens, chevauchement d'une phrase, minimum 15 tokens | 200 tokens du tokenizer E5, chevauchement par phrases entières jusqu'à 40 tokens, minimum 50 | On utilise le vrai tokenizer au lieu de « mots × 1,3 ». Le minimum de 50 est plus strict. |
| A2 : suppression des balises `table` dans le HTML | cellules numériques de tableaux retirées après extraction | Certains 10-K mettent les titres « Item 1 » dans des tableaux : supprimer les tableaux ferait perdre ces titres. |
| A3 : API XBRL companyfacts | SEC Financial Statement Data Sets (sub, num, tag, pre) | C'est la consigne du professeur (FSDS = source principale). companyfacts peut servir à vérifier. Mêmes tags et mêmes replis, aucun 0 par défaut, tag utilisé conservé. |
| A4 : `ratios.parquet` (debt, cash_inv, interest_income, impure_income_est, revenue, shares, price, price_date, market_cap, total_assets, r1_debt, r2_cash, r3_impure, pass_r1/r2/r3, tags, missing_flags) | identique (+ pass_all, purification_pct, r1_assets, r2_assets) | `impure_income_est` reste vide : il viendra du texte (axes B et C). R3 est donc une borne basse (intérêts seuls), signalée dans missing_flags. |

## Ce que fait A2 (v4)
- Elle exclut 4 fonds (GDLC, HZEN, UUP, EZBC).
- Elle coupe l'Item 1A quand l'extraction A1 a débordé dessus. C'est le cas de 7 entreprises : FBYDW, CLMB, JSDA, ICE, PHIO, DBGI, EFSI.
- Elle retire les numéros de page, les cellules de tableaux, les en-têtes et pieds de page répétés, le sommaire de tête et les titres de fin.
- Elle découpe chaque texte par phrases, en chunks d'environ 200 tokens du tokenizer E5. Le chevauchement va jusqu'à 40 tokens, par phrases entières.
- Elle écrit `companies.parquet` au schéma du guide : `year`, `section` (= item_1) et `chunk_id` numéroté dans la section.
- Elle produit, dans `data_a2/` : `companies.parquet`, `stats_textes.csv`, `stats_chunks.txt`, `controle_chunks.csv`, `exclusions_A2.csv` et `run_info.json`.

## Fichiers à la racine
- `item1_extract.py` et `a1_validate.py` sont les versions récentes, celles qui étaient nommées « (1) ».
  Les anciennes versions sont rangées dans `_anciennes_versions/` pour la traçabilité.
- `fichiercsv.py` lit désormais le User-Agent dans `SEC_USER_AGENT`, au lieu d'avoir un email écrit en dur.

## Limites connues (à reporter dans la Data_Card)
- L'échantillon sur-représente volontairement 5 secteurs sensibles, et il ne contient que 4 entreprises de tabac.
- L'extraction de l'Item 1 se fait par règles : 13 % d'échecs, remplacés par la réserve, et 7 débordements sur l'Item 1A, corrigés en A2. Seul l'Item 1 est traité, alors que le guide propose aussi les Items 1A et 7.
- Les cours viennent de Yahoo Finance (source non officielle), à une date unique (31/12/2025), alors que les exercices se clôturent entre février et décembre 2025.
- Certains tickers ne sont pas des actions ordinaires : WTFCN, RWTS, CFG-PI, TXCP-PB, AHRT-PA, GOOGM, SKYD-WT, ainsi que des bons de souscription (FBYDW, TVGNW, BCTXZ, MDCXW).
- MRMD (cannabis) est un intoxicant qui ne correspond à aucune des 5 catégories exclues. Il faut décider comment le traiter.
