# Données réelles (scénario B)

## Reçu de Mohamed Choukri le 20/12/2026
| Dossier | Contenu | Statut |
|---|---|---|
| `A3_financier/` | `financial_clean.parquet/.csv` (355 entreprises retenues), `financial_data.parquet/.csv` (396, avant nettoyage), `exclusions.csv` (41 hors périmètre et leur motif), `couverture.txt`, `dictionnaire_variables.csv`, `dette_audit.csv`, `diag_*.txt`, `verif_devises.txt`, `conflits.csv` (vide), `valeurs_brutes.csv` | **réel**, utilisé par `run_pipeline.py reel-financier` |
| `A2_textes_controle/` | `controle_chunks.csv` (200 passages tirés au hasard), `stats_chunks.txt`, `stats_textes.csv`, `exclusions_A2.csv`, `run_info.json` (396 entreprises, 29 396 passages, tokenizer E5, 200 tokens, chevauchement 40) | **réel**, sert au contrôle de format seulement |
| `A2_textes/companies.parquet` | textes A2 complets : 396 entreprises, 29 396 passages (`cik, ticker, coLe script A4.2 de A (`a4_2_ratios.py`) est dans `contributions/membre_A_reference/` (l'ancienne version v9 y reste
sous `a4_2_ratios_v9.py`).

## Reçu de Mohamed Choukri le 24/12/2026
| Dossier | Contenu | Statut |
|---|---|---|
| `A4_ratios/ratios.parquet` | 355 entreprises (mêmes que `financial_clean`) au schéma du guide : `debt, cash_inv, interest_income, revenue, shares, price` (clôture au 31/12/2025, `price_ticker` = ligne cotée utilisée), `market_cap, total_assets`, ses tests `pass_r1/r2/r3/pass_all`, `debt_status`, `shares_source`, `missing_flags` | **réel**, source financière par défaut (`config.REEL_FINANCES`) |

Contrôles (voir `outputs/scenario_B_reel/financier/validation_financiers.csv`) : 353/355 cours (FISN, ENHA sans cours) ;
9 nombres d'actions hors FSDS ; 3 capitalisations ≠ actions × cours (KUST, XXII, ELVG) ; les 13 dettes « ligne sans
valeur » mises à 0 par A repassent en indéterminées (`debt_selon_A` garde sa valeur).

## Absent du dépôt
| Fichier | Pourquoi |
|---|---|
| `embeddings_e5/chunk_embeddings.npy` + `chunks.csv` | calculés le 24/12/2026, mais hors du dépôt (environ 90 Mo) ; à recréer avec `python run_pipeline.py reel --encoder`. Les résultats sont dans `outputs/scenario_B_reel/` |
| `labels.csv` (`cik, label_exclu, categorie`) | après l'annotation des fichiers `outputs/scenario_B_reel/complet/annotation/a_annoter_*.csv` |

## Commandes (terminal PyCharm, à la racine du projet)
```
python run_pipeline.py reel-financier                          # ratios réels (capitalisation + sensibilités), déjà calculés
python run_pipeline.py reel --encoder                          # 1 fois (30-60 min) : E5 + scores + fusion + échantillon à annoter
python scripts/partie_B_reel.py                                # partie B : clusters, topics, figure UMAP
python run_pipeline.py reel --labels data/reel/labels.csv      # après annotation : seuils appris + métriques
```

               # dès maintenant : ratios sur actifs
python run_pipeline.py reel --financiers data/reel/A3_financier/financial_clean.parquet   # ancienne base (sans cours)
```

## Règles appliquées au schéma A3
- CIK sur 10 caractères (`0000002098`) convertis en entier (2098) ; une valeur non numérique arrête tout.
- `dette_portant_interet` est la dette mesurée. S'il n'y en a pas : 0 si **aucune ligne de dette au bilan** (décision
  d'équipe de A, 63 entreprises), **indéterminée** si une ligne existe sans valeur (13 entreprises ; `financial_clean`
  met 0 dans `dette_finale`, gardé en sensibilité). Réglable dans `config.POLITIQUE_DETTE_A3`.
- `revenus_interets` absent n'est pas un 0 : R3 reste non calculable (sensibilité « absent = 0 » publiée à part).
