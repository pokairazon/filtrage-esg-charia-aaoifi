# Données réelles (scénario B)

## Reçu de Mohamed Choukri le 20/12/2026
| Dossier | Contenu | Statut |
|---|---|---|
| `A3_financier/` | `financial_clean.parquet/.csv` (355 entreprises retenues), `financial_data.parquet/.csv` (396, avant nettoyage), `exclusions.csv` (41 hors périmètre et leur motif), `couverture.txt`, `dictionnaire_variables.csv`, `dette_audit.csv`, `diag_*.txt`, `verif_devises.txt`, `conflits.csv` (vide), `valeurs_brutes.csv` | **réel**, utilisé par `run_pipeline.py reel-financier` |
| `A2_textes_controle/` | `controle_chunks.csv` (200 passages tirés au hasard), `stats_chunks.txt`, `stats_textes.csv`, `exclusions_A2.csv`, `run_info.json` (396 entreprises, 29 396 passages, tokenizer E5, 200 tokens, chevauchement 40) | **réel**, sert au contrôle de format seulement |
| `A2_textes/companies.parquet` | textes A2 complets : 396 entreprises, 29 396 passages (`cik, ticker, coLe script A4.2 de A (`a4_2_ratios.py`) est dans `contributions/membre_A_reference/` (l'ancienne version v9 y reste
sous `a4_2_ratios_v9.py`).

## Encore attendu
| Fichier | Pourquoi |
|---|---|
| cours de l'étape A4.1 : `cours_2025-12-31.csv` (`ticker_cours, cours_cloture, statut_cours`) | variante principale (capitalisation) |
| `embeddings_e5/chunk_embeddings.npy` + `chunks.csv` | produits **sur le PC** par `python run_pipeline.py reel --encoder` (ou par B, sur les passages de A) |
| `labels.csv` (`cik, label_exclu, categorie`) | après l'annotation des fichiers `outputs/scenario_B_reel/complet/annotation/a_annoter_*.csv` |

## Commandes (terminal PyCharm, à la racine du projet)
```
python run_pipeline.py reel-financier                          # ratios réels sur actifs (déjà calculés)
python run_pipeline.py reel-financier --cours data/reel/cours_2025-12-31.csv   # + capitalisation
python run_pipeline.py reel --encoder                          # 1 fois (30-60 min) : E5 + scores + fusion + échantillon à annoter
python scripts/partie_B_reel.py                                # partie B : clusters, topics, figure UMAP
python run_pipeline.py reel --labels data/reel/labels.csv      # après annotation : seuils appris + métriques
```

               # dès maintenant : ratios sur actifs
python run_pipeline.py reel-financier --cours data/reel/cours_2025-12-31.csv   # + capitalisation
python run_pipeline.py reel --textes data/reel/companies.parquet --financiers data/reel/A3_financier/financial_clean.parquet --embeddings data/reel/embeddings_e5
```

## Règles appliquées au schéma A3
- CIK sur 10 caractères (`0000002098`) convertis en entier (2098) ; une valeur non numérique arrête tout.
- `dette_portant_interet` est la dette mesurée. S'il n'y en a pas : 0 si **aucune ligne de dette au bilan** (décision
  d'équipe de A, 63 entreprises), **indéterminée** si une ligne existe sans valeur (13 entreprises ; `financial_clean`
  met 0 dans `dette_finale`, gardé en sensibilité). Réglable dans `config.POLITIQUE_DETTE_A3`.
- `revenus_interets` absent n'est pas un 0 : R3 reste non calculable (sensibilité « absent = 0 » publiée à part).
