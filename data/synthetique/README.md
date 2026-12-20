# Données du scénario A (synthétique)

| Fichier | Contenu | Origine | Statut |
|---|---|---|---|
| `companies.csv` | 390 entreprises fictives (`cik, name, item1_text`) | corpus du groupe | synthétique |
| `verite_terrain.csv` | secteur, type (neutre, exclue, mixte, jeux vidéo), catégories exclues, `exclue_vraie` | corpus du groupe | vérité synthétique |
| `ratios_groupe.csv` | ratios sur actifs + `F_vrai` | corpus du groupe | synthétique |
| `requetes_exclusion.csv` | 60 requêtes (5 catégories × 6 × EN/FR) | Ranya Chebani | — |
| `embeddings_e5/` | `chunk_embeddings.npy` (801×768) + `chunks.csv`, `embeddings.npy` (390×768) + `ids.csv` (trié par CIK), `query_embeddings.npz` (5×6×768, EN), `scores_similarite.csv` | Ranya Chebani, `multilingual-e5-base` | vrais calculs sur textes synthétiques |
| `annotations/` | `annote_A|B|C.csv`, `labels.csv` (80, vote majoritaire), `echantillon_commun.csv` (15) | annotation manuelle | vraies annotations |
| `financiers_complets_SIMULES.csv` | dette, trésorerie, intérêts, revenus interdits, CA, actions, cours, actifs, capitalisation | `synthetic.generer_financiers` (graine 42) | **SIMULÉ** (vérité financière) |
| `financiers_observes_SIMULES.csv` | même chose avec des trous réalistes (`flags_simules`) | `synthetic.observer` | **SIMULÉ** |
| `format_reel/` | le même corpus réécrit au format des livrables de A | `synthetic.exporter_format_reel` | **SIMULÉ**, sert à tester le scénario B |

Régénérer les fichiers simulés : `python run_pipeline.py preparer-synthetique`.

Les sorties d'Abdellah Karrouchi (clusters, topics, classifieurs...) sont dans `data/membre_B/`.
