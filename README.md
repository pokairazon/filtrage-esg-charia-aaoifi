# Filtrage sémantique et conformité charia (AAOIFI n°21) : projet intégré

**Dashboard en ligne : https://blank-app-hw77z3z9ff.streamlit.app/** (code : https://github.com/pokairazon/blank-app).
Il montre les décisions pour les 396 vraies entreprises, avec le passage du rapport et les ratios qui les expliquent.
S'il est endormi, cliquer sur « Yes, get this app back up! ».

> Chaque section du notebook indique son auteur (Mohamed Choukri, Abdellah Karrouchi, Ranya Chebani ou intégration). Le tableau « Qui a fait quoi »
> est en tête du notebook et dans `docs/METHODOLOGIE.md`, section 0.
>
> **Équipe** : A = Mohamed Choukri (données et finance), B = Abdellah Karrouchi (embeddings et non supervisé), C = Ranya Chebani (filtrage et validation). Les lettres A, B, C qui restent dans le texte et les noms de dossiers (`membre_B/`, `partie_B/`) désignent ces trois personnes ; les étapes A1 à A4 sont celles de Mohamed Choukri.

Projet de Machine Learning « Filtrage des entreprises selon leurs activités et leur conformité financière
à la charia ». Ce dossier **intègre** les travaux des trois membres dans une seule pipeline :

- **Mohamed Choukri** (données et finance) : Item 1 des 10-K, données FSDS, ratios AAOIFI -> `companies`, `ratios`.
- **Abdellah Karrouchi** (embeddings et non supervisé) : 3 encodeurs comparés (E5 retenu), UMAP, HDBSCAN, baseline PCA + K-means,
  BERTopic, cohérence, embeddings gaussiens, corpus synthétique interne, classifieur léger (CV imbriquée) et interprétabilité.
  Son code est intégré **sans modification** dans `src/partie_B/`, ses sorties dans `data/membre_B/`.
- **Ranya Chebani** (filtrage, validation, intégration) : requêtes, similarités, seuils, annotation, kappas, fusion.

> **Ce qui est réel et ce qui est simulé.** Les résultats sur **données réelles** (10-K 2025, SEC) sont : la validation
> des textes A2 et des finances A3, et les ratios AAOIFI sur la base actifs pour 355 entreprises, vérifiés contre le
> code de A (section 10.2 du notebook, `outputs/scenario_B_reel/financier/`) ; et, depuis le 24/12/2026, l'encodage E5
> des 29 396 passages, les groupes d'activité, les scores sémantiques et la fusion (voir « Résultats réels » plus bas).
> Le seuil sémantique réel est **provisoire** (transféré du corpus synthétique) : aucune précision, aucun rappel ni F1
> n'est mesuré sur le réel tant que les 80 entreprises ne sont pas annotées.
> Tous les autres résultats chiffrés portent sur le **corpus synthétique** du groupe (scénario A) : embeddings,
> clusters et annotations y sont de vrais calculs sur des textes fictifs, et les variables financières brutes sont
> **simulées**.

## Contenu

| Livrable demandé | Où |
|---|---|
| 1. Notebook principal exécutable | `notebooks/projet_principal.ipynb` (déjà exécuté, sorties incluses) |
| 2. Dossier de données synthétiques | `data/synthetique/` (voir son README) |
| 3. Module pour les données réelles | `src/esg_charia/pipeline.py` + `run_pipeline.py reel` ; `data/reel/README.md` |
| 4. Calcul et validation des ratios AAOIFI | `src/esg_charia/aaoifi.py` (formules, variantes, NA, indicateur, tests) |
| 5. Tableaux de résultats | `outputs/scenario_A_synthetique/*.csv` (simulés), `outputs/scenario_B_reel/{financier,partie_B,complet}/` (réels) |
| 6. Graphiques d'évaluation | `outputs/scenario_A_synthetique/figures/*.png` |
| 7. Interprétation | notebook (lectures après chaque étape, section 11) et `docs/METHODOLOGIE.md` |
| 8. Documentation des étapes et des choix | `docs/METHODOLOGIE.md` |

```
esg_charia_integre/
├── run_pipeline.py              # ligne de commande : preparer-synthetique | synthetique | reel-financier | reel
├── scripts/partie_B_reel.py     # partie B (clusters, topics, classifieurs) sur les données réelles
├── requirements.txt
├── src/esg_charia/
│   ├── config.py                # catégories, variantes AAOIFI, seuils, graines (tous les choix)
│   ├── io_validation.py         # chargement + contrôles d'interface (CIK, colonnes, alignement)
│   ├── synthetic.py             # scénario A : finances simulées, annotateurs simulés, export au format A
│   ├── semantic.py              # requêtes, cosinus, normalisation, seuils, CV, classifieur léger
│   ├── aaoifi.py                # ratios R1 R2 R3, variantes, données manquantes, ICQ, tests de formules
│   ├── fusion.py                # règle de décision, situations S1..S8
│   ├── evaluation.py            # métriques, AUC, bootstrap, Cohen, Fleiss, analyse d'erreurs
│   ├── plots.py                 # figures
│   └── pipeline.py              # chaîne complète du scénario B
├── src/partie_B/                # code d'Abdellah Karrouchi, copié tel quel (embed, cluster, classify, synth, plots)
├── notebooks/projet_principal.ipynb   (+ _construire_notebook.py qui le régénère)
├── data/synthetique/            # corpus du groupe, embeddings E5 (C), annotations, finances simulées
├── data/membre_B/               # toutes les sorties de B (TF-IDF, gaussiens, corpus interne) + tableaux E5 de son rapport
├── data/reel/                   # données réelles de A : A1 (provisoire), A2 textes, A3 finances
├── outputs/                     # tableaux et figures produits
├── docs/METHODOLOGIE.md
├── tests/test_pipeline.py
└── contributions/               # travaux d'origine conservés (C) et références (A, B)
```

## Résultats réels (24/12/2026)

396 rapports 10-K, exercice 2025, capitalisation au 31/12/2025, seuil sémantique provisoire (z ≥ 1,257).

| Décision | Entreprises | Détail |
|---|---|---|
| Conforme | 34 | aucune activité exclue et ratios conformes |
| Exclue | 238 | 109 par les ratios seuls, 68 par les deux filtres, 46 par l'activité (ratios incomplets), 15 par l'activité seule |
| À vérifier | 124 | aucune activité exclue, données financières incomplètes |

- **Groupes d'activité** (`outputs/scenario_B_reel/partie_B/`) : 25 groupes avec UMAP + HDBSCAN, 7,6 % d'entreprises hors
  groupe, cohérence c_v de 0,62 (0,23 au hasard). Selon les réglages, on obtient de 6 à 29 groupes.
- **Scores et décisions** (`outputs/scenario_B_reel/complet/`) : `resultats_finaux.csv`, une ligne par entreprise.
- **Limites connues** : fausses alertes (Microsoft, à cause du mot « gaming ») et oublis (7 banques sur 21 non repérées
  par leur texte).

## Installation et lancement dans PyCharm

1. **File > Open** : choisir le dossier `esg_charia_integre` dézippé.
2. **Settings > Project > Python Interpreter > Add Interpreter > Virtualenv** (Python 3.10 à 3.13), ou réutiliser
   le `.venv` du projet `esg_partie_B` (il contient déjà les paquets).
3. Onglet **Terminal** de PyCharm (en bas), à la racine du projet :
   ```
   pip install -r requirements.txt
   python tests/test_pipeline.py          # 9 tests, une minute environ
   ```
4. Ouvrir `notebooks/projet_principal.ipynb` dans PyCharm et cliquer sur **Run All** (environ 1 minute,
   rien n'est téléchargé : les embeddings E5 sont déjà fournis).
5. Version « ligne de commande » du scénario A (même code que le scénario B) :
   `python run_pipeline.py synthetique`

## Données réelles (scénario B)

Tout ce que A a livré est dans `data/reel/` : textes A2 (`A2_textes/companies.parquet`, 396 entreprises,
29 396 passages), finances A3 (`A3_financier/`, 355 entreprises), ratios A4 avec les cours au 31/12/2025
(`A4_ratios/ratios.parquet`, mêmes 355 entreprises), métadonnées A1. Détail : `data/reel/README.md`.

1. **Déjà calculé ici** : `python run_pipeline.py reel-financier` donne les ratios AAOIFI réels
   (`outputs/scenario_B_reel/financier/`). Variante principale (capitalisation) : 49 conformes, 177 non conformes,
   129 indéterminées ; base actifs en sensibilité : 42 / 174 / 139. Nos tests sont identiques à ceux de A (0 écart
   avec sa dette ; 12 écarts R1 dus à la règle des 13 dettes « ligne sans valeur »).
2. **Déjà calculé le 24/12/2026** ; à relancer seulement pour recréer les vecteurs (calculs lourds, il faut `pip install sentence-transformers umap-learn gensim`) :
   ```
   python run_pipeline.py reel --encoder      # encode les passages de A avec E5 (30-60 min), scores, fusion, échantillon à annoter
   python scripts/partie_B_reel.py            # partie B : UMAP + HDBSCAN, K-means, c-TF-IDF, figure
   ```
   Les vecteurs des passages (environ 90 Mo) ne sont pas dans le dépôt. Ils sont sauvegardés dans `data/reel/embeddings_e5/` : les lancements suivants ne ré-encodent rien.
3. **Annoter** `outputs/scenario_B_reel/complet/annotation/a_annoter_A|B|C.csv` (un fichier par annotateur, 15
   entreprises communes), consolider en `data/reel/labels.csv` (`cik, label_exclu, categorie`), puis :
   ```
   python run_pipeline.py reel --labels data/reel/labels.csv
   python scripts/partie_B_reel.py --labels data/reel/labels.csv
   ```
   Les seuils sont alors appris sur ces annotations et les métriques calculées. Relancer ensuite le notebook :
   la section 10.4 affiche automatiquement les résultats réels.
4. **Cours livrés (24/12/2026)** : `data/reel/A4_ratios/ratios.parquet` contient la capitalisation au 31/12/2025.
   C'est la source financière par défaut : la décision se fait sur la variante principale (capitalisation),
   sans option à ajouter. `--financiers data/reel/A3_financier/financial_clean.parquet` revient à l'ancienne base.
