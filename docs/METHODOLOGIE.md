# Méthodologie et choix du projet intégré

Ce document explique chaque étape, le choix fait et sa justification. Les chiffres cités viennent du
**scénario A (corpus synthétique)** ; ils sont produits par `notebooks/projet_principal.ipynb` et
enregistrés dans `outputs/scenario_A_synthetique/`. Les résultats sur les données SEC
réelles sont décrits en section 9 et dans le README (« Résultats réels »).

---

## 0. Qui a fait quoi, et comment les travaux s'assemblent

> **Équipe** : A = Mohamed Choukri (données et finance), B = Abdellah Karrouchi (embeddings et non supervisé), C = Ranya Chebani (filtrage et validation). Les lettres A, B, C qui restent dans le texte et les noms de dossiers (`membre_B/`, `partie_B/`) désignent ces trois personnes ; les étapes A1 à A4 sont celles de Mohamed Choukri.

| Membre | Ce qu'il a fait | Livrables utilisés ici | Où dans le projet intégré |
|---|---|---|---|
| **Mohamed Choukri (A) : données et finance** | collecte SEC EDGAR (10-K 2025), Item 1, nettoyage et découpage (A1, A2), FSDS (A3), ratios AAOIFI avec règles de données manquantes (A4) | `companies`, `ratios` (à livrer en CSV), `a4_2_ratios.py`, fichier A1 provisoire | `aaoifi.py` reprend ses règles ; section 7 et 10 du notebook ; `contributions/membre_A_reference/` |
| **Abdellah Karrouchi (B) : embeddings et non supervisé** | 3 encodeurs gelés comparés (TF-IDF+SVD, E5, MiniLM ; E5 retenu), UMAP + HDBSCAN, baseline PCA + K-means, grille d'hyperparamètres, c-TF-IDF et clusters nommés, BERTopic, cohérence c_v / NPMI contre topics aléatoires, validation sur embeddings gaussiens, corpus synthétique interne (`synth.py`), classifieur léger (dummy, LR TF-IDF, LR et SVM sur embeddings, CV imbriquée), interprétabilité (coefficients TF-IDF, chunks explicatifs), rapport (sections 1.4, 2, 4.3) | tout `esg_partie_B/` | code **non modifié** dans `src/partie_B/`, sorties dans `data/membre_B/`, tableaux E5 de son rapport dans `data/membre_B/resultats_e5_rapport_B/` ; section 3, 6.2 à 6.4 et second avis en 8 du notebook |
| **Ranya Chebani (C) : filtrage et validation** | requêtes, encodage E5 des chunks et requêtes, similarité cosinus, z-score, échantillon d'annotation, annotation (A, B, C), kappas | zip « projet amrani » | `semantic.py` reprend ses calculs ; sections 4, 5, 6.1 |
| **Intégration** | contrôles d'interface, finances simulées, module AAOIFI (variantes, indicateur), fusion, évaluation, scénario B | — | `src/esg_charia/`, sections 1, 2, 7 à 11 |

Le **contrat d'interface** : la clé commune est le **CIK** (entier). Un passage est identifié par
`(cik, section, chunk_id)`. La ligne *i* d'un fichier `.npy` correspond à la ligne *i* du CSV qui
l'accompagne (`ids.csv` ou `chunks.csv`), et à rien d'autre.

### Ce que le travail de C avait laissé de côté du travail de B (corrigé dans cette version)
- **Les embeddings de B** : le contrat de B prévoyait que le score « max sur les chunks » utilise ses
  `chunk_embeddings.npy` + `chunks.csv` (E5, environ 200 mots, chevauchement 40). C a ré-encodé le corpus avec
  son propre découpage (450 tokens, chevauchement 50). Les fichiers E5 de B n'étant pas dans le dossier partagé,
  les scores utilisent encore ceux de C ; la pipeline accepte ceux de B sans modification dès qu'ils sont versés.
- **La comparaison des encodeurs** (E5 retenu sur l'ARI), la **baseline PCA + K-means**, la **grille HDBSCAN**,
  la **cohérence comparée à des topics aléatoires**, **BERTopic**, l'**expérience gaussienne** et le **corpus
  synthétique interne** : absents du travail de C (qui avait relancé son propre UMAP + HDBSCAN), désormais en section 3.
- **Le classifieur léger** : C avait réécrit une régression logistique et une SVM, sans dummy, sans baseline TF-IDF et
  sans CV imbriquée. Le « zoo » de B (`classify.py`) est maintenant utilisé tel quel, entraîné sur les 80 annotations
  humaines, avec son analyse d'erreurs par type et son interprétabilité.
- **Le classifieur dans la décision** : B l'avait sauvegardé (`classifier_logreg_emb.joblib`) pour qu'il serve ;
  il est maintenant le **second avis** de la fusion (relecture quand C et B divergent).

### Interfaces vérifiées (section 1 du notebook)
- 390 CIK identiques dans les 7 fichiers du corpus de groupe, sans doublon ni manquant.
- **Piège détecté et neutralisé** : `companies.csv` et `clusters.csv` (B) suivent l'ordre d'origine,
  `ids.csv` (C) est trié. Tout est fusionné par CIK. (Un alignement par position avait donné une AUC
  de 0,46 dans la première version du notebook de C.)
- `embeddings.npy` de C = moyenne normée de ses `chunk_embeddings.npy` (écart 0) : les deux niveaux sont cohérents.
- Les scores recalculés reproduisent `scores_similarite.csv` de C à 4·10⁻⁷ près.
- **Types de CIK** : A lit les CIK en texte (`dtype=str`), C en entier. `io_validation.normaliser_cik`
  convertit tout en entier et refuse une valeur non numérique (on ne devine jamais un identifiant).
- Les embeddings du dossier partagé de B sont ceux de l'encodeur **TF-IDF+SVD** (dimension ≠ 768) :
  ils ne peuvent pas être comparés aux requêtes E5. La pipeline le détecte (contrôle de dimension).
  Les scores utilisent donc les embeddings **E5** calculés par C. Les fichiers E5 de B (sur son PC)
  se déposent dans `data/membre_B/donnees_groupe/e5/` au même format (liste en section 9).

---

## 1. Les deux scénarios

**Scénario A, synthétique.** On réutilise le corpus du groupe (390 entreprises fictives, 13 secteurs,
150 exclues principales, 20 mixtes marginales, 20 mixtes significatives, 24 éditeurs de jeux vidéo
comme confondant lexical, 176 neutres) avec ses embeddings E5, ses clusters et ses 80 annotations
humaines. On y ajoute des **variables financières brutes simulées** (`src/esg_charia/synthetic.py`) :
le fichier `ratios.csv` du groupe ne donnait que des ratios sur actifs, insuffisants pour tester la
formule AAOIFI (capitalisation) et les données manquantes. Les variables sont construites pour
redonner exactement les ratios du groupe (contrôle : accord de 100 % avec `F_vrai`), puis on retire
des valeurs comme dans les vraies données de A (cours, dette, intérêts, CA manquants ;
`impure_income_est` toujours vide).

**Scénario B, réel.** `src/esg_charia/pipeline.py` (appelé par `run_pipeline.py reel`) lit les CSV de A
et les embeddings de B, valide tout, calcule les scores et les ratios, fusionne. Sans annotations, il
crée l'échantillon à annoter et utilise des seuils **provisoires** (marqués comme tels), sans calculer
de métriques. Le code a été testé de bout en bout sur le corpus synthétique réécrit au format de A
(`data/synthetique/format_reel/`) : mêmes décisions que le notebook pas à pas (accord 100 %).
Le fichier réel provisoire de A (`A1_item1_entreprises_PROVISOIRE.csv`, 400 entreprises) est lu sans erreur.

---

## 2. Embeddings et approche non supervisée (Abdellah Karrouchi)

Réutilisés sans relance (fichiers TF-IDF présents ; résultats E5 et MiniLM recopiés du rapport de B, exécutions du 17 et 19 déc. sur son PC).

| Résultat de B | Valeur | Source |
|---|---|---|
| Encodeurs comparés | TF-IDF+SVD (100 dim), E5 (768), MiniLM (384) ; modèles gelés | rapport B, tableau B1 |
| ARI UMAP + HDBSCAN / PCA + K-means | E5 0,972 / 0,966 ; MiniLM 0,954 / 0,977 ; TF-IDF 0,964 / 0,977 | tableau B2 |
| Encodeur retenu | **E5** (meilleur ARI HDBSCAN, 13 clusters, 0 % de bruit, stable sur la grille : 0,966 à 0,972) | tableau B2, texte 2.1 |
| Clusters E5 nommés | 13 clusters, pureté 94 à 100 % ; intrus des clusters exclus = mixtes significatives ; jeux vidéo séparés des jeux de hasard | tableau B3 |
| Cohérence c_v | c-TF-IDF 0,948 (E5), BERTopic 0,778 (E5), topics aléatoires ≈ 0,43 | tableau B4 |
| Embeddings gaussiens | HDBSCAN s'effondre entre r = 4 et r = 6 (ARI 0,98 -> 0,13) ; la baseline résiste mieux ; avec 30 % de mixtes, 23 % partent en bruit | `gauss_ari_vs_noise.csv`, `gauss_mixed.csv` |
| Corpus synthétique interne | 13 secteurs, mixtes à 35 % et 7 % du texte ; ARI 0,967 (TF-IDF) | `synthetic/comparaison_encodeurs.csv` |

Lecture de B reprise telle quelle : sur ce corpus très typé, la baseline PCA + K-means fait jeu égal avec UMAP + HDBSCAN ; l'intérêt de HDBSCAN (k libre, bruit) se jugera sur les vrais 10-K.

**Un cluster n'est pas un label.** Les clusters suivent l'activité *principale* : les mixtes tombent
dans le cluster de leur activité dominante. Ils servent à décrire le corpus et à expliquer les erreurs
(colonne `cluster_B` des tableaux d'erreurs), jamais de référence d'évaluation.

## 3. Filtre sémantique (faible supervision)

| Choix | Décision | Justification |
|---|---|---|
| Requêtes | 5 catégories × 6 phrases anglaises (produit, revenus, clients, réglementation) | une phrase ressemble plus à un passage de 10-K qu'un mot-clé ; plusieurs formulations stabilisent le score |
| Encodeur | `multilingual-e5-base`, préfixes `query:` / `passage:` | même espace pour requêtes et passages ; comparé par B à MiniLM et TF-IDF |
| Similarité | cosinus (vecteurs normés -> produit scalaire) | standard pour E5 |
| Agrégation | moyenne sur les requêtes, **maximum sur les chunks** | « existe-t-il un passage qui décrit l'activité ? » ; mesuré : AUC mixtes significatives vs marginales 0,912 (max) contre 0,892 (moyenne) |
| Normalisation | **z-score par catégorie** sur tout le corpus, sans label | lignes de base différentes (armement 0,777, tabac 0,796) ; AUC 0,986 (brut) -> 0,991 (z) ; aucune fuite |
| Score global | z_max = max des 5 z | une seule catégorie suffit à exclure |
| Seuil | **un seuil global sur z_max**, F1 maximal sur les 80 annotations, le plus bas en cas d'égalité | choisi sur la CV seule : égalité avec 5 seuils par catégorie (F1 0,947 contre 0,944), donc règle la plus simple (certaines catégories n'ont que 7 positifs annotés) ; seuil bas = priorité au rappel |

---

## 4. Annotation, accord, évaluation

- **Annotation réelle** : 80 entreprises stratifiées par score (32 hautes / 24 moyennes / 24 basses), 15 communes
  aux trois annotateurs, vote majoritaire (`labels.csv` est reproduit exactement).
- **Accord** : Cohen (chaque paire) et Fleiss = 1,0 sur les 15 communes. Limite : ces 15 cas sont faciles
  (10 exclues principales, 4 neutres, 1 jeu vidéo). Une **simulation** avec 7 cas difficiles sur 15 donne
  un Fleiss moyen de 0,55 (de 0,22 à 0,79 selon la graine) : l'accord dépend surtout de la composition de l'échantillon commun.
  Seules 2 remarques justificatives sur 110 lignes ont été remplies : à compléter.
- **Humains contre vérité** : 3 faux positifs humains (2 mixtes marginales, 1 logiciel), accord 96 %.
- **Validation sans fuite** : CV stratifiée 5 plis × 10 répétitions ; les seuils et l'hyperparamètre C sont
  appris **dans** les plis d'apprentissage (CV imbriquée pour le classifieur).
- **Hors échantillon (synthétique uniquement)** : apprentissage sur 80, test sur 310 contre la vérité.
- Métriques : matrice de confusion, accuracy, précision, rappel, F1, AUC (avec un score continu :
  marge au seuil, probabilité, ou plus petite marge des deux filtres pour la fusion), IC bootstrap du F1.

| Méthode (auteur) | F1 CV 5×10 (80 annotées) | F1 hors échantillon (310) | Rappel hors échantillon |
|---|---|---|---|
| seuils par catégorie (C) | 0,944 ± 0,046 | 0,900 | 0,878 |
| **seuil global z_max (C, retenu)** | 0,947 ± 0,047 | 0,908 | 0,967 |
| LogReg sur 5 z-scores (C) | 0,713 ± 0,087 | 0,619 | 0,634 |
| dummy (B) | 0,644 ± 0,050 | 0,522 | 0,667 |
| LR TF-IDF (B) | 0,940 ± 0,042 | 0,955 | 0,951 |
| LR sur embedding E5 (B) | 0,941 ± 0,041 | 0,953 | 0,984 |
| SVM RBF sur embedding E5 (B) | 0,952 ± 0,042 | 0,975 | 0,967 |

Les modèles de B sont exécutés avec son code (`src/partie_B/classify.py`, CV imbriquée) mais entraînés sur les
80 annotations **humaines** (B avait utilisé 100 annotations simulées : F1 hors échantillon 0,979 pour la LR et
0,983 pour la SVM sur E5, tableau B6 de son rapport).

Lecture : en CV, toutes les méthodes sauf la LR sur z-scores sont à égalité (écarts < écarts-types). La règle
retenue est la plus simple et la plus explicable (seuil global, choisi **avant** le test). Hors échantillon, les
classifieurs de B font mieux ; on ne change pas de règle après coup (ce serait choisir sur le test), mais ils doivent
être recomparés en CV sur les annotations réelles, et le classifieur de B sert de **second avis**. Les erreurs des
deux approches sont complémentaires : le score de C signale 57 % des jeux vidéo (confondant « gaming »), les
classifieurs de B 0 à 5 % ; les classifieurs de B ratent davantage de mixtes significatives (dilution de
l'embedding moyen, comme B l'avait écrit).

---

## 5. Filtre quantitatif AAOIFI n°21

### 5.1 Formules (variante principale)
- R1 = dette portant intérêt / capitalisation boursière < 30 %
- R2 = (trésorerie + placements portant intérêt) / capitalisation boursière < 30 %
- R3 = (revenus d'intérêts + revenus d'activités interdites) / chiffre d'affaires < 5 %
- capitalisation = actions × cours de clôture au 31/12/2025 (convention de Mohamed Choukri)

### 5.2 Versions et interprétations de la norme (toutes calculées, une seule principale)

| Variante (code) | Dénominateur | R1 / R2 / R3 | Rôle |
|---|---|---|---|
| `AAOIFI_SS21` | capitalisation | 30 % / 30 % / 5 % | **principale** (texte de la norme) |
| `AAOIFI_actifs` | total des actifs | 30 % / 30 % / 5 % | sensibilité : décision d'équipe de Mohamed Choukri (base comptable 100 % SEC) |
| `MSCI_FTSE_actifs` | total des actifs | 33,33 % / 33,33 % / 5 % | sensibilité : interprétation d'indices |
| `DJIM_SP_cap` | capitalisation | 33 % / non appliqué / 5 % | sensibilité : méthodologies DJIM et S&P depuis 2023 (qui lissent la capitalisation sur 24 ou 36 mois) |

Points documentés :
- **Inégalité** : le code suit la convention stricte de Mohamed Choukri (`<`). Certains textes disent « ne doit pas
  dépasser » (`≤`). Le paramètre `inegalite` permet de basculer ; l'effet ne concerne que les valeurs exactement au seuil.
- **Moyenne de la capitalisation** : la norme ne fixe pas de période dans les sources consultées ; les indices
  lissent sur 24 ou 36 mois. Ici, une seule date (limite : sensibilité au cours du jour).
- **Revenus non permis** : seuls les intérêts sont publiés (XBRL). Les revenus d'activités interdites
  (`impure_income_est`) restent vides : R3 est une **borne basse**, signalée par `r3_borne_basse`.
  La fusion avec le filtre sémantique couvre cette lacune.
- Effet du dénominateur : **30,8 %** des verdicts changent entre capitalisation et actifs dans le scénario A (simulé),
  **111 sur 355 (31 %)** sur les données réelles (section 9.2).

### 5.3 Données manquantes
Un ratio n'est calculé que si le numérateur existe et que le dénominateur est > 0. Un critère non calculable
vaut `<NA>`. Statut : `non_conforme` si un critère calculable échoue, `conforme` si tous passent,
`indetermine` sinon. **Un manquant n'est jamais conforme.** Vérifié sur 8 cas construits à la main
(`aaoifi.verifier_formules`) et, grâce à la vérité simulée, sur le scénario A : 0 indéterminée comptée
conforme ; les 7 « conformes à tort » viennent tous de R3 en borne basse.

### 5.4 Indicateur de conformité quantitative (par entreprise)
- `ICQ` = part des critères vérifiés (NA = non vérifié) ; ICQ = 1 ⇔ conforme.
- `completude` = part des critères calculables.
- `marge_min` = min sur les critères de (seuil − R) / seuil ; négatif si un critère échoue (sert au classement et à l'AUC).
- `critere_limitant`, `motif` : explication lisible. Tableau complet : `07_aaoifi_tableau_detaille_SIMULE.csv`.

### 5.5 Sources consultées
- AAOIFI, *Shari'ah Standard No. 21 : Financial Papers (Shares and Bonds)*, page officielle (texte intégral réservé aux membres) : https://cis.aaoifi.com/ar/?p=1714
- Tableau comparatif des filtres (AAOIFI 30 % / 30 % / 5 % sur capitalisation ; DJIM 33 % sur capitalisation moyenne 24 mois ;
  S&P 33 % sur 36 mois ; MSCI et FTSE 33,33 % sur actifs) : arXiv 2512.22858, *Beyond Binary Screens* : https://arxiv.org/html/2512.22858v2
- Rappel du dénominateur « valeur de marché » de la norme n°21 : https://www.halalterminal.com/learn/market-value-basis
- À relire avant le rendu (documents officiels des indices, non relus ici) : méthodologie S&P Shariah Indices,
  guide de filtrage FTSE IdealRatings.

> Le texte intégral de la norme n'étant pas accessible librement, les seuils sont ceux rapportés de façon
> concordante par ces sources. Si l'équipe obtient le texte officiel, il faut vérifier le numéro de clause,
> l'inégalité et la définition exacte des dépôts portant intérêt.

---

## 6. Fusion

Règle stricte : **CONFORME ⇔ aucune activité exclue détectée ET ratios conformes.** Un filtre qui exclut
suffit ; un filtre qui ne conclut pas donne « À VÉRIFIER ». Situations S1 à S8 : voir `src/esg_charia/fusion.py`.
Option `zone_grise` : renvoyer en relecture les entreprises dont le score est juste sous le seuil.

Résultats (scénario A, simulé) : 115 conformes, 256 exclues (86 par le seul filtre sémantique, 69 par le
seul filtre financier, 79 par les deux, 22 par l'activité avec ratios incomplets), 19 à vérifier.

| Règle | Précision | Rappel | F1 |
|---|---|---|---|
| filtre financier seul | 0,592 | 0,862 | 0,702 |
| filtre sémantique seul | 0,616 | 0,906 | 0,733 |
| **fusion stricte (retenue)** | **0,957** | 0,797 | **0,870** |
| fusion lâche (Q ou F) | 0,464 | 0,971 | 0,628 |

Kappa Q / F = 0,11 : les filtres mesurent des choses différentes, d'où l'intérêt de les combiner.

**Second avis du classifieur de B** : quand le filtre de C et la LR sur E5 de B divergent (37 entreprises), la
décision passe en relecture humaine. Ces 37 entreprises contiennent 15 des 33 erreurs de la fusion stricte.

Lors de l'évaluation, « À VÉRIFIER » compte comme non conforme (prudence). Sur données réelles,
l'annotation porte sur l'activité : elle valide Q, pas F ; F se contrôle par recalcul manuel de
quelques ratios et par comparaison avec un indice charia publié.

---

## 7. Analyse d'erreurs (résumé)
- Faux positifs du filtre sémantique : éditeurs de **jeux vidéo** (vocabulaire « gaming ») et quelques
  neutres proches d'une requête (distribution -> « alcool », immobilier -> « finance »).
- Faux négatifs : **mixtes significatives à activité de crédit** (restaurants qui accordent des prêts),
  où la phrase exclue est noyée et éloignée des requêtes bancaires -> enrichir les requêtes « finance à intérêt ».
- Erreurs de la fusion : 15 « À VÉRIFIER » (données incomplètes), 13 faux signalements sémantiques,
  4 conformes à tort à cause de R3 en borne basse, 1 activité exclue non détectée.

## 9. Données réelles de Mohamed Choukri reçues (A1 à A3, 20/12/2026)

**Reçu** : `financial_clean` (355 entreprises), `financial_data` (396), exclusions (41), diagnostics de dette,
couverture, et un échantillon de contrôle des textes A2 (200 passages). **Pas reçu** : les textes complets
(`companies.parquet`), les cours (A4.1), `ratios.parquet` (A4.2, non nécessaire : la pipeline recalcule).

**Adaptation du chargeur** (`io_validation.preparer_financiers_A3`) : renommage des colonnes françaises de A3,
CIK à 10 caractères convertis en entier, règle de dette par `statut_dette` (`config.POLITIQUE_DETTE_A3`).
Écart assumé avec `financial_clean` : pour les 13 entreprises dont la ligne de dette existe sans valeur, A met 0
(`dette_finale`) ; on laisse la dette indéterminée (décision du 19/12, et règle « un manquant n'est jamais conforme »).
L'effet est publié en sensibilité (2 verdicts changent).

**Résultats réels (partiels)**, `outputs/scenario_B_reel/financier/` :

| Variante | Conformes | Non conformes | Indéterminées | Calculable |
|---|---|---|---|---|
| AAOIFI, capitalisation (principale) | — | 25 (échec R3 certain) | 330 | **non : cours manquants** |
| AAOIFI, total des actifs | 42 | 174 | 139 | oui |
| MSCI / FTSE, actifs 33,33 % | 47 | 158 | 150 | oui |

Par critère (base actifs 30 %) : R1 passe 242, échoue 100, non calculable 13 ; R2 passe 283, échoue 72 ;
R3 passe 87, échoue 25, **non calculable 243** (209 sans tag de revenus d'intérêts, 48 sans chiffre d'affaires).
Les indéterminées viennent surtout de R3 : si l'on supposait « intérêts absents = 0 », 102 passeraient conformes. C'est une
hypothèse à faire valider par A, pas un résultat.

### 9.1 Textes réels A2 et script A4.2 (reçus le 20/12/2026 au soir)

**Textes** (`data/reel/A2_textes/companies.parquet`) : 396 entreprises, 29 396 passages de l'Item 1, découpés
avec le tokenizer de E5 (médiane 180 tokens, chevauchement ≤ 40). Clé `(cik, section, chunk_id)` unique, aucun
texte vide. Les 355 entreprises de A3 sont toutes incluses ; les 41 autres passent dans le filtre sémantique, et
la fusion les classe « À VÉRIFIER » (ou EXCLUE si activité détectée), avec le motif d'exclusion de A.

**Décision d'intégration : A découpe, B encode les passages de A tels quels.** Un seul découpage par texte, et
l'alignement texte ↔ vecteur est contrôlé par la clé `(cik, chunk_id)` (contrôle bloquant si un passage manque).

**Vérification croisée avec `a4_2_ratios.py` de A** (exécuté tel quel, section 10.2 du notebook) : R1 et R2 sur
actifs et R3 sont **identiques à 0 près** sur toutes les entreprises calculées des deux côtés, et le verdict sur
capitalisation est le même (25 non conformes, 330 indéterminées sans cours). Seule différence : les 13 dettes
« ligne sans valeur », que le code de A met à 0 via `dette_finale` alors que son en-tête annonce qu'un manquant
n'est jamais remplacé par 0. On garde la règle écrite (indéterminée), la version de A est en sensibilité.

**Groupe SIC de A1 = contrôle de cohérence, pas un label.** A a sur-échantillonné 81 entreprises de secteurs
sensibles d'après leur code SIC (alcool 22, jeux 22, finance 21, armement 12, tabac 4). Le SIC ignore les
activités secondaires : il sert seulement à vérifier que le score de chaque catégorie est plus élevé sur son
secteur (AUC « proxy », `controle_proxy_SIC.csv`). Précision, rappel et F1 ne sont calculés que sur
l'annotation humaine.

**Calculs lourds sur le PC** (choix de B) : l'encodage E5 des 29 396 passages (30 à 60 min sur CPU) se fait une
fois avec `python run_pipeline.py reel --encoder` ; `scripts/partie_B_reel.py` fait ensuite la partie B
(moyenne normalisée par entreprise avec `embed.aggregate` de B, PCA + K-means, grille UMAP + HDBSCAN choisie
sans vérité : ≥ 4 clusters, ≤ 30 % de bruit, meilleure silhouette ; c-TF-IDF, cohérence, BERTopic en option,
classifieurs de B si `labels.csv` existe). Toute la chaîne a été testée ici sur les vrais textes avec des
vecteurs de substitution ; **aucun de ces chiffres de test n'est livré**.

**Fait le 24/12/2026** : les 29 396 passages ont été encodés avec E5 et toute la chaîne a tourné. Résultats dans
`outputs/scenario_B_reel/partie_B/` (25 groupes, 7,6 % hors groupe, c_v 0,62) et `outputs/scenario_B_reel/complet/`
(34 conformes, 238 exclues, 124 à vérifier). Le seuil reste provisoire jusqu'à l'annotation.

**Échantillon à annoter** : 80 entreprises tirées par niveau de score (25 % hauts, 35 % moyens, 40 % bas), dont
15 communes aux trois annotateurs. Chaque fichier donne le début de l'Item 1 (3 000 caractères, limite des
cellules Excel) et les 3 passages les plus proches d'une requête, **sans la catégorie**, pour ne pas orienter
le jugement.

**Encore à demander à A** : voir 9.2 (les cours sont arrivés le 24/12).

### 9.2 `ratios.parquet` de A4 avec les cours (reçu le 24/12/2026)

**Reçu** : `data/reel/A4_ratios/ratios.parquet`, 355 entreprises (les mêmes que `financial_clean`, valeurs A3
identiques), plus `shares`, `price` (clôture au 31/12/2025), `market_cap`, et les tests de A (`pass_r1/r2/r3`,
`pass_all`). C'est désormais la **source financière par défaut** (`config.REEL_FINANCES`) ; `financial_clean`
reste lisible par `--financiers`.

**Adaptation** (`io_validation.preparer_ratios_A4`) : on ne reprend pas les tests de A, on recalcule. Règle de dette
`config.POLITIQUE_DETTE_A3` appliquée à `debt_status` (13 « lignes sans valeur » : A met 0, on garde indéterminé ;
valeur de A dans `debt_selon_A`). Contrôles ajoutés (non bloquants) : 353/355 cours (FISN, ENHA sans cours) ;
14 cours pris sur l'action ordinaire (`price_ticker`, ex. USB-PS -> USB) ; 9 nombres d'actions hors FSDS
(5 saisis dans le 10-K, 3 Yahoo, 1 moyenne pondérée) ; 3 capitalisations ≠ actions × cours (KUST, XXII, ELVG,
probablement un regroupement d'actions), gardées telles que A les donne et signalées.

**Résultats réels** (`outputs/scenario_B_reel/financier/`) :

| Variante | Conformes | Non conformes | Indéterminées |
|---|---|---|---|
| **AAOIFI SS n°21, capitalisation (principale)** | **49** | **177** | **129** |
| AAOIFI, total des actifs (sensibilité) | 42 | 174 | 139 |
| MSCI / FTSE, actifs 33,33 % | 47 | 158 | 150 |
| DJIM / S&P, capitalisation, dette 33 % | 59 | 126 | 170 |

Par critère (capitalisation) : R1 passe 227, échoue 114, non calculable 14 ; R2 passe 260, échoue 93, non
calculable 2 ; R3 passe 87, échoue 25, non calculable 243. **111 verdicts sur 355 changent** entre capitalisation
et actifs (19 conformes sur capitalisation échouent sur actifs, 12 l'inverse). Sensibilités : dette de A -> 51
conformes ; « intérêts absents = 0 » -> 153 conformes (hypothèse, pas un résultat).

**Contrôle croisé avec les tests de A** (`controle_croise_A4.csv`) : avec la dette de A, `pass_r1`, `pass_r2` et
`pass_r3` sont **identiques pour les 355 entreprises** (0 écart). Avec la règle retenue : 12 écarts, tous sur R1 et
tous des « lignes sans valeur » (la 13ᵉ, ENHA, n'a pas de cours).

**Encore à demander à A** : les revenus d'intérêts absents (209 entreprises, ils bloquent R3) ; la règle des 13 dettes
« ligne sans valeur » ; les 3 capitalisations incohérentes et les 2 cours manquants ; la source des 9 nombres
d'actions hors FSDS (à citer dans la Data Card) ; la relecture des 32 écarts > 25 % et des dettes supérieures aux actifs.

## 9 bis. Fichiers d'Abdellah Karrouchi encore sur son PC

Le dossier partagé `esg_partie_B/outputs/` ne contient que l'encodeur TF-IDF+SVD. À verser dans
`data/membre_B/donnees_groupe/` (même arborescence que `run_real.py`) :
- `comparaison_encodeurs.csv` complet (3 lignes) ;
- `e5/` : `embeddings.npy`, `ids.csv`, `chunk_embeddings.npy`, `chunks.csv`, `clusters.csv`, `clusters_topics.csv`,
  `fig_umap_2d.png`, `hdbscan_grille.csv`, `clustering_comparaison.csv`, `bertopic_topics.csv`, `coherence.csv`,
  `classif_cv_imbriquee.csv`, `classif_hors_echantillon.csv`, `classif_erreurs_par_type.csv`,
  `interpretabilite_mots_tfidf.csv`, `classifier_logreg_emb.joblib`, `echantillon_annote_simule.csv` ;
- `minilm/` : mêmes fichiers ;
- éventuellement `outputs/synthetic/e5/` et `minilm/`.

Avec ces fichiers : scores calculés sur les chunks de B, ablation de la taille des chunks, clusters E5 dans
l'analyse d'erreurs, et tableaux B2 à B8 lus depuis la source au lieu d'être recopiés.

## 10. Limites
Corpus à gabarits (performances optimistes) ; finances brutes simulées ; cours à date unique ; R3 sans
revenus d'activités interdites ; Item 1 seul ; requêtes françaises non encodées ; 15 annotations
communes faciles ; fichiers E5 et MiniLM de B absents du dossier partagé (section 9).
