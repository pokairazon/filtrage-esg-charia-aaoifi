"""Construit notebooks/projet_principal.ipynb (le notebook est ensuite exécuté par nbclient).
Garder ce script permet de régénérer proprement le notebook après une modification."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# =============================================================================================
md(r"""
# Filtrage des entreprises selon leurs activités et leur conformité financière à la charia (AAOIFI n°21)

**Projet intégré** : données et ratios (Mohamed Choukri), embeddings et non supervisé (Abdellah Karrouchi), filtrage, validation et intégration (Ranya Chebani).

### Qui a fait quoi

> **Équipe** : A = Mohamed Choukri (données et finance), B = Abdellah Karrouchi (embeddings et non supervisé), C = Ranya Chebani (filtrage et validation). Les lettres A, B, C qui restent dans le texte et les noms de dossiers (`membre_B/`, `partie_B/`) désignent ces trois personnes ; les étapes A1 à A4 sont celles de Mohamed Choukri.

| Partie | Auteur | Sections du notebook | Code |
|---|---|---|---|
| Collecte SEC EDGAR, Item 1, nettoyage, découpage, données FSDS, ratios AAOIFI (règles NA, R3 borne basse, base actifs) | **Mohamed Choukri** | 7 (règles reprises), 10.1 | `contributions/membre_A_reference/`, archive `projet_lamrani_v9.zip` |
| Embeddings (3 encodeurs, E5 retenu), UMAP, HDBSCAN, baseline PCA + K-means, c-TF-IDF, BERTopic, cohérence, embeddings gaussiens, corpus synthétique interne, classifieur léger (dummy, LR TF-IDF, LR et SVM sur embeddings, CV imbriquée), interprétabilité | **Abdellah Karrouchi** | 3, 6.2 à 6.4, second avis en 8 | `src/partie_B/` (non modifié), `data/membre_B/` |
| Requêtes d'exclusion, embeddings E5 des chunks et des requêtes, similarité cosinus, z-score, seuils, échantillon et annotation, kappas | **Ranya Chebani** | 4, 5, 6.1 | `contributions/membre_C_original/` |
| Intégration : validation des interfaces, finances simulées, module AAOIFI (variantes, indicateur), fusion, évaluation, scénario B | **Intégration** | 1, 2, 7, 8, 9, 10, 11 | `src/esg_charia/` |

Ce notebook suit la démarche du rapport (`Rapport_Filtrage_ESG_Charia.docx`) : données → non supervisé → faible supervision (requêtes et similarité) → validation (annotation, accord, métriques, classifieur) → filtre quantitatif AAOIFI → fusion → analyse d'erreurs → passage aux données réelles. Le calcul est fait par le paquet `src/esg_charia/` ; le notebook enchaîne les étapes, affiche les résultats et explique les choix.

### Comment lire les résultats : d'où vient chaque chiffre

| Élément | Origine | Statut |
|---|---|---|
| Textes « Item 1 » (390 entreprises `Societe_XXXX`) | corpus du groupe | **synthétique** |
| Vérité (`verite_terrain.csv` : secteur, type, exclue_vraie) | corpus du groupe | **synthétique**, connue par construction |
| Embeddings E5 des chunks et des requêtes | calculés par Ranya Chebani avec `multilingual-e5-base` | **vrai modèle**, appliqué au corpus synthétique |
| Clusters, topics, cohérence, expérience gaussienne (fichiers) | Abdellah Karrouchi (`esg_partie_B`, encodeur TF-IDF+SVD) | **vrais calculs** sur corpus synthétique |
| Résultats E5 / MiniLM de B (comparaison d'encodeurs, clusters E5 nommés, classifieurs E5) | rapport de B, exécutions sur son PC | **vrais calculs**, recopiés de son rapport (fichiers sources à verser) |
| Classifieurs de B ré-entraînés sur les 80 annotations humaines | code de B (`src/partie_B/classify.py`) exécuté ici | **vrais calculs** sur corpus synthétique |
| Annotations A, B, C (80 entreprises, 15 communes) | annotation manuelle par les trois membres | **vraies annotations humaines** du corpus synthétique |
| Ratios sur actifs (`ratios_groupe.csv`) | corpus du groupe | **synthétique** |
| Variables financières brutes (dette, CA, capitalisation…) | générées ici (`synthetic.py`), cohérentes avec les ratios du groupe | **SIMULÉES** |
| Données SEC réelles (10-K 2025, FSDS, cours au 31/12/2025) | Mohamed Choukri (A2, A3, A4 livrés) | **réelles** : volet financier calculé (section 10.2), volet sémantique à lancer sur le PC (10.4) |

> Règle suivie partout : aucun résultat n'est présenté comme « réel » s'il vient du corpus synthétique. La section 10 prépare le scénario B (données réelles) et vérifie le format d'un fichier réel provisoire de Mohamed Choukri, sans produire de métriques inventées.
""")

code(r"""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(RACINE / "src"))
from esg_charia import config, io_validation as iov, synthetic, semantic, aaoifi, fusion, evaluation as ev, plots
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 80)

D = config.DATA_SYNTH
OUT = config.OUTPUTS / "scenario_A_synthetique"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NOTE_SIM = "Scénario A : corpus synthétique du groupe. Résultats simulés, pas des données SEC réelles."
print("Racine du projet :", RACINE.name)
""")

# =============================================================================================
md(r"""
## 1. Vérification des interfaces entre les trois membres — *Intégration*

Avant tout calcul, on vérifie que les fichiers des trois membres « se branchent » : mêmes identifiants (CIK), mêmes entreprises, embeddings alignés, dimensions compatibles. C'est l'étape la plus importante de l'intégration : une première version du notebook de Ranya Chebani obtenait une AUC de 0,46 (le hasard) uniquement parce que deux fichiers n'étaient pas dans le même ordre.

**Règle d'or : on aligne toujours PAR CIK, jamais par position.**
""")
code(r"""
R = iov.RapportValidation()
companies, _ = iov.charger_textes(D / "companies.csv", R)
verite = iov.lire_table(D / "verite_terrain.csv"); verite["cik"] = iov.normaliser_cik(verite["cik"])
ratios_g = iov.lire_table(D / "ratios_groupe.csv"); ratios_g["cik"] = iov.normaliser_cik(ratios_g["cik"])

# Embeddings E5 (Ranya Chebani) : chunks + entreprises
E_chunks, chunks = iov.charger_chunk_embeddings(D / "embeddings_e5", R)
Emean = iov.charger_embeddings_entreprises(D / "embeddings_e5", R)
Q_emb = dict(np.load(D / "embeddings_e5" / "query_embeddings.npz"))
R.ajouter("Requêtes E5 : dimension = chunks", all(q.shape[1] == E_chunks.shape[1] for q in Q_emb.values()),
          f"{ {k: q.shape for k, q in Q_emb.items()} }")

# Livrables d'Abdellah Karrouchi (encodeur TF-IDF+SVD : seul disponible dans le dossier partagé)
clusters_B = iov.lire_table(RACINE / "data" / "membre_B" / "donnees_groupe" / "tfidf_svd" / "clusters.csv"); clusters_B["cik"] = iov.normaliser_cik(clusters_B["cik"])

# Annotations humaines (Ranya Chebani et co-annotateurs)
labels = iov.lire_table(D / "annotations" / "labels.csv"); labels["cik"] = iov.normaliser_cik(labels["cik"])
labels = labels.set_index("cik")

ref = pd.Index(companies["cik"])
iov.verifier_couverture(R, ref, {"verite": verite.cik, "ratios du groupe": ratios_g.cik, "chunks E5": chunks.cik.unique(),
                                 "embeddings E5 (ids.csv)": Emean.index, "clusters B": clusters_B.cik}, bloquant=True)
R.ajouter("labels.csv : CIK inclus dans le corpus", labels.index.isin(ref).all(), f"{len(labels)} annotations")
iov.verifier_ordre(R, "companies.csv", companies.cik, "ids.csv (C, trié)", Emean.index)
iov.verifier_ordre(R, "companies.csv", companies.cik, "clusters.csv (B)", clusters_B.cik)
iov.verifier_ordre(R, "clusters.csv (B)", clusters_B.cik, "ids.csv (C)", Emean.index)

# L'embedding moyen de C doit être exactement la moyenne normée de ses chunks (même ordre de CIK)
g = chunks.groupby("cik").indices
Em2 = np.vstack([E_chunks[g[c]].mean(0) for c in Emean.index]); Em2 /= np.linalg.norm(Em2, axis=1, keepdims=True)
R.ajouter("embeddings.npy = moyenne normée des chunk_embeddings (alignement)", np.allclose(Em2, Emean.values, atol=1e-5),
          f"écart max {np.abs(Em2 - Emean.values).max():.1e}")
R.lever_si_erreur()
tab_valid = R.tableau(); tab_valid.to_csv(OUT / "01_validation_interfaces.csv", index=False)
tab_valid
""")
md(r"""
**Lecture.** Toutes les entreprises sont présentes dans tous les fichiers, sans doublon. Les contrôles « Ordre des lignes » sont des **alertes attendues** : `companies.csv` et `clusters.csv` (Abdellah Karrouchi) suivent l'ordre d'origine du corpus, alors que `ids.csv` (Ranya Chebani) est trié par CIK. C'est sans danger parce que tout le code fusionne par CIK, mais cela montre pourquoi une concaténation « par position » donnerait des résultats faux.
""")

# =============================================================================================
md(r"""
## 2. Scénario A : le jeu de données synthétique — *corpus du groupe + finances simulées (intégration)*

### 2.1 Le corpus textuel du groupe (réutilisé)
390 entreprises fictives réparties dans 13 secteurs, avec des **cas difficiles volontaires** : entreprises mixtes (une activité exclue marginale ou significative), et jeux vidéo (confondant lexical de « gaming » avec les jeux de hasard).
""")
code(r"""
v = verite.set_index("cik")
display(pd.crosstab(v.secteur_vrai, v.type_entreprise, margins=True, margins_name="total"))
print("Entreprises réellement exclues (vérité) :", int(v.exclue_vraie.sum()), "/", len(v))
print("Exemple de texte :", companies.item1_text.iloc[0][:400], "...")
""")
md(r"""
### 2.2 Les variables financières simulées

`ratios_groupe.csv` ne contient que des ratios déjà rapportés aux **actifs** (`dette_actifs`, `liquidites_actifs`, `rev_non_conformes`). Pour tester la vraie formule AAOIFI (dénominateur = **capitalisation boursière**) et la gestion des données manquantes, `synthetic.generer_financiers` fabrique des états financiers fictifs **cohérents** avec ces ratios :

- total des actifs : loi log-normale (médiane 2 Md USD) ;
- dette = `dette_actifs` × actifs ; trésorerie et placements = `liquidites_actifs` × actifs ;
- chiffre d'affaires = actifs × rotation de l'actif propre au secteur (banques 0,07, distribution 1,8…) ;
- revenus non permis = `rev_non_conformes` × CA, répartis entre intérêts (100 % pour les banques) et revenus d'activités interdites ;
- capitalisation = actifs × facteur log-normal (médiane 1,5 ; 0,12 pour les banques, 0,8 pour l'immobilier coté).

Puis `synthetic.observer` retire des valeurs **comme dans les vraies données de Mohamed Choukri** : `impure_income_est` toujours vide (non publié dans les états financiers), 5 % de cours absents, 3 % de dettes, 4 % de revenus d'intérêts, 2 % de CA manquants.

**Contrôle de non-régression** : avec le dénominateur « actifs », notre code doit retrouver exactement le verdict `F_vrai` du groupe.
""")
code(r"""
fin_vrai = pd.read_csv(D / "financiers_complets_SIMULES.csv")      # vérité financière (simulée, complète)
fin_obs  = pd.read_csv(D / "financiers_observes_SIMULES.csv")      # ce que l'on « observe » (avec trous)
st_actifs = aaoifi.calculer_ratios(fin_vrai, "AAOIFI_actifs").set_index("cik")
fv = ratios_g.set_index("cik").F_vrai.map({1: "conforme", 0: "non_conforme"})
print("Accord avec F_vrai du groupe (base actifs) :", (st_actifs.statut_financier == fv.loc[st_actifs.index]).mean())
print("Écart max |R1 recalculé - dette_actifs| :", float((st_actifs.r1 - ratios_g.set_index('cik').dette_actifs).abs().max()))
display(fin_obs.head())
print("Valeurs manquantes observées :", fin_obs[config.COLONNES_FINANCIERES].isna().sum().to_dict())
""")

# =============================================================================================
md(r"""
## 3. Embeddings et approche non supervisée — *Abdellah Karrouchi*

> **Auteur : Abdellah Karrouchi.** Toute cette section présente le travail d'Abdellah Karrouchi (`esg_partie_B` : `src/embed.py`, `cluster.py`, `classify.py`, `synth.py`, `plots.py`, `run_real.py`, `run_synthetic.py`, rapport `Partie_B_sections_rapport.docx`). Son code est intégré **sans modification** dans `src/partie_B/` et ses sorties dans `data/membre_B/`. Rien n'est relancé ici (consigne : ne pas relancer les calculs coûteux) : on relit ses fichiers.
>
> Deux sources, à ne pas confondre :
> - **fichiers présents** dans le dossier partagé : encodeur TF-IDF+SVD (corpus du groupe et corpus synthétique interne), expérience gaussienne ;
> - **résultats E5 et MiniLM** : calculés sur le PC d'Abdellah Karrouchi (17 et 19 déc.), connus par les tableaux B1 à B8 de son rapport, recopiés dans `data/membre_B/resultats_e5_rapport_B/`. Les fichiers sources (embeddings, clusters E5…) restent à verser (liste en section 10.7).
""")
code(r"""
DB = RACINE / "data" / "membre_B"
RB = DB / "resultats_e5_rapport_B"
CB = DB / "donnees_groupe" / "tfidf_svd"           # sorties TF-IDF de B sur le corpus du groupe (fichiers présents)
lire_B = lambda f: pd.read_csv(RB / f, encoding="utf-8-sig")
""")
md(r"""
### 3.1 Encodage (B) : trois encodeurs gelés comparés

Chaque Item 1 est coupé en chunks aux frontières de phrases, avec chevauchement, puis encodé par un modèle **gelé** (pas de ré-entraînement, vecteurs calculés une fois et sauvegardés). Vecteurs normés : produit scalaire = cosinus. Une entreprise = moyenne normée de ses chunks (clustering, classifieur) ; les chunks sont gardés pour le score « max » du filtre sémantique. Consigne du cours respectée : au moins deux encodeurs comparés, plus une baseline sans réseau de neurones.
""")
code(r"""
display(lire_B("B1_encodeurs.csv"))
""")
md(r"""
**Point d'interface relevé à l'intégration.** Le contrat de B prévoit que le filtre sémantique utilise **ses** `chunk_embeddings.npy` + `chunks.csv` (E5, chunks d'environ 200 mots, chevauchement 40). Ranya Chebani a ré-encodé le corpus avec son propre découpage (450 tokens, chevauchement 50 : 801 chunks). Les scores de ce notebook utilisent donc les vecteurs de C, faute d'avoir ceux de B dans le dossier partagé ; dès que les fichiers E5 de B sont versés, `pipeline.executer` les prend directement (même format), et l'ablation « taille des chunks » devient possible.
""")
md(r"""
### 3.2 Comparaison des encodeurs (B) : clustering sur le corpus du groupe
ARI = accord avec les 13 secteurs vrais (1 = parfait, ≈ 0 = hasard).
""")
code(r"""
print("Tableau B2 (rapport de B, exécutions sur son PC) :")
display(lire_B("B2_clustering_par_encodeur.csv"))
print("Contrôle sur les fichiers présents (TF-IDF+SVD, exécution partagée) :")
display(pd.read_csv(DB / "donnees_groupe" / "comparaison_encodeurs.csv"))
""")
md(r"""
Les trois encodeurs retrouvent la structure sectorielle (ARI 0,95 à 0,97). **E5 est retenu par B** (meilleur ARI HDBSCAN, 0,972, et meilleure silhouette). La baseline PCA + K-means fait jeu égal : sur un corpus très typé, la méthode simple suffit ; l'intérêt de HDBSCAN (nombre de clusters libre, bruit) se jugera sur les vrais 10-K. Note : les deux exécutions TF-IDF diffèrent légèrement (0,964 contre 0,983) ; B signale une variabilité d'ARI de 0,95 à 0,97 selon la machine et la version d'UMAP.

### 3.3 UMAP + HDBSCAN (B) et robustesse aux hyperparamètres
UMAP (cosinus, n_neighbors = 15, min_dist = 0) en 5D pour le clustering et 2D pour la figure ; HDBSCAN (min_cluster_size = 8, min_samples = 3). Grille testée : n_neighbors ∈ {10, 15, 30} × min_cluster_size ∈ {8, 10, 15}. Avec E5, B rapporte 13 clusters, 0 % de bruit et un ARI entre 0,966 et 0,972 sur toute la grille.
""")
code(r"""
display(pd.read_csv(CB / "clustering_comparaison.csv"))
display(pd.read_csv(CB / "hdbscan_grille.csv"))
display(Image(filename=str(CB / "fig_umap_2d.png"), width=620))
""")
md(r"""
### 3.4 Nommage des clusters par c-TF-IDF (B)
$W(t,c) = tf(t,c) \times \log(1 + A / f(t))$ : un mot fréquent dans un seul cluster pèse lourd, un mot présent partout est écrasé. Clusters E5 nommés à la main par B :
""")
code(r"""
display(lire_B("B3_clusters_e5_nommes.csv"))
topics = pd.read_csv(CB / "clusters_topics.csv").set_index("cluster")    # version TF-IDF (fichier présent), utilisée plus bas
""")
md(r"""
Les intrus des clusters exclus (pureté 94-97 %) sont des **mixtes significatives** : leur activité exclue (≈ un tiers du texte) suffit à les rapprocher du secteur exclu, ce qui est cohérent avec la vérité. Les jeux vidéo (C2) restent séparés des jeux de hasard (C3) : le confondant « gaming » ne contamine pas la **structure**.

### 3.5 BERTopic et cohérence des topics (B)
Cohérence c_v et NPMI (gensim, 10 premiers mots), toujours comparées à des topics **aléatoires** de même taille : seule cette comparaison donne un sens au chiffre.
""")
code(r"""
display(lire_B("B4_coherence_par_encodeur.csv"))
display(pd.read_csv(CB / "coherence.csv"))
bt = pd.read_csv(CB / "bertopic_topics.csv")
print("BERTopic (TF-IDF, fichier présent) :", len(bt) - 1, "topics + bruit ; exemples :")
display(bt[["Topic", "Count", "Name"]].head(8))
""")
md(r"""
Avec E5, BERTopic donne des topics plus larges (13) dont un « fourre-tout » de phrases génériques, d'où une cohérence plus faible (0,78) ; B propose de tester un `min_cluster_size` plus petit.

### 3.6 Validation du clustering sur embeddings gaussiens (B)
Huit centres sur la sphère de dimension 768, bruit gaussien de norme *r*, 400 points, 5 graines : un cas où la vérité est parfaitement connue.
""")
code(r"""
display(pd.read_csv(DB / "synthetic" / "gauss_ari_vs_noise.csv"))
display(Image(filename=str(DB / "synthetic" / "fig_gauss_ari_vs_noise.png"), width=520))
print("Entreprises mixtes (points entre deux centres, r = 4) :")
display(pd.read_csv(DB / "synthetic" / "gauss_mixed.csv"))
""")
md(r"""
UMAP + HDBSCAN montre une transition brutale entre r = 4 et r = 6 et se dégrade plus tôt que la baseline : quand les groupes se chevauchent, HDBSCAN fragmente et déclare du bruit. Avec 30 % de mixtes, l'ARI sur les entreprises pures reste à 0,88 et 23 % des mixtes partent en bruit : **HDBSCAN signale les conglomérats au lieu de les forcer dans un groupe**, ce qui justifie la faible supervision de la section 4.

### 3.7 Le corpus synthétique interne de B
`src/partie_B/synth.py` génère un second corpus à vérité connue (13 secteurs, 20 mixtes significatives à 35 % du texte, 20 marginales à 7 %), qui a servi à B pour tester sa chaîne avant les données du groupe. Il fait partie du scénario A : il permet de vérifier que les conclusions ne dépendent pas d'un seul corpus.
""")
code(r"""
cs = pd.read_parquet(DB / "synthetic" / "companies_synth.parquet")
display(pd.crosstab(cs.sector, cs.type))
display(pd.read_csv(DB / "synthetic" / "comparaison_encodeurs.csv"))
""")
md(r"""
### 3.8 Un cluster n'est pas un label d'exclusion (lecture intégrée B + C)

Un cluster regroupe des textes **qui se ressemblent** ; il ne dit pas si l'activité est interdite. Le tableau croise les clusters de B (fichier TF-IDF présent) avec la vérité d'exclusion : les mixtes tombent dans le cluster de leur activité **principale**. Les clusters servent à **décrire** le corpus et à **expliquer** les erreurs, jamais de vérité d'évaluation.
""")
code(r"""
cl = clusters_B.set_index("cik").cluster
tab = pd.DataFrame({"cluster": cl, "nom": cl.map(topics.groupe_dominant), "exclue_vraie": v.exclue_vraie.loc[cl.index],
                    "type": v.type_entreprise.loc[cl.index]})
t = tab.groupby(["cluster", "nom"]).agg(n=("exclue_vraie", "size"), exclues=("exclue_vraie", "sum"))
t["taux_exclues"] = (t.exclues / t.n).round(2)
display(t)
mixtes_ok = tab[tab.type.str.startswith("mixte")]
print("Entreprises mixtes : cluster de leur activité PRINCIPALE ->", mixtes_ok.groupby("nom").size().to_dict())
""")

md(r"""
## 4. Filtre sémantique : requêtes, similarité cosinus, normalisation, agrégation — *Ranya Chebani*

### 4.1 Les requêtes d'exclusion
Pour chaque catégorie, 6 requêtes anglaises (les 10-K sont en anglais) décrivent l'activité par des **phrases** (produit, distribution, service…), pas par des mots-clés. Les versions françaises existent dans le fichier (annexe B du rapport) mais leurs embeddings n'ont pas été calculés : le test FR/EN reste à faire sur le PC.
""")
code(r"""
req = pd.read_csv(D / "requetes_exclusion.csv")
print(req.groupby(["categorie", "langue"]).size().unstack())
display(req[req.langue == "en"][["categorie", "angle", "requete"]].head(12))
""")
md(r"""
### 4.2 Score de similarité

Pour une entreprise *i* découpée en chunks $c_1 \dots c_m$ et une catégorie *k* décrite par les requêtes $q_1 \dots q_r$ :

$$ s(i,k) = \max_{j} \; \frac{1}{r}\sum_{l=1}^{r} \cos(c_j, q_l) $$

Les vecteurs sont normés, donc $\cos(c_j, q_l) = c_j \cdot q_l$. La **moyenne sur les requêtes** rend le score moins dépendant d'une formulation ; le **maximum sur les chunks** répond à la question « existe-t-il un passage qui décrit cette activité ? », la bonne question pour une activité accessoire.

On recalcule les scores à partir des embeddings et on vérifie qu'on retrouve ceux de Ranya Chebani.
""")
code(r"""
S = semantic.scores_cosinus(E_chunks, chunks.cik.to_numpy(), Q_emb, agregation="max")
S_C = pd.read_csv(D / "embeddings_e5" / "scores_similarite.csv", index_col="cik")
print("Écart max avec scores_similarite.csv de Ranya Chebani :", float((S[S_C.columns] - S_C).abs().max().max()))
display(S.describe().loc[["mean", "std", "min", "max"]].round(4))
""")
md(r"""
### 4.3 Normalisation et agrégation des catégories

Les similarités E5 sont toutes élevées (≈ 0,75 à 0,85) et **leur ligne de base dépend de la catégorie** (armement ≈ 0,777, tabac ≈ 0,796). Comparer les catégories en brut favoriserait le tabac. On centre-réduit donc **par catégorie** (z-score, statistiques calculées sur les 390 entreprises **sans utiliser aucun label**, donc sans fuite), puis le score global est le maximum des z.

On compare plusieurs choix avec l'AUC contre la vérité synthétique (mesure indépendante de tout seuil).
""")
code(r"""
y_vrai = v.exclue_vraie.loc[S.index]
y_cat = pd.DataFrame({k: v.categories_exclues_vraies.fillna("").str.contains(config.CAT_VERS_SECTEUR[k]).astype(int)
                      for k in config.CATEGORIES}).loc[S.index]
S_mean = semantic.scores_cosinus(E_chunks, chunks.cik.to_numpy(), Q_emb, agregation="mean")
rows = []
for agg, SS in [("max sur chunks", S), ("moyenne sur chunks", S_mean)]:
    for norm in ["brut", "zscore", "minmax", "rang"]:
        Zn = semantic.normaliser(SS, norm)
        r = {"agrégation chunks": agg, "normalisation": norm, "AUC globale (max des catégories)": ev.roc_auc_score(y_vrai, Zn.max(axis=1))}
        mix = v.loc[S.index].type_entreprise
        msk = mix.isin(["mixte_significatif", "mixte_marginal"])
        r["AUC mixtes signif. vs marginales"] = ev.roc_auc_score(mix[msk].eq("mixte_significatif"), Zn.max(axis=1)[msk])
        rows.append(r)
ablation = pd.DataFrame(rows); ablation.to_csv(OUT / "04_ablation_normalisation_agregation.csv", index=False)
display(ablation.round(3))
Z = semantic.normaliser(S, "zscore"); zmax = semantic.score_global(Z)
auc_cat = pd.DataFrame({"n_positifs": y_cat.sum(), "AUC (z de la catégorie)": [ev.roc_auc_score(y_cat[k], Z[k]) for k in Z]})
display(auc_cat.round(3))
""")

# =============================================================================================
md(r"""
## 5. Annotation manuelle et accord entre annotateurs — *Ranya Chebani (annotation : A, B, C)*

### 5.1 Protocole réellement suivi
- Échantillon de **80 entreprises stratifié par score** (32 au score élevé, 24 moyen, 24 bas), tiré avec la graine 42 dans `import_corrige.ipynb` ;
- **15 entreprises communes** aux trois annotateurs A, B, C (mesure de l'accord), les 65 autres réparties entre eux ;
- consigne : `label_exclu` = 1 si une activité exclue est une part significative et identifiable de l'Item 1, avec la catégorie ;
- vérité consolidée (`labels.csv`) : vote majoritaire sur les communes.
""")
code(r"""
ann = pd.concat([iov.lire_table(D / "annotations" / f"annote_{w}.csv") for w in "ABC"], ignore_index=True)
ann["cik"] = iov.normaliser_cik(ann.cik)
communs = pd.read_csv(D / "annotations" / "echantillon_commun.csv").cik
print("Lignes annotées par annotateur :", ann.annotateur.value_counts().to_dict())
print("Remarques justificatives renseignées :", ann.assign(r=ann.remarque.fillna("").str.strip().ne("")).groupby("annotateur").r.sum().to_dict())
mat = ann[ann.cik.isin(communs)].pivot(index="cik", columns="annotateur", values="label_exclu")
accord = ev.accord_annotateurs(mat)
accord["interprétation (Landis & Koch)"] = accord.valeur.map(ev.echelle_landis_koch)
accord.to_csv(OUT / "05_accord_annotateurs_REEL.csv", index=False)
display(accord.round(3))
print("Positifs parmi les 15 communes :", int(mat.mean(axis=1).ge(0.5).sum()),
      "| types (vérité) des communes :", v.loc[mat.index].type_entreprise.value_counts().to_dict())

# Re-calcul de la vérité consolidée et contrôle avec labels.csv
cons = (ann.groupby("cik").label_exclu.mean() >= 0.5).astype(int)
print("labels.csv reproduit par vote majoritaire :", bool((cons.loc[labels.index] == labels.label_exclu).all()))
""")
md(r"""
**Lecture.** Les trois annotateurs sont parfaitement d'accord sur les 15 entreprises communes (κ = 1). Ce chiffre ne prouve **pas** que la tâche est facile : le tableau des types montre que les 15 communes sont presque toutes des cas clairs (exclues principales et neutres). Avec un échantillon commun qui contient des cas difficiles, l'accord baisse, comme le montre la simulation suivante (clairement **simulée**, elle ne remplace pas l'annotation réelle).
""")
code(r"""
rows = []
for graine in range(20):
    sim = synthetic.simuler_annotateurs(verite, n_communs=15, n_mixtes=7, seed=graine)
    a = ev.accord_annotateurs(sim.set_index("cik")[["A", "B", "C"]])
    rows.append({"graine": graine, "Fleiss": a.valeur.iloc[-1], "Cohen moyen": a.valeur.iloc[:3].mean()})
simk = pd.DataFrame(rows)
print("SIMULATION (3 annotateurs fictifs, 2 % d'erreur sur cas clairs, 25 % sur cas difficiles, 7 difficiles / 15) :")
print(simk[["Fleiss", "Cohen moyen"]].describe().loc[["mean", "std", "min", "max"]].round(3))
simk.to_csv(OUT / "05_kappa_SIMULE_cas_difficiles.csv", index=False)
""")
md(r"""
### 5.2 Les annotations humaines face à la vérité synthétique
Parce que le corpus est synthétique, on peut vérifier les annotateurs eux-mêmes (impossible sur données réelles).
""")
code(r"""
mh = labels.join(v[["secteur_vrai", "type_entreprise", "exclue_vraie"]])
print(pd.crosstab(mh.label_exclu, mh.exclue_vraie, rownames=["annotation humaine"], colnames=["vérité"]))
print("Accord humain / vérité :", round((mh.label_exclu == mh.exclue_vraie).mean(), 3))
desacc = mh[mh.label_exclu != mh.exclue_vraie]
display(desacc[["label_exclu", "categorie", "secteur_vrai", "type_entreprise"]])
""")
md(r"""
Les 3 désaccords sont des **faux positifs humains** : deux entreprises « mixtes marginales » (une activité exclue accessoire, que la vérité juge non significative) et une entreprise de logiciels annotée « armement ». C'est exactement la frontière floue « marginal / significatif » : elle relève d'une règle de gestion à écrire dans le guide d'annotation, pas d'un calcul. Dans la suite, **les annotations humaines restent la référence d'apprentissage des seuils** (c'est la seule disponible sur données réelles) ; la vérité synthétique ne sert qu'à mesurer l'erreur hors échantillon.
""")

# =============================================================================================
md(r"""
## 6. Seuils de décision (C) et classifieur léger (B) : évaluation

### 6.1 Deux règles de seuil candidates
- **Seuils par catégorie** (proposition initiale du rapport, section 3.5) : un seuil $\tau_k$ par catégorie, choisi en maximisant le F1 sur « l'entreprise relève de *k* » ; une entreprise est signalée si au moins une catégorie dépasse son seuil.
- **Seuil global** : un seul seuil $\tau$ sur $z_{max}$, choisi en maximisant le F1 sur `label_exclu`. C'est possible parce que les z-scores ont déjà mis les catégories sur la même échelle.

Dans les deux cas, en cas d'égalité de F1, on garde le seuil le plus bas : laisser passer une entreprise exclue est plus grave que d'en écarter une à tort. Le choix entre les deux règles se fait en 6.2, **sur la validation croisée uniquement** (la vérité synthétique n'est pas utilisée pour choisir, car elle n'existera pas sur données réelles).
""")
code(r"""
lab = labels[["label_exclu", "categorie"]].copy()
seuils_cat = semantic.apprendre_seuils(Z, lab, par_categorie=True)
seuil_glob = semantic.apprendre_seuils(Z, lab, par_categorie=False)
print("Seuils par catégorie (z) :", {k: round(t, 3) for k, t in seuils_cat.items()})
print("Seuil global (z_max)     :", round(seuil_glob["global"], 3), " <- tracé en pointillés sur les distributions")
(OUT / "seuils_semantiques.json").write_text(json.dumps({"seuils": seuil_glob, "mode": config.MODE_SEUIL, "origine":
    "appris sur les 80 annotations humaines du corpus synthétique (scénario A)"}, indent=2, ensure_ascii=False))
plots.distributions_scores(Z, y_cat, {k: seuil_glob["global"] for k in Z}, FIG / "06_distributions_z_par_categorie.png", note=NOTE_SIM); plt.show()
plots.f1_selon_seuil(zmax.loc[lab.index], lab.label_exclu, seuil_glob["global"],
                     "Précision, rappel et F1 selon le seuil global (80 annotées)", FIG / "06_f1_selon_seuil.png", note=NOTE_SIM); plt.show()
""")
md(r"""
### 6.2 Évaluation sans fuite : validation croisée sur les 80 annotations

Avec 80 exemples, un unique découpage apprentissage / test serait trop instable : on utilise une **validation croisée stratifiée 5 plis × 10 répétitions** (mêmes plis, graine 42, pour toutes les méthodes). Les seuils sont **appris à l'intérieur de chaque pli d'apprentissage** puis appliqués au pli de test.

Deux familles de méthodes, chacune créditée à son auteur :
- **Ranya Chebani (faible supervision)** : seuils par catégorie, seuil global sur $z_{max}$, et une régression logistique sur les 5 z-scores ;
- **Abdellah Karrouchi (classifieur léger)** : le « zoo » de `src/partie_B/classify.py`, utilisé **tel quel** : `dummy` (plancher), `logreg_tfidf` (baseline NLP, TF-IDF appris dans chaque pli), `logreg_emb` (régression logistique L2 sur l'embedding E5 moyen), `svm_emb` (SVM RBF) ; validation croisée **imbriquée** (boucle interne 3 plis pour choisir C) : aucune fuite.

**Ce qui change par rapport aux résultats de B (section 4.3 de son rapport)** : B avait entraîné ses modèles sur un échantillon **simulé** de 100 entreprises (labels = vérité, cas difficiles sur-représentés). Ici, son code est entraîné sur les **80 annotations humaines réelles** : c'est l'intégration B × C que le notebook de Ranya Chebani n'avait pas faite (il avait réécrit une régression logistique et une SVM sans baseline TF-IDF ni dummy).
""")
code(r"""
sys.path.insert(0, str(RACINE / "src" / "partie_B"))
import classify as CL_B                                   # code d'Abdellah Karrouchi, non modifié
textes = companies.set_index("cik").item1_text
def entree_B(ix):
    return {"emb": Emean.loc[ix].to_numpy(), "text": textes.loc[ix].tolist()}
cv_B = CL_B.nested_cv(CL_B.model_zoo(), entree_B(lab.index), lab.label_exclu.to_numpy())

cv_cat = semantic.cv_seuils(Z, lab, par_categorie=True)
cv_glob = semantic.cv_seuils(Z, lab, par_categorie=False)
cv_lr_sc = semantic.cv_classifieur(Z, lab)
lignes = [ev.resume_cv(cv_cat, "[C] seuils par catégorie"), ev.resume_cv(cv_glob, "[C] seuil global z_max"),
          ev.resume_cv(cv_lr_sc, "[C] LogReg sur z-scores")]
for m in ["dummy", "logreg_tfidf", "logreg_emb", "svm_emb"]:
    d = cv_B[cv_B.model == m].rename(columns={"recall": "rappel", "f1": "F1"}).assign(AUC=np.nan)
    lignes.append(ev.resume_cv(d, f"[B] {m}"))
res_cv = pd.DataFrame(lignes)
res_cv.to_csv(OUT / "06_cv_80_annotations.csv", index=False)
res_cv
""")
md(r"""
**Choix de la règle retenue (décidé sur la CV, avant tout test hors échantillon).** Seuils par catégorie, seuil global et classifieurs de B sur l'embedding obtiennent des F1 équivalents en validation croisée (les écarts sont bien inférieurs aux écarts-types). À performance égale, on retient la règle la plus **simple** et la plus **explicable** : le **seuil global sur $z_{max}$** (1 paramètre au lieu de 5 ; avec 80 annotations, certaines catégories n'ont que 7 exemples positifs, trop peu pour régler un seuil propre). Il reste explicable : on sait quelle catégorie et quel passage ont déclenché l'exclusion. Le classifieur `logreg_emb` d'Abdellah Karrouchi est conservé comme **second avis** dans la décision finale (section 8) : c'est le modèle que B avait sauvegardé (`classifier_logreg_emb.joblib`) pour cet usage. Tous les modèles de B battent nettement le `dummy`. La régression logistique sur les 5 z-scores est nettement moins bonne : un modèle linéaire additionne les catégories, alors que la décision est un « OU » (une seule catégorie élevée suffit).
""")
md(r"""
### 6.3 Test hors échantillon sur les 310 entreprises non annotées (possible seulement en synthétique)

On apprend chaque méthode sur les 80 annotées et on la teste sur les 310 autres, comparées à la **vérité synthétique**. Sur données réelles, cette étape est impossible : la validation croisée de 6.2 sera alors la seule estimation.
""")
code(r"""
test = Z.index.difference(lab.index)
y_test = v.exclue_vraie.loc[test]
Q_cat = semantic.appliquer_seuils(Z, seuils_cat); marge_cat = semantic.score_marge(Z, seuils_cat)
Q_glob = semantic.appliquer_seuils(Z, seuil_glob); marge_glob = semantic.score_marge(Z, seuil_glob)
_, p_sc = semantic.entrainer_classifieur(Z, lab)
# Classifieurs de B : entraînés sur les 80 annotations, testés sur les 310 (fonction evaluate_holdout de B)
hold_B, fit_B = CL_B.evaluate_holdout(CL_B.model_zoo(), entree_B(lab.index), lab.label_exclu.to_numpy(),
                                      entree_B(test), y_test.to_numpy())
lr_B = fit_B["models"]["logreg_emb"]
p_emb = pd.Series(lr_B.predict_proba(Emean.loc[Z.index].to_numpy())[:, 1], index=Z.index)   # second avis de B
score_B = {"dummy": None, "logreg_tfidf": fit_B["models"]["logreg_tfidf"].predict_proba(textes.loc[test].tolist())[:, 1],
           "logreg_emb": p_emb.loc[test].to_numpy(), "svm_emb": fit_B["models"]["svm_emb"].decision_function(Emean.loc[test].to_numpy())}
hors = pd.DataFrame([
    ev.metriques(y_test, Q_cat.Q_exclu.loc[test], marge_cat.loc[test], "[C] seuils par catégorie"),
    ev.metriques(y_test, Q_glob.Q_exclu.loc[test], marge_glob.loc[test], "[C] seuil global z_max"),
    ev.metriques(y_test, (p_sc.loc[test] >= .5).astype(int), p_sc.loc[test], "[C] LogReg z-scores"),
] + [ev.metriques(y_test, fit_B["preds"][m], score_B[m], f"[B] {m}") for m in ["dummy", "logreg_tfidf", "logreg_emb", "svm_emb"]])
hors["hyperparamètres"] = [""] * 3 + hold_B.set_index("model").loc[["dummy", "logreg_tfidf", "logreg_emb", "svm_emb"], "hyperparams"].tolist()
ic = ev.ic_bootstrap(y_test, Q_glob.Q_exclu.loc[test])
hors.to_csv(OUT / "06_hors_echantillon_310_SYNTHETIQUE.csv", index=False)
display(hors.round(3))
print(f"IC bootstrap 95 % du F1 (seuil global retenu) : [{ic[0]:.3f} ; {ic[1]:.3f}]")
plots.barres_metriques(hors, "evaluation", "Filtre sémantique : test sur les 310 entreprises non annotées (vérité synthétique)",
                       FIG / "06_hors_echantillon_barres.png", note=NOTE_SIM); plt.show()
plots.courbes_roc_pr(y_test, {"[C] z_max (règle retenue)": zmax.loc[test], "[C] seuils par catégorie": marge_cat.loc[test],
                              "[B] logreg_tfidf": score_B["logreg_tfidf"], "[B] logreg_emb": p_emb.loc[test],
                              "[B] svm_emb": score_B["svm_emb"]},
                     "Filtre sémantique, 310 entreprises non annotées", FIG / "06_roc_pr.png", note=NOTE_SIM); plt.show()
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
plots.matrice_confusion(hors.iloc[1], "[C] seuil global (retenu)", axes[0]); plots.matrice_confusion(hors.iloc[5], "[B] logreg_emb", axes[1])
plt.tight_layout(); fig.savefig(FIG / "06_matrices_confusion.png"); plt.show()
""")
md(r"""
**Lecture (corpus synthétique).** Le seuil global retenu (C) confirme hors échantillon ce que la CV annonçait : F1 0,908 et **rappel 0,967** (4 entreprises exclues manquées sur 123), pour une précision de 0,856. Les seuils par catégorie, réglés sur trop peu d'exemples, sont trop hauts pour l'alcool et le tabac (rappel 0,878).

Les **classifieurs d'Abdellah Karrouchi**, entraînés sur les mêmes 80 annotations humaines, font mieux hors échantillon : SVM sur E5 F1 0,975, régression logistique TF-IDF 0,955, régression logistique sur E5 0,953 (rappel 0,984). Tous dépassent largement le dummy (0,522). Cela confirme, avec de **vraies** annotations, les résultats du rapport de B (F1 0,96 à 0,98, obtenus avec un échantillon simulé). On ne change pas de règle après coup, car ce serait choisir sur le jeu de test. Mais c'est un argument fort pour (1) garder le classifieur de B comme second avis dans la décision finale (section 8) et (2) refaire le choix en validation croisée sur les annotations réelles, où les modèles de B pourraient l'emporter. La régression logistique sur les z-scores (C) confirme sa faiblesse structurelle : la règle est un « OU » entre catégories, qu'un modèle linéaire capte mal.
""")

# =============================================================================================
md(r"""
### 6.4 Interprétabilité et analyse d'erreurs du classifieur — *Abdellah Karrouchi*
Fonctions de `src/partie_B/classify.py` : `tfidf_top_words` (coefficients de la LR TF-IDF), `error_rates_by_type` (taux de signalement par type d'entreprise) et `explain_by_nearest_chunks` (pour la LR sur embedding, modèle linéaire : score d'un chunk = $w \cdot e_{chunk}$, on lit les passages qui « tirent » vers l'exclusion).
""")
code(r"""
display(CL_B.tfidf_top_words(fit_B["models"]["logreg_tfidf"], top_n=10))
types_test = v.type_entreprise.loc[test].to_numpy()
err_B = CL_B.error_rates_by_type(types_test, fit_B["preds"])
err_B.to_csv(OUT / "06_B_signalement_par_type_310.csv")
print("Part (%) d'entreprises signalées « exclues » par type (310 non annotées) :")
display(err_B)
# Explication locale d'une entreprise mixte significative (le cas difficile)
ex_cik = v.loc[test][v.loc[test].type_entreprise == "mixte_significatif"].index[0]
chunks_str = chunks.assign(cik=chunks.cik.astype(str))
print(f"CIK {ex_cik} ({v.loc[ex_cik, 'secteur_vrai']}, activité exclue : {v.loc[ex_cik, 'categories_exclues_vraies']}),",
      f"proba d'exclusion selon B = {p_emb.loc[ex_cik]:.2f}")
with pd.option_context("display.max_colwidth", 400):
    display(CL_B.explain_by_nearest_chunks(E_chunks, chunks_str, lr_B.best_estimator_, ex_cik, top_k=2))
""")
md(r"""
**Pour comparaison, les résultats du rapport de B** (E5 et MiniLM sur son PC, échantillon annoté **simulé** de 100 entreprises, test sur 290) :
""")
code(r"""
display(lire_B("B6_classifieurs_e5.csv")); display(lire_B("B7_F1_hors_echantillon_par_encodeur.csv")); display(lire_B("B8_signalement_par_type.csv"))
""")
md(r"""
**Lecture.** Comme dans le rapport de B, les erreurs de ses classifieurs se concentrent sur les **mixtes significatives** : l'embedding moyen dilue une activité qui ne couvre qu'un tiers du texte (détectées à 65 % par la LR TF-IDF, 77 % par la SVM, 88 % par la LR sur E5 ; le rapport de B donnait 50 %, 75 % et 62,5 % sur 8 cas seulement). À l'inverse, le confondant **jeux vidéo** ne trompe presque pas les classifieurs de B (0 à 5 % de fausses alertes), alors que le score par similarité de C en signale 57 %. Les deux approches font donc des erreurs différentes, et la recommandation de B (« combiner le classifieur avec le score max sur les chunks ») se vérifie. L'explication locale montre, pour une entreprise de logiciels ayant une activité tabac, que ce sont bien les passages sur les cigares qui poussent la décision vers « exclue ».
""")

md(r"""
## 7. Filtre quantitatif : ratios financiers AAOIFI n°21 — *règles de Mohamed Choukri, module d'intégration*

### 7.1 Les formules

Pour l'entreprise *i*, avec $D_i$ le dénominateur retenu :

$$R_1 = \frac{\text{dette portant intérêt}}{D_i} \qquad R_2 = \frac{\text{trésorerie} + \text{placements portant intérêt}}{D_i} \qquad R_3 = \frac{\text{revenus d'intérêts} + \text{revenus d'activités interdites}}{\text{chiffre d'affaires}}$$

Variante principale (AAOIFI SS n°21) : $D_i = \text{capitalisation boursière} = \text{nombre d'actions} \times \text{cours}$, et l'entreprise est conforme si $R_1 < 30\,\%$, $R_2 < 30\,\%$ et $R_3 < 5\,\%$.

### 7.2 Les variables nécessaires (schéma `ratios.parquet` de Mohamed Choukri)

| Variable | Définition | Source (Mohamed Choukri) | Sert à |
|---|---|---|---|
| `debt` | dette portant intérêt (court + long terme, y compris part courante) | FSDS, tags `LongTermDebt…`, `ShortTermBorrowings…` ; somme des lignes du bilan en repli | R1 |
| `cash_inv` | trésorerie + placements court terme + dépôts portant intérêt | FSDS, `CashAndCashEquivalents…`, `ShortTermInvestments…` | R2 |
| `interest_income` | revenus d'intérêts | FSDS, `InvestmentIncomeInterest…` | R3 |
| `impure_income_est` | revenus des activités interdites (alcool, jeu…) | **non publiés** : vides ; couverts par le filtre sémantique | R3 |
| `revenue` | chiffre d'affaires de l'exercice | FSDS, `Revenues`, `RevenueFromContractWithCustomer…` | R3 |
| `shares` × `price` | nombre d'actions × cours au 31/12/2025 | FSDS (page de garde / bilan) × Yahoo Finance | D (capitalisation) |
| `total_assets` | total des actifs | FSDS, `Assets` | D (variante actifs) |

### 7.3 Pourquoi la capitalisation au dénominateur, et les autres interprétations

La norme AAOIFI n°21 rapporte la dette et les placements portant intérêt à la **valeur de marché** (capitalisation). Les fournisseurs d'indices ont fait d'autres choix ; on les calcule **à titre de sensibilité**, sans les confondre avec la norme :

| Variante | Dénominateur R1, R2 | Seuils R1 / R2 / R3 | Statut dans le projet |
|---|---|---|---|
| **AAOIFI SS n°21** | capitalisation | 30 % / 30 % / 5 % | **principale** |
| AAOIFI, base actifs | total des actifs | 30 % / 30 % / 5 % | sensibilité (décision d'équipe de Mohamed Choukri, base 100 % SEC) |
| type MSCI / FTSE | total des actifs | 33,33 % / 33,33 % / 5 % | sensibilité (interprétation d'indice) |
| type DJIM / S&P (depuis 2023) | capitalisation (moyenne 24 ou 36 mois chez eux) | 33 % / — / 5 % | sensibilité (interprétation d'indice) |

Justification du choix principal : (1) c'est le texte de la norme demandée ; (2) la capitalisation mesure le poids de la dette par rapport à ce que vaut l'entreprise pour l'actionnaire ; (3) **limite assumée** : un cours à une seule date (31/12/2025) rend le ratio sensible à la volatilité ; les indices lissent sur 24-36 mois. La base actifs, purement comptable, est plus stable et entièrement disponible dans les FSDS : c'est pourquoi on la garde en sensibilité. Les références sont dans `docs/METHODOLOGIE.md`.

### 7.4 Données manquantes
Un manquant n'est **jamais** remplacé par 0 ni considéré conforme. Un critère non calculable vaut `<NA>` ; l'entreprise est non conforme si un critère calculable échoue, conforme si tous passent, **indéterminée** sinon. R3 sans `impure_income_est` est une **borne basse** : un échec est certain, une réussite ne l'est pas (signalée).

### 7.5 Vérification des formules sur des cas construits à la main
""")
code(r"""
tests = aaoifi.verifier_formules()
display(tests)
assert (tests.test == "OK").all(), "Une formule ne donne pas le résultat attendu"
""")
md("### 7.6 Application au scénario A (variables observées, avec données manquantes)")
code(r"""
resF = aaoifi.calculer_ratios(fin_obs, config.VARIANTE_PRINCIPALE)
F = resF.set_index("cik")
noms = companies.set_index("cik").name
detail = aaoifi.tableau_detaille(fin_obs, resF, noms)
detail.to_csv(OUT / "07_aaoifi_tableau_detaille_SIMULE.csv", index=False, encoding="utf-8-sig")
print(F.statut_financier.value_counts().to_dict())
print("Échecs par critère :", {k: int(F[f'pass_{k}'].eq(False).sum()) for k in ['r1', 'r2', 'r3']},
      "| non calculables :", {k: int(F[f'pass_{k}'].isna().sum()) for k in ['r1', 'r2', 'r3']})
print("R3 calculé en borne basse (intérêts seuls) :", int(F.r3_borne_basse.sum()))
display(detail[["cik", "name", "r1", "r2", "r3", "statut_financier", "ICQ", "completude", "marge_min", "critere_limitant", "motif"]].head(12))
plots.distribution_ratios(resF, config.VARIANTES_AAOIFI["AAOIFI_SS21"]["seuils"], "Ratios AAOIFI (capitalisation) - scénario A",
                          FIG / "07_distribution_ratios.png", note=NOTE_SIM); plt.show()
""")
md(r"""
**L'indicateur de conformité quantitative** : `ICQ` = part des critères **vérifiés** (un critère non calculable compte comme non vérifié, donc ICQ = 1 ⇔ conforme) ; `completude` = part des critères calculables ; `marge_min` = plus petite marge relative au seuil, $(\text{seuil}-R)/\text{seuil}$, négative si un critère échoue (utile pour classer et pour l'AUC) ; `critere_limitant` = le critère le plus proche du seuil.
""")
code(r"""
var_obs = aaoifi.comparer_variantes(fin_obs)
resume = aaoifi.resume_variantes(var_obs); resume.to_csv(OUT / "07_variantes_aaoifi.csv", index=False)
display(resume)
print("Changement de verdict entre capitalisation et actifs (30 %) :",
      round((var_obs.AAOIFI_SS21 != var_obs.AAOIFI_actifs).mean(), 3))
display(pd.crosstab(var_obs.AAOIFI_SS21, var_obs.AAOIFI_actifs, rownames=["capitalisation"], colnames=["actifs"]))
print("Taux de conformité (variante principale) par secteur :")
display(F.statut_financier.eq("conforme").groupby(v.secteur_vrai.loc[F.index]).mean().round(2).sort_values().to_frame("taux conformes"))
""")
md("### 7.7 Les données manquantes ont-elles été traitées prudemment ? (contrôle possible grâce à la vérité simulée)")
code(r"""
F_vrai = aaoifi.calculer_ratios(fin_vrai, config.VARIANTE_PRINCIPALE).set_index("cik")
cmp = pd.crosstab(F.statut_financier, F_vrai.statut_financier, rownames=["observé"], colnames=["vrai (données complètes)"])
display(cmp)
faux_conformes = ((F.statut_financier == "conforme") & (F_vrai.statut_financier == "non_conforme"))
print("Entreprises jugées conformes à tort :", int(faux_conformes.sum()))
print(" dont à cause de R3 en borne basse (revenus d'activités interdites invisibles) :",
      int((faux_conformes & F.r3_borne_basse).sum()))
print("Indéterminées : aucune n'est comptée conforme ; leur vrai statut :", F_vrai.statut_financier[F.statut_financier == "indetermine"].value_counts().to_dict())
""")
md(r"""
**Lecture.** Les entreprises « indéterminées » ne sont jamais déclarées conformes. Les seules erreurs du filtre financier viennent de **R3 calculé en borne basse** : les revenus d'activités interdites ne sont pas publiés dans les états financiers, donc le filtre financier seul ne peut pas les voir. C'est précisément le rôle du filtre sémantique dans la fusion (section 8).
""")

# =============================================================================================
md(r"""
## 8. Fusion du filtre sémantique et du filtre quantitatif — *Intégration (avec le second avis du classifieur de B)*

**Règle de décision (stricte)** : CONFORME ⇔ (aucune activité exclue détectée) **ET** (ratios conformes). Un seul filtre qui exclut suffit à exclure ; un filtre qui ne peut pas conclure donne « À VÉRIFIER », jamais « conforme ».

| Q (activité) | F (ratios) | Décision | Situation |
|---|---|---|---|
| aucune activité exclue | conforme | CONFORME | S1 |
| activité exclue | conforme | EXCLUE | S2 (filtre sémantique seul) |
| aucune activité exclue | non conforme | EXCLUE | S3 (filtre financier seul) |
| activité exclue | non conforme | EXCLUE | S4 (les deux) |
| aucune activité exclue | indéterminé | À VÉRIFIER | S5 |
| activité exclue | indéterminé | EXCLUE | S6 |
| texte manquant | — | À VÉRIFIER ou EXCLUE si F non conforme | S7 |

Le filtre sémantique déployé est celui retenu en section 6 (seuil global sur $z_{max}$, appris sur les 80 annotations).
""")
code(r"""
Qd = Q_glob.copy(); Qd["marge_Q"] = marge_glob
Dfus = fusion.fusionner(Qd, F)
Dfus.insert(0, "name", noms.reindex(Dfus.index))
Dfus["cluster_B (descriptif)"] = cl.reindex(Dfus.index).map(topics.groupe_dominant)
# Second avis : classifieur logreg_emb d'Abdellah Karrouchi (entraîné sur les 80 annotations, section 6.3)
Dfus["proba_exclu_B"] = p_emb.reindex(Dfus.index).round(3)
Dfus["desaccord_C_B"] = Dfus.Q_exclu.ne((Dfus.proba_exclu_B >= .5).astype(int))
print("Désaccords entre le filtre sémantique (C) et le classifieur de B :", int(Dfus.desaccord_C_B.sum()), "entreprises")
Dfus.to_csv(OUT / "08_resultats_finaux_SIMULES.csv", encoding="utf-8-sig")
sit = fusion.tableau_situations(Dfus); sit.to_csv(OUT / "08_situations.csv", index=False)
display(sit)
plots.barres_situations(sit, "Décision finale par situation - scénario A", FIG / "08_situations.png", note=NOTE_SIM); plt.show()
print("Exclues par le filtre sémantique :", int(Dfus.exclue_par_semantique.sum()),
      "| par le filtre financier :", int(Dfus.exclue_par_financier.sum()),
      "| par les deux :", int((Dfus.exclue_par_semantique & Dfus.exclue_par_financier).sum()))
display(pd.crosstab(v.secteur_vrai.loc[Dfus.index], Dfus.situation))
""")
md("### 8.1 Évaluation de la décision finale (vérité synthétique : non exclue ET ratios vrais conformes)")
code(r"""
conf_vrai = ((v.exclue_vraie.loc[Dfus.index] == 0) & (F_vrai.statut_financier.loc[Dfus.index] == "conforme")).astype(int)
pred = {"filtre financier seul": F.statut_financier.loc[Dfus.index].eq("conforme").astype(int),
        "filtre sémantique seul": Dfus.Q_exclu.eq(0).astype(int),
        "fusion stricte Q ET F (retenue)": Dfus.decision.eq("CONFORME").astype(int),
        "fusion + relecture si C et B divergent": (Dfus.decision.eq("CONFORME") & ~Dfus.desaccord_C_B).astype(int),
        "fusion lâche Q OU F": fusion.regle_lache(Dfus)}
score_conf = pd.concat([-Dfus.marge_Q, F.marge_min.loc[Dfus.index]], axis=1).min(axis=1)   # plus petite marge des deux filtres
eval_fus = pd.DataFrame([ev.metriques(conf_vrai, p, score_conf if "stricte" in n else None, n) for n, p in pred.items()])
eval_fus["retenues"] = [int(p.sum()) for p in pred.values()]
erreurs_fusion = ev.type_erreur(conf_vrai, pred["fusion stricte Q ET F (retenue)"]).isin(["FP", "FN"])
print("Entreprises envoyées en relecture par la règle « C et B divergent » :", int(Dfus.desaccord_C_B.sum()),
      f"| elles contiennent {int((erreurs_fusion & Dfus.desaccord_C_B).sum())} des {int(erreurs_fusion.sum())} erreurs de la fusion stricte")
eval_fus.to_csv(OUT / "08_evaluation_fusion_SYNTHETIQUE.csv", index=False)
print("Entreprises réellement conformes :", int(conf_vrai.sum()), "/", len(conf_vrai))
display(eval_fus.round(3))
plots.barres_metriques(eval_fus, "evaluation", "Détection des entreprises conformes selon la règle (vérité synthétique)",
                       FIG / "08_fusion_barres.png", note=NOTE_SIM); plt.show()
q_ok, f_ok = Dfus.Q_exclu.eq(0).astype(int), F.statut_financier.loc[Dfus.index].eq("conforme").astype(int)
print("Concordance Q / F : kappa de Cohen =", round(ev.cohen_kappa_score(q_ok, f_ok), 3))
display(pd.crosstab(q_ok, f_ok, rownames=["Q : pas d'activité exclue"], colnames=["F : ratios conformes"]))
""")
md(r"""
**Lecture.** Le filtre financier seul laisse passer beaucoup d'entreprises dont l'**activité** est interdite (alcool, tabac, armement, jeu : les ratios ne les voient pas) ; le filtre sémantique seul laisse passer des entreprises **trop endettées**. La règle stricte combine les deux : sa précision est la plus élevée (≈ 0,96 contre ≈ 0,6 pour chaque filtre seul), ce qui est la priorité d'un filtre d'exclusion ; son rappel (≈ 0,80) est diminué par les entreprises « À VÉRIFIER » (données financières incomplètes, comptées ici comme non conformes par prudence) et par les faux signalements « jeux vidéo ». Le kappa Q/F faible (≈ 0,11) signifie que les deux filtres mesurent des choses différentes : c'est ce qui rend la fusion utile (un kappa élevé signifierait qu'un des deux est redondant). Sur données réelles, on s'attend à un kappa un peu plus élevé (les banques échouent aux deux filtres).

**Second avis d'Abdellah Karrouchi.** Le classifieur `logreg_emb` de B et le filtre sémantique de C divergent sur 37 entreprises (9,5 %). Ces 37 entreprises contiennent **15 des 33 erreurs** de la fusion stricte : la relecture humaine des désaccords cible donc efficacement les cas douteux. Dans le tableau, la ligne « relecture » compte ces 37 entreprises comme non conformes tant qu'elles ne sont pas relues : la précision monte un peu (0,963) et le rappel baisse (0,746). C'est le comportement attendu d'une mise en attente, pas une perte définitive.
""")

# =============================================================================================
md(r"""
## 9. Analyse des erreurs

### 9.1 Filtre sémantique : taux de signalement par type d'entreprise (310 non annotées)
""")
code(r"""
typ = v.type_entreprise.loc[test]
tx = pd.concat({"[C] seuil global (retenu)": ev.taux_par_groupe(Q_glob.Q_exclu.loc[test], typ).taux,
                "[C] seuils par catégorie": ev.taux_par_groupe(Q_cat.Q_exclu.loc[test], typ).taux,
                "[B] logreg_emb": ev.taux_par_groupe((p_emb.loc[test] >= .5).astype(int), typ).taux,
                "[B] svm_emb": ev.taux_par_groupe(pd.Series(fit_B["preds"]["svm_emb"], index=test), typ).taux,
                "n": typ.value_counts()}, axis=1)
display(tx)
err = ev.type_erreur(y_test, Q_glob.Q_exclu.loc[test])
ex = pd.DataFrame({"erreur": err, "type": typ, "secteur": v.secteur_vrai.loc[test], "categories_vraies": v.categories_exclues_vraies.loc[test],
                   "detectees": Q_glob.categories_detectees.loc[test], "B_logreg_emb": (p_emb.loc[test] >= .5).astype(int), "z_max": zmax.loc[test].round(2),
                   "cluster_B": cl.loc[test].map(topics.groupe_dominant)})
ex = ex[ex.erreur.isin(["FP", "FN"])].sort_values("erreur")
ex.to_csv(OUT / "09_erreurs_filtre_semantique.csv")
display(ex)
""")
md(r"""
**Lecture.** Deux familles d'erreurs dominent, et les clusters de B aident à les expliquer (sans servir de label) :
- **Faux positifs « jeux vidéo »** : le vocabulaire *gaming, tournaments, players* rapproche les éditeurs de jeux vidéo des requêtes « jeux de hasard ». C'est le confondant prévu dans le corpus : le score par similarité y est sensible (≈ 57 % signalés), alors que la régression logistique sur l'embedding, qui voit tout le contexte du texte, ne s'y trompe pas (0 %).
- **Faux négatifs « finance à intérêt » dans des entreprises mixtes** (restaurants qui accordent des crédits) : l'activité exclue tient en une phrase noyée dans un texte d'une autre nature, et la formulation « originate lines of credit » est éloignée des requêtes bancaires. La piste est d'enrichir les requêtes « finance à intérêt » (crédit à la consommation, financement des clients).

Dans les deux cas, la régression logistique donne la bonne réponse : une règle « second avis » (relecture humaine quand les deux méthodes divergent) est la piste la plus prometteuse pour les données réelles.
""")
md("### 9.2 Lecture des textes en erreur : le passage le plus proche des requêtes")
code(r"""
txt = chunks.set_index("cik")
def passage_cle(cik, cat):
    idx = g[cik]
    sims = (E_chunks[idx] @ Q_emb[cat].T).mean(1)
    t = chunks.text.iloc[idx[int(np.argmax(sims))]]
    # phrase contenant le plus de mots de la catégorie, pour l'affichage
    return t[:350] + "..."
for cik, r in ex.head(8).iterrows():
    cat = (r.detectees.split(";")[0] if r.detectees else Z.loc[cik].idxmax())
    print(f"[{r.erreur}] CIK {cik} | type={r.type} | secteur={r.secteur} | catégorie la plus proche={cat} | z_max={r.z_max}")
    print("   ", passage_cle(cik, cat), "\n")
""")
md(r"""
### 9.3 Fusion : d'où viennent les erreurs de la décision finale ?
""")
code(r"""
pf = pred["fusion stricte Q ET F (retenue)"]
ef = ev.type_erreur(conf_vrai, pf)
cause = pd.Series("", index=Dfus.index)
cause[(ef == "FP") & (Dfus.Q_exclu == 0) & (v.exclue_vraie.loc[Dfus.index] == 1)] = "activité exclue non détectée (Q)"
cause[(ef == "FP") & (cause == "")] = "ratios jugés conformes à tort (R3 borne basse)"
cause[(ef == "FN") & (Dfus.situation == "S5")] = "données financières incomplètes -> À VÉRIFIER"
cause[(ef == "FN") & Dfus.exclue_par_semantique & (cause == "")] = "faux signalement sémantique (Q)"
cause[(ef == "FN") & (cause == "")] = "autre"
display(pd.crosstab(cause[ef.isin(["FP", "FN"])], ef[ef.isin(["FP", "FN"])]))
""")

# =============================================================================================
md(r"""
## 10. Scénario B : données réelles — *données de Mohamed Choukri, pipeline d'intégration*

### 10.1 Contrôle d'interface sur le fichier réel provisoire de Mohamed Choukri
`data/reel/A1_item1_entreprises_PROVISOIRE.csv` est la sortie A1 (Item 1 extrait des 10-K 2025, avant nettoyage A2). On vérifie seulement qu'il est **lisible** par le module (colonnes, CIK, textes) : ce n'est pas la livraison définitive.
""")
code(r"""
RA = iov.RapportValidation()
f_reel = config.DATA_REEL / "A1_item1_entreprises_PROVISOIRE.csv"
if f_reel.exists():
    comp_reel, _ = iov.charger_textes(f_reel, RA)
    brut = pd.read_csv(f_reel, usecols=["cik", "ticker", "sens_group", "is_reserve", "extraction_method"])
    display(RA.tableau())
    print("Entreprises :", len(comp_reel), "| groupes sensibles (échantillonnage de A) :", brut.sens_group.fillna("aucun").value_counts().to_dict())
    print("Remarque : les CIK réels sont des entiers sans zéros de tête après normalisation ->", comp_reel.cik.head(3).tolist())
else:
    print("Fichier réel provisoire absent : rien à contrôler.")
""")
md(r"""
### 10.2 Données financières RÉELLES de Mohamed Choukri (A3 le 20/12, A4 avec les cours le 24/12/2026)

> **Résultats réels.** Cette sous-section travaille sur `data/reel/A4_ratios/ratios.parquet`, livré par Mohamed Choukri le 24/12/2026. Il reprend les 355 entreprises de `financial_clean` (A3 : 10-K 2025 retrouvé dans les Financial Statement Data Sets de la SEC ; 41 autres listées dans `exclusions.csv`) et y ajoute **le nombre d'actions, le cours de clôture au 31/12/2025 et la capitalisation** (étape A4.1). La **variante principale de la norme (capitalisation boursière) est donc calculable**. Les chiffres affichés sont calculés sur ces vraies données, sans rien inventer.

**Adaptation du chargeur au schéma A4** (`io_validation.preparer_ratios_A4`). Les colonnes sont déjà au schéma standard (`debt, cash_inv, interest_income, revenue, shares, price, market_cap, total_assets`). On **ne reprend pas** les tests `pass_*` de A : on recalcule tout avec `aaoifi.calculer_ratios`, puis on compare (contrôle croisé plus bas). Une seule adaptation : la règle de dette `config.POLITIQUE_DETTE_A3` appliquée à `debt_status` (A met 0 pour les 13 « lignes sans valeur », on les garde indéterminées ; la valeur de A reste dans `debt_selon_A`).
""")
code(r"""
from esg_charia import pipeline
DR = config.DATA_REEL / "A3_financier"
outF = pipeline.executer_financier_reel(config.REEL_FINANCES, config.OUTPUTS / "scenario_B_reel" / "financier",
                                        exclusions=DR / "exclusions.csv", provenance="données RÉELLES A4 (Mohamed Choukri)")
print("Fichier financier utilisé :", config.REEL_FINANCES.relative_to(RACINE))
display(outF["validation"].tableau())
print("Hors périmètre financier selon A (exclusions.csv) :", outF["exclusions"].motif_exclusion.value_counts().to_dict())
""")
md(r"""
**Ce que dit la validation.** Les 355 CIK sont présents, uniques, tous retrouvés dans les FSDS, sans valeur négative. Points d'attention, gardés et signalés (rien n'est corrigé en silence) :
- **cours** : 353 entreprises sur 355 ont un cours au 31/12/2025 ; FISN et ENHA n'en ont pas, leur capitalisation reste vide. Pour 14 titres (actions privilégiées, warrants…), A a pris le cours de l'**action ordinaire** (`price_ticker`, ex. USB-PS -> USB) : c'est la bonne valeur pour la capitalisation de l'émetteur ;
- **nombre d'actions** : 9 ne viennent pas des FSDS (5 relevés à la main dans le 10-K, 3 pris sur Yahoo Finance, 1 moyenne pondérée de l'exercice) ;
- **capitalisation ≠ actions × cours** pour 3 micro-capitalisations (KUST, XXII, ELVG) : sans doute un regroupement d'actions (*reverse split*) entre la clôture et le 31/12/2025. On garde la valeur de A et on le signale ;
- **dette « ligne sans valeur »** (13 entreprises) : règle prudente (indéterminée), version de A en sensibilité. Les 63 entreprises **sans aucune ligne de dette au bilan** sont à 0 (décision d'équipe).
""")
code(r"""
display(outF["resume"])
display(outF["par_critere"].pivot(index="critere", columns="variante", values=["passe", "echoue", "non_calculable"]))
fin_r = outF["fin"].set_index("cik")
print("Pourquoi R3 est souvent non calculable : revenus d'intérêts absents =", int(fin_r.interest_income.isna().sum()),
      "| chiffre d'affaires absent =", int(fin_r.revenue.isna().sum()), "| les deux =",
      int((fin_r.interest_income.isna() & fin_r.revenue.isna()).sum()), "sur", len(fin_r))
print("Changement de verdict capitalisation -> actifs :")
display(pd.crosstab(outF["variantes"].AAOIFI_SS21, outF["variantes"].AAOIFI_actifs, rownames=["capitalisation (principale)"], colnames=["actifs"]))
print("Sensibilités (hypothèses, pas des résultats principaux) :")
display(outF["sensibilites"])
plots.distribution_ratios(outF["res"], config.VARIANTES_AAOIFI["AAOIFI_SS21"]["seuils"],
                          "Ratios AAOIFI n°21 (capitalisation au 31/12/2025) - 355 entreprises RÉELLES (10-K 2025)",
                          FIG.parent.parent / "scenario_B_reel" / "financier" / "ratios_capitalisation_REEL.png",
                          note="Données réelles : FSDS de la SEC + cours de clôture au 31/12/2025 (Mohamed Choukri, A4)."); plt.show()
res_actifs = aaoifi.calculer_ratios(outF["fin"], "AAOIFI_actifs")
plots.distribution_ratios(res_actifs, config.VARIANTES_AAOIFI["AAOIFI_actifs"]["seuils"],
                          "Ratios AAOIFI sur le total des actifs (sensibilité) - 355 entreprises RÉELLES",
                          FIG.parent.parent / "scenario_B_reel" / "financier" / "ratios_actifs_REEL.png",
                          note="Données réelles SEC (FSDS, Mohamed Choukri). Base comptable, sans cours."); plt.show()
""")
md(r"""
**Lecture (données réelles).**
- **Variante principale (capitalisation)** : **49 conformes, 177 non conformes, 129 indéterminées** sur 355. Sur la base actifs (sensibilité) : 42 / 174 / 139.
- **R1 et R2 sont presque toujours calculables.** Sur capitalisation, 114 entreprises dépassent 30 % de dette et 93 dépassent 30 % de trésorerie et placements : ces échecs sont **certains**, quel que soit R3.
- **R3 reste le maillon faible** : calculable pour 112 entreprises seulement (209 sans tag de revenus d'intérêts, 48 sans chiffre d'affaires). D'où les 129 « indéterminées » : c'est la règle « un manquant n'est jamais conforme » qui joue. L'hypothèse « intérêts absents = 0 » ferait monter les conformes de 49 à 153 : elle montre l'enjeu, mais un tag absent ne prouve pas l'absence d'intérêts.
- **Le dénominateur compte** : 111 entreprises sur 355 changent de verdict entre capitalisation et actifs. 19 conformes sur capitalisation échouent sur actifs (entreprises dont la bourse valorise beaucoup plus que le bilan), 12 font l'inverse. C'est pourquoi la base actifs est publiée en sensibilité, jamais confondue avec la norme.
- La dette de A (0 pour les 13 « lignes sans valeur ») au lieu de la règle prudente ne change que 2 verdicts (51 conformes au lieu de 49).
""")
md(r"""
#### Contrôle croisé avec les tests de Mohamed Choukri (`pass_r1`, `pass_r2`, `pass_r3` de `ratios.parquet`)
Mohamed Choukri a calculé ses propres tests dans A4.2. On les compare à ceux de notre code, recalculés sur les mêmes variables. Deux codes écrits séparément qui donnent les mêmes verdicts, c'est la meilleure preuve que les formules sont bien appliquées.
""")
code(r"""
display(outF["comparaison_A4"])
ecarts = pd.read_csv(config.OUTPUTS / "scenario_B_reel" / "financier" / "controle_croise_A4_ecarts.csv")
print(len(ecarts), "écarts avec la règle retenue, tous sur", ecarts.test.unique().tolist(), ":",
      sorted(fin_r.loc[ecarts.cik, "statut_dette"].unique()))
""")
md(r"""
**Lecture.** Avec la dette de A, les trois tests sont **identiques pour les 355 entreprises** (0 écart) : les formules, les seuils et l'inégalité stricte sont les mêmes. Avec la règle retenue, les seuls écarts (12, sur R1) sont des entreprises à « ligne de dette sans valeur » : A y met 0 et conclut « R1 passe », nous laissons R1 non calculable (la 13ᵉ, ENHA, n'a pas de cours, donc R1 n'est calculable d'aucun côté).

### 10.3 Textes RÉELS de Mohamed Choukri (A2, `companies.parquet`, reçu le 20/12/2026)
""")
code(r"""
RT = iov.RapportValidation()
comp_r, ch_r = iov.charger_textes(config.REEL_TEXTES, RT)
meta_r = iov.charger_metadonnees_A1(config.REEL_META_A1, RT)
iov.verifier_couverture(RT, pd.Index(comp_r.cik), {"finances A3/A4": fin_r.index, "A1 (400 entreprises)": meta_r.index})
display(RT.tableau())
brut_r = pd.read_parquet(config.REEL_TEXTES, columns=["cik", "n_tokens", "n_tokens_chevauchement"])
par_ent = brut_r.groupby("cik").size()
print(f"{len(brut_r)} passages, {brut_r.cik.nunique()} entreprises ; tokens E5 par passage : médiane {brut_r.n_tokens.median():.0f} "
      f"(min {brut_r.n_tokens.min()}, max {brut_r.n_tokens.max()}) ; passages par entreprise : médiane {par_ent.median():.0f} "
      f"(min {par_ent.min()}, max {par_ent.max()})")
grp = meta_r.reindex(comp_r.cik)["categorie_SIC"].fillna("autre secteur")
print("Groupe SIC attribué par A (plan d'échantillonnage, PAS un label) :", grp.value_counts().to_dict())
""")
md(r"""
**Lecture.** Le fichier est propre : 396 entreprises, 29 396 passages, clé `(cik, section, chunk_id)` unique, aucun texte vide, une seule section (`item_1`). Les passages ont été découpés par A avec le **tokenizer de E5** (environ 180 tokens, chevauchement de 40 au plus), donc ils sont prêts à être encodés par E5 sans dépasser sa limite de 512 tokens.

**Décision d'intégration : qui découpe ?** C'est **A** qui découpe, et B encode les passages de A **tels quels**. La clé commune `(cik, chunk_id)` garantit l'alignement texte ↔ vecteur, que la pipeline vérifie (contrôle « passages embeddés = passages de A, textes identiques »). On évite ainsi deux découpages différents du même texte, comme dans le scénario A où C avait re-découpé (section 3.1).

**Couverture.** Les 355 entreprises de A3 sont toutes dans A2. Les 41 autres ont un texte mais pas de finances exploitables (motif dans `exclusions.csv` : devise non USD, dépôt absent des FSDS…). Elles passent quand même dans le filtre sémantique et la fusion les classe « À VÉRIFIER », ou « EXCLUE » si une activité interdite est détectée : jamais « conforme ».

**Le groupe SIC n'est pas un label.** A a sur-échantillonné 81 entreprises de secteurs sensibles d'après leur code SIC. Le code SIC décrit l'activité **principale déclarée** : il ignore une activité secondaire (une chaîne de restaurants qui vend de l'alcool, un conglomérat avec une filiale d'armement). Il sert seulement de **contrôle de cohérence** : le score sémantique doit être plus élevé sur ces secteurs. Les métriques (précision, rappel, F1) ne seront calculées que sur les **annotations humaines**.

### 10.4 Chaîne complète sur les données réelles (calculs lourds : sur le PC)
Encoder les 29 396 passages avec E5 prend de 30 à 60 minutes sur le processeur d'un PC portable. C'est une étape coûteuse, faite **une seule fois** ; les vecteurs sont ensuite sauvegardés dans `data/reel/embeddings_e5/`. La cellule suivante affiche les résultats réels **s'ils existent**, sinon les commandes à lancer. Aucun chiffre n'est inventé en leur absence.
""")
code(r"""
EMB_R = config.REEL_EMBEDDINGS
if (EMB_R / "chunk_embeddings.npy").exists():
    outR = pipeline.executer(textes=config.REEL_TEXTES, financiers=config.REEL_FINANCES, dossier_embeddings=EMB_R,
                             requetes_npz=D / "embeddings_e5" / "query_embeddings.npz",
                             labels=(config.DATA_REEL / "labels.csv") if (config.DATA_REEL / "labels.csv").exists() else None,
                             seuils_provisoires=OUT / "seuils_semantiques.json", exclusions=DR / "exclusions.csv",
                             meta_A1=config.REEL_META_A1, sortie=config.OUTPUTS / "scenario_B_reel" / "complet",
                             provenance="SCÉNARIO B - données RÉELLES")
    display(outR["validation"].tableau().query("statut != 'OK'"))
    print("Variante AAOIFI de la décision :", outR["variante"])
    display(outR["situations"])
    print("Contrôle de cohérence avec le code SIC (proxy, PAS une évaluation) :")
    display(outR["controle_sic"].round(3))
    if len(outR["evaluation"]):
        display(outR["evaluation"].round(3))
    else:
        print("Pas encore d'annotations réelles : aucune métrique. Fichiers à annoter :",
              "outputs/scenario_B_reel/complet/annotation/a_annoter_A|B|C.csv")
else:
    print("Embeddings E5 réels pas encore calculés : rien n'est affiché (on n'invente pas de résultat).")
    print("Dans le terminal PyCharm, à la racine du projet :")
    print("  python run_pipeline.py reel --encoder          # 1 fois : encode les passages de A (30-60 min), puis scores + fusion")
    print("  python scripts/partie_B_reel.py                # partie B : UMAP + HDBSCAN, K-means, c-TF-IDF, figure")
    print("  python run_pipeline.py reel --labels data/reel/labels.csv   # après l'annotation : seuils appris + métriques")
PB = config.OUTPUTS / "scenario_B_reel" / "partie_B"
if (PB / "clustering_comparaison.csv").exists():
    print("Partie B sur données réelles :")
    display(pd.read_csv(PB / "clustering_comparaison.csv").round(3))
    display(pd.read_csv(PB / "clusters_topics.csv"))
""")
md(r"""
**Ce que les fichiers réels permettront de lire**, une fois la commande lancée sur le PC :
- `validation_interfaces.csv` : tous les contrôles (dimension 768, alignement des passages, couverture des CIK) ;
- `controle_proxy_SIC.csv` : l'AUC du score de chaque catégorie face au groupe SIC de A. Une AUC proche de 0,5 sur une catégorie signalerait des requêtes à revoir **avant** d'annoter ;
- `annotation/a_annoter_A|B|C.csv` : 80 entreprises tirées par niveau de score, dont 15 communes aux trois annotateurs. Chaque ligne donne le début de l'Item 1 et les 3 passages les plus proches d'une requête, **sans indiquer la catégorie** pour ne pas orienter l'annotateur ;
- `resultats_finaux.csv` : décision par entreprise, situation (S1 à S7), motif financier, et groupe SIC affiché à titre indicatif.

**À demander encore à Mohamed Choukri** :
1. Les **revenus d'intérêts** des 209 entreprises sans tag : distinguer « tag absent » de « intérêts nuls », ou essayer d'autres tags (`InvestmentIncomeInterestAndDividend`, `InterestAndOtherIncome`…). C'est ce qui bloque R3 (129 indéterminées).
2. La règle pour les **13 dettes « ligne sans valeur »** : son code met 0, son en-tête dit « indéterminée ».
3. Les **3 capitalisations incohérentes** (KUST, XXII, ELVG : capitalisation ≠ actions × cours, regroupement d'actions ?) et les **2 cours manquants** (FISN, ENHA).
4. Les **9 nombres d'actions hors FSDS** (5 saisis dans le 10-K, 3 Yahoo, 1 moyenne pondérée) : à citer dans la Data Card.
5. Les **32 écarts > 25 %** entre tags et somme du bilan, et les entreprises dont la dette dépasse les actifs : relus ou non ?
""")

md(r"""
### 10.5 Ce que le scénario B attend (formats acceptés)

| Fichier | Colonnes minimales | Contrôles automatiques |
|---|---|---|
| `companies.csv` (ou `.parquet`) de A | `cik, section, chunk_id, text` (+ `company_name, ticker, year`) **ou** `cik, name, item1_text` | CIK numériques et uniques, clé (cik, section, chunk_id) unique, textes vides |
| `ratios.csv` de A | `cik, debt, cash_inv, interest_income, revenue, total_assets` (+ `shares, price, market_cap, impure_income_est`) ou noms français de A3 | colonnes requises, taux de remplissage, valeurs négatives, capitalisation |
| `chunk_embeddings.npy` + `chunks.csv` de B | une ligne de `.npy` par ligne de `chunks.csv` (`cik, chunk_id, text`) | même nombre de lignes, dimension 768, normes, alignement avec les chunks de A |
| `query_embeddings.npz` (C) | 5 catégories × 6 requêtes, même encodeur que B | dimension identique aux chunks |
| `labels.csv` (C, après annotation) | `cik, label_exclu, categorie` | valeurs 0/1, deux classes, ≥ 30 annotations |

Sans `labels.csv` : la pipeline calcule les scores, applique des seuils **provisoires** (ceux du scénario A, marqués comme tels), crée les fichiers `a_annoter_A/B/C.csv` et **ne calcule aucune métrique**.

### 10.6 Test de bout en bout du code du scénario B
Pour vérifier le code avant l'arrivée des vraies données, on fait tourner exactement la fonction du scénario B sur le corpus synthétique **réécrit au format des livrables de A** (`data/synthetique/format_reel/`). Les chiffres obtenus sont donc **simulés**.
""")
code(r"""
from esg_charia import pipeline
outB = pipeline.executer(
    textes=D / "format_reel" / "companies.csv", financiers=D / "format_reel" / "ratios.csv",
    dossier_embeddings=D / "embeddings_e5", requetes_npz=D / "embeddings_e5" / "query_embeddings.npz",
    labels=D / "annotations" / "labels.csv", verite=D / "verite_terrain.csv", clusters=RACINE / "data" / "membre_B" / "donnees_groupe" / "tfidf_svd" / "clusters.csv",
    sortie=config.OUTPUTS / "scenario_A_pipeline_format_reel",
    provenance="TEST du code du scénario B sur le corpus synthétique au format de A (résultats simulés)")
print("Erreurs de validation :", len(outB["validation"].erreurs))
display(outB["situations"])
same = (outB["fusion"].decision == Dfus.decision.loc[outB["fusion"].index]).mean()
print("Même décision que le notebook pas à pas :", round(same, 3))
""")
md(r"""
Commande pour les vraies données, dans le terminal de PyCharm, à la racine du projet :
```
python run_pipeline.py reel --encoder                       # textes, finances et exclusions réels par défaut
python scripts/partie_B_reel.py                             # partie B sur les mêmes vecteurs
# après annotation des fichiers outputs/scenario_B_reel/complet/annotation/a_annoter_*.csv -> data/reel/labels.csv :
python run_pipeline.py reel --labels data/reel/labels.csv
python scripts/partie_B_reel.py --labels data/reel/labels.csv
```
""")

# =============================================================================================
md(r"""
### 10.7 Fichiers d'Abdellah Karrouchi encore sur son PC (à verser dans le dossier partagé)
Le dossier partagé `esg_partie_B/outputs/` ne contient que l'encodeur **TF-IDF+SVD**. Les sorties suivantes, produites par `run_real.py --encoders tfidf_svd e5 minilm` sur le PC de B, manquent ; à copier dans `data/membre_B/donnees_groupe/` (même arborescence) :

| Fichier (dans `outputs/donnees_groupe/`) | Sert à |
|---|---|
| `comparaison_encodeurs.csv` complet (3 lignes : tfidf_svd, e5, minilm) | remplacer la transcription du tableau B2 par le fichier source |
| `e5/embeddings.npy`, `e5/ids.csv`, `e5/chunk_embeddings.npy`, `e5/chunks.csv` | scores du filtre sémantique sur **les** chunks de B (contrat d'interface), ablation de la taille des chunks |
| `e5/clusters.csv`, `e5/clusters_topics.csv`, `e5/fig_umap_2d.png`, `e5/hdbscan_grille.csv`, `e5/clustering_comparaison.csv` | clusters E5 nommés (tableau B3) au lieu des clusters TF-IDF dans l'analyse d'erreurs |
| `e5/bertopic_topics.csv`, `e5/coherence.csv` | tableau B4 depuis la source |
| `e5/classif_cv_imbriquee.csv`, `e5/classif_hors_echantillon.csv`, `e5/classif_erreurs_par_type.csv`, `e5/interpretabilite_mots_tfidf.csv`, `e5/classifier_logreg_emb.joblib`, `e5/echantillon_annote_simule.csv` | tableaux B6 à B8 depuis la source |
| le dossier `minilm/` (mêmes fichiers) | second encodeur neuronal (consigne : comparer au moins deux encodeurs) |
| éventuellement `outputs/synthetic/e5/` et `minilm/` si `run_synthetic.py --encoders ... e5 minilm` a été lancé | corpus synthétique interne |

Une fois versés, aucune ligne de code à changer : `pipeline.executer(dossier_embeddings=".../e5")` lit ces fichiers et les valide (dimension 768, alignement `chunks.csv`).
""")

md(r"""
## 11. Synthèse des résultats (scénario A, corpus synthétique)
""")
code(r"""
def ligne(nom, val, statut): return {"résultat": nom, "valeur": val, "statut": statut}
synth = pd.DataFrame([
    ligne("Interfaces A/B/C : erreurs bloquantes", len(R.erreurs), "vérifié"),
    ligne("[B] ARI HDBSCAN avec E5 (corpus du groupe)", "0,972", "rapport de B (PC de B)"),
    ligne("[B] F1 hors échantillon LR / SVM sur E5 (100 annotées simulées)", "0,979 / 0,983", "rapport de B (PC de B)"),
    ligne("[B] F1 CV logreg_emb sur les 80 annotations humaines", res_cv.set_index("methode").loc["[B] logreg_emb", "F1"], "code de B exécuté ici"),
    ligne("[B] F1 hors échantillon logreg_emb (310)", round(hors.set_index("evaluation").loc["[B] logreg_emb", "F1"], 3), "code de B exécuté ici"),
    ligne("AUC globale du score z_max (390, vérité)", round(ev.roc_auc_score(y_vrai, zmax), 3), "corpus synthétique, vrai modèle E5"),
    ligne("Kappa de Fleiss (15 communes, 3 annotateurs)", round(accord.valeur.iloc[-1], 3), "annotation humaine réelle"),
    ligne("F1 CV 5x10, seuil global retenu (80 annotées)", res_cv.F1.iloc[1], "corpus synthétique, annotations réelles"),
    ligne("F1 hors échantillon, seuil global retenu (310)", round(hors.F1.iloc[1], 3), "corpus synthétique"),
    ligne("Rappel hors échantillon, seuil global retenu (310)", round(hors.rappel.iloc[1], 3), "corpus synthétique"),
    ligne("Filtre financier : conformes / non conformes / indéterminées",
          "/".join(str(int((F.statut_financier == s).sum())) for s in ["conforme", "non_conforme", "indetermine"]), "SIMULÉ"),
    ligne("Verdicts modifiés capitalisation -> actifs", f"{(var_obs.AAOIFI_SS21 != var_obs.AAOIFI_actifs).mean():.1%}", "SIMULÉ"),
    ligne("Fusion stricte : précision / rappel / F1",
          "/".join(f"{eval_fus.iloc[2][m]:.3f}" for m in ["precision", "rappel", "F1"]), "SIMULÉ"),
    ligne("Fusion + relecture des désaccords C/B : précision / rappel / F1",
          "/".join(f"{eval_fus.iloc[3][m]:.3f}" for m in ["precision", "rappel", "F1"]), "SIMULÉ"),
    ligne("Kappa Q / F", round(ev.cohen_kappa_score(q_ok, f_ok), 3), "SIMULÉ"),
    ligne("[RÉEL] Finances A3/A4 : entreprises analysées", len(outF["fin"]), "réel (FSDS + cours au 31/12/2025, Mohamed Choukri)"),
    ligne("[RÉEL] Capitalisation (principale) : conformes / non conformes / indéterminées",
          "/".join(str(int((outF["res"].statut_financier == x).sum())) for x in ["conforme", "non_conforme", "indetermine"]), "réel (R3 souvent non calculable)"),
    ligne("[RÉEL] Base actifs (sensibilité) : conformes / non conformes / indéterminées",
          "/".join(str(int((res_actifs.statut_financier == x).sum())) for x in ["conforme", "non_conforme", "indetermine"]), "réel"),
    ligne("[RÉEL] Verdicts modifiés capitalisation -> actifs", int((outF["variantes"].AAOIFI_SS21 != outF["variantes"].AAOIFI_actifs).sum()), "réel"),
    ligne("[RÉEL] Textes A2 : entreprises / passages", f"{comp_r.cik.nunique()} / {len(ch_r)}", "réel, validé"),
    ligne("[RÉEL] Tests R1-R3 : notre code = ratios.parquet de A", "0 écart avec sa dette (12 écarts R1 = règle des 13 dettes)", "réel, vérifié"),
    ligne("[RÉEL] Filtre sémantique et fusion", "calcul E5 à lancer sur le PC (section 10.4)", "à venir"),
])
synth.to_csv(OUT / "11_synthese.csv", index=False)
synth
""")
md(r"""
### Interprétation

1. **Intégration.** Les livrables des trois membres sont compatibles une fois alignés par CIK ; le seul piège (ordres de lignes différents entre B et C) est neutralisé par construction.
2. **Filtre sémantique.** Avec E5, le maximum des z-scores sépare très bien exclues et non exclues (AUC ≈ 0,99). La normalisation par catégorie améliore légèrement l'AUC (0,986 → 0,991) et le **maximum sur les chunks** fait mieux que la moyenne, surtout pour distinguer les mixtes significatives des marginales (0,912 contre 0,892) : c'est l'argument attendu en faveur du maximum, qui devrait peser davantage sur de vrais 10-K, longs et hétérogènes.
3. **Validation.** L'accord parfait entre annotateurs porte sur 15 cas faciles : il faut l'écrire comme une limite (la simulation avec des cas difficiles donne un Fleiss d'environ 0,55). La règle de seuil a été choisie sur la CV seule ; le test hors échantillon la confirme (rappel ≈ 0,97). Les erreurs restantes sont le confondant **jeux vidéo** et les **mixtes** à activité financière accessoire ; la frontière « marginal / significatif » reste une règle de gestion à écrire dans le guide d'annotation.
4. **Filtre AAOIFI.** Les formules sont vérifiées sur des cas construits à la main et reproduisent exactement le verdict du groupe sur la base actifs ; sur les vraies données, elles redonnent les tests de Mohamed Choukri à 0 écart près. Le choix du dénominateur change le verdict pour une part importante des entreprises : il doit être justifié et la sensibilité publiée. Les données manquantes ne produisent jamais de « conforme ».
5. **Fusion.** Les deux filtres sont faiblement liés (kappa ≈ 0,11) et se complètent : le financier ne voit pas l'activité, le sémantique ne voit pas l'endettement. La règle stricte maximise la précision, ce qui convient à un filtre d'exclusion ; les cas « À VÉRIFIER » sont renvoyés à une relecture humaine.

6. **Apport d'Abdellah Karrouchi.** E5 a été retenu par B sur une comparaison de trois encodeurs (ARI 0,972). UMAP + HDBSCAN retrouve les secteurs, mais la baseline PCA + K-means fait jeu égal sur ce corpus, et l'expérience gaussienne montre que HDBSCAN signale les conglomérats en bruit. Son classifieur, ré-entraîné ici sur les annotations humaines, est le meilleur hors échantillon (SVM F1 0,975), et ses erreurs sont complémentaires de celles du score par similarité. Il sert donc de second avis dans la décision finale.

**Limites.** Corpus synthétique à gabarits (les performances réelles seront plus basses) ; finances brutes simulées ; cours à une date unique ; R3 sans revenus d'activités interdites ; Item 1 seul ; requêtes françaises non testées ; fichiers E5 et MiniLM de B encore sur son PC (section 10.7) : les scores utilisent les chunks de C, et l'analyse d'erreurs utilise les clusters TF-IDF de B.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
Path(__file__).with_name("projet_principal.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("Notebook écrit.")
