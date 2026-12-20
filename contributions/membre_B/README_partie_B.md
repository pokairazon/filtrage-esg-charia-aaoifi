# Partie B — NLP & Machine Learning (Membre B : Abdellah)

Projet : *Filtrage ESG et conformité charia par embeddings de rapports d'entreprises.*
Ce dossier contient la **v1 du code de la partie B**, testée de bout en bout sur données synthétiques.

## 1. Lancer

```bash
pip install -r requirements.txt
python run_synthetic.py --fast            # ~1 min, test rapide
python run_synthetic.py                   # ~2 min, version complète (5 graines, CV 5×10)
python run_synthetic.py --encoders tfidf_svd e5 minilm   # + les 2 encodeurs neuronaux (internet au 1er lancement)

# quand A aura livré companies.parquet (et C labels.csv) :
python run_real.py --companies data/interim/companies.parquet --labels data/processed/labels.csv
```

## 1 bis. Sous PyCharm (pas à pas)

1. **File > Open** -> choisis le dossier `esg_partie_B` dézippé.
2. **Settings > Project > Python Interpreter > Add Interpreter > Virtualenv** (Python 3.10 à 3.12) -> OK.
3. Onglet **Terminal** de PyCharm (en bas), tape : `pip install -r requirements.txt`
   (sentence-transformers installe aussi PyTorch : ~1 Go, 5 à 10 min la première fois).
4. Clic droit sur `run_real.py` -> **Modify Run Configuration** -> champ *Parameters* :
   `--companies data/raw/companies.csv --truth data/raw/verite.csv --encoders tfidf_svd e5 minilm --out outputs/donnees_groupe --min-cluster-size 8`
   puis **Run**. Au premier lancement, e5 et MiniLM se téléchargent tout seuls depuis Hugging Face (≈ 1,1 Go
   au total, mis en cache dans `~/.cache/huggingface`) ; les fois suivantes, plus rien à télécharger.
5. Résultats : `outputs/donnees_groupe/comparaison_encodeurs.csv` (+ un dossier par encodeur).

Sans GPU, compte ~5 à 15 min pour encoder les 390 entreprises avec e5.

## 1 ter. Données du groupe (`data/raw/`)

`companies.csv` (cik, name, item1_text), `ratios.csv` (pour A/C, pas utilisé par B) et `verite.csv`
(secteur_vrai, type_entreprise, exclue_vraie). Ce sont des données **synthétiques** (390 entreprises,
13 secteurs) : la vérité permet de calculer l'ARI et de simuler un échantillon annoté de 100 entreprises.

## 2. Ce que fait chaque fichier

| Fichier | Rôle | Section du rapport |
|---|---|---|
| `src/synth.py` | génère (a) un corpus de faux « Item 1 » à vérité connue, (b) des embeddings gaussiens | 1.5, 2.4 |
| `src/embed.py` | découpage en chunks, 3 encodeurs (TF-IDF+SVD, e5, MiniLM), agrégation par entreprise, sauvegarde | 1.4 |
| `src/cluster.py` | UMAP, HDBSCAN, baseline PCA+K-means, grille d'hyperparamètres, c-TF-IDF, BERTopic, cohérence c_v / NPMI | 2 |
| `src/classify.py` | baseline + 3 modèles, CV imbriquée, test hors échantillon, interprétabilité, analyse d'erreurs | 4.3, 4.4 |
| `src/plots.py` | figures du rapport | — |
| `run_synthetic.py` / `run_real.py` | enchaînent tout, écrivent les CSV/PNG dans `outputs/` ou `data/processed/` | — |

**Livrables produits (contrat avec A et C)** dans `<sortie>/<encodeur>/` :
`embeddings.npy` + `ids.csv` (une ligne par entreprise, même ordre), `chunk_embeddings.npy` + `chunks.csv`
(pour la similarité « max sur les chunks » de C), `clusters.csv`, `clusters_topics.csv`, `bertopic_topics.csv`,
`coherence.csv`, `classifier_logreg_emb.joblib`.

## 3. Comprendre la chaîne en 5 idées

1. **Embedding** = un texte devient un vecteur ; deux textes de sens proche ont des vecteurs proches.
   On normalise (norme 1), donc *produit scalaire = similarité cosinus*.
2. **Chunks** : e5 ne lit que 512 tokens (~350 mots). Un Item 1 de 5 000 mots est coupé en morceaux de
   ~200 mots qui se chevauchent de 40 mots. L'entreprise = **moyenne** de ses chunks (pour clusters et
   classifieur). On garde aussi chaque chunk car la moyenne *dilue* une activité minoritaire.
3. **UMAP puis HDBSCAN** : en 768 dimensions les distances se ressemblent toutes ; UMAP projette en 5D en
   gardant les voisins proches, puis HDBSCAN cherche des zones denses, trouve seul le nombre de groupes
   et peut répondre « bruit ». Baseline du cours : PCA + K-means (k choisi par la silhouette).
4. **c-TF-IDF / BERTopic** nomme les clusters : un mot fréquent dans *un seul* cluster pèse lourd, un mot
   présent partout (« company ») est écrasé. La **cohérence c_v** se lit *par comparaison* à des topics tirés au hasard.
5. **Classifieur léger** : régression logistique sur l'embedding. Le paramètre **C** = inverse de la force de
   régularisation (petit C = modèle prudent). On le choisit par **CV imbriquée** : la boucle interne choisit C,
   la boucle externe mesure la performance sur des plis jamais vus -> pas de fuite.

## 4. Résultats sur données synthétiques (encodeur TF-IDF+SVD, graine 42)

**Embeddings gaussiens (8 clusters, dim 768, 5 graines)** — ARI moyen :

| bruit r | 2 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|
| UMAP + HDBSCAN | 1.00 | 0.98 | 0.69 | 0.13 | 0.02 |
| PCA + K-means (baseline) | 1.00 | 1.00 | 0.98 | 0.77 | 0.08 |

Avec 30 % d'entreprises « mixtes » (r = 4), l'ARI sur les entreprises pures reste à 0.88 et 23 % des mixtes
partent en bruit : HDBSCAN *signale* les conglomérats au lieu de les forcer dans un groupe.

**Corpus textuel (390 entreprises, 13 secteurs)** :
- UMAP+HDBSCAN : 14 clusters, 0 % bruit, ARI 0.97 (les jeux vidéo sont scindés en 2). PCA+K-means : ARI 0.99.
- Jeux vidéo et jeux de hasard restent dans des clusters séparés (le confondant « gaming » ne contamine pas).
- Cohérence c_v : 0.94 (c-TF-IDF) et 0.86 (BERTopic sur chunks) contre 0.41 pour des topics aléatoires.
- Classifieur, CV imbriquée 5×10 sur 100 entreprises annotées (F1) : dummy 0.48, SVM 0.90, LR embeddings 0.92,
  LR TF-IDF 0.93. Hors échantillon (290 entreprises) : F1 0.96 à 0.97.
- **Analyse d'erreurs** : les mixtes significatives (35 % du texte) ne sont détectées qu'à 38–50 % par les
  classifieurs sur l'embedding moyen -> c'est exactement le cas où le score « max sur les chunks » de C est utile.

**Lecture honnête** : sur ces données simples, la baseline PCA+K-means fait *aussi bien ou mieux* que
UMAP+HDBSCAN. C'est un résultat à écrire tel quel dans le rapport ; l'intérêt de HDBSCAN (bruit, pas de k à fixer)
se jugera sur les vraies données, plus hétérogènes. Attention aussi : la silhouette calculée dans l'espace UMAP
n'est pas comparable à celle calculée dans l'espace PCA.

## 5. Hypothèses (à valider)

- `companies.parquet` de A contient `cik`, `name`, `item1` (et si possible `sic`). Le découpage en chunks est
  fait ici, avec une taille adaptée à chaque encodeur (MiniLM ne lit que 128 tokens -> chunks de 80 mots).
- `labels.csv` de C suit l'annexe C : `cik, label_exclu, categorie, annotateur, remarque` ; vote majoritaire si
  plusieurs annotateurs, « à revoir » écartés.
- Encodeur retenu par défaut : multilingual-e5-base ; comparé à MiniLM multilingue et à la baseline TF-IDF+SVD
  (consigne : au moins deux encodeurs).
- Ces encodeurs neuronaux n'ont pas pu tourner ici (téléchargement Hugging Face impossible) : à lancer sur ta machine.
