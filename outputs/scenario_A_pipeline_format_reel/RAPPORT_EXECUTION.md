# Résultats de la pipeline - TEST du code du scénario B sur le corpus synthétique au format de A (résultats simulés)

Exécution : 2026-12-20 22:51
Textes : companies.csv
Finances : ratios.csv (brut)
Embeddings : embeddings_e5
Seuils sémantiques : appris sur les annotations (F1 max, mode global)

## Validation des interfaces
                                                    controle statut                                                                                                                                                                          detail
0                                 Textes : filtre de section     OK                                                                                                                                               section=item_1 : 801/801 passages
1               Textes : clé (cik, section, chunk_id) unique     OK                                                                                                                                                               0 doublons de clé
2                                    Textes : format reconnu     OK                                                                                                                                                       chunks A2 (companies.csv)
3                                      Textes : CIK présents     OK                                                                                                                                                                     0 CIK vides
4                                       Textes : CIK uniques     OK                                                                                                                                                                                
5                                 Textes : aucun Item 1 vide     OK                                                                                                                        0 entreprises sans texte (écartées du filtre sémantique)
6                           Textes : longueur médiane (mots)     OK                                                                                                                          512 mots (passages concaténés, chevauchements compris)
7                                    Finances : CIK présents     OK                                                                                                                                                                     0 CIK vides
8                                     Finances : CIK uniques     OK                                                                                                                                                                                
9                               Finances : colonnes requises     OK                                                                                                                                                                 manquantes : []
10                            Finances : taux de remplissage     OK  {'debt': 0.979, 'cash_inv': 1.0, 'interest_income': 0.946, 'impure_income_est': 0.0, 'revenue': 0.99, 'shares': 1.0, 'price': 0.941, 'market_cap': 0.941, 'total_assets': 1.0}
11                         Finances : aucune valeur négative     OK                                                                                                                                                                   0 valeurs < 0
12                      Finances : capitalisation disponible     OK                                                                                                                        sans capitalisation, seule la base actifs est calculable
13  Embeddings chunks : même nombre de lignes que chunks.csv     OK                                                                                                                                                     801 vecteurs / 801 passages
14                             Embeddings chunks : dimension     OK                                                                                                                        dim=768 (attendu 768 pour intfloat/multilingual-e5-base)
15                      Embeddings chunks : normés (norme 1)     OK                                                                                                                                                    normes dans [1.0000, 1.0000]
16               Embeddings chunks : aucune valeur manquante     OK                                                                                                                                                                                
17            Embeddings chunks : clé (cik, chunk_id) unique     OK                                                                                                                                                                                
18                         Requêtes : 5 catégories attendues     OK                                                                                               trouvées : ['alcool', 'armement', 'finance_a_interet', 'jeux_de_hasard', 'tabac']
19                  Requêtes : même dimension que les chunks     OK                                                                                                                                                              dimension(s) {768}
20                                 Couverture CIK : finances     OK                                                                                                                                      0 CIK de référence absents, 0 CIK inconnus
21                      Couverture CIK : chunks embeddés (B)     OK                                                                                                                                      0 CIK de référence absents, 0 CIK inconnus
22          Alignement chunks B <-> chunks A (cik, chunk_id)     OK                                                                                                                                                  0 passages de B absents chez A
23                     Alignement chunks : textes identiques     OK                                                                               100.0% identiques (si < 100 % : B a re-découpé les textes, les embeddings restent valides pour B)
24                                      Labels : valeurs 0/1     OK                                                                                                                                                                                
25                          Labels : au moins 30 annotations     OK                                                                                                                                                                  80 annotations
26                           Labels : deux classes présentes     OK                                                                                                                                                                  {1: 50, 0: 30}

## Situations de la fusion
situation   decision                                                                        description   n  part
       S1   CONFORME                                         aucune activité exclue et ratios conformes 115 0.295
       S2     EXCLUE  activité exclue détectée, ratios conformes : exclue par le seul filtre sémantique  86 0.221
       S3     EXCLUE aucune activité exclue, ratios non conformes : exclue par le seul filtre financier  69 0.177
       S4     EXCLUE              activité exclue et ratios non conformes : exclue par les deux filtres  79 0.203
       S5 À VÉRIFIER                            aucune activité exclue, données financières incomplètes  19 0.049
       S6     EXCLUE                          activité exclue détectée, données financières incomplètes  22 0.056

## Variantes AAOIFI (décision prise sur : AAOIFI_SS21)
        variante                                                                                    libelle  conforme  non_conforme  indetermine
     AAOIFI_SS21         AAOIFI SS n°21 - capitalisation boursière, 30 % / 30 % / 5 % (variante principale)       201           148           41
   AAOIFI_actifs            Seuils AAOIFI, dénominateur = total des actifs (décision d'équipe, sensibilité)       164           211           15
MSCI_FTSE_actifs     Type MSCI / FTSE - total des actifs, 33,33 % / 33,33 % / 5 % (interprétation d'indice)       192           181           17
     DJIM_SP_cap Type DJIM / S&P (depuis 2023) - capitalisation, dette 33 %, pas de critère trésorerie, 5 %       236           109           45

## Évaluation
                                                            evaluation   n  positifs  VP  FP  FN  VN  accuracy  precision  rappel    F1   AUC
Q vs annotations (seuils appris sur ces mêmes annotations : optimiste)  80        50  47   1   3  29     0.950      0.979   0.940 0.959 0.981
                                               Q vs vérité SYNTHÉTIQUE 390       170 166  21   4 199     0.936      0.888   0.976 0.930 0.991