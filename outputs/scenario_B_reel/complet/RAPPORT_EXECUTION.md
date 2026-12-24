# Résultats de la pipeline - SCÉNARIO B - données réelles (SEC EDGAR, Mohamed Choukri)

Exécution : 2026-12-24 20:35
Textes : companies.parquet
Finances : ratios.parquet (brut)
Embeddings : embeddings_e5
Seuils sémantiques : PROVISOIRES (transférés du scénario synthétique) : à remplacer après annotation

## Validation des interfaces
                                                    controle  statut                                                                                                                                                                                                                                          detail
0                                 Textes : filtre de section      OK                                                                                                                                                                                                           section=item_1 : 29396/29396 passages
1               Textes : clé (cik, section, chunk_id) unique      OK                                                                                                                                                                                                                               0 doublons de clé
2                                    Textes : format reconnu      OK                                                                                                                                                                                                                   chunks A2 (companies.parquet)
3                                      Textes : CIK présents      OK                                                                                                                                                                                                                                     0 CIK vides
4                                       Textes : CIK uniques      OK                                                                                                                                                                                                                                                
5                                 Textes : aucun Item 1 vide      OK                                                                                                                                                                                        0 entreprises sans texte (écartées du filtre sémantique)
6                           Textes : longueur médiane (mots)      OK                                                                                                                                                                                         7092 mots (passages concaténés, chevauchements compris)
7                                    Finances : CIK présents      OK                                                                                                                                                                                                                                     0 CIK vides
8                                     Finances : CIK uniques      OK                                                                                                                                                                                                                                                
9                               Finances A4 : règle de dette      OK                                                                           {'dette_mesuree': 279, 'zero:aucune_ligne_de_dette_au_bilan': 63, 'indeterminee:ligne_de_dette_sans_valeur_exercice': 13} ; 13 dettes de A repassées en indéterminées
10            Finances A4 : capitalisation = actions x cours  ALERTE                                                                                                                                                                      3 écarts : ['KUST', 'XXII', 'ELVG'] (capitalisation de A gardée, signalée)
11              Finances A4 : nombre d'actions issu des FSDS  ALERTE                                                                                                                                            9 hors FSDS : {'saisie_manuelle_10K': 5, 'yahoo_get_shares_full': 3, 'moyenne_ponderee_exercice': 1}
12                         Finances A4 : cours au 31/12/2025  ALERTE                                                                                                                                                                                                         353/355 ; sans cours : ['FISN', 'ENHA']
13  Finances A4 : cours pris sur une autre ligne de cotation      OK  14 (actions privilégiées, warrants... -> action ordinaire) : USB-PS->USB, STT-PG->STT, BUSEP->BUSE, CFG-PI->CFG, DCOM-P->DCOM, PPLC->PPL, RWTS->RWT, WTFCN->WTFC, ACR-PD->ACR, AMH-PH->AMH, GOOGM->GOOGL, NE-WT->NE, ENHA->APAD, SKYD-WT->SKYD
14                              Finances : colonnes requises      OK                                                                                                                                                                                                                                 manquantes : []
15                            Finances : taux de remplissage      OK                                                                 {'debt': 0.963, 'cash_inv': 1.0, 'interest_income': 0.411, 'impure_income_est': 0.0, 'revenue': 0.865, 'shares': 1.0, 'price': 0.994, 'market_cap': 0.994, 'total_assets': 1.0}
16                         Finances : aucune valeur négative      OK                                                                                                                                                                                                                                   0 valeurs < 0
17                      Finances : capitalisation disponible      OK                                                                                                                                                                                        sans capitalisation, seule la base actifs est calculable
18  Embeddings chunks : même nombre de lignes que chunks.csv      OK                                                                                                                                                                                                                 29396 vecteurs / 29396 passages
19                             Embeddings chunks : dimension      OK                                                                                                                                                                                        dim=768 (attendu 768 pour intfloat/multilingual-e5-base)
20                      Embeddings chunks : normés (norme 1)      OK                                                                                                                                                                                                                    normes dans [1.0000, 1.0000]
21               Embeddings chunks : aucune valeur manquante      OK                                                                                                                                                                                                                                                
22            Embeddings chunks : clé (cik, chunk_id) unique      OK                                                                                                                                                                                                                                                
23                         Requêtes : 5 catégories attendues      OK                                                                                                                                                               trouvées : ['alcool', 'armement', 'finance_a_interet', 'jeux_de_hasard', 'tabac']
24                  Requêtes : même dimension que les chunks      OK                                                                                                                                                                                                                              dimension(s) {768}
25                     Métadonnées A1 : groupes SIC reconnus      OK                                                                                                                                                   {'alcool': 22, 'jeux_casinos': 22, 'finance_conventionnelle': 21, 'armement': 12, 'tabac': 4}
26         Exclusions A3 : tickers retrouvés dans les textes      OK                                                                                                                                                                                                                              0 tickers sans CIK
27                                 Couverture CIK : finances  ALERTE                                                                                                                                             41 CIK de référence absents, 0 CIK inconnus (ex. absents : [16875, 62362, 102752, 774415, 1076930])
28                      Couverture CIK : chunks embeddés (B)      OK                                                                                                                                                                                                      0 CIK de référence absents, 0 CIK inconnus
29          Alignement chunks B <-> chunks A (cik, chunk_id)      OK                                                                                                                                                                                                                  0 passages de B absents chez A
30                     Alignement chunks : textes identiques      OK                                                                                                                                               100.0% identiques (si < 100 % : B a re-découpé les textes, les embeddings restent valides pour B)

## Situations de la fusion
situation   decision                                                                        description   n  part
       S1   CONFORME                                         aucune activité exclue et ratios conformes  34 0.086
       S2     EXCLUE  activité exclue détectée, ratios conformes : exclue par le seul filtre sémantique  15 0.038
       S3     EXCLUE aucune activité exclue, ratios non conformes : exclue par le seul filtre financier 109 0.275
       S4     EXCLUE              activité exclue et ratios non conformes : exclue par les deux filtres  68 0.172
       S5 À VÉRIFIER                            aucune activité exclue, données financières incomplètes 124 0.313
       S6     EXCLUE                          activité exclue détectée, données financières incomplètes  46 0.116

## Variantes AAOIFI (décision prise sur : AAOIFI_SS21)
        variante                                                                                    libelle  conforme  non_conforme  indetermine
     AAOIFI_SS21         AAOIFI SS n°21 - capitalisation boursière, 30 % / 30 % / 5 % (variante principale)        49           177          129
   AAOIFI_actifs            Seuils AAOIFI, dénominateur = total des actifs (décision d'équipe, sensibilité)        42           174          139
MSCI_FTSE_actifs     Type MSCI / FTSE - total des actifs, 33,33 % / 33,33 % / 5 % (interprétation d'indice)        47           158          150
     DJIM_SP_cap Type DJIM / S&P (depuis 2023) - capitalisation, dette 33 %, pas de critère trésorerie, 5 %        59           126          170

## Contrôle de cohérence avec le code SIC de A1 (proxy, PAS une évaluation)
        categorie  n_groupe_SIC  AUC_score_z_vs_groupe_SIC (proxy)  part_du_groupe_signalee_par_Q
           alcool            22                              0.941                          0.864
         armement            12                              0.926                          0.750
finance_a_interet            21                              0.917                          0.667
   jeux_de_hasard            22                              0.785                          0.545
            tabac             4                              0.999                          1.000
   toutes (z_max)            81                              0.809                          0.716

## Évaluation
Aucune référence (ni annotation ni vérité) : AUCUNE métrique n'est calculée. Annoter les fichiers annotation/a_annoter_*.csv puis relancer avec --labels.