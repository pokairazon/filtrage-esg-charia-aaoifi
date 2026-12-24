# Volet financier - données RÉELLES A4 (Mohamed Choukri)

Exécution : 2026-12-24 19:57
Fichier : ratios.parquet (355 entreprises)
Variantes calculables : ['AAOIFI_SS21', 'AAOIFI_actifs', 'MSCI_FTSE_actifs', 'DJIM_SP_cap']
Variante de référence du tableau détaillé : AAOIFI_SS21

## Validation
                                                controle statut                                                                                                                                                                                                                                         detail
                                 Finances : CIK présents     OK                                                                                                                                                                                                                                    0 CIK vides
                                  Finances : CIK uniques     OK                                                                                                                                                                                                                                               
                            Finances A4 : règle de dette     OK                                                                          {'dette_mesuree': 279, 'zero:aucune_ligne_de_dette_au_bilan': 63, 'indeterminee:ligne_de_dette_sans_valeur_exercice': 13} ; 13 dettes de A repassées en indéterminées
          Finances A4 : capitalisation = actions x cours ALERTE                                                                                                                                                                     3 écarts : ['KUST', 'XXII', 'ELVG'] (capitalisation de A gardée, signalée)
            Finances A4 : nombre d'actions issu des FSDS ALERTE                                                                                                                                           9 hors FSDS : {'saisie_manuelle_10K': 5, 'yahoo_get_shares_full': 3, 'moyenne_ponderee_exercice': 1}
                       Finances A4 : cours au 31/12/2025 ALERTE                                                                                                                                                                                                        353/355 ; sans cours : ['FISN', 'ENHA']
Finances A4 : cours pris sur une autre ligne de cotation     OK 14 (actions privilégiées, warrants... -> action ordinaire) : USB-PS->USB, STT-PG->STT, BUSEP->BUSE, CFG-PI->CFG, DCOM-P->DCOM, PPLC->PPL, RWTS->RWT, WTFCN->WTFC, ACR-PD->ACR, AMH-PH->AMH, GOOGM->GOOGL, NE-WT->NE, ENHA->APAD, SKYD-WT->SKYD
                            Finances : colonnes requises     OK                                                                                                                                                                                                                                manquantes : []
                          Finances : taux de remplissage     OK                                                                {'debt': 0.963, 'cash_inv': 1.0, 'interest_income': 0.411, 'impure_income_est': 0.0, 'revenue': 0.865, 'shares': 1.0, 'price': 0.994, 'market_cap': 0.994, 'total_assets': 1.0}
                       Finances : aucune valeur négative     OK                                                                                                                                                                                                                                  0 valeurs < 0
                    Finances : capitalisation disponible     OK                                                                                                                                                                                       sans capitalisation, seule la base actifs est calculable

## Statut par variante
        variante                                                                                    libelle  conforme  non_conforme  indetermine  calculable
     AAOIFI_SS21         AAOIFI SS n°21 - capitalisation boursière, 30 % / 30 % / 5 % (variante principale)        49           177          129        True
   AAOIFI_actifs            Seuils AAOIFI, dénominateur = total des actifs (décision d'équipe, sensibilité)        42           174          139        True
MSCI_FTSE_actifs     Type MSCI / FTSE - total des actifs, 33,33 % / 33,33 % / 5 % (interprétation d'indice)        47           158          150        True
     DJIM_SP_cap Type DJIM / S&P (depuis 2023) - capitalisation, dette 33 %, pas de critère trésorerie, 5 %        59           126          170        True

## Par critère
        variante critere  passe  echoue  non_calculable
     AAOIFI_SS21      r1    227     114              14
     AAOIFI_SS21      r2    260      93               2
     AAOIFI_SS21      r3     87      25             243
   AAOIFI_actifs      r1    242     100              13
   AAOIFI_actifs      r2    283      72               0
   AAOIFI_actifs      r3     87      25             243
MSCI_FTSE_actifs      r1    251      91              13
MSCI_FTSE_actifs      r2    292      63               0
MSCI_FTSE_actifs      r3     87      25             243
     DJIM_SP_cap      r1    236     105              14
     DJIM_SP_cap      r3     87      25             243

## Sensibilités (hypothèses, pas des résultats principaux)
                                                     hypothese  non_conforme  indetermine  conforme
                                                 règle retenue           177          129        49
dette = dette_finale de A (0 aussi pour « ligne sans valeur »)           177          127        51
         R3 : revenus d'intérêts absents comptés 0 (hypothèse)           177           25       153

## Hors périmètre selon A : 41 entreprises
motif_exclusion
instrument_non_ordinaire         16
actifs_inferieurs_a_1,000,000    16
depot_absent_des_fsds             5
actifs_nuls_ou_absents            2
devise_non_usd                    1
dette_indeterminee                1

## Contrôle croisé avec les tests pass_* de ratios.parquet (A4, Mohamed Choukri)
                   calcul    test  identiques  ecarts
dette de A (debt_selon_A) pass_r1         355       0
dette de A (debt_selon_A) pass_r2         355       0
dette de A (debt_selon_A) pass_r3         355       0
            règle retenue pass_r1         343      12
            règle retenue pass_r2         355       0
            règle retenue pass_r3         355       0