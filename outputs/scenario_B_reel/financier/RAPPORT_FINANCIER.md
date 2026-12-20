# Volet financier - données RÉELLES A3 (Mohamed Choukri)

Exécution : 2026-12-20 23:08
Fichier : financial_clean.parquet (355 entreprises)
Variantes calculables : ['AAOIFI_actifs', 'MSCI_FTSE_actifs']
Variante de référence du tableau détaillé : AAOIFI_actifs

## Validation
                                   controle statut                                                                                                                                                                        detail
                    Finances : CIK présents     OK                                                                                                                                                                   0 CIK vides
                     Finances : CIK uniques     OK                                                                                                                                                                              
Finances A3 : lignes marquées exclues par A     OK                                                                                                                            0 lignes avec motif_exclusion (gardées, signalées)
               Finances A3 : règle de dette     OK                  {'dette_mesuree': 279, 'zero:aucune_ligne_de_dette_au_bilan': 63, 'indeterminee:ligne_de_dette_sans_valeur_exercice': 13} ; 13 écarts avec dette_finale de A
   Finances A3 : dépôt trouvé dans les FSDS     OK                                                                                                                                                              0 dépôts absents
               Finances : colonnes requises     OK                                                                                                                                                               manquantes : []
             Finances : taux de remplissage     OK {'debt': 0.963, 'cash_inv': 1.0, 'interest_income': 0.411, 'impure_income_est': 0.0, 'revenue': 0.865, 'shares': 0.992, 'price': 0.0, 'market_cap': 0.0, 'total_assets': 1.0}
          Finances : aucune valeur négative     OK                                                                                                                                                                 0 valeurs < 0
       Finances : capitalisation disponible ALERTE                                                                                                                      sans capitalisation, seule la base actifs est calculable

## Statut par variante
        variante                                                                                    libelle  conforme  non_conforme  indetermine  calculable
     AAOIFI_SS21         AAOIFI SS n°21 - capitalisation boursière, 30 % / 30 % / 5 % (variante principale)         0            25          330       False
   AAOIFI_actifs            Seuils AAOIFI, dénominateur = total des actifs (décision d'équipe, sensibilité)        42           174          139        True
MSCI_FTSE_actifs     Type MSCI / FTSE - total des actifs, 33,33 % / 33,33 % / 5 % (interprétation d'indice)        47           158          150        True
     DJIM_SP_cap Type DJIM / S&P (depuis 2023) - capitalisation, dette 33 %, pas de critère trésorerie, 5 %         0            25          330       False

## Par critère
        variante critere  passe  echoue  non_calculable
     AAOIFI_SS21      r1      0       0             355
     AAOIFI_SS21      r2      0       0             355
     AAOIFI_SS21      r3     87      25             243
   AAOIFI_actifs      r1    242     100              13
   AAOIFI_actifs      r2    283      72               0
   AAOIFI_actifs      r3     87      25             243
MSCI_FTSE_actifs      r1    251      91              13
MSCI_FTSE_actifs      r2    292      63               0
MSCI_FTSE_actifs      r3     87      25             243
     DJIM_SP_cap      r1      0       0             355
     DJIM_SP_cap      r3     87      25             243

## Sensibilités (hypothèses, pas des résultats principaux)
                                                     hypothese  non_conforme  indetermine  conforme
                                                 règle retenue           174          139        42
dette = dette_finale de A (0 aussi pour « ligne sans valeur »)           174          137        44
         R3 : revenus d'intérêts absents comptés 0 (hypothèse)           174           37       144

## Hors périmètre selon A : 41 entreprises
motif_exclusion
instrument_non_ordinaire         16
actifs_inferieurs_a_1,000,000    16
depot_absent_des_fsds             5
actifs_nuls_ou_absents            2
devise_non_usd                    1
dette_indeterminee                1