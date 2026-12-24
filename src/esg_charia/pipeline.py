"""
Pipeline générique (scénario B, données réelles ; testée sur le corpus synthétique mis au format A).

    textes (A) ─┐
                ├─> validation ─> scores cosinus (C) ─> normalisation ─> seuils ─> Q ─┐
    embeddings (B) ┘                                                               ├─> fusion ─> résultats
    finances (A) ──> validation ─> ratios AAOIFI (variante principale + variantes) ─> F ┘
    labels (C, optionnel) ─> seuils appris + évaluation ; sinon échantillon à annoter + seuils provisoires

Aucun résultat n'est inventé : sans annotation, aucune métrique n'est calculée et les seuils sont
marqués « provisoires ».
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import aaoifi, config, evaluation, fusion, semantic
from .io_validation import (RapportValidation, charger_chunk_embeddings, charger_financiers, charger_textes,
                            lire_table, normaliser_cik, verifier_couverture)


def charger_requetes_npz(chemin, rapport: RapportValidation, dim=config.DIM_ENCODEUR) -> dict:
    q = np.load(chemin)
    Q = {k: q[k] for k in q.files}
    rapport.ajouter("Requêtes : 5 catégories attendues", set(Q) == set(config.CATEGORIES), f"trouvées : {sorted(Q)}")
    dims = {v.shape[1] for v in Q.values()}
    rapport.ajouter("Requêtes : même dimension que les chunks", dims == {dim}, f"dimension(s) {dims}")
    return Q


def charger_labels(chemin, rapport: RapportValidation) -> pd.DataFrame:
    lab = lire_table(chemin)
    lab["cik"] = normaliser_cik(lab["cik"])
    lab = lab.set_index("cik")
    rapport.ajouter("Labels : valeurs 0/1", set(lab.label_exclu.dropna().astype(int)) <= {0, 1}, "")
    rapport.ajouter("Labels : au moins 30 annotations", len(lab) >= 30, f"{len(lab)} annotations", bloquant=False)
    rapport.ajouter("Labels : deux classes présentes", lab.label_exclu.nunique() == 2, str(lab.label_exclu.value_counts().to_dict()))
    if "categorie" not in lab:
        lab["categorie"] = ""
    return lab[["label_exclu", "categorie"]].assign(label_exclu=lambda d: d.label_exclu.astype(int))


def creer_echantillon_annotation(z_max: pd.Series, companies: pd.DataFrame, dossier, n=(32, 24, 24), n_communs=15,
                                 seed=config.SEED, passages: pd.Series | None = None, max_car=3000) -> pd.Index:
    """Échantillon stratifié par score (25 % hauts / 35 % moyens / 40 % bas), comme dans le notebook du
    Ranya Chebani, avec un sous-ensemble commun aux 3 annotateurs. N'écrase JAMAIS des fichiers existants."""
    dossier = Path(dossier)
    if all((dossier / f"a_annoter_{w}.csv").exists() for w in "ABC"):
        return pd.Index(pd.read_csv(dossier / "echantillon_scores.csv")["cik"])
    s = z_max.sort_values(ascending=False)
    k1, k2 = int(0.25 * len(s)), int(0.60 * len(s))
    rng = np.random.default_rng(seed)
    pick = (list(rng.choice(s.index[:k1], min(n[0], k1), replace=False))
            + list(rng.choice(s.index[k1:k2], min(n[1], k2 - k1), replace=False))
            + list(rng.choice(s.index[k2:], min(n[2], len(s) - k2), replace=False)))
    base = companies.set_index("cik").loc[pick, ["name", "item1_text"]].copy()
    # Une cellule Excel est limitée à 32 767 caractères : on donne le début de l'Item 1 et, si disponibles,
    # les passages les plus proches des requêtes (le texte complet reste dans companies.parquet).
    base["item1_text"] = base["item1_text"].str.slice(0, max_car)
    base = base.rename(columns={"item1_text": f"debut_item1_{max_car}_car"})
    if passages is not None:
        base["passages_cles"] = passages.reindex(base.index).fillna("")
    for c in ["label_exclu", "categorie", "remarque"]:
        base[c] = ""
    common = list(rng.choice(pick, min(n_communs, len(pick)), replace=False))
    parts = np.array_split(rng.permutation([c for c in pick if c not in set(common)]), 3)
    dossier.mkdir(parents=True, exist_ok=True)
    for k, w in enumerate("ABC"):
        out = base.loc[common + list(parts[k])].copy()
        out["annotateur"] = w
        out.sample(frac=1, random_state=k).to_csv(dossier / f"a_annoter_{w}.csv", encoding="utf-8-sig")
    pd.Series(common, name="cik").to_csv(dossier / "echantillon_commun.csv", index=False)
    z_max.loc[pick].rename("score_z_max").to_csv(dossier / "echantillon_scores.csv")
    return pd.Index(pick)


def executer(textes, financiers, dossier_embeddings, requetes_npz, sortie, labels=None, seuils_provisoires=None,
             verite=None, clusters=None, provenance="données réelles", zone_grise=None, cours=None,
             exclusions=None, variante=None, meta_A1=None) -> dict:
    """Exécute toute la chaîne et écrit les résultats dans `sortie`. Retourne un dictionnaire d'objets.

    cours      : fichier de cours A4.1 (ajoute la capitalisation) ;
    exclusions : exclusions.csv de A3 (entreprises sans finances exploitables, motif conservé) ;
    variante   : variante AAOIFI de la décision. Par défaut la variante principale si la capitalisation
                 existe, sinon AAOIFI_actifs (signalé dans la validation et dans le rapport) ;
    meta_A1    : métadonnées A1 (code SIC, groupe sensible) pour un contrôle de cohérence qui n'est
                 PAS une évaluation (le SIC n'est pas une annotation)."""
    from .io_validation import ajouter_cours, charger_metadonnees_A1
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    R = RapportValidation()

    # 1. Chargement et validation des interfaces -------------------------------------------------
    companies, chunks_A = charger_textes(textes, R)
    fin, type_fin = charger_financiers(financiers, R)
    if cours:
        fin = ajouter_cours(fin, cours, R)
    if variante is None:
        variante = config.VARIANTE_PRINCIPALE
        den = config.VARIANTES_AAOIFI[variante]["denominateur"]
        if type_fin == "brut" and fin[den].isna().all():
            variante = "AAOIFI_actifs"
            R.ajouter("Variante AAOIFI de la décision", False, f"{config.VARIANTE_PRINCIPALE} non calculable (aucune "
                      "capitalisation : cours A4.1 absents) -> décision sur AAOIFI_actifs", bloquant=False)
    E, ch = charger_chunk_embeddings(dossier_embeddings, R)
    Q_emb = charger_requetes_npz(requetes_npz, R, dim=E.shape[1])
    ref = pd.Index(companies["cik"])
    meta = charger_metadonnees_A1(meta_A1, R) if meta_A1 else None
    excl = None
    if exclusions:
        excl = lire_table(exclusions)
        if "cik" not in excl and "ticker" in excl:          # exclusions.csv de A3 n'a que le ticker
            tick = lire_table(textes)[["cik", "ticker"]].drop_duplicates("ticker")
            excl = excl.merge(tick, on="ticker", how="left")
            R.ajouter("Exclusions A3 : tickers retrouvés dans les textes", excl["cik"].notna().all(),
                      f"{int(excl['cik'].isna().sum())} tickers sans CIK", bloquant=False)
            excl = excl.dropna(subset=["cik"])
        excl["cik"] = normaliser_cik(excl["cik"])
        excl = excl.drop_duplicates("cik").set_index("cik")
    verifier_couverture(R, ref, {"finances": fin["cik"], "chunks embeddés (B)": ch["cik"].unique()})
    if chunks_A is not None and "chunk_id" in ch:
        # Les passages embeddés doivent correspondre aux passages de A (même clé, même texte)
        m = ch.merge(chunks_A, on=["cik", "chunk_id"], how="left", suffixes=("_B", "_A"), indicator=True)
        R.ajouter("Alignement chunks B <-> chunks A (cik, chunk_id)", (m._merge == "both").all(),
                  f"{int((m._merge != 'both').sum())} passages de B absents chez A", bloquant=False)
        if (m._merge == "both").any():
            same = (m.text_A.str.strip() == m.text_B.str.strip())[m._merge == "both"].mean()
            R.ajouter("Alignement chunks : textes identiques", same == 1.0, f"{same:.1%} identiques "
                      "(si < 100 % : B a re-découpé les textes, les embeddings restent valides pour B)", bloquant=False)
    labels_df = charger_labels(labels, R) if labels else None
    R.tableau().to_csv(sortie / "validation_interfaces.csv", index=False)
    R.lever_si_erreur()

    # 2. Filtre sémantique -----------------------------------------------------------------------
    S = semantic.scores_cosinus(E, ch["cik"].to_numpy(), Q_emb, ordre_cik=sorted(ref))
    sans_texte = S.isna().any(axis=1)
    Z = semantic.normaliser(S.dropna())
    S.to_csv(sortie / "scores_similarite.csv")
    Z.to_csv(sortie / "scores_z.csv")

    info_seuils = {}
    if labels_df is not None:
        labels_df = labels_df.loc[labels_df.index.intersection(Z.index)]
        par_cat = config.MODE_SEUIL == "par_categorie"
        seuils = semantic.apprendre_seuils(Z, labels_df, par_categorie=par_cat)
        info_seuils = {"origine": f"appris sur les annotations (F1 max, mode {config.MODE_SEUIL})", "valides": True}
        cv = semantic.cv_seuils(Z, labels_df, par_categorie=par_cat)
        cv.to_csv(sortie / "cv_seuils_par_pli.csv", index=False)
    else:
        seuils = json.loads(Path(seuils_provisoires).read_text())["seuils"] if seuils_provisoires else \
            {"global": 1.5}   # valeur d'attente arbitraire, signalée comme provisoire
        info_seuils = {"origine": "PROVISOIRES (transférés du scénario synthétique) : à remplacer après annotation",
                       "valides": False}
        creer_echantillon_annotation(Z.max(axis=1), companies, sortie / "annotation",
                                     passages=passages_cles(E, ch, Q_emb))
    Path(sortie / "seuils.json").write_text(json.dumps({"seuils": seuils, **info_seuils}, indent=2, ensure_ascii=False))
    Q = semantic.appliquer_seuils(Z, seuils)
    Q["marge_Q"] = semantic.score_marge(Z, seuils)
    Q = Q.reindex(ref)
    Q.loc[sans_texte.reindex(ref).fillna(True).to_numpy(), "Q_exclu"] = np.nan

    # 3. Filtre quantitatif ----------------------------------------------------------------------
    if type_fin == "brut":
        variante = variante or config.VARIANTE_PRINCIPALE
        res = aaoifi.calculer_ratios(fin, variante)
        F = res.set_index("cik")
        variantes = aaoifi.comparer_variantes(fin)
        variantes.to_csv(sortie / "aaoifi_statut_par_variante.csv")
        aaoifi.resume_variantes(variantes).to_csv(sortie / "aaoifi_resume_variantes.csv", index=False)
        aaoifi.tableau_detaille(fin, res, companies.set_index("cik")["name"]).to_csv(
            sortie / "aaoifi_tableau_detaille.csv", index=False, encoding="utf-8-sig")
    else:
        F = pd.DataFrame({"statut_financier": aaoifi.ratios_groupe_vers_statut(fin).values,
                          "motif": "ratios fournis sur actifs (pas de variables brutes)"},
                         index=pd.Index(fin["cik"], name="cik"))

    if excl is not None:
        # Entreprises écartées par A avant A3 (fonds, dépôts absents...) : pas de finances -> indéterminé,
        # avec le motif de A (jamais « conforme » par défaut).
        motif_col = [c for c in excl.columns if "motif" in c.lower()] or list(excl.columns[-1:])
        manquantes = excl.index.difference(F.index).intersection(ref)
        F = pd.concat([F, pd.DataFrame({"statut_financier": "indetermine",
                                        "motif": "hors périmètre A3 : " + excl.loc[manquantes, motif_col[0]].astype(str)},
                                       index=pd.Index(manquantes, name="cik"))])

    # 4. Fusion ----------------------------------------------------------------------------------
    D = fusion.fusionner(Q.reindex(ref), F.reindex(ref), zone_grise=zone_grise)
    D.insert(0, "name", companies.set_index("cik")["name"].reindex(D.index))
    if clusters is not None:
        cl = lire_table(clusters)
        cl["cik"] = normaliser_cik(cl["cik"])
        D["cluster_B (descriptif, pas un label)"] = cl.set_index("cik")["cluster"].reindex(D.index)
    if meta is not None:
        D["categorie_SIC_A1 (proxy, pas un label)"] = meta["categorie_SIC"].reindex(D.index)
    D.to_csv(sortie / "resultats_finaux.csv", encoding="utf-8-sig")
    controle_sic = None
    if meta is not None:
        controle_sic = controle_proxy_sic(Z, Q, meta)
        controle_sic.to_csv(sortie / "controle_proxy_SIC.csv", index=False)
    situations = fusion.tableau_situations(D)
    situations.to_csv(sortie / "situations.csv", index=False)

    # 5. Évaluation (seulement si une référence existe) -----------------------------------------
    evals = []
    if labels_df is not None:
        h = labels_df.index
        evals.append(evaluation.metriques(labels_df.label_exclu, D.loc[h, "Q_exclu"].fillna(1), D.loc[h, "marge_Q"],
                                          "Q vs annotations (seuils appris sur ces mêmes annotations : optimiste)"))
    if verite is not None:
        v = lire_table(verite)
        v["cik"] = normaliser_cik(v["cik"])
        v = v.set_index("cik").reindex(D.index)
        evals.append(evaluation.metriques(v.exclue_vraie, D.Q_exclu.fillna(1), D.marge_Q, "Q vs vérité SYNTHÉTIQUE"))
    if evals:
        pd.DataFrame(evals).to_csv(sortie / "evaluation.csv", index=False)

    # 6. Rapport texte ---------------------------------------------------------------------------
    L = [f"# Résultats de la pipeline - {provenance}", "",
         f"Exécution : {datetime.now():%Y-%m-%d %H:%M}", f"Textes : {Path(textes).name}", f"Finances : {Path(financiers).name} ({type_fin})",
         f"Embeddings : {Path(dossier_embeddings).name}", f"Seuils sémantiques : {info_seuils['origine']}", "",
         "## Validation des interfaces", R.tableau().to_markdown(index=False) if _has_tabulate() else R.tableau().to_string(), "",
         "## Situations de la fusion", situations.to_string(index=False), ""]
    if type_fin == "brut":
        L += [f"## Variantes AAOIFI (décision prise sur : {variante})",
              aaoifi.resume_variantes(variantes).to_string(index=False), ""]
    if controle_sic is not None:
        L += ["## Contrôle de cohérence avec le code SIC de A1 (proxy, PAS une évaluation)",
              controle_sic.round(3).to_string(index=False), ""]
    L += ["## Évaluation", pd.DataFrame(evals).round(3).to_string(index=False) if evals else
          "Aucune référence (ni annotation ni vérité) : AUCUNE métrique n'est calculée. "
          "Annoter les fichiers annotation/a_annoter_*.csv puis relancer avec --labels."]
    (sortie / "RAPPORT_EXECUTION.md").write_text("\n".join(L), encoding="utf-8")
    return {"validation": R, "scores": S, "z": Z, "seuils": seuils, "Q": Q, "F": F, "fusion": D,
            "situations": situations, "evaluation": pd.DataFrame(evals), "companies": companies, "fin": fin,
            "variante": variante, "controle_sic": controle_sic}


def passages_cles(E, ch, Q_emb, top_k=3) -> pd.DataFrame:
    """Pour chaque entreprise, les `top_k` passages les plus proches d'une requête d'exclusion
    (toutes catégories confondues). Aide l'annotateur à aller droit aux phrases qui comptent ;
    il garde le début de l'Item 1 pour le contexte."""
    best = np.max(np.stack([(E @ np.asarray(Q).T).mean(axis=1) for Q in Q_emb.values()], axis=1), axis=1)
    # La catégorie n'est volontairement pas affichée : elle orienterait le jugement de l'annotateur.
    d = ch.assign(sim=best).sort_values(["cik", "sim"], ascending=[True, False])
    d = d.groupby("cik").head(top_k)
    return d.groupby("cik").apply(lambda g: " || ".join(g.text),
                                  include_groups=False).rename("passages_cles")


def controle_proxy_sic(Z: pd.DataFrame, Q: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Concordance entre le filtre sémantique et le groupe SIC de A1. Le SIC n'est pas une annotation
    (une activité secondaire n'a pas de code SIC) : ce tableau vérifie seulement que le score
    « monte » bien sur les secteurs attendus. Aucune précision / rappel n'en est tirée."""
    from sklearn.metrics import roc_auc_score
    idx = Z.index.intersection(meta.index)
    m = meta.loc[idx, "categorie_SIC"]
    rows = []
    for k in Z.columns:
        y = m.eq(k).astype(int)
        if 0 < y.sum() < len(y):
            rows.append({"categorie": k, "n_groupe_SIC": int(y.sum()),
                         "AUC_score_z_vs_groupe_SIC (proxy)": roc_auc_score(y, Z.loc[idx, k]),
                         "part_du_groupe_signalee_par_Q": float(Q.reindex(idx).loc[y.eq(1), "Q_exclu"].mean())})
    y = m.notna().astype(int)
    if 0 < y.sum() < len(y):
        rows.append({"categorie": "toutes (z_max)", "n_groupe_SIC": int(y.sum()),
                     "AUC_score_z_vs_groupe_SIC (proxy)": roc_auc_score(y, Z.loc[idx].max(axis=1)),
                     "part_du_groupe_signalee_par_Q": float(Q.reindex(idx).loc[y.eq(1), "Q_exclu"].mean())})
    return pd.DataFrame(rows)


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


# ============================================================================================
# Scénario B, volet financier seul (données réelles A3 reçues avant les textes et les cours)
# ============================================================================================
def executer_financier_reel(financiers, sortie, cours=None, exclusions=None, provenance="données réelles A3/A4") -> dict:
    """Valide ratios.parquet (A4, par défaut) ou financial_clean (A3) et calcule tout ce qui est calculable sans inventer :
    - variantes AAOIFI sur actifs (calculables) et sur capitalisation (seulement si `cours` est fourni) ;
    - tableau détaillé par entreprise, décompte par critère, liste de ce qui manque ;
    - deux sensibilités clairement nommées : dette selon A (dette_finale) et R3 « intérêts absents = 0 »."""
    from .io_validation import ajouter_cours
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    R = RapportValidation()
    fin, type_fin = charger_financiers(financiers, R)
    if cours:
        fin = ajouter_cours(fin, cours, R)
    R.tableau().to_csv(sortie / "validation_financiers.csv", index=False)
    R.lever_si_erreur()
    noms = fin.set_index("cik")["company_name"] if "company_name" in fin else None

    calculables = [v for v, d in config.VARIANTES_AAOIFI.items() if fin[d["denominateur"]].notna().any()]
    variantes = aaoifi.comparer_variantes(fin)
    variantes.to_csv(sortie / "aaoifi_statut_par_variante.csv")
    resume = aaoifi.resume_variantes(variantes)
    resume["calculable"] = resume.variante.isin(calculables)
    resume.to_csv(sortie / "aaoifi_resume_variantes.csv", index=False)

    par_critere = []
    for v in config.VARIANTES_AAOIFI:
        r = aaoifi.calculer_ratios(fin, v)
        for k in ("r1", "r2", "r3"):
            if config.VARIANTES_AAOIFI[v]["seuils"][k] is None:
                continue
            par_critere.append({"variante": v, "critere": k, "passe": int(r[f"pass_{k}"].eq(True).sum()),
                                "echoue": int(r[f"pass_{k}"].eq(False).sum()), "non_calculable": int(r[f"pass_{k}"].isna().sum())})
    par_critere = pd.DataFrame(par_critere)
    par_critere.to_csv(sortie / "aaoifi_par_critere.csv", index=False)

    ref = config.VARIANTE_PRINCIPALE if config.VARIANTE_PRINCIPALE in calculables else "AAOIFI_actifs"
    res = aaoifi.calculer_ratios(fin, ref)
    detail = aaoifi.tableau_detaille(fin, res, noms)
    for c in ["ticker", "period", "regle_dette_C", "debt_selon_A", "instrument_suspect", "dette_sup_actifs"]:
        if c in fin:
            detail[c] = fin[c].values
    detail.to_csv(sortie / f"aaoifi_tableau_detaille_{ref}_REEL.csv", index=False, encoding="utf-8-sig")

    # Sensibilités (jamais utilisées comme résultat principal)
    sens = {}
    fA = fin.assign(debt=fin["debt_selon_A"]) if "debt_selon_A" in fin else None
    if fA is not None:
        sens["dette = dette_finale de A (0 aussi pour « ligne sans valeur »)"] = aaoifi.calculer_ratios(fA, ref).statut_financier
    sens["R3 : revenus d'intérêts absents comptés 0 (hypothèse)"] = aaoifi.calculer_ratios(
        fin.assign(interest_income=fin["interest_income"].fillna(0)), ref).statut_financier
    sens_tab = pd.DataFrame([{"hypothese": "règle retenue", **res.statut_financier.value_counts().to_dict()}] +
                            [{"hypothese": k, **s.value_counts().to_dict()} for k, s in sens.items()]).fillna(0)
    sens_tab.to_csv(sortie / f"aaoifi_sensibilites_{ref}.csv", index=False)

    # Ce qui manque, entreprise par entreprise
    manques = pd.DataFrame({"cik": fin["cik"], "ticker": fin.get("ticker"),
                            "manque": [";".join(c for c in ["debt", "revenue", "interest_income", "shares", "price"]
                                                if pd.isna(fin.at[i, c])) for i in fin.index]})
    manques.to_csv(sortie / "donnees_manquantes_par_entreprise.csv", index=False)
    excl = None
    if exclusions:
        excl = lire_table(exclusions)
        excl.to_csv(sortie / "hors_perimetre_financier_selon_A.csv", index=False)

    L = [f"# Volet financier - {provenance}", "", f"Exécution : {datetime.now():%Y-%m-%d %H:%M}",
         f"Fichier : {Path(financiers).name} ({len(fin)} entreprises)", f"Variantes calculables : {calculables}",
         f"Variante de référence du tableau détaillé : {ref}", "", "## Validation", R.tableau().to_string(index=False), "",
         "## Statut par variante", resume.to_string(index=False), "", "## Par critère", par_critere.to_string(index=False),
         "", "## Sensibilités (hypothèses, pas des résultats principaux)", sens_tab.to_string(index=False)]
    if excl is not None:
        L += ["", f"## Hors périmètre selon A : {len(excl)} entreprises",
              excl.iloc[:, -1].value_counts().to_string()]
    (sortie / "RAPPORT_FINANCIER.md").write_text("\n".join(L), encoding="utf-8")
    comparaison = comparer_avec_A4(fin, sortie)
    if comparaison is not None:
        (sortie / "RAPPORT_FINANCIER.md").write_text(
            (sortie / "RAPPORT_FINANCIER.md").read_text(encoding="utf-8")
            + "\n\n## Contrôle croisé avec les tests pass_* de ratios.parquet (A4, Mohamed Choukri)\n"
            + comparaison.to_string(index=False), encoding="utf-8")
    return {"validation": R, "fin": fin, "resume": resume, "par_critere": par_critere, "detail": detail,
            "sensibilites": sens_tab, "manques": manques, "exclusions": excl, "reference": ref, "res": res,
            "variantes": variantes, "comparaison_A4": comparaison}


def comparer_avec_A4(fin: pd.DataFrame, sortie) -> pd.DataFrame | None:
    """Recalcule les tests de A4 avec NOTRE code et les compare aux colonnes pass_* de ratios.parquet.
    Deux calculs : (1) avec la dette de A (debt_selon_A) -> doit donner 0 écart si les formules sont les mêmes ;
    (2) avec la règle retenue (13 « lignes sans valeur » indéterminées) -> les écarts viennent de cette règle seule."""
    cols_A = {"pass_r1": "r1", "pass_r2": "r2", "pass_r3": "r3"}
    if not set(cols_A) <= set(fin.columns) or "debt_selon_A" not in fin:
        return None
    rows, detail = [], []
    for nom, f in [("dette de A (debt_selon_A)", fin.assign(debt=fin["debt_selon_A"])), ("règle retenue", fin)]:
        r = aaoifi.calculer_ratios(f, "AAOIFI_SS21")
        for colA, k in cols_A.items():
            a = fin[colA].astype("boolean").reset_index(drop=True)
            b = r[f"pass_{k}"].reset_index(drop=True)
            diff = ~((a == b).fillna(False) | (a.isna() & b.isna()))
            rows.append({"calcul": nom, "test": colA, "identiques": int((~diff).sum()), "ecarts": int(diff.sum())})
            if nom == "règle retenue":
                detail += [{"cik": fin["cik"].iat[i], "ticker": fin.get("ticker", pd.Series(index=fin.index)).iat[i],
                            "test": colA, "A4": a.iat[i], "pipeline": b.iat[i]} for i in np.where(diff)[0]]
    tab = pd.DataFrame(rows)
    tab.to_csv(Path(sortie) / "controle_croise_A4.csv", index=False)
    pd.DataFrame(detail).to_csv(Path(sortie) / "controle_croise_A4_ecarts.csv", index=False)
    return tab
