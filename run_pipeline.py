"""
Point d'entrée en ligne de commande.

  python run_pipeline.py preparer-synthetique
      -> génère les états financiers simulés et le jeu « format réel » dans data/synthetique/

  python run_pipeline.py synthetique
      -> scénario A en mode « pipeline » (même code que le scénario B) sur le jeu au format réel

  python run_pipeline.py reel-financier [--cours data/reel/cours_2025-12-31.csv]
      -> volet financier seul sur financial_clean (A3) : ratios sur actifs tout de suite, sur capitalisation
         dès que les cours de A4.1 sont fournis. Aucun texte nécessaire.

  python run_pipeline.py reel [--encoder] [--labels data/reel/labels.csv] [--cours ...]
      (par défaut : data/reel/A2_textes/companies.parquet, A3_financier/financial_clean.parquet,
       data/reel/embeddings_e5 ; --encoder encode une seule fois les 29 396 passages de A avec E5)
      -> scénario B. Sans --labels : validation + scores + échantillon à annoter, seuils PROVISOIRES,
         aucune métrique. Avec --labels : seuils appris + évaluation.

  Option --encoder : si les embeddings de B ne sont pas encore disponibles, encode les passages de A
  avec multilingual-e5-base (sentence-transformers, sur le PC) et les sauvegarde au format de B.
"""
import argparse
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))

import pandas as pd  # noqa: E402

from esg_charia import config, pipeline, synthetic  # noqa: E402
from esg_charia.io_validation import RapportValidation, charger_textes  # noqa: E402

D = config.DATA_SYNTH


def preparer_synthetique():
    r = pd.read_csv(D / "ratios_groupe.csv")
    v = pd.read_csv(D / "verite_terrain.csv")
    fin = synthetic.generer_financiers(r, v)
    fin.to_csv(D / "financiers_complets_SIMULES.csv", index=False)
    obs = synthetic.observer(fin)
    obs.to_csv(D / "financiers_observes_SIMULES.csv", index=False)
    comp = pd.read_csv(D / "companies.csv")
    ch = pd.read_csv(D / "embeddings_e5" / "chunks.csv", encoding="utf-8-sig")
    f = synthetic.exporter_format_reel(comp, ch, obs, D / "format_reel")
    print("Écrit :", D / "financiers_complets_SIMULES.csv", D / "financiers_observes_SIMULES.csv", *f.values())


def encoder_si_besoin(textes, dossier):
    import numpy as np
    from esg_charia import semantic
    R = RapportValidation()
    _, chunks = charger_textes(textes, R)
    if chunks is None:
        raise SystemExit("--encoder demande un fichier de textes au format chunks (companies.parquet de A).")
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    if (dossier / "chunk_embeddings.npy").exists():
        print("Embeddings déjà présents : pas de ré-encodage.")
        return
    E = semantic.encoder_chunks(chunks["text"].tolist())
    np.save(dossier / "chunk_embeddings.npy", E)
    chunks.to_csv(dossier / "chunks.csv", index=False, encoding="utf-8-sig")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scenario", choices=["preparer-synthetique", "synthetique", "reel", "reel-financier"])
    p.add_argument("--textes")
    p.add_argument("--financiers")
    p.add_argument("--embeddings")
    p.add_argument("--requetes", default=str(D / "embeddings_e5" / "query_embeddings.npz"))
    p.add_argument("--labels")
    p.add_argument("--clusters")
    p.add_argument("--seuils-provisoires", default=str(config.OUTPUTS / "scenario_A_synthetique" / "seuils_semantiques.json"))
    p.add_argument("--sortie")
    p.add_argument("--encoder", action="store_true")
    p.add_argument("--cours", help="cours de l'étape A4.1 (ticker_cours, cours_cloture, statut_cours)")
    p.add_argument("--exclusions", help="exclusions.csv de A3 (entreprises hors périmètre financier)")
    a = p.parse_args()

    if a.scenario == "preparer-synthetique":
        preparer_synthetique()
    elif a.scenario == "synthetique":
        if not (D / "format_reel" / "companies.csv").exists():
            preparer_synthetique()
        out = pipeline.executer(
            textes=D / "format_reel" / "companies.csv", financiers=D / "format_reel" / "ratios.csv",
            dossier_embeddings=D / "embeddings_e5", requetes_npz=a.requetes,
            labels=D / "annotations" / "labels.csv", verite=D / "verite_terrain.csv",
            clusters=config.DATA / "membre_B" / "donnees_groupe" / "tfidf_svd" / "clusters.csv",
            sortie=a.sortie or config.OUTPUTS / "scenario_A_pipeline_format_reel",
            provenance="SCÉNARIO A - corpus synthétique au format des livrables de A (résultats simulés)")
        print(out["validation"].tableau().to_string())
        print(out["situations"].to_string())
        print(out["evaluation"].round(3).to_string())
    elif a.scenario == "reel-financier":
        out = pipeline.executer_financier_reel(
            a.financiers or config.DATA_REEL / "A3_financier" / "financial_clean.parquet",
            a.sortie or config.OUTPUTS / "scenario_B_reel" / "financier",
            cours=a.cours, exclusions=a.exclusions or config.DATA_REEL / "A3_financier" / "exclusions.csv")
        print(out["validation"].tableau().to_string())
        print(out["resume"].to_string())
        print(out["sensibilites"].to_string())
    else:
        # Par défaut : les fichiers réels déjà livrés par A (data/reel/) et les embeddings produits sur le PC.
        textes = a.textes or config.REEL_TEXTES
        financiers = a.financiers or config.REEL_FINANCES
        emb = a.embeddings or config.REEL_EMBEDDINGS
        if a.encoder:
            encoder_si_besoin(textes, emb)
        if not (Path(emb) / "chunk_embeddings.npy").exists():
            raise SystemExit(f"Pas d'embeddings dans {emb}. Lancer une fois (sur le PC, ~30 à 60 min sur CPU) :\n"
                             "    python run_pipeline.py reel --encoder\n"
                             "ou déposer chunk_embeddings.npy + chunks.csv de B (E5, passages de A) dans ce dossier.")
        out = pipeline.executer(
            textes=textes, financiers=financiers, dossier_embeddings=emb, requetes_npz=a.requetes,
            labels=a.labels, seuils_provisoires=a.seuils_provisoires if Path(a.seuils_provisoires).exists() else None,
            clusters=a.clusters, sortie=a.sortie or config.OUTPUTS / "scenario_B_reel" / "complet",
            cours=a.cours, exclusions=a.exclusions or (config.REEL_EXCLUSIONS if not a.financiers else None),
            meta_A1=config.REEL_META_A1 if config.REEL_META_A1.exists() else None,
            provenance="SCÉNARIO B - données réelles (SEC EDGAR, Mohamed Choukri)")
        print(out["validation"].tableau().to_string())
        print(out["situations"].to_string())
        if out["controle_sic"] is not None:
            print(out["controle_sic"].round(3).to_string())


if __name__ == "__main__":
    main()
