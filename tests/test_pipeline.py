"""Tests rapides : python tests/test_pipeline.py (ou pytest tests/)."""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

import numpy as np
import pandas as pd

from esg_charia import aaoifi, config, evaluation, fusion, io_validation, semantic


def test_formules_aaoifi():
    assert (aaoifi.verifier_formules().test == "OK").all()


def test_non_regression_ratios_groupe():
    """Base actifs : on doit retrouver F_vrai du groupe."""
    from esg_charia import synthetic
    r = pd.read_csv(config.DATA_SYNTH / "ratios_groupe.csv")
    v = pd.read_csv(config.DATA_SYNTH / "verite_terrain.csv")
    st = aaoifi.calculer_ratios(synthetic.generer_financiers(r, v), "AAOIFI_actifs").statut_financier
    assert (st.values == np.where(r.F_vrai == 1, "conforme", "non_conforme")).all()


def test_cik():
    s = io_validation.normaliser_cik(pd.Series(["0000071829", "71829", 71829.0]))
    assert s.tolist() == [71829] * 3


def test_fleiss_cas_connu():
    # Tous d'accord sur des sujets variés -> 1 ; un seul sujet en désaccord total -> < 1
    assert evaluation.kappa_fleiss(np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1]])) == 1.0
    assert evaluation.kappa_fleiss(np.array([[1, 1, 0], [0, 0, 0], [1, 1, 1]])) < 1.0


def test_fusion_situations():
    Q = pd.DataFrame({"Q_exclu": [0, 1, 0, 1, 0, 1]}, index=range(6))
    F = pd.DataFrame({"statut_financier": ["conforme", "conforme", "non_conforme", "non_conforme",
                                           "indetermine", "indetermine"]}, index=range(6))
    d = fusion.fusionner(Q, F)
    assert d.situation.tolist() == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert d.decision.tolist() == ["CONFORME", "EXCLUE", "EXCLUE", "EXCLUE", "À VÉRIFIER", "EXCLUE"]


def test_scores_reproduisent_membre_C():
    d = config.DATA_SYNTH / "embeddings_e5"
    E = np.load(d / "chunk_embeddings.npy")
    ch = pd.read_csv(d / "chunks.csv", encoding="utf-8-sig")
    Q = dict(np.load(d / "query_embeddings.npz"))
    S = semantic.scores_cosinus(E, ch.cik.to_numpy(), Q)
    S_C = pd.read_csv(d / "scores_similarite.csv", index_col="cik")
    assert float((S[S_C.columns] - S_C).abs().max().max()) < 1e-5


def test_chargeur_A3_reel():
    R = io_validation.RapportValidation()
    f, t = io_validation.charger_financiers(config.DATA_REEL / "A3_financier" / "financial_clean.parquet", R)
    assert t == "brut" and len(f) == 355 and not R.erreurs
    # la ligne de dette sans valeur reste indéterminée (jamais 0 silencieux)
    m = f.regle_dette_C.str.startswith("indeterminee")
    assert f.loc[m, "debt"].isna().all()




def test_textes_reels_A2():
    R = io_validation.RapportValidation()
    comp, ch = io_validation.charger_textes(config.REEL_TEXTES, R)
    assert not R.erreurs and comp.cik.nunique() == 396 and len(ch) == 29396


def test_scenario_reel_bout_en_bout(tmp_path=None):
    """Plomberie du scénario B sur 20 vraies entreprises avec des vecteurs ALÉATOIRES (aucun résultat gardé) :
    validation, scores, fusion, échantillon d'annotation, et AUCUNE métrique sans annotation."""
    import tempfile
    from esg_charia import pipeline
    tmp = Path(tmp_path or tempfile.mkdtemp())
    t = pd.read_parquet(config.REEL_TEXTES)
    t = t[t.cik.isin(sorted(t.cik.unique())[:20])]
    t.to_parquet(tmp / "textes.parquet")
    rng = np.random.default_rng(0)
    E = rng.normal(size=(len(t), 768)).astype(np.float32)
    (tmp / "emb").mkdir()
    np.save(tmp / "emb" / "chunk_embeddings.npy", E / np.linalg.norm(E, axis=1, keepdims=True))
    t[["cik", "chunk_id", "text"]].to_csv(tmp / "emb" / "chunks.csv", index=False)
    Q = {k: (lambda q: q / np.linalg.norm(q, axis=1, keepdims=True))(rng.normal(size=(6, 768))) for k in config.CATEGORIES}
    np.savez(tmp / "q.npz", **Q)
    out = pipeline.executer(tmp / "textes.parquet", config.REEL_FINANCES, tmp / "emb", tmp / "q.npz", tmp / "out",
                            exclusions=config.REEL_EXCLUSIONS, meta_A1=config.REEL_META_A1)
    assert not out["validation"].erreurs and len(out["fusion"]) == 20
    assert out["variante"] == "AAOIFI_actifs"                      # pas de cours -> base actifs, signalée
    assert len(out["evaluation"]) == 0                             # pas d'annotation -> pas de métrique
    assert (tmp / "out" / "annotation" / "a_annoter_A.csv").exists()
    assert not out["fusion"].decision.eq("CONFORME")[out["fusion"].statut_financier.ne("conforme")].any()


if __name__ == "__main__":
    for nom, f in list(globals().items()):
        if nom.startswith("test_"):
            f()
            print("OK", nom)
