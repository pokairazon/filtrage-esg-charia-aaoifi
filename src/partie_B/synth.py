"""
Données synthétiques pour la partie B (NLP & ML).

Deux générateurs, deux usages :

1. `make_text_corpus` : un corpus de faux « Item 1 » (section Business des 10-K)
   dont on connaît la vérité (secteur, entreprise exclue ou non, type de cas).
   Sert à tester TOUTE la chaîne texte -> embeddings -> clusters -> topics -> classifieur.

2. `make_gaussian_embeddings` : des embeddings directement tirés autour de centres
   sur la sphère unité (dimension 768 comme e5-base). Sert à tester UMAP + HDBSCAN
   seuls, en contrôlant précisément le niveau de bruit et la part d'entreprises mixtes.

Idée clé (consigne du projet) : on fabrique des données dont on MAÎTRISE le mécanisme,
on vérifie que le pipeline le retrouve, PUIS on l'applique aux vraies données SEC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Corpus textuel synthétique
# ---------------------------------------------------------------------------

# Chaque secteur : catégorie exclue (ou None), verbes, produits, clients, réglementation.
SECTORS = {
    "alcool": dict(
        excl="alcool",
        verbs=["brew", "distill", "produce", "bottle", "distribute"],
        products=["beer", "craft beer", "wine", "spirits", "whiskey", "vodka", "hard seltzers", "liquor"],
        clients=["distributors", "bars", "restaurants", "liquor stores", "wholesalers"],
        reg=["alcoholic beverage regulations and excise taxes", "state liquor control laws"],
    ),
    "jeux_hasard": dict(
        excl="jeux_hasard",
        verbs=["operate", "offer", "develop", "license", "manage"],
        products=["casino resorts", "slot machines", "sports betting", "lottery games", "online gambling",
                  "table games", "poker rooms", "wagering platforms"],
        clients=["gaming regulators", "casino operators", "tribal partners", "bettors", "lottery agencies"],
        reg=["gaming licenses and responsible gambling rules", "state gaming commissions"],
    ),
    "armement": dict(
        excl="armement",
        verbs=["manufacture", "design", "supply", "integrate", "produce"],
        products=["missiles", "ammunition", "firearms", "armored vehicles", "military aircraft",
                  "weapon systems", "munitions", "combat ships"],
        clients=["the Department of Defense", "armed forces", "allied governments", "military agencies"],
        reg=["export controls on defense articles", "government contracting rules"],
    ),
    "finance_interet": dict(
        excl="finance_interet",
        verbs=["originate", "underwrite", "offer", "service", "provide"],
        products=["commercial loans", "residential mortgages", "credit cards", "consumer loans",
                  "interest-bearing deposit accounts", "auto loans", "lines of credit", "savings accounts"],
        clients=["depositors", "borrowers", "small businesses", "retail banking customers"],
        reg=["banking regulators and capital requirements", "deposit insurance rules"],
    ),
    "tabac": dict(
        excl="tabac",
        verbs=["manufacture", "sell", "market", "distribute", "produce"],
        products=["cigarettes", "cigars", "smokeless tobacco", "e-cigarettes", "nicotine pouches",
                  "vapor products", "tobacco leaf", "rolling tobacco"],
        clients=["convenience stores", "adult consumers", "wholesalers", "tobacco retailers"],
        reg=["tobacco product regulations and excise taxes", "FDA tobacco rules"],
    ),
    "logiciels": dict(
        excl=None,
        verbs=["develop", "license", "deliver", "host", "sell"],
        products=["cloud software", "subscription platforms", "cyber defense platforms",
                  "core banking software", "data analytics tools", "developer tools", "CRM software"],
        clients=["enterprises", "developers", "IT departments", "financial institutions"],
        reg=["data privacy laws", "software export rules"],
    ),
    "biotech": dict(
        excl=None,
        verbs=["develop", "commercialize", "test", "manufacture", "license"],
        products=["monoclonal antibodies", "gene therapies", "vaccines", "oncology drugs",
                  "diagnostic tests", "rare disease therapies"],
        clients=["hospitals", "patients", "pharmaceutical partners", "physicians"],
        reg=["FDA approval processes", "clinical trial regulations"],
    ),
    "distribution": dict(
        excl=None,
        verbs=["sell", "source", "distribute", "offer", "stock"],
        products=["fresh food", "groceries", "household items", "pharmacy products", "electronics",
                  "apparel", "private-label products"],
        clients=["households", "shoppers", "online customers", "families"],
        reg=["consumer protection laws", "food safety rules"],
    ),
    "energie": dict(
        excl=None,
        verbs=["produce", "refine", "transport", "explore for", "sell"],
        products=["crude oil", "natural gas", "refined products", "electric power", "pipelines capacity",
                  "liquefied natural gas"],
        clients=["utilities", "industrial customers", "refiners", "power grids"],
        reg=["environmental regulations", "energy market rules"],
    ),
    "immobilier": dict(
        excl=None,
        verbs=["own", "lease", "develop", "manage", "acquire"],
        products=["office buildings", "shopping centers", "self-storage facilities", "apartments",
                  "industrial warehouses", "hotels"],
        clients=["tenants", "retailers", "residents", "logistics companies"],
        reg=["REIT tax rules", "zoning laws"],
    ),
    "industrie": dict(
        excl=None,
        verbs=["manufacture", "engineer", "supply", "assemble", "design"],
        products=["industrial equipment", "construction materials", "packaging", "pumps and valves",
                  "machine tools", "electrical components"],
        clients=["original equipment manufacturers", "construction firms", "industrial customers"],
        reg=["workplace safety rules", "environmental permits"],
    ),
    "restauration": dict(
        excl=None,
        verbs=["operate", "franchise", "serve", "develop", "own"],
        products=["casual dining restaurants", "coffee shops", "quick-service restaurants",
                  "delivery services", "family dining"],
        clients=["guests", "franchisees", "diners", "delivery partners"],
        reg=["food safety and labor laws", "franchise regulations"],
    ),
    "jeux_video": dict(  # CONFONDANT lexical avec les jeux de hasard ("gaming", "players")
        excl=None,
        verbs=["develop", "publish", "stream", "license", "operate"],
        products=["video games", "mobile games", "esports tournaments", "multiplayer gaming platforms",
                  "console games", "gaming content for streamers"],
        clients=["players", "gamers", "streamers", "console makers"],
        reg=["consumer data rules", "age rating systems"],
    ),
}
EXCLUDED_SECTORS = [s for s, d in SECTORS.items() if d["excl"]]
NEUTRAL_SECTORS = [s for s, d in SECTORS.items() if not d["excl"]]
MIX_HOSTS = ["distribution", "industrie", "immobilier", "restauration", "logiciels", "jeux_video"]

TEMPLATES = [
    "We {verb} {product} for {client}.",
    "Our {product} business serves {client} in the United States and internationally.",
    "Our strategy is to grow our {product} offering and expand relationships with {client}.",
    "We compete with other companies that {verb} {product}, on the basis of price, quality, brand and service.",
    "Sales of {product} represented a significant portion of our revenue.",
    "We {verb} {product} and also {verb2} {product2} to {client}.",
    "Our operations are subject to {reg}.",
]
GENERIC = [
    "Our principal executive offices are located in Delaware.",
    "As of year end we had approximately {n} full-time employees.",
    "Our board of directors maintains audit and compensation committees and a code of conduct.",
    "We face intense competition and our results may fluctuate from quarter to quarter.",
    "We make our annual and quarterly reports available free of charge on our website.",
    "Our business depends on our ability to attract and retain qualified personnel.",
    "We believe our relationships with our employees are good.",
    "Seasonality affects our results in some quarters.",
    "We rely on information technology systems to operate our business.",
    "We are committed to sustainability and to the communities in which we operate.",
]


def _sector_sentence(rng, sector, prods, clis):
    d = SECTORS[sector]
    t = rng.choice(TEMPLATES)
    p, p2 = rng.choice(prods, 2, replace=True)
    return t.format(verb=rng.choice(d["verbs"]), verb2=rng.choice(d["verbs"]), product=p, product2=p2,
                    client=rng.choice(clis), reg=rng.choice(d["reg"]))


def _company_text(rng, main, second=None, share=0.0):
    """Item 1 fictif : ~40 % de phrases génériques, le reste propre au secteur.
    Si `second` est donné, une part `share` des phrases d'activité décrit ce secteur exclu."""
    n = int(rng.integers(30, 51))
    pools = {}
    for s in [main] + ([second] if second else []):
        d = SECTORS[s]
        # chaque entreprise ne retient que 3 produits et 2 clients -> variabilité intra-secteur
        pools[s] = (list(rng.choice(d["products"], 3, replace=False)), list(rng.choice(d["clients"], 2, replace=False)))
    sents = []
    for _ in range(n):
        if rng.random() < 0.4:
            sents.append(rng.choice(GENERIC).format(n=int(rng.integers(50, 50000))))
        else:
            s = second if (second and rng.random() < share) else main
            sents.append(_sector_sentence(rng, s, *pools[s]))
    return " ".join(sents)


def make_text_corpus(n_per_sector: int = 30, n_mixed_sig: int = 20, n_mixed_marg: int = 20,
                     sig_share: float = 0.35, marg_share: float = 0.07, seed: int = 42) -> pd.DataFrame:
    """Retourne un DataFrame : cik, name, item1, sector, type, excluded, category.

    Vérité terrain (règle explicite) : exclue si secteur principal exclu, OU activité secondaire
    exclue > 30 % de la description (mixte significative). Mixte marginale (7 %) = non exclue.
    """
    rng = np.random.default_rng(seed)
    rows = []
    # On choisit d'avance quelles entreprises hôtes deviendront mixtes
    host_slots = [(s, i) for s in MIX_HOSTS for i in range(n_per_sector)]
    chosen = rng.choice(len(host_slots), n_mixed_sig + n_mixed_marg, replace=False)
    mixed = {}
    for k, idx in enumerate(chosen):
        mixed[host_slots[idx]] = ("mixte_significative" if k < n_mixed_sig else "mixte_marginale",
                                  rng.choice(EXCLUDED_SECTORS))
    cik = 1000000
    for sector in SECTORS:
        for i in range(n_per_sector):
            cik += int(rng.integers(1, 50))
            if (sector, i) in mixed:
                typ, sec2 = mixed[(sector, i)]
                share = sig_share if typ == "mixte_significative" else marg_share
                text = _company_text(rng, sector, sec2, share)
                excluded = typ == "mixte_significative"
                cat = sec2 if excluded else "aucune"
            else:
                text = _company_text(rng, sector)
                excl = SECTORS[sector]["excl"]
                typ = "exclue" if excl else ("jeux_video" if sector == "jeux_video" else "neutre")
                excluded = excl is not None
                cat = excl or "aucune"
            rows.append(dict(cik=str(cik), name=f"{sector.upper()}-{i:02d} Corp", item1=text,
                             sector=sector, type=typ, excluded=int(excluded), category=cat))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Embeddings gaussiens synthétiques
# ---------------------------------------------------------------------------

def _unit(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def make_gaussian_embeddings(n: int = 400, k: int = 8, dim: int = 768, r: float = 4.0,
                             mixed_share: float = 0.0, seed: int = 42):
    """k centres tirés uniformément sur la sphère unité de R^dim.
    Chaque entreprise = centre + bruit gaussien isotrope dont la NORME vaut ≈ r × ||centre|| = r,
    puis normalisation (comme de vrais embeddings normalisés).
    Une part `mixed_share` d'entreprises est au milieu de deux centres (conglomérats).

    Retourne X (n, dim), y (vrai cluster, -2 pour les mixtes), info (DataFrame).
    """
    rng = np.random.default_rng(seed)
    C = _unit(rng.standard_normal((k, dim)))
    y = rng.integers(0, k, n)
    base = C[y].copy()
    is_mixed = rng.random(n) < mixed_share
    other = (y + rng.integers(1, k, n)) % k
    base[is_mixed] = _unit((C[y[is_mixed]] + C[other[is_mixed]]) / 2)
    # bruit de norme ≈ r : chaque coordonnée ~ N(0, r²/dim)
    noise = rng.standard_normal((n, dim)) * (r / np.sqrt(dim))
    X = _unit(base + noise).astype(np.float32)
    y_true = np.where(is_mixed, -2, y)
    info = pd.DataFrame(dict(true_cluster=y, other_cluster=np.where(is_mixed, other, -1), mixed=is_mixed))
    return X, y_true, info
