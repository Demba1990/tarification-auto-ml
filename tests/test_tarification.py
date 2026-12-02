"""Tests sur un portefeuille simulé dont les vrais effets sont connus."""
import numpy as np
import pandas as pd
import pytest

from tarification import config as c
from tarification import evaluation as ev
from tarification.donnees import VARIABLES, preparer, separer
from tarification.modeles import GLM, Constante, LightGBM, XGBoost
from tarification.tarif import Tarif, analyser_graves, part_baisses_malus


@pytest.fixture(scope="module")
def base():
    """Fréquence vraie : 10 % × 1,25^((BM-50)/10) × 1,3 si diesel."""
    rng = np.random.default_rng(0)
    n = 40_000
    freq = pd.DataFrame({
        "IDpol": np.arange(1.0, n + 1),
        "Exposure": rng.uniform(0.3, 1.0, n),
        "VehPower": rng.integers(4, 13, n),
        "VehAge": rng.integers(0, 25, n),
        "DrivAge": rng.integers(18, 85, n),
        "BonusMalus": rng.integers(50, 121, n),
        "VehBrand": rng.choice(["B1", "B2", "B12"], n),
        "VehGas": rng.choice(["Regular", "Diesel"], n),
        "Density": rng.integers(1, 20_000, n).astype(float),
        "Region": rng.choice(["R11", "R24", "R93"], n),
    })
    mu = 0.10 * 1.25 ** ((freq.BonusMalus - 50) / 10) * np.where(freq.VehGas == "Diesel", 1.3, 1.0)
    freq["ClaimNb"] = rng.poisson(mu * freq.Exposure)
    ids = freq["IDpol"].repeat(freq["ClaimNb"])
    sev = pd.DataFrame({"IDpol": ids.to_numpy(), "ClaimAmount": rng.gamma(2, 750, len(ids))})
    return preparer(freq, sev)


def _contrats(**colonnes):
    n = len(colonnes["IDpol"])
    defaut = {"VehPower": 6, "VehAge": 3, "DrivAge": 40, "BonusMalus": 50, "VehBrand": "B1",
              "VehGas": "Diesel", "Density": 100.0, "Region": "R24", "Exposure": 1.0, "ClaimNb": 0}
    return pd.DataFrame({k: [v] * n for k, v in defaut.items()} | colonnes)


def test_preparation_corrige_les_anomalies():
    freq = _contrats(IDpol=[1.0, 2.0, 3.0], ClaimNb=[1, 1, 6], Exposure=[1.5, 1.0, 1.0])
    sev = pd.DataFrame({"IDpol": [2.0] + [3.0] * 6, "ClaimAmount": [100_000.0] + [1_000.0] * 6})
    df = preparer(freq, sev)
    assert df["Nb"].tolist() == [0, 1, c.NB_SINISTRES_MAX]      # sans montant -> 0 ; plafond
    assert df["Exposure"].max() == 1.0
    assert df["ChargeEcretee"].tolist() == [0, c.SEUIL_GRAVE, 4_000]
    assert df["ChargeTotale"].tolist() == [0, 100_000, 4_000]


def test_ecretement_par_sinistre_et_non_par_contrat():
    sev = pd.DataFrame({"IDpol": [1.0, 1.0], "ClaimAmount": [15_000.0, 15_000.0]})
    df = preparer(_contrats(IDpol=[1.0]), sev)
    assert df["ChargeEcretee"].iloc[0] == 30_000


def test_aucun_profil_commun_entre_apprentissage_et_test():
    df = preparer(_contrats(IDpol=np.arange(200.0), DrivAge=list(np.arange(200) % 50 + 20)),
                  pd.DataFrame({"IDpol": [1.0], "ClaimAmount": [10.0]}))
    app, test = separer(df)
    assert len(app) + len(test) == 200
    assert set(app["Groupe"]).isdisjoint(test["Groupe"])


def test_glm_retrouve_les_vrais_effets(base):
    glm = GLM("poisson").fit(base, base.Nb / base.Exposure, base.Exposure)
    r = glm.relativites()
    bm = r[r.variable == "BonusMalus"].set_index("modalite").relativite
    # La classe 56-90 est la plus exposée, donc la référence (relativité 1).
    reference = np.mean(1.25 ** ((np.arange(56, 91) - 50) / 10))
    assert glm.references_["BonusMalus"] == "56-90"
    assert bm["101+"] == pytest.approx(np.mean(1.25 ** ((np.arange(101, 121) - 50) / 10)) / reference, rel=0.07)
    assert bm["91-99"] == pytest.approx(np.mean(1.25 ** ((np.arange(91, 100) - 50) / 10)) / reference, rel=0.07)
    gaz = r[r.variable == "VehGas"].iloc[0]
    effet = gaz.relativite if gaz.modalite == "Diesel" else 1 / gaz.relativite
    assert effet == pytest.approx(1.3, abs=0.08)


@pytest.mark.parametrize("modele", [
    Constante(), GLM("poisson"), LightGBM("poisson", arbres=60), XGBoost("count:poisson", arbres=60),
    LightGBM("poisson", arbres=30, base=GLM("poisson"), croissantes=()),
])
def test_equilibre_technique(modele, base):
    """Le nombre de sinistres prédit doit égaler le nombre observé."""
    modele.fit(base, (base.Nb / base.Exposure).to_numpy(), base.Exposure.to_numpy())
    pred = modele.predict(base)
    assert (pred > 0).all()
    assert (pred * base.Exposure).sum() == pytest.approx(base.Nb.sum(), rel=1e-3)


@pytest.mark.parametrize("modele", [
    LightGBM("poisson", arbres=100), XGBoost("count:poisson", arbres=100)])
def test_un_malus_ne_fait_jamais_baisser_la_prime(modele, base):
    modele.fit(base, (base.Nb / base.Exposure).to_numpy(), base.Exposure.to_numpy())
    profil = pd.concat([base.iloc[[0]]] * 71, ignore_index=True)
    profil["BonusMalus"] = np.arange(50.0, 121.0)
    assert (np.diff(modele.predict(profil)) >= -1e-9).all()


def test_la_prime_finale_respecte_le_malus(base):
    s = base[base.Nb > 0]
    tarif = Tarif(
        LightGBM("poisson", arbres=60).fit(base, (base.Nb / base.Exposure).to_numpy(), base.Exposure.to_numpy()),
        LightGBM("gamma", arbres=60).fit(s, (s.ChargeEcretee / s.Nb).to_numpy(), s.Nb.to_numpy()),
        taux_graves=0.4)
    assert part_baisses_malus(tarif, base.head(100)) == 0


def test_gini():
    charge, expo = np.array([0.0, 0.0, 0.0, 100.0]), np.ones(4)
    assert ev.gini(charge, np.array([1, 2, 3, 4]), expo) == pytest.approx(0.75)
    assert ev.gini(charge, np.array([4, 3, 2, 1]), expo) == pytest.approx(-0.75)
    assert ev.gini(charge, np.ones(4), expo) == 0


def test_tranches_de_meme_exposition():
    rng = np.random.default_rng(1)
    w = rng.uniform(0, 1, 10_000)
    t = ev.quantiles_ponderes(rng.normal(size=10_000), w)
    parts = np.bincount(t, weights=w) / w.sum()
    assert np.allclose(parts, 0.1, atol=0.001)


def test_concurrence_le_meilleur_segmenteur_gagne():
    vrai = np.repeat([100.0, 300.0], 1000)
    r = ev.concurrence(vrai, np.full(2000, 200.0), vrai, np.ones(2000), 0.30)
    assert r["sp_b"] == pytest.approx(0.70)
    assert r["sp_a"] == pytest.approx(1.05)   # l'assureur au tarif unique est anti-sélectionné


def test_devis_se_decompose(base):
    tarif = Tarif(Constante().fit(base, np.full(len(base), 0.1), base.Exposure),
                  Constante().fit(base, np.full(len(base), 1000.0), base.Exposure), taux_graves=0.5)
    d = tarif.devis(base[VARIABLES].head(1)).iloc[0]
    assert d.prime_pure == pytest.approx(150)
    assert d.prime_commerciale_ht == pytest.approx(150 / 0.70)


def test_graves():
    r = analyser_graves(np.r_[np.full(990, 1_000.0), np.linspace(25_000, 100_000, 10)])
    assert r["nb_graves"] == 10
    assert r["taux_graves"] == pytest.approx((625_000 - 200_000) / (990_000 + 200_000))
