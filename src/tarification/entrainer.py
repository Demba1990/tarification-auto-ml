"""Chaîne complète : données -> validation croisée -> test -> rapport.

Usage : python -m tarification.entrainer
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import config as c
from . import evaluation as ev
from . import graphiques as gr
from .donnees import charger, separer
from .modeles import GLM, Constante, LightGBM, XGBoost
from .tarif import Tarif, analyser_graves, part_baisses_malus

# Seuls ces modèles garantissent qu'un malus ne fait jamais baisser la prime.
# Les modèles « libres » mesurent ce que coûte cette exigence commerciale.
MONOTONES = {"Constante", "GLM Poisson", "LightGBM", "XGBoost"}

GRILLE_LGB = [
    {"num_leaves": 8, "min_data_in_leaf": 1000, "lambda_l2": 5},
    {"num_leaves": 16, "min_data_in_leaf": 1000, "lambda_l2": 5},
    {"num_leaves": 32, "min_data_in_leaf": 500, "lambda_l2": 5},
    {"num_leaves": 32, "min_data_in_leaf": 2000, "lambda_l2": 20},
]
GRILLE_XGB = [
    {"max_depth": 3, "min_child_weight": 10, "lambda": 5},
    {"max_depth": 5, "min_child_weight": 10, "lambda": 5},
    {"max_depth": 6, "min_child_weight": 30, "lambda": 20},
]
GRILLE_COUT = [
    {"num_leaves": 4, "min_data_in_leaf": 300, "lambda_l2": 20, "learning_rate": 0.02},
    {"num_leaves": 8, "min_data_in_leaf": 300, "lambda_l2": 20, "learning_rate": 0.02},
]


def valider(fabrique, df, y, w, puissance):
    """Déviance de validation croisée par groupes, et nombre d'arbres moyen.

    Les boostings s'arrêtent sur le pli de validation : leur score est donc très
    légèrement optimiste. Le jeu de test, lui, n'est jamais consulté.
    """
    scores, arbres = [], []
    for i, j in GroupKFold(c.NB_PLIS).split(df, groups=df["Groupe"]):
        modele = fabrique()
        if isinstance(modele, (LightGBM, XGBoost)):
            modele.fit(df.iloc[i], y[i], w[i], validation=(df.iloc[j], y[j], w[j]))
            arbres.append(modele.nb_arbres_)
        else:
            modele.fit(df.iloc[i], y[i], w[i])
        scores.append(ev.deviance(y[j], modele.predict(df.iloc[j]), w[j], puissance))
    return float(np.mean(scores)), int(np.mean(arbres)) if arbres else None


def selectionner(candidats, df, y, w, puissance, eligibles=None):
    """Par famille : meilleure configuration en CV, réajustée sur tout l'apprentissage."""
    ajustes, resume = {}, {}
    for nom, (fabrique, grille) in candidats.items():
        t0 = time.time()
        essais = [(*valider(lambda: fabrique(p, 3000), df, y, w, puissance), p) for p in grille]
        score, arbres, params = min(essais, key=lambda e: e[0])
        ajustes[nom] = fabrique(params, arbres).fit(df, y, w)
        resume[nom] = {"deviance_cv": score, "arbres": arbres, "params": params}
        print(f"  {nom:<21} CV = {score:.5f}  arbres = {arbres}  ({time.time() - t0:.0f} s)", flush=True)
    choix = min(eligibles or resume, key=lambda n: resume[n]["deviance_cv"])
    return ajustes, resume, choix


def main():
    for d in (c.MODELES, c.RAPPORTS, c.FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    df = charger()
    app, test = separer(df)
    print(f"{len(app)} contrats en apprentissage, {len(test)} en test", flush=True)

    # --- Fréquence ---
    print("Fréquence")
    wf = app["Exposure"].to_numpy()
    yf = app["Nb"].to_numpy() / wf
    freq, res_freq, choix_freq = selectionner({
        "Constante": (lambda p, n: Constante(), [{}]),
        "GLM Poisson": (lambda p, n: GLM("poisson"), [{}]),
        "LightGBM": (lambda p, n: LightGBM("poisson", p, n), GRILLE_LGB),
        "XGBoost": (lambda p, n: XGBoost("count:poisson", p, n), GRILLE_XGB),
        "LightGBM libre": (lambda p, n: LightGBM("poisson", p, n, croissantes=()), GRILLE_LGB),
        "GLM + LightGBM libre": (
            lambda p, n: LightGBM("poisson", p, n, base=GLM("poisson"), croissantes=()), GRILLE_LGB),
    }, app, yf, wf, 1, eligibles=MONOTONES)
    wt = test["Exposure"].to_numpy()
    yt = test["Nb"].to_numpy() / wt
    for nom, m in freq.items():
        p = m.predict(test)
        res_freq[nom] |= {"deviance_test": ev.deviance(yt, p, wt, 1),
                          "gini_test": ev.gini(test["Nb"], p, wt),
                          "reel_sur_predit": float(test["Nb"].sum() / (p * wt).sum())}

    # --- Coût moyen écrêté ---
    # La contrainte de malus vaut aussi ici : la prime est le produit des deux modèles.
    print("Coût moyen")
    s_app, s_test = (d[d["Nb"] > 0].reset_index(drop=True) for d in (app, test))
    ws = s_app["Nb"].to_numpy()
    ys = s_app["ChargeEcretee"].to_numpy() / ws
    cout, res_cout, choix_cout = selectionner({
        "Constante": (lambda p, n: Constante(), [{}]),
        "GLM Gamma": (lambda p, n: GLM("gamma"), [{}]),
        "LightGBM": (lambda p, n: LightGBM("gamma", p, n), GRILLE_COUT),
    }, s_app, ys, ws, 2)
    wst = s_test["Nb"].to_numpy()
    yst = s_test["ChargeEcretee"].to_numpy() / wst
    for nom, m in cout.items():
        p = m.predict(s_test)
        res_cout[nom] |= {"deviance_test": ev.deviance(yst, p, wst, 2),
                          "reel_sur_predit": float(s_test["ChargeEcretee"].sum() / (p * wst).sum())}

    # --- Prime pure ---
    print("Prime pure (Tweedie directe)")
    yp = app["ChargeEcretee"].to_numpy() / wf
    tweedie, res_tw, _ = selectionner(
        {"LightGBM Tweedie": (lambda p, n: LightGBM("tweedie", p, n), GRILLE_LGB)},
        app, yp, wf, c.PUISSANCE_TWEEDIE)

    nom_retenu = f"{choix_freq} × {choix_cout}"
    primes = {
        "Tarif unique": np.full(len(test), np.average(yp, weights=wf)),
        "GLM × GLM": freq["GLM Poisson"].predict(test) * cout["GLM Gamma"].predict(test),
        "LightGBM Tweedie": tweedie["LightGBM Tweedie"].predict(test),
        nom_retenu: freq[choix_freq].predict(test) * cout[choix_cout].predict(test),
    }
    charge = test["ChargeEcretee"].to_numpy()
    res_prime = {nom: {
        "deviance_tweedie_test": ev.deviance(charge / wt, p, wt, c.PUISSANCE_TWEEDIE),
        "gini_test": ev.gini(charge, p, wt),
        "reel_sur_predit": float(charge.sum() / (p * wt).sum()),
    } for nom, p in primes.items()}

    # --- Graves : estimés sur les seuls contrats d'apprentissage ---
    sev = pd.read_parquet(c.DONNEES / "freMTPL2sev.parquet")
    graves = analyser_graves(sev.loc[sev["IDpol"].isin(app["IDpol"]), "ClaimAmount"])
    tarif = Tarif(freq[choix_freq], cout[choix_cout], graves["taux_graves"])
    tarif_glm = Tarif(freq["GLM Poisson"], cout["GLM Gamma"], graves["taux_graves"])

    p_glm, p_ml = primes["GLM × GLM"], primes[nom_retenu]
    dl = ev.double_lift(charge, p_glm, p_ml, wt)
    devis = tarif.devis(test)
    baisses = part_baisses_malus(tarif, test.sample(min(2_000, len(test)), random_state=c.GRAINE))
    resultats = {
        "donnees": {
            "contrats": len(df),
            "exposition": float(df["Exposure"].sum()),
            "sinistres_retenus": int(df["Nb"].sum()),
            "contrats_sinistres_sans_montant": int(((df["NbDeclare"] > 0) & (df["NbBrut"] == 0)).sum()),
            "lignes_profil_repete": int(df.duplicated("Groupe").sum()),
            "frequence": float(df["Nb"].sum() / df["Exposure"].sum()),
            "cout_moyen_ecrete": float(df["ChargeEcretee"].sum() / df["Nb"].sum()),
            "contrats_app": len(app),
            "contrats_test": len(test),
        },
        "frequence": res_freq,
        "cout_moyen": res_cout,
        "tweedie": res_tw,
        "prime_pure": res_prime,
        "retenu": {"frequence": choix_freq, "cout_moyen": choix_cout},
        "gain_gini_prime_vs_glm": ev.bootstrap_gini(charge, p_glm, p_ml, wt, test["Groupe"]),
        "gain_gini_frequence_vs_glm": ev.bootstrap_gini(
            test["Nb"], freq["GLM Poisson"].predict(test), freq[choix_freq].predict(test),
            wt, test["Groupe"]),
        "concurrence_a_glm_b_ml": ev.concurrence(
            charge * (1 + graves["taux_graves"]), p_glm * (1 + graves["taux_graves"]),
            p_ml * (1 + graves["taux_graves"]), wt, c.TAUX_FRAIS + c.TAUX_MARGE),
        "graves": graves,
        "part_profils_prime_en_baisse_avec_malus": baisses,
        "primes_test": {
            "commerciale_moyenne": float(np.average(devis["prime_commerciale_ht"], weights=wt)),
            "quantiles_1_50_99": np.percentile(devis["prime_commerciale_ht"], [1, 50, 99]).tolist(),
            "charge_totale_reelle_sur_prime_pure": float(
                test["ChargeTotale"].sum() / (devis["prime_pure"] * wt).sum()),
        },
    }
    (c.RAPPORTS / "resultats.json").write_text(
        json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
    freq["GLM Poisson"].relativites().round(4).to_csv(c.RAPPORTS / "relativites_frequence.csv", index=False)
    cout["GLM Gamma"].relativites().round(4).to_csv(c.RAPPORTS / "relativites_cout_moyen.csv", index=False)
    dl.round(2).to_csv(c.RAPPORTS / "double_lift.csv")
    joblib.dump({"ml": tarif, "glm": tarif_glm}, c.MODELES / "tarifs.joblib", compress=3)

    # --- Graphiques ---
    gr.anomalie_donnees(df)
    gr.effets(test, freq["GLM Poisson"].predict(test), freq[choix_freq].predict(test))
    gr.importance_shap(freq["LightGBM"].contributions(
        test.sample(min(20_000, len(test)), random_state=c.GRAINE)))
    gr.courbes_lorenz(charge, p_glm, p_ml, wt, res_prime["GLM × GLM"]["gini_test"],
                      res_prime[nom_retenu]["gini_test"])
    gr.lift(ev.table_lift(charge, p_glm, wt), ev.table_lift(charge, p_ml, wt))
    gr.graph_double_lift(dl)
    print(f"Tarif retenu : {nom_retenu}. Résultats dans {c.RAPPORTS}")


if __name__ == "__main__":
    main()
