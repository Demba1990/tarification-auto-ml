"""Modèles de fréquence, de coût moyen et de prime pure.

Tous partagent la même interface : ``fit(df, y, w)`` puis ``predict(df)``, où
``y`` est un taux (par an ou par sinistre) et ``w`` le poids associé.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import GammaRegressor, PoissonRegressor

from . import config as c
from .donnees import VARIABLES

CATEGORIES = ["VehBrand", "VehGas", "Region"]
NUMERIQUES = [v for v in VARIABLES if v not in CATEGORIES]

# Classes tarifaires du GLM : bornes inférieures incluses.
CLASSES = {
    # 50 = bonus maximal ; 100 = niveau d'un nouveau conducteur ; au-delà = malus.
    "BonusMalus": ([0, 51, 56, 91, 100, 101, 400], ["50", "51-55", "56-90", "91-99", "100", "101+"]),
    "DrivAge": ([18, 21, 26, 31, 41, 51, 71, 200],
                ["18-20", "21-25", "26-30", "31-40", "41-50", "51-70", "71+"]),
    "VehAge": ([0, 1, 5, 11, 16, 200], ["0", "1-4", "5-10", "11-15", "16+"]),
    "VehPower": ([0, 5, 6, 7, 8, 9, 10, 200], ["4", "5", "6", "7", "8", "9", "10+"]),
}


class Constante:
    """Référence : la moyenne du portefeuille pour tout le monde."""

    def fit(self, df, y, w):
        self.moyenne_ = float(np.average(y, weights=w))
        return self

    def predict(self, df):
        return np.full(len(df), self.moyenne_)


class GLM:
    """GLM log-lien (Poisson ou Gamma) à classes tarifaires, avec erreurs standards.

    La modalité la plus exposée de chaque variable sert de référence.
    """

    def __init__(self, famille: str):
        self.famille = famille

    @staticmethod
    def _classer(df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for var, (bornes, noms) in CLASSES.items():
            out[var] = pd.cut(df[var], bornes, right=False, labels=noms).astype(str)
        for var in CATEGORIES:
            out[var] = df[var].astype(str)
        return pd.DataFrame(out, index=df.index)

    def _matrice(self, df: pd.DataFrame) -> np.ndarray:
        classes = self._classer(df)
        colonnes = [(classes[v] == m).to_numpy(float) for v, m in self.modalites_]
        colonnes.append(np.log(df["Density"].to_numpy()) - self.log_densite_)
        return np.column_stack(colonnes)

    def fit(self, df, y, w):
        y, w = np.asarray(y, float), np.asarray(w, float)
        classes = self._classer(df)
        self.references_, self.modalites_ = {}, []
        for var in classes:
            poids = pd.Series(w).groupby(classes[var].to_numpy()).sum()
            self.references_[var] = poids.idxmax()
            self.modalites_ += [(var, m) for m in poids.index if m != poids.idxmax()]
        self.log_densite_ = float(np.average(np.log(df["Density"]), weights=w))

        X = self._matrice(df)
        classe = {"poisson": PoissonRegressor, "gamma": GammaRegressor}[self.famille]
        # Pénalité ridge quasi nulle : elle stabilise seulement le calcul.
        reg = classe(alpha=1e-7, solver="newton-cholesky", max_iter=100, tol=1e-7)
        reg.fit(X, y, sample_weight=w)
        self.beta_ = np.r_[reg.intercept_, reg.coef_]

        # Information de Fisher, avec dispersion de Pearson.
        Xc = np.column_stack([np.ones(len(X)), X])
        mu = np.exp(Xc @ self.beta_)
        variance = mu if self.famille == "poisson" else mu**2
        self.phi_ = float((w * (y - mu) ** 2 / variance).sum() / (len(y) - len(self.beta_)))
        poids_irls = w * (mu if self.famille == "poisson" else 1.0)
        fisher = (Xc * poids_irls[:, None]).T @ Xc
        self.se_ = np.sqrt(self.phi_ * np.diag(np.linalg.inv(fisher)))
        return self

    def predict(self, df):
        return np.exp(self.beta_[0] + self._matrice(df) @ self.beta_[1:])

    def relativites(self) -> pd.DataFrame:
        """Table des coefficients tarifaires multiplicatifs, avec IC à 95 %."""
        noms = [("Constante", "")] + self.modalites_ + [("Density", "par unité de log")]
        z = self.beta_ / self.se_
        return pd.DataFrame({
            "variable": [n[0] for n in noms],
            "modalite": [n[1] for n in noms],
            "relativite": np.exp(self.beta_),
            "ic95_bas": np.exp(self.beta_ - 1.96 * self.se_),
            "ic95_haut": np.exp(self.beta_ + 1.96 * self.se_),
            "p_valeur": 2 * stats.norm.sf(np.abs(z)),
        })


class _Boosting:
    """Socle commun : encodage fixe des catégories et calage sur l'observé."""

    def _apprendre_categories(self, df):
        self.categories_ = {v: sorted(df[v].astype(str).unique()) for v in CATEGORIES}

    def _encoder(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[NUMERIQUES].astype(float)
        for var in CATEGORIES:
            X[var] = pd.Categorical(df[var].astype(str), categories=self.categories_[var])
        return X[VARIABLES]

    def _caler(self, df, y, w):
        """Équilibre technique : charge prédite = charge observée en apprentissage."""
        self.calage_ = 1.0
        self.calage_ = float(np.sum(w * y) / np.sum(w * self.predict(df)))


class LightGBM(_Boosting):
    """Gradient boosting LightGBM ; hybride si ``base`` fournit un GLM de départ.

    Dans l'hybride, ``croissantes`` porte sur la correction apportée au GLM et non
    sur la prime : imposer la croissance interdirait de réduire une pente trop forte.
    """

    def __init__(self, objectif, params=None, arbres=2000, base=None, croissantes=("BonusMalus",)):
        self.objectif, self.params, self.arbres = objectif, params or {}, arbres
        self.base, self.croissantes = base, croissantes

    def _jeu(self, df, y, w, reference=None):
        depart = None if self.base is None else np.log(self.base.predict(df))
        return lgb.Dataset(self._encoder(df), y, weight=w, init_score=depart, reference=reference)

    def fit(self, df, y, w, validation=None):
        self._apprendre_categories(df)
        if self.base is not None:
            self.base.fit(df, y, w)
        params = {
            "objective": self.objectif, "learning_rate": 0.05, "verbosity": -1,
            "monotone_constraints": [int(v in self.croissantes) for v in VARIABLES],
            "bagging_freq": 1, "bagging_fraction": 0.8, "feature_fraction": 0.8,
            "cat_smooth": 50, "seed": c.GRAINE,
            "deterministic": True, "force_row_wise": True, **self.params,
        }
        if self.objectif == "tweedie":
            params["tweedie_variance_power"] = c.PUISSANCE_TWEEDIE
        app = self._jeu(df, y, w)
        options = {}
        if validation is not None:
            options = {"valid_sets": [self._jeu(*validation, reference=app)],
                       "callbacks": [lgb.early_stopping(50, verbose=False)]}
        self.booster_ = lgb.train(params, app, self.arbres, **options)
        self.nb_arbres_ = self.booster_.best_iteration if validation is not None else self.arbres
        self._caler(df, y, w)
        return self

    def predict(self, df):
        brut = self.booster_.predict(self._encoder(df), raw_score=True,
                                     num_iteration=self.nb_arbres_)
        socle = 1.0 if self.base is None else self.base.predict(df)
        return self.calage_ * socle * np.exp(brut)

    def contributions(self, df) -> pd.DataFrame:
        """Valeurs de SHAP exactes (TreeSHAP), sur l'échelle logarithmique."""
        s = self.booster_.predict(self._encoder(df), pred_contrib=True,
                                  num_iteration=self.nb_arbres_)
        return pd.DataFrame(s[:, :-1], columns=VARIABLES, index=df.index)


class XGBoost(_Boosting):
    """Gradient boosting XGBoost, variables catégorielles en indicatrices."""

    def __init__(self, objectif, params=None, arbres=2000, croissantes=("BonusMalus",)):
        self.objectif, self.params, self.arbres = objectif, params or {}, arbres
        self.croissantes = croissantes

    def _dmatrix(self, df, y=None, w=None):
        X = pd.get_dummies(self._encoder(df), columns=CATEGORIES, dtype=float)
        self.colonnes_ = list(X.columns)
        return xgb.DMatrix(X, y, weight=w)

    def fit(self, df, y, w, validation=None):
        self._apprendre_categories(df)
        app = self._dmatrix(df, y, w)
        params = {
            "objective": self.objectif, "eta": 0.05, "tree_method": "hist",
            "subsample": 0.8, "colsample_bytree": 0.8, "seed": c.GRAINE, "verbosity": 0,
            "monotone_constraints": tuple(int(v in self.croissantes) for v in self.colonnes_),
            **self.params,
        }
        options = {}
        if validation is not None:
            options = {"evals": [(self._dmatrix(*validation), "val")],
                       "early_stopping_rounds": 50, "verbose_eval": False}
        self.booster_ = xgb.train(params, app, self.arbres, **options)
        self.nb_arbres_ = self.booster_.best_iteration + 1 if validation is not None else self.arbres
        self._caler(df, y, w)
        return self

    def predict(self, df):
        return self.calage_ * self.booster_.predict(
            self._dmatrix(df), iteration_range=(0, self.nb_arbres_)).astype(float)
