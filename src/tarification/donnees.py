"""Téléchargement, contrôle et préparation de la base freMTPL2."""
from __future__ import annotations

import hashlib
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from . import config as c

# « Area » est exclue : elle se déduit entièrement de « Density ».
VARIABLES = [
    "BonusMalus", "DrivAge", "VehAge", "VehPower",
    "Density", "VehBrand", "VehGas", "Region",
]


def telecharger() -> None:
    """Télécharge les fichiers manquants et vérifie leur empreinte SHA-256."""
    c.DONNEES.mkdir(parents=True, exist_ok=True)
    for nom, (url, empreinte) in c.SOURCES.items():
        chemin = c.DONNEES / nom
        if not chemin.exists():
            print(f"Téléchargement de {nom}…")
            urllib.request.urlretrieve(url, chemin)
        if hashlib.sha256(chemin.read_bytes()).hexdigest() != empreinte:
            raise ValueError(f"{nom} : empreinte inattendue, supprimez le fichier et relancez.")


def preparer(freq: pd.DataFrame, sev: pd.DataFrame) -> pd.DataFrame:
    """Construit une ligne par contrat, avec charge écrêtée et charge totale.

    - Le nombre de sinistres est recalculé depuis la table des montants : des
      milliers de contrats déclarent un sinistre sans aucun montant associé.
    - Chaque sinistre (et non chaque contrat) est écrêté au seuil des graves.
    """
    sev = sev.assign(Ecrete=sev["ClaimAmount"].clip(upper=c.SEUIL_GRAVE))
    agg = sev.groupby("IDpol").agg(
        NbBrut=("ClaimAmount", "size"),
        ChargeTotale=("ClaimAmount", "sum"),
        ChargeEcretee=("Ecrete", "sum"),
    )
    df = freq.rename(columns={"ClaimNb": "NbDeclare"}).merge(
        agg, left_on="IDpol", right_index=True, how="left"
    )
    df[agg.columns] = df[agg.columns].fillna(0.0)

    df["Exposure"] = df["Exposure"].clip(upper=c.EXPOSITION_MAX)
    df["Nb"] = df["NbBrut"].clip(upper=c.NB_SINISTRES_MAX)
    # Le plafonnement du nombre conserve le coût moyen du contrat.
    ratio = np.where(df["NbBrut"] > 0, df["Nb"] / df["NbBrut"].clip(lower=1), 0.0)
    df["ChargeTotale"] *= ratio
    df["ChargeEcretee"] *= ratio

    for col in ("VehBrand", "VehGas", "Region"):
        df[col] = df[col].astype(str).astype("category")
    for col in ("BonusMalus", "DrivAge", "VehAge", "VehPower", "Density"):
        df[col] = df[col].astype(float)

    # Un même profil peut occuper plusieurs lignes : il doit rester du même côté.
    df["Groupe"] = df.groupby(VARIABLES, observed=True).ngroup()
    return df.reset_index(drop=True)


def charger() -> pd.DataFrame:
    telecharger()
    return preparer(
        pd.read_parquet(c.DONNEES / "freMTPL2freq.parquet"),
        pd.read_parquet(c.DONNEES / "freMTPL2sev.parquet"),
    )


def separer(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Séparation apprentissage / test par groupes de profils identiques."""
    decoupe = GroupShuffleSplit(n_splits=1, test_size=c.PART_TEST, random_state=c.GRAINE)
    i_app, i_test = next(decoupe.split(df, groups=df["Groupe"]))
    return df.iloc[i_app].reset_index(drop=True), df.iloc[i_test].reset_index(drop=True)
