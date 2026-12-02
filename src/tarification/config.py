"""Hypothèses et chemins du projet, réunis en un seul endroit."""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
DONNEES = RACINE / "data" / "raw"
MODELES = RACINE / "models"
RAPPORTS = RACINE / "reports"
FIGURES = RAPPORTS / "figures"

GRAINE = 42
PART_TEST = 0.20
NB_PLIS = 4

# --- Hypothèses actuarielles ---
SEUIL_GRAVE = 20_000.0   # € : écrêtement de chaque sinistre
NB_SINISTRES_MAX = 4     # au-delà : erreurs de saisie manifestes
EXPOSITION_MAX = 1.0     # année-police
PUISSANCE_TWEEDIE = 1.5  # puissance de la déviance d'évaluation

# Chargements ILLUSTRATIFS, en % de la prime commerciale hors taxes
TAUX_FRAIS = 0.25
TAUX_MARGE = 0.05

SOURCES = {
    "freMTPL2freq.parquet": (
        "https://data.openml.org/datasets/0004/41214/dataset_41214.pq",
        "aead80a9ac68baf2c78fc1beaa287441d88d06cc11be60a1f226784d164c6dd7",
    ),
    "freMTPL2sev.parquet": (
        "https://data.openml.org/datasets/0004/41215/dataset_41215.pq",
        "c721d570c42eeaf4a70cc12f4c1e04095a6046f6cdbc01fad919274879783e60",
    ),
}
