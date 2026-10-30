"""Rutas y parámetros que comparten todos los scripts de modelado."""

import os
import random
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]


def buscar_dataset():
    """Busca la carpeta dataset_bcs/ dentro de data/ (o en BCS_DATASET si está definida)."""
    if os.environ.get("BCS_DATASET"):
        return Path(os.environ["BCS_DATASET"]).resolve()
    for candidata in [RAIZ / "data" / "preparado" / "dataset_bcs", RAIZ / "data" / "dataset_bcs"]:
        if (candidata / "indice_imagenes.csv").is_file():
            return candidata
    raise FileNotFoundError("No encontré data/preparado/dataset_bcs/. Revisa el README de Modelado.")


DATA = RAIZ / "data"
CACHE = DATA / "cache"
RESULTADOS = RAIZ / "results"
ARTEFACTOS = RAIZ / "modelado" / "artefactos"

# Lado largo de las fotos de la caché. Las fotos originales miden hasta 4284 x 5712.
LADO_CACHE = 512

VISTAS = ["posterior", "lateral_izq", "lateral_der"]
K = 5
SEMILLA = 2026

# Hilos de torch. La máquina del equipo es compartida, así que no usamos todos los núcleos.
HILOS = int(os.environ.get("BCS_HILOS", 8))

# Escala completa del BCS. Las predicciones se recortan a este rango.
BCS_MIN, BCS_MAX = 1.0, 5.0


def fijar_semillas(semilla=SEMILLA):
    """Fija las semillas de random, numpy y torch para que las corridas se puedan repetir."""
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import torch

        torch.manual_seed(semilla)
    except ImportError:
        pass
