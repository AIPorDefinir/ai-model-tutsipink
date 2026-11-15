"""Dataset SINTÉTICO con la misma forma que el real (vacas.csv, indice_imagenes.csv, imagenes/<vista>/<vaca>/*.jpg).

Sirve para las pruebas y el notebook de demostración: no contiene ninguna foto ni etiqueta real. Cada «vaca» es un
rectángulo cuyo tono depende de su BCS más ruido, así que un extractor trivial de color ya encuentra señal.
Los pliegues se asignan como en la preparación de datos del equipo: vacas ordenadas por BCS e id, round-robin módulo 5.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def bcs_sinteticos(n, rng):
    rejilla = np.arange(2.25, 3.76, 0.25)
    y = rng.choice(rejilla, n, p=[0.08, 0.14, 0.2, 0.22, 0.18, 0.12, 0.06])
    medios = rng.random(n) < 0.15  # algunas vacas con BCS x.125 (promedio de dos evaluadores)
    return np.round(np.where(medios, np.minimum(y + 0.125, 3.875), y), 3)


def tablas(n_vacas=40, fotos_por_vaca=(3, 6), semilla=0):
    """Devuelve (vacas, indice) como DataFrames con las columnas del dataset."""
    rng = np.random.default_rng(semilla)
    ids = [f"{1000 + i}" for i in range(n_vacas)]
    y = bcs_sinteticos(n_vacas, rng)
    orden = sorted(range(n_vacas), key=lambda i: (y[i], int(ids[i])))
    fold = np.empty(n_vacas, int)
    fold[orden] = np.arange(n_vacas) % config.K
    vacas = pd.DataFrame({"id_vaca": ids, "en_entrenamiento": "si", "fold": fold, "bcs_entrenamiento": y})
    filas = []
    for i, v in enumerate(ids):
        for j in range(int(rng.integers(fotos_por_vaca[0], fotos_por_vaca[1] + 1))):
            vista = config.VISTAS[j % len(config.VISTAS)]
            usable = "si" if rng.random() > 0.1 or j == 0 else "no"
            carpeta = vista if usable == "si" else "no_usables"
            filas.append({"ruta": f"imagenes/{carpeta}/{v}/{v}_{j}.jpg", "id_vaca": v, "vista": vista,
                          "usable": usable, "usar_en_entrenamiento": usable, "fold": fold[i], "bcs_entrenamiento": y[i]})
    return vacas, pd.DataFrame(filas)


def imagen(bcs, rng, alto=128, ancho=96):
    """Imagen RGB uint8: fondo gris con un rectángulo cuyo tono crece con el BCS."""
    x = np.full((alto, ancho, 3), 124, np.uint8)
    t = (bcs - 2.0) / 2.0
    color = np.array([60 + 150 * t, 90 + 60 * t, 160 - 100 * t]) + rng.normal(0, 12, 3)
    y0, x0 = int(rng.integers(5, 25)), int(rng.integers(5, 20))
    x[y0:alto - y0, x0:ancho - x0] = np.clip(color, 0, 255).astype(np.uint8)
    return np.clip(x.astype(int) + rng.normal(0, 6, x.shape), 0, 255).astype(np.uint8)


def escribir(destino, n_vacas=40, semilla=0):
    """Escribe el dataset sintético en `destino` y devuelve (vacas, indice)."""
    from PIL import Image

    destino = Path(destino)
    rng = np.random.default_rng(semilla + 1)
    vacas, indice = tablas(n_vacas, semilla=semilla)
    destino.mkdir(parents=True, exist_ok=True)
    vacas.to_csv(destino / "vacas.csv", index=False)
    indice.to_csv(destino / "indice_imagenes.csv", index=False)
    for _, r in indice.iterrows():
        ruta = destino / r["ruta"]
        ruta.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        Image.fromarray(imagen(r["bcs_entrenamiento"], rng)).save(buf, "JPEG", quality=90)
        ruta.write_bytes(buf.getvalue())
    return vacas, indice


def embeddings(n_vacas=40, dim=16, ruido=0.3, semilla=0):
    """Embeddings sintéticos por foto (sin imágenes) para probar las cabezas: E, y, vacas, fold."""
    rng = np.random.default_rng(semilla)
    vacas, indice = tablas(n_vacas, semilla=semilla)
    indice = indice[indice["usar_en_entrenamiento"] == "si"].reset_index(drop=True)
    y = indice["bcs_entrenamiento"].to_numpy(float)
    direccion = rng.normal(size=dim)
    efecto_vaca = pd.Series(rng.normal(0, ruido, n_vacas), index=vacas["id_vaca"])
    z = (y - 3.0) + efecto_vaca.loc[indice["id_vaca"]].to_numpy() * 0.5
    E = np.outer(z, direccion) + rng.normal(0, ruido, (len(y), dim))
    return E, y, indice["id_vaca"].to_numpy(), indice["fold"].to_numpy(int)
