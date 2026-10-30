"""Extrae los vectores de características (embeddings) de redes preentrenadas congeladas.

Se calculan una sola vez por red sobre la caché de fotos y se guardan en
data/cache/embeddings_<red>.npz. El vector de cada foto es el promedio del de la foto
y el de la foto volteada horizontalmente.

    python -m src.modelado.embeddings --redes efficientnet_b0 efficientnet_b2
"""

import argparse
import time

import numpy as np
import torch

from . import config, datos, red


def ruta_embeddings(nombre):
    return config.CACHE / f"embeddings_{nombre}.npz"


@torch.no_grad()
def extraer(nombre, indice, lote=16):
    modelo = red.crear_red(nombre).eval()
    tf = red.transform_eval(nombre)
    fotos = datos.cargar_fotos(indice)
    vectores = []
    for i in range(0, len(fotos), lote):
        x = torch.stack([tf(f) for f in fotos[i : i + lote]])
        v = (modelo(x) + modelo(torch.flip(x, dims=[3]))) / 2
        vectores.append(v.numpy())
    return np.concatenate(vectores).astype(np.float32)


def cargar(nombre, indice):
    """Carga los embeddings guardados y los ordena igual que el índice."""
    z = np.load(ruta_embeddings(nombre), allow_pickle=False)
    pos = {r: i for i, r in enumerate(z["rutas"])}
    return z["X"][[pos[r] for r in indice["ruta"]]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--redes", nargs="+", default=list(red.REDES))
    a = p.parse_args()
    torch.set_num_threads(config.HILOS)
    config.fijar_semillas()
    indice = datos.leer_indice()
    for nombre in a.redes:
        t0 = time.time()
        X = extraer(nombre, indice)
        np.savez(ruta_embeddings(nombre), X=X, rutas=indice["ruta"].to_numpy(dtype=str))
        print(f"{nombre}: {X.shape} en {time.time() - t0:.0f} s")
