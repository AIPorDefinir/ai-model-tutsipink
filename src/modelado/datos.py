"""Lectura del índice de fotos y caché de fotos reducidas.

Uso para generar la caché (una sola vez, tarda menos de un minuto):

    python -m src.modelado.datos --cache
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from . import config


def abrir_foto(ruta, lado=config.LADO_CACHE):
    """Abre una foto, la endereza según su EXIF y la reduce para que su lado largo mida `lado`."""
    with Image.open(ruta) as im:
        # draft() decodifica el JPG a una escala menor, así no cargamos los 24 MP completos.
        im.draft("RGB", (lado, lado))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((lado, lado), Image.Resampling.LANCZOS)
        return im.copy()


def leer_indice(dataset=None):
    """Lee indice_imagenes.csv y deja solo las fotos que entran al entrenamiento."""
    dataset = Path(dataset) if dataset else config.buscar_dataset()
    indice = pd.read_csv(dataset / "indice_imagenes.csv", dtype={"id_vaca": str})
    indice = indice[indice["usar_en_entrenamiento"] == "si"].copy()
    indice["fold"] = indice["fold"].astype(int)
    indice = indice.sort_values(["id_vaca", "vista", "ruta"]).reset_index(drop=True)
    return indice


def leer_evaluaciones(dataset=None):
    """Lee evaluaciones.csv (una fila por evaluación real de BCS, sin promediar)."""
    dataset = Path(dataset) if dataset else config.buscar_dataset()
    evaluaciones = pd.read_csv(dataset / "evaluaciones.csv", dtype={"id_vaca": str})
    return evaluaciones[evaluaciones["en_entrenamiento"] == "si"].copy()


def ruta_cache(ruta):
    """Ruta de la foto reducida dentro de data/cache/."""
    return config.CACHE / f"fotos_{config.LADO_CACHE}" / ruta


def _guardar_en_cache(args):
    origen, destino = args
    if destino.exists():
        return False
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".tmp")
    abrir_foto(origen).save(tmp, "JPEG", quality=95)
    tmp.rename(destino)
    return True


def generar_cache(dataset=None, procesos=8):
    """Reduce una sola vez cada foto del índice y la guarda en data/cache/fotos_<lado>/."""
    dataset = Path(dataset) if dataset else config.buscar_dataset()
    indice = leer_indice(dataset)
    tareas = [(dataset / r, ruta_cache(r)) for r in indice["ruta"]]
    with ProcessPoolExecutor(procesos) as ex:
        nuevas = sum(ex.map(_guardar_en_cache, tareas))
    faltan = [d for _, d in tareas if not d.exists()]
    print(f"Caché: {len(tareas)} fotos, {nuevas} nuevas, {len(faltan)} faltantes")
    return indice


def cargar_fotos(indice):
    """Carga en memoria las fotos de la caché del índice (unos pocos MB en total)."""
    return [Image.open(ruta_cache(r)).convert("RGB") for r in indice["ruta"]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", action="store_true", help="genera la caché de fotos reducidas")
    a = p.parse_args()
    if a.cache:
        generar_cache()
    else:
        p.print_help()
