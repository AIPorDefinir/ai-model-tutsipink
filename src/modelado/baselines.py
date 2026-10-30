"""Modelos base evaluados con los 5 pliegues por vaca.

* media: predice la media del BCS de las fotos de entrenamiento.
* ridge_foto_<red>_<vistas>: regresión Ridge sobre los embeddings congelados de cada foto.
  A nivel vaca se promedian las predicciones de sus fotos.
* ridge_vaca_<red>: regresión Ridge a nivel vaca sobre el promedio de los embeddings de sus
  fotos posteriores y el de sus fotos laterales (fusión de vistas por embeddings).

Los hiperparámetros (alpha y el peso de las fotos) se eligen con validación cruzada anidada:
para cada pliegue de prueba se hace una búsqueda dejando fuera, uno por uno, los otros
4 pliegues de entrenamiento. El pliegue de prueba no se usa para nada en la búsqueda.

    python -m src.modelado.baselines --redes efficientnet_b0 efficientnet_b2
"""

import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, datos, embeddings, metricas, red, resultados

# Hay más variables (1280 o 1408) que fotos, así que con alpha <= 0.1 Ridge ya da la solución de
# norma mínima: probamos bajar hasta 1e-3 y las métricas salieron idénticas, por eso el grid
# empieza en 0.1.
ALPHAS = np.logspace(-1, 5, 13)
PESOS = ["foto", "vaca"]


def media(indice):
    pred = indice[["ruta", "id_vaca", "vista", "fold"]].copy()
    pred["bcs"] = indice["bcs_entrenamiento"]
    for k in range(config.K):
        prueba = indice["fold"] == k
        pred.loc[prueba, "pred"] = indice.loc[~prueba, "bcs_entrenamiento"].mean()
    return pred


def _pesos(indice, tipo):
    """'foto': cada foto pesa 1. 'vaca': cada vaca pesa 1 en total, sin importar cuántas fotos tenga."""
    if tipo == "foto":
        return np.ones(len(indice))
    return 1.0 / indice.groupby("id_vaca")["ruta"].transform("size").to_numpy()


def _ajustar(X, y, w, alpha):
    m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    m.fit(X, y, ridge__sample_weight=w)
    return m


def _mae_vaca(indice, pred):
    v = pd.DataFrame({"id_vaca": indice["id_vaca"].to_numpy(), "y": indice["bcs_entrenamiento"].to_numpy(), "p": pred})
    v = v.groupby("id_vaca").mean()
    return float(np.abs(v["p"] - v["y"]).mean())


def buscar(X, indice, grid, ajustar_predecir):
    """Elige la combinación del grid con menor MAE a nivel vaca dejando fuera cada pliegue de `indice`."""
    pliegues = sorted(indice["fold"].unique())
    mejor, mejor_mae = None, np.inf
    for params in grid:
        maes = []
        for k in pliegues:
            val = (indice["fold"] == k).to_numpy()
            p = ajustar_predecir(X[~val], indice[~val], X[val], indice[val], params)
            maes.append(_mae_vaca(indice[val], p))
        if np.mean(maes) < mejor_mae:
            mejor, mejor_mae = params, float(np.mean(maes))
    return mejor, mejor_mae


def _ridge_foto(Xtr, itr, Xte, ite, params):
    alpha, peso = params
    m = _ajustar(Xtr, itr["bcs_entrenamiento"].to_numpy(), _pesos(itr, peso), alpha)
    return metricas.recortar(m.predict(Xte))


def con_vista(X, indice):
    """Agrega a los embeddings tres columnas con la vista de la foto (codificación one-hot)."""
    vista = np.stack([(indice["vista"] == v).to_numpy() for v in config.VISTAS], axis=1).astype(np.float32)
    return np.hstack([X, vista])


def ridge_foto_pliegue(X, indice, k):
    """Búsqueda anidada y predicción del pliegue de prueba k. Solo lee etiquetas de los otros pliegues."""
    grid = list(itertools.product(ALPHAS, PESOS))
    prueba = (indice["fold"] == k).to_numpy()
    itr = indice[~prueba]
    params, mae_int = buscar(X[~prueba], itr, grid, _ridge_foto)
    pred = _ridge_foto(X[~prueba], itr, X[prueba], indice[prueba], params)
    return pred, {"alpha": float(params[0]), "peso": params[1], "mae_vaca_interno": mae_int}


def ridge_foto(X, indice):
    pred = indice[["ruta", "id_vaca", "vista", "fold"]].copy()
    pred["bcs"] = indice["bcs_entrenamiento"]
    elegidos = {}
    for k in range(config.K):
        pred.loc[(indice["fold"] == k).to_numpy(), "pred"], elegidos[k] = ridge_foto_pliegue(X, indice, k)
    return pred, elegidos


def matriz_vacas(X, indice):
    """Una fila por vaca: promedio de embeddings posteriores, promedio de laterales e indicadores.

    Cuando la vaca no tiene fotos de un grupo de vistas, ese bloque se deja en NaN y se llena
    con la media del entrenamiento dentro del ajuste (ver _ridge_vaca), para no usar datos de prueba.
    """
    grupos = {"posterior": indice["vista"] == "posterior", "lateral": indice["vista"] != "posterior"}
    vacas = indice.groupby("id_vaca").agg(fold=("fold", "first"), bcs_entrenamiento=("bcs_entrenamiento", "first"))
    bloques = []
    for nombre, mascara in grupos.items():
        df = pd.DataFrame(X[mascara.to_numpy()], index=indice.loc[mascara, "id_vaca"].to_numpy())
        bloques.append(df.groupby(level=0).mean().reindex(vacas.index).to_numpy())
    tiene = np.stack([~np.isnan(b[:, 0]) for b in bloques], axis=1).astype(np.float32)
    return np.hstack(bloques + [tiene]), vacas.reset_index()


def _ridge_vaca(Xtr, itr, Xte, ite, params):
    (alpha,) = params
    medias = np.nanmean(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), medias, Xtr)
    Xte = np.where(np.isnan(Xte), medias, Xte)
    m = _ajustar(Xtr, itr["bcs_entrenamiento"].to_numpy(), None, alpha)
    return metricas.recortar(m.predict(Xte))


def ridge_vaca(X, indice):
    Xv, vacas = matriz_vacas(X, indice)
    grid = [(a,) for a in ALPHAS]
    pred = vacas[["id_vaca", "fold"]].copy()
    pred["bcs"] = vacas["bcs_entrenamiento"]
    elegidos = {}
    for k in range(config.K):
        prueba = (vacas["fold"] == k).to_numpy()
        params, mae_int = buscar(Xv[~prueba], vacas[~prueba], grid, _ridge_vaca)
        pred.loc[prueba, "pred"] = _ridge_vaca(Xv[~prueba], vacas[~prueba], Xv[prueba], vacas[prueba], params)
        elegidos[k] = {"alpha": float(params[0]), "mae_vaca_interno": mae_int}
    pred["n_fotos"] = indice.groupby("id_vaca").size().reindex(pred["id_vaca"]).to_numpy()
    return pred, elegidos


def correr(redes):
    config.fijar_semillas()
    indice = datos.leer_indice()
    post = (indice["vista"] == "posterior").to_numpy()

    resultados.guardar_modelo("media", "Predice la media del BCS de las fotos de entrenamiento del pliegue.", media(indice))
    resultados.guardar_modelo(
        "media_posterior", "Igual que media, evaluado solo con fotos posteriores.", media(indice[post].reset_index(drop=True))
    )

    for nombre in redes:
        X = embeddings.cargar(nombre, indice)
        desc = f"Embeddings congelados de {red.REDES[nombre]} + Ridge"
        p, e = ridge_foto(con_vista(X, indice), indice)
        resultados.guardar_modelo(
            f"ridge_foto_{nombre}_todas", f"{desc} por foto, todas las vistas (con la vista como variable); vaca = promedio de sus fotos.", p, extra={"hiperparametros": e}
        )
        ip = indice[post].reset_index(drop=True)
        p, e = ridge_foto(X[post], ip)
        resultados.guardar_modelo(
            f"ridge_foto_{nombre}_posterior", f"{desc} por foto, solo vista posterior; vaca = promedio de sus fotos posteriores.", p, extra={"hiperparametros": e}
        )
        p, e = ridge_vaca(X, indice)
        resultados.guardar_modelo(
            f"ridge_vaca_{nombre}", f"{desc} a nivel vaca sobre el promedio de embeddings posteriores y laterales (fusión por embeddings).", None, p, extra={"hiperparametros": e}
        )
    resultados.tabla_comparativa()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--redes", nargs="+", default=list(red.REDES))
    a = p.parse_args()
    correr(a.redes)
