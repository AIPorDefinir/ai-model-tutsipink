"""Métricas de evaluación a nivel foto y a nivel vaca, por pliegue y en resumen."""

import numpy as np
import pandas as pd

from . import config

# Tolerancia numérica para que un error de exactamente 0.25 cuente como "dentro de ±0.25".
EPS = 1e-9


def metricas(y, pred):
    """MAE, RMSE y porcentaje de predicciones dentro de ±0.25 y ±0.5 de BCS."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = np.abs(pred - y)
    return {
        "mae": float(err.mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "dentro_025": float(100 * (err <= 0.25 + EPS).mean()),
        "dentro_050": float(100 * (err <= 0.5 + EPS).mean()),
        "n": int(len(y)),
    }


def agregar_por_vaca(pred_fotos, col="pred"):
    """Promedia las predicciones de las fotos de cada vaca (fusión de vistas a nivel vaca)."""
    return (
        pred_fotos.groupby("id_vaca")
        .agg(fold=("fold", "first"), bcs=("bcs", "first"), pred=(col, "mean"), n_fotos=(col, "size"))
        .reset_index()
    )


def tabla_por_pliegue(pred_fotos, pred_vacas=None, evaluaciones=None):
    """Métricas de cada pliegue a nivel foto y a nivel vaca.

    pred_fotos necesita las columnas id_vaca, fold, bcs y pred. Si no se pasa pred_vacas,
    se calcula promediando las fotos de cada vaca. Si se pasan las evaluaciones reales,
    también se mide el MAE de la vaca contra cada evaluación sin promediar.
    """
    if pred_vacas is None:
        pred_vacas = agregar_por_vaca(pred_fotos)
    filas = []
    for fold in sorted(pred_vacas["fold"].unique()):
        fila = {"fold": int(fold)}
        if pred_fotos is not None:
            f = pred_fotos[pred_fotos["fold"] == fold]
            fila.update({f"foto_{k}": v for k, v in metricas(f["bcs"], f["pred"]).items()})
        v = pred_vacas[pred_vacas["fold"] == fold]
        fila.update({f"vaca_{k}": v_ for k, v_ in metricas(v["bcs"], v["pred"]).items()})
        if evaluaciones is not None:
            e = evaluaciones.merge(v[["id_vaca", "pred"]], on="id_vaca")
            fila["vaca_mae_eval"] = float(np.abs(e["pred"] - e["bcs"]).mean())
        filas.append(fila)
    return pd.DataFrame(filas)


def resumen(por_pliegue):
    """Promedio y desviación estándar entre pliegues (ddof=1) de cada métrica."""
    cols = [c for c in por_pliegue.columns if c != "fold" and not c.endswith("_n")]
    out = {}
    for c in cols:
        out[f"{c}_media"] = float(por_pliegue[c].mean())
        out[f"{c}_std"] = float(por_pliegue[c].std(ddof=1))
    for c in [c for c in por_pliegue.columns if c.endswith("_n")]:
        out[c] = int(por_pliegue[c].sum())
    return out


def recortar(pred):
    """Recorta las predicciones a la escala de BCS."""
    return np.clip(pred, config.BCS_MIN, config.BCS_MAX)
