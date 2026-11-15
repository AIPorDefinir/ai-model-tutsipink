"""Métricas por VACA (nunca por foto).

Métrica principal: vacas con |error| <= 0.25, reportadas como n/N (N = vacas evaluadas). Acompañan el MAE por vaca
y el % de vacas dentro de ±0.50. La salida redondeada a 0.25 se reporta en columna aparte, junto a la continua.
"""
import numpy as np
import pandas as pd

from . import config

EPS = 1e-9


def redondear_025(pred, bcs_min=config.BCS_MIN, bcs_max=config.BCS_MAX):
    """Salida redondeada a 0.25: la escala BCS se califica en pasos de 0.25 (Edmonson et al. 1989; Ferguson et al.
    1994). Redondeo al múltiplo de 0.25 más cercano (medios hacia arriba) y recorte al rango de BCS del TRAIN del
    pliegue. Regla fija, sin hiperparámetros. Ojo: para etiquetas en la rejilla, equivale a aceptar errores continuos
    de hasta ~0.375; por eso se reporta aparte y no reemplaza la cifra continua."""
    pred = np.asarray(pred, dtype=float)
    return np.clip(np.floor(pred / config.PASO_BCS + 0.5) * config.PASO_BCS, bcs_min, bcs_max)


def por_vaca(fotos, agregacion="media"):
    """fotos: columnas id_vaca, bcs, pred (y opcionalmente fold). Vaca = media o mediana de sus fotos."""
    fn = {"media": "mean", "mediana": "median"}[agregacion]
    cols = {"bcs": ("bcs", "first"), "pred": ("pred", fn), "n_fotos": ("pred", "size")}
    if "fold" in fotos:
        cols["fold"] = ("fold", "first")
    return fotos.groupby("id_vaca", as_index=False).agg(**cols)


def resumen(bcs, pred):
    e = np.abs(np.asarray(pred, float) - np.asarray(bcs, float))
    n = int(e.size)
    n025 = int((e <= 0.25 + EPS).sum())
    return {
        "n_vacas": n,
        "vacas_025": n025,
        "pct_025": 100.0 * n025 / n if n else float("nan"),
        "mae": float(e.mean()) if n else float("nan"),
        "pct_050": 100.0 * float((e <= 0.5 + EPS).mean()) if n else float("nan"),
    }


def tabla(vacas):
    """vacas: id_vaca, bcs, pred y opcionalmente bcs_min_train / bcs_max_train. Devuelve continua y redondeada."""
    fila = {"continua": resumen(vacas["bcs"], vacas["pred"])}
    lo = vacas["bcs_min_train"] if "bcs_min_train" in vacas else config.BCS_MIN
    hi = vacas["bcs_max_train"] if "bcs_max_train" in vacas else config.BCS_MAX
    fila["redondeada_025"] = resumen(vacas["bcs"], redondear_025(vacas["pred"], lo, hi))
    return fila


def texto(r):
    return f"{r['vacas_025']}/{r['n_vacas']} vacas ±0.25 ({r['pct_025']:.1f} %), MAE {r['mae']:.3f}, ±0.50 {r['pct_050']:.1f} %"


def errores_vaca(id_vaca, y, pred, agregacion="media"):
    v = por_vaca(pd.DataFrame({"id_vaca": id_vaca, "bcs": y, "pred": pred}), agregacion)
    return (v["pred"] - v["bcs"]).to_numpy()


def mae_vaca(id_vaca, y, pred, agregacion="media"):
    return float(np.abs(errores_vaca(id_vaca, y, pred, agregacion)).mean())
