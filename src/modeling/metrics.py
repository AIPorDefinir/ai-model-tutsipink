"""Métricas por vaca: vacas dentro de ±0.25 (n/N), MAE y % dentro de ±0.50, continuas y con salida redondeada."""
import numpy as np
import pandas as pd

from . import config


def redondear_025(pred, bcs_min=config.BCS_MIN, bcs_max=config.BCS_MAX):
    """Salida redondeada a 0.25: múltiplo de 0.25 más cercano, recortado al rango de BCS del TRAIN."""
    pred = np.asarray(pred, dtype=float)
    return np.clip(np.floor(pred / config.PASO_BCS + 0.5) * config.PASO_BCS, bcs_min, bcs_max)


def pesos_vaca(id_vaca):
    """Peso por foto = 1 / fotos de su vaca, normalizado a media 1: cada vaca pesa lo mismo."""
    _, inv, cuenta = np.unique(np.asarray(id_vaca), return_inverse=True, return_counts=True)
    w = 1.0 / cuenta[inv]
    return w / w.mean()


def por_vaca(fotos, agregacion="media"):
    """fotos: id_vaca, bcs, pred (y opcionalmente fold). Vaca = media o mediana de sus fotos."""
    fn = {"media": "mean", "mediana": "median"}[agregacion]
    cols = {"bcs": ("bcs", "first"), "pred": ("pred", fn), "n_fotos": ("pred", "size")}
    if "fold" in fotos:
        cols["fold"] = ("fold", "first")
    return fotos.groupby("id_vaca", as_index=False).agg(**cols)


def errores_vaca(id_vaca, y, pred, agregacion="media"):
    v = por_vaca(pd.DataFrame({"id_vaca": id_vaca, "bcs": y, "pred": pred}), agregacion)
    return (v["pred"] - v["bcs"]).to_numpy()


def mae_vaca(id_vaca, y, pred, agregacion="media"):
    return float(np.abs(errores_vaca(id_vaca, y, pred, agregacion)).mean())


def dentro(errores, tolerancia=0.25):
    return int((np.abs(np.asarray(errores, float)) <= tolerancia + config.EPS).sum())


def resumen(bcs, pred):
    e = np.asarray(pred, float) - np.asarray(bcs, float)
    n = int(e.size)
    return {
        "n_vacas": n,
        "vacas_025": dentro(e),
        "pct_025": 100.0 * dentro(e) / n if n else float("nan"),
        "mae": float(np.abs(e).mean()) if n else float("nan"),
        "pct_050": 100.0 * dentro(e, 0.5) / n if n else float("nan"),
    }


def tabla(vacas):
    """vacas: id_vaca, bcs, pred y opcionalmente bcs_min_train / bcs_max_train. Devuelve continua y redondeada."""
    fila = {"continua": resumen(vacas["bcs"], vacas["pred"])}
    lo = vacas["bcs_min_train"] if "bcs_min_train" in vacas else config.BCS_MIN
    hi = vacas["bcs_max_train"] if "bcs_max_train" in vacas else config.BCS_MAX
    fila["redondeada_025"] = resumen(vacas["bcs"], redondear_025(vacas["pred"], lo, hi))
    return fila


def texto(r, sufijo=""):
    return (f"{r['vacas_025' + sufijo]}/{r['n_vacas']} vacas ±0.25 ({r['pct_025' + sufijo]:.1f} %), "
            f"MAE {r['mae' + sufijo]:.3f}, ±0.50 {r['pct_050' + sufijo]:.1f} %")


def lectura_oficial(salidas, oficial):
    """Métricas de la lectura oficial de un modelo a partir de resumen["salidas"] de evaluate.evaluar."""
    sufijo = "_redondeada" if oficial.get("redondeada_025") else ""
    r = salidas[oficial["salida"]]
    return {"salida": oficial["salida"], "redondeada_025": bool(sufijo), "n_vacas": r["n_vacas"],
            **{m: r[m + sufijo] for m in ("vacas_025", "pct_025", "mae", "pct_050")}}
