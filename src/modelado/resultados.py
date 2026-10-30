"""Guardado de predicciones y métricas de cada modelo, y tabla comparativa en results/.

Uso para rehacer la tabla comparativa a partir de lo que ya está en results/modelos/:

    python -m src.modelado.resultados
"""

import json

import numpy as np
import pandas as pd

from . import config, metricas
from .datos import leer_evaluaciones

COLUMNAS_TABLA = [
    ("vaca_mae", "MAE vaca"),
    ("vaca_rmse", "RMSE vaca"),
    ("vaca_dentro_025", "% vaca ±0.25"),
    ("vaca_dentro_050", "% vaca ±0.5"),
    ("vaca_mae_eval", "MAE vaca vs evaluaciones"),
    ("foto_mae", "MAE foto"),
    ("foto_rmse", "RMSE foto"),
    ("foto_dentro_025", "% foto ±0.25"),
    ("foto_dentro_050", "% foto ±0.5"),
]


def guardar_modelo(nombre, descripcion, pred_fotos=None, pred_vacas=None, extra=None):
    """Guarda las predicciones fuera de pliegue y las métricas de un modelo en results/modelos/<nombre>/."""
    carpeta = config.RESULTADOS / "modelos" / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    if pred_vacas is None:
        pred_vacas = metricas.agregar_por_vaca(pred_fotos)
    por_pliegue = metricas.tabla_por_pliegue(pred_fotos, pred_vacas, leer_evaluaciones())
    if pred_fotos is not None:
        pred_fotos.to_csv(carpeta / "predicciones_fotos.csv", index=False)
    pred_vacas.to_csv(carpeta / "predicciones_vacas.csv", index=False)
    por_pliegue.to_csv(carpeta / "metricas_pliegue.csv", index=False)
    res = {"modelo": nombre, "descripcion": descripcion, **metricas.resumen(por_pliegue), **(extra or {})}
    (carpeta / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"{nombre}: MAE vaca {res['vaca_mae_media']:.3f} ± {res['vaca_mae_std']:.3f}", end="")
    if "foto_mae_media" in res:
        print(f", MAE foto {res['foto_mae_media']:.3f} ± {res['foto_mae_std']:.3f}", end="")
    print()
    return res


def _celda(fila, col):
    m, s = fila.get(f"{col}_media"), fila.get(f"{col}_std")
    if m is None or pd.isna(m):
        return "n/a"
    return f"{m:.1f} ± {s:.1f}" if "dentro" in col else f"{m:.3f} ± {s:.3f}"


def tabla_comparativa():
    """Junta los resumen.json de results/modelos/ en results/comparacion.csv y results/comparacion.md."""
    filas = [json.loads(p.read_text()) for p in sorted((config.RESULTADOS / "modelos").glob("*/resumen.json"))]
    tabla = pd.DataFrame(filas).sort_values("vaca_mae_media").reset_index(drop=True)
    tabla.to_csv(config.RESULTADOS / "comparacion.csv", index=False)

    lineas = [
        "# Comparación de modelos (validación cruzada de 5 pliegues por vaca)",
        "",
        "Promedio ± desviación estándar entre los 5 pliegues. Ordenado por MAE a nivel vaca.",
        "A nivel vaca se promedian las predicciones de todas las fotos de la vaca.",
        "",
        "| Modelo | Vacas | Fotos | " + " | ".join(t for _, t in COLUMNAS_TABLA) + " |",
        "| :---- | ----: | ----: | " + " | ".join("----:" for _ in COLUMNAS_TABLA) + " |",
    ]
    for _, f in tabla.iterrows():
        n_fotos = f.get("foto_n")
        n_fotos = "n/a" if n_fotos is None or pd.isna(n_fotos) else int(n_fotos)
        celdas = [_celda(f, c) for c, _ in COLUMNAS_TABLA]
        lineas.append(f"| {f['modelo']} | {int(f['vaca_n'])} | {n_fotos} | " + " | ".join(celdas) + " |")
    lineas += ["", "Descripción de cada modelo:", ""]
    lineas += [f"* **{f['modelo']}**: {f['descripcion']}" for _, f in tabla.iterrows()]
    (config.RESULTADOS / "comparacion.md").write_text("\n".join(lineas) + "\n")
    return tabla


def evaluar_en_posterior(nombre):
    """Evalúa un modelo de todas las vistas solo con sus fotos posteriores (fuera de pliegue).

    Sirve para compararlo en igualdad de condiciones con los modelos de solo vista posterior,
    que no pueden predecir las 7 vacas sin foto posterior.
    """
    carpeta = config.RESULTADOS / "modelos" / nombre
    pred = pd.read_csv(carpeta / "predicciones_fotos.csv", dtype={"id_vaca": str})
    pred = pred[pred["vista"] == "posterior"].reset_index(drop=True)
    desc = json.loads((carpeta / "resumen.json").read_text())["descripcion"]
    return guardar_modelo(f"{nombre}_eval_posterior", f"{desc} Evaluado solo con las fotos posteriores (mismas 59 vacas que los modelos de vista posterior).", pred)


def semillas(base):
    """Junta las corridas de validación cruzada de un modelo con distintas semillas.

    Guarda results/semillas_<base>.csv (una fila por semilla) y agrega el modelo
    <base>_ensamble, que promedia por foto las predicciones fuera de pliegue de todas las semillas.
    Como cada semilla es una validación cruzada honesta, su promedio también lo es.
    """
    modelos = config.RESULTADOS / "modelos"
    carpetas = [modelos / base, *sorted(modelos.glob(f"{base}_s[0-9]*"))]
    filas, preds = [], []
    for c in carpetas:
        r = json.loads((c / "resumen.json").read_text())
        filas.append({"modelo": c.name, "semilla": r.get("semilla"), **{k: v for k, v in r.items() if k.endswith(("_media", "_std"))}})
        preds.append(pd.read_csv(c / "predicciones_fotos.csv", dtype={"id_vaca": str}))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(config.RESULTADOS / f"semillas_{base}.csv", index=False)
    ens = preds[0].drop(columns="pred").copy()
    ens["pred"] = np.mean([p.set_index("ruta").loc[ens["ruta"], "pred"].to_numpy() for p in preds], axis=0)
    desc = json.loads((carpetas[0] / "resumen.json").read_text())["descripcion"]
    guardar_modelo(f"{base}_ensamble", f"Promedio de {len(preds)} semillas de: {desc}", ens)
    return tabla


def errores_por_bcs(nombre):
    """Error a nivel vaca por cada valor de BCS real, para ver si el modelo se pega a la media."""
    carpeta = config.RESULTADOS / "modelos" / nombre
    v = pd.read_csv(carpeta / "predicciones_vacas.csv", dtype={"id_vaca": str})
    v["error"] = v["pred"] - v["bcs"]
    tabla = v.groupby("bcs").agg(
        vacas=("id_vaca", "size"),
        pred_media=("pred", "mean"),
        error_medio=("error", "mean"),
        mae=("error", lambda e: e.abs().mean()),
    ).reset_index()
    tabla.to_csv(carpeta / "errores_por_bcs.csv", index=False)
    resumen = {
        "correlacion_pearson": float(v["bcs"].corr(v["pred"])),
        "desv_bcs_real": float(v["bcs"].std()),
        "desv_bcs_predicho": float(v["pred"].std()),
        "pred_min": float(v["pred"].min()),
        "pred_max": float(v["pred"].max()),
    }
    (carpeta / "dispersion.json").write_text(json.dumps(resumen, indent=2))
    return tabla, resumen


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-posterior", nargs="*", default=[], help="modelos de todas las vistas que también se evalúan solo con fotos posteriores")
    p.add_argument("--semillas", nargs="*", default=[], help="modelos con repeticiones de semilla (<modelo>_s<semilla>) para resumir y promediar")
    p.add_argument("--errores-por-bcs", nargs="*", default=[], help="modelos para los que se calcula el error por valor de BCS")
    a = p.parse_args()
    for nombre in a.semillas:
        print(semillas(nombre).filter(regex="modelo|vaca_mae|foto_mae").to_string())
    for nombre in a.eval_posterior:
        evaluar_en_posterior(nombre)
    for nombre in a.errores_por_bcs:
        print(nombre, errores_por_bcs(nombre)[1])
    t = tabla_comparativa()
    print(t[["modelo", "vaca_mae_media", "vaca_mae_std", "foto_mae_media"]].to_string())
