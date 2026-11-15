"""Evaluación por VACA con Spark: continua y salida redondeada a 0.25, lado a lado.

Lee las predicciones por vaca del modelo (data/spark/predictions/<modelo>/, una fila por vaca y salida), calcula con
Spark SQL las vacas dentro de ±0.25 (n/N), el MAE por vaca y el % dentro de ±0.50, en total y por pliegue, y guarda
solo AGREGADOS en results/<modelo>/resumen.json (fuera de Git). Las predicciones por vaca nunca salen de data/.

Uso: python -m src.modeling.evaluate --modelo resnet50_vacas
"""
import argparse
import json

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from . import config

EPS = 1e-9


def con_redondeo(vacas: DataFrame) -> DataFrame:
    """Agrega pred_redondeada: múltiplo de 0.25 más cercano, recortado al rango de BCS del TRAIN del pliegue
    (misma regla que metrics.redondear_025)."""
    r = F.floor(F.col("pred") / config.PASO_BCS + 0.5) * config.PASO_BCS
    return vacas.withColumn("pred_redondeada", F.least(F.greatest(r, F.col("bcs_min_train")), F.col("bcs_max_train")))


def _agregados(col_pred, sufijo):
    err = F.abs(F.col(col_pred) - F.col("bcs"))
    return [
        F.count(F.lit(1)).alias("n_vacas"),
        F.sum(F.when(err <= 0.25 + EPS, 1).otherwise(0)).alias(f"vacas_025{sufijo}"),
        F.avg(err).alias(f"mae{sufijo}"),
        F.avg(F.when(err <= 0.5 + EPS, 100.0).otherwise(0.0)).alias(f"pct_050{sufijo}"),
    ]


def metricas(vacas: DataFrame, por=("modelo", "salida")) -> DataFrame:
    v = con_redondeo(vacas)
    cont = v.groupBy(*por).agg(*_agregados("pred", ""))
    red = v.groupBy(*por).agg(*_agregados("pred_redondeada", "_redondeada")).drop("n_vacas")
    m = cont.join(red, list(por))
    return (m.withColumn("pct_025", 100.0 * F.col("vacas_025") / F.col("n_vacas"))
             .withColumn("pct_025_redondeada", 100.0 * F.col("vacas_025_redondeada") / F.col("n_vacas")))


def revisar_cobertura(vacas: DataFrame):
    """Cada vaca debe evaluarse exactamente una vez por salida."""
    dup = vacas.groupBy("salida", "id_vaca").count().filter("count != 1").count()
    if dup:
        raise ValueError(f"{dup} vacas evaluadas más de una vez en alguna salida")


def texto(fila, sufijo=""):
    return (f"{fila['vacas_025' + sufijo]}/{fila['n_vacas']} vacas ±0.25 ({fila['pct_025' + sufijo]:.1f} %), "
            f"MAE {fila['mae' + sufijo]:.3f}, ±0.50 {fila['pct_050' + sufijo]:.1f} %")


def evaluar(spark, modelo, salidas=None):
    vacas = spark.read.parquet(str(config.PREDICCIONES / modelo))
    if salidas:
        vacas = vacas.filter(F.col("salida").isin(*salidas))
    vacas = vacas.cache()
    revisar_cobertura(vacas)
    total = metricas(vacas).toPandas()
    pliegues = metricas(vacas, ("modelo", "salida", "fold")).toPandas().sort_values(["salida", "fold"])
    elecciones = (vacas.select("salida", "k", "info").distinct().toPandas().sort_values(["salida", "k"]))
    carpeta = config.RESULTADOS / modelo
    carpeta.mkdir(parents=True, exist_ok=True)
    resumen = {
        "modelo": modelo,
        "titulo": config.MODELOS.get(modelo, modelo),
        "metrica_principal": "vacas con |error| <= 0.25 (n/N), por vaca",
        "salidas": {r["salida"]: {k: (None if v != v else v) for k, v in r.drop(["modelo", "salida"]).to_dict().items()}
                    for _, r in total.iterrows()},
        "por_pliegue": pliegues.drop(columns="modelo").to_dict("records"),
        "elecciones_por_pliegue": [{"salida": r["salida"], "k": int(r["k"]), **json.loads(r["info"])}
                                   for _, r in elecciones.iterrows()],
    }
    (carpeta / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=float))
    for _, r in total.sort_values("salida").iterrows():
        print(f"{config.MODELOS.get(modelo, modelo)} [{r['salida']}]", flush=True)
        print(f"  continua:               {texto(r)}", flush=True)
        print(f"  salida redondeada 0.25: {texto(r, '_redondeada')}", flush=True)
    print(f"Resumen agregado en {carpeta / 'resumen.json'}", flush=True)
    return resumen


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", required=True, help="identificador del modelo (nombre de su configuración)")
    a = p.parse_args()
    spark = config.crear_spark("bcs-evaluar")
    try:
        evaluar(spark, a.modelo)
    finally:
        spark.stop()
