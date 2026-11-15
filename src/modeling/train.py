"""Redes Keras entrenadas de punta a punta (Modelo 1: CNN propia; y la referencia EfficientNetB0 del 3 de noviembre).

Protocolo por pliegue externo k (protocol.py): la época de paro se elige con un pliegue interno del TRAIN
(protocol.pliegue_paro), entrenando con los demás pliegues del TRAIN; luego se reentrena con todo el TRAIN durante esa
época y se predice el pliegue evaluado una sola vez (con reflejo horizontal). Vaca = promedio de sus fotos.

Uso directo (sin pasar por pipeline.py), p. ej. para la referencia EfficientNet:
  python -m src.modeling.train --variante b0_last2_all [--pliegues 0 1] [--epocas-max 2]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from . import config, protocol


def leer_fotos(entrada="original", vistas="all"):
    import pyarrow.parquet as pq

    fotos = pq.read_table(str(config.fotos_parquet(entrada)), partitioning="hive").to_pandas()
    fotos["fold"] = fotos["fold"].astype(int)
    fotos["id_vaca"] = fotos["id_vaca"].astype(str)
    if vistas != "all":
        fotos = fotos[fotos["vista"] == vistas]
    return fotos.sort_values(["id_vaca", "vista", "ruta"]).reset_index(drop=True)


def tarea_cnn(cfg, k):
    from . import network
    from .metrics import por_vaca
    from .tasks import filas_vacas

    hp = config.hiperparametros(cfg.get("variante", "cnn_propia"), **cfg.get("hiperparametros", {}))
    esquema = cfg["protocolo"]
    semilla = int(cfg["semilla"]) + k
    logs = config.ARTEFACTOS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    nombre = f"{cfg['nombre']}_k{k}"
    with open(logs / f"{nombre}.log", "w") as archivo_log:
        def registro(msg):
            print(f"[{nombre}] {msg}", flush=True)
            archivo_log.write(msg + "\n")
            archivo_log.flush()

        t0 = time.time()
        gpus = network.configurar_gpu(hp["dtype"])
        registro(f"GPU: {gpus}, hiperparámetros: {json.dumps(hp)}")
        fotos = leer_fotos(cfg["entrada"], hp["vistas"])
        X = network.decodificar(fotos["jpg"].tolist())
        fold, vacas, y = fotos["fold"].to_numpy(), fotos["id_vaca"].to_numpy(), fotos["bcs"].to_numpy(float)
        ev, tr = protocol.particion(fold, k, esquema)
        protocol.revisar(vacas, ev, tr)
        paro = protocol.pliegue_paro(k, esquema)
        ival = tr & (fold == paro)
        itr = tr & ~ival
        _, mejor_epoca, historia = network.entrenar(
            hp, X[itr], y[itr], vacas[itr], hp["epocas_max"], val=(X[ival], y[ival], vacas[ival]),
            semilla=semilla, registro=registro)
        mejor_epoca = max(1, int(mejor_epoca))
        modelo, _, _ = network.entrenar(hp, X[tr], y[tr], vacas[tr], mejor_epoca, semilla=semilla, registro=registro)
        pred = network.predecir(modelo, X[ev], hp)
        v = por_vaca(pd.DataFrame({"id_vaca": vacas[ev], "bcs": y[ev], "pred": pred}), "media")
        info = {"variante": hp["variante"], "pliegue_paro": paro, "mejor_epoca": mejor_epoca, "gpus": gpus,
                "mae_vaca_paro": min(h["mae_vaca_val"] for h in historia), "semilla": semilla,
                "segundos": round(time.time() - t0)}
        registro(f"listo: {json.dumps(info)}")
    return filas_vacas(v, cfg["nombre"], "continua", k, protocol.pliegue_evaluado(k, esquema), y[tr], info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variante", required=True, choices=list(config.VARIANTES))
    p.add_argument("--pliegues", type=int, nargs="+", default=list(range(config.K)))
    p.add_argument("--protocolo", default="laboratorio", choices=list(protocol.ESQUEMAS))
    p.add_argument("--epocas-max", type=int, help="solo para pruebas cortas")
    p.add_argument("--microlote", type=int)
    p.add_argument("--dtype", choices=["float32", "mixed_float16", "mixed_bfloat16"])
    a = p.parse_args()
    cambios = {k: v for k, v in {"epocas_max": a.epocas_max, "microlote": a.microlote, "dtype": a.dtype}.items() if v}
    cfg = {"nombre": a.variante, "tipo": "cnn", "variante": a.variante, "entrada": "original", "protocolo": a.protocolo,
           "semilla": config.SEMILLA, "hiperparametros": cambios}
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from . import tasks

    spark = config.crear_spark("bcs-entrenar", una_tarea_a_la_vez=True)
    t0 = time.time()
    try:
        destino = config.PREDICCIONES / (a.variante + ("_prueba" if cambios or len(a.pliegues) < config.K else ""))
        tasks.lanzar(spark, [{"cfg": json.dumps(cfg), "k": k, "semilla": config.SEMILLA} for k in a.pliegues], destino)
        print(f"Predicciones por vaca en {destino}", flush=True)
    finally:
        spark.stop()
    print(f"Listo en {time.time() - t0:.0f} s", flush=True)
