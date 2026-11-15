"""Tareas por pliegue (las mismas que Spark reparte) ejecutadas en el proceso, sobre embeddings de color de fotos
sintéticas escritos en Parquet. Cubre el camino tarea -> predicciones por vaca -> métricas sin necesitar Java."""
import json

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def datos(tmp_path_factory):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.modeling import config, embeddings, synthetic

    raiz = tmp_path_factory.mktemp("bcs")
    config.usar_datos(raiz)
    _, indice = synthetic.escribir(config.DATASET_LOCAL, n_vacas=25)
    fotos = indice[indice["usar_en_entrenamiento"] == "si"].reset_index(drop=True)
    jpgs = [(config.DATASET_LOCAL / r).read_bytes() for r in fotos["ruta"]]
    E = embeddings.embeber(embeddings.extractor_color_demo(), jpgs)
    tabla = pd.DataFrame({"ruta": fotos["ruta"], "id_vaca": fotos["id_vaca"].astype(str), "vista": fotos["vista"],
                          "fold": fotos["fold"].astype(int), "bcs": fotos["bcs_entrenamiento"].astype(float),
                          "emb": list(E.astype(np.float32))})
    pq.write_to_dataset(pa.Table.from_pandas(tabla, preserve_index=False),
                        str(embeddings.ruta_embeddings("color_demo", "original")), partition_cols=["fold"])
    return config


def _correr(cfg):
    from src.modeling import tasks

    cfg_json = json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")})
    return pd.concat([tasks.correr({"cfg": cfg_json, "k": k, "semilla": 2026}) for k in range(5)], ignore_index=True)


def test_regresion_por_pliegue(datos):
    from src.modeling import metrics

    cfg = datos.cargar_config("demo_sintetica")
    vacas = _correr(cfg)
    assert vacas["id_vaca"].nunique() == 25 and len(vacas) == 25
    assert set(vacas["salida"]) == {"continua"}
    t = metrics.tabla(vacas)
    assert t["continua"]["n_vacas"] == 25
    assert t["continua"]["mae"] < np.abs(vacas["bcs"] - vacas["bcs"].mean()).mean()
    infos = [json.loads(i) for i in vacas.drop_duplicates("k")["info"]]
    assert all("|" in i["receta"] for i in infos)


def test_clasificacion_por_pliegue(datos):
    cfg = {**datos.cargar_config("demo_sintetica"), "nombre": "demo_clasificacion", "tipo": "embeddings_clasificacion",
           "clasificacion": {"C": [0.1, 1.0]}}
    vacas = _correr(cfg)
    assert set(vacas["salida"]) == {"clase_mas_probable", "valor_esperado"}
    cmp = vacas[vacas["salida"] == "clase_mas_probable"]
    assert len(cmp) == 25
    assert np.allclose((cmp["pred"] * 4) % 1, 0)
