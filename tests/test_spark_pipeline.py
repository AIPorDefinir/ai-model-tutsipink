"""Pipeline de punta a punta con Spark sobre el dataset sintético (se salta si no hay pyspark + Java)."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import requiere_spark


@pytest.fixture(scope="module")
def entorno(tmp_path_factory):
    from src.modeling import config, synthetic

    raiz = tmp_path_factory.mktemp("bcs")
    config.usar_datos(raiz)
    synthetic.escribir(config.DATASET_LOCAL, n_vacas=25)
    spark = config.crear_spark("bcs-pruebas", nucleos=2, memoria="1g")
    yield spark, config
    spark.stop()


@requiere_spark
def test_preparar_valida_y_particiona(entorno):
    from src.modeling import prepare

    spark, config = entorno
    prepare.preparar(spark, str(config.DATASET_LOCAL))
    fotos = spark.read.parquet(str(config.FOTOS_PARQUET)).toPandas()
    indice = pd.read_csv(config.DATASET_LOCAL / "indice_imagenes.csv")
    assert len(fotos) == (indice["usar_en_entrenamiento"] == "si").sum()
    assert fotos.groupby("id_vaca")["fold"].nunique().max() == 1
    assert fotos["jpg"].notna().all()


@requiere_spark
def test_preparar_rechaza_pliegue_inconsistente(entorno, tmp_path):
    import shutil

    from src.modeling import prepare

    spark, config = entorno
    copia = tmp_path / "dataset"
    shutil.copytree(config.DATASET_LOCAL, copia)
    vacas = pd.read_csv(copia / "vacas.csv")
    vacas.loc[0, "fold"] = (vacas.loc[0, "fold"] + 1) % 5
    vacas.to_csv(copia / "vacas.csv", index=False)
    with pytest.raises(ValueError, match="pliegue o BCS distinto"):
        prepare.preparar(spark, str(copia), destino=tmp_path / "fotos")


@requiere_spark
def test_embeddings_entrenar_y_evaluar(entorno):
    from src.modeling import embeddings, evaluate, tasks

    spark, config = entorno
    embeddings.extraer(spark, "color_demo", "original")
    cfg = config.cargar_config("demo_sintetica")
    cfg_json = json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")})
    destino = config.PREDICCIONES / cfg["nombre"]
    tasks.lanzar(spark, [{"cfg": cfg_json, "k": k, "semilla": 2026} for k in range(5)], destino)
    resumen = evaluate.evaluar(spark, cfg["nombre"])
    r = resumen["salidas"]["continua"]
    assert r["n_vacas"] == 25
    vacas = spark.read.parquet(str(destino)).toPandas()
    assert vacas["id_vaca"].nunique() == 25
    e = np.abs(vacas["pred"] - vacas["bcs"])
    assert r["vacas_025"] == int((e <= 0.25 + 1e-9).sum())
    assert np.isclose(r["mae"], e.mean())
    assert r["vacas_025_redondeada"] >= 0
