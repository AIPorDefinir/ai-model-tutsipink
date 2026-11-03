"""Pruebas de src/modelado_spark/. Corren en la PC de entrenamiento (necesitan PySpark y TensorFlow).

    source scripts/pc/entorno.sh && python -m pytest tests/test_modelado_spark.py -q
"""

import io

import numpy as np
import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")

from src.modelado import metricas as metricas_pd  # noqa: E402
from src.modelado_spark import config  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = config.crear_spark("pruebas", memoria="2g")
    yield s
    s.stop()


def _predicciones(n_vacas=30, semilla=0):
    gen = np.random.default_rng(semilla)
    filas = []
    for v in range(n_vacas):
        bcs = gen.choice([2.5, 2.75, 3.0, 3.25, 3.5])
        for f in range(gen.integers(1, 6)):
            filas.append({"modelo": "m", "id_vaca": str(v), "fold": v % 5, "bcs": bcs, "pred": bcs + gen.normal(0, 0.3)})
    # errores exactos de 0.25 y 0.5 para revisar la tolerancia
    filas.append({"modelo": "m", "id_vaca": "x", "fold": 0, "bcs": 3.0, "pred": 3.25})
    filas.append({"modelo": "m", "id_vaca": "y", "fold": 1, "bcs": 3.0, "pred": 2.5})
    return pd.DataFrame(filas)


def test_metricas_spark_igual_que_pandas(spark):
    from src.modelado_spark import evaluar

    pred = _predicciones()
    evals = pd.DataFrame({"id_vaca": pred["id_vaca"].unique()}).assign(bcs=lambda d: 3.0)
    sp = evaluar.metricas_por_pliegue(spark.createDataFrame(pred), spark.createDataFrame(evals)).toPandas()
    sp = sp.sort_values("fold").reset_index(drop=True)
    ref = metricas_pd.tabla_por_pliegue(pred, evaluaciones=evals).sort_values("fold").reset_index(drop=True)
    for c in [c for c in ref.columns if c != "fold"]:
        np.testing.assert_allclose(sp[c].to_numpy(dtype=float), ref[c].to_numpy(dtype=float), atol=1e-9, err_msg=c)
    res = evaluar.resumen(spark.createDataFrame(sp.assign(modelo="m"))).toPandas().iloc[0]
    ref_res = metricas_pd.resumen(ref)
    for k, v in ref_res.items():
        assert res[k] == pytest.approx(v), k


def test_reducir_jpg_endereza_y_reduce():
    from PIL import Image

    from src.modelado_spark.preparar import reducir_jpg

    im = Image.new("RGB", (1600, 1200), (200, 10, 10))  # horizontal, con EXIF de rotación 90°
    exif = im.getexif()
    exif[0x0112] = 6
    b = io.BytesIO()
    im.save(b, "JPEG", exif=exif)
    with Image.open(io.BytesIO(reducir_jpg(b.getvalue()))) as r:
        assert r.size == (384, 512)


def test_pesos_por_vaca():
    from src.modelado_spark.red_tf import pesos_por_foto

    w = pesos_por_foto(["a", "a", "a", "b"])
    assert w.mean() == pytest.approx(1.0)
    assert w[:3].sum() == pytest.approx(w[3])


@pytest.fixture(scope="module")
def tf():
    tf = pytest.importorskip("tensorflow")
    from src.modelado_spark.red_tf import configurar_gpu

    configurar_gpu()
    return tf


def test_capas_entrenables(tf):
    import keras

    from src.modelado_spark.red_tf import crear_modelo

    hp = config.hiperparametros("b0_cola2_todas", tamano=[64, 48])
    m = crear_modelo(hp, centro=3.0, pesos=None)
    entrenables = {c.name for c in m.layers if c.trainable and c.weights}
    assert all(n.startswith(("block6", "block7", "top_", "cabeza")) for n in entrenables)
    assert not any(isinstance(c, keras.layers.BatchNormalization) and c.trainable for c in m.layers)
    salida = m(np.zeros((2, 64, 48, 3), np.float32), training=False)
    np.testing.assert_allclose(np.asarray(salida)[:, 0], 3.0)  # cabeza en cero: predice el centro
    completa = crear_modelo(config.hiperparametros("b0_completa_todas", tamano=[64, 48]), 3.0, pesos=None)
    assert len(completa.trainable_variables) > 3 * len(m.trainable_variables)


def test_entrenamiento_corto(tf):
    from src.modelado_spark import red_tf

    gen = np.random.default_rng(0)
    X = gen.integers(0, 255, size=(20, 512, 384, 3), dtype=np.uint8)
    y = np.repeat([2.5, 3.0, 3.5, 3.0, 2.75], 4)
    ids = np.repeat(list("abcde"), 4)
    hp = config.hiperparametros("b0_cola2_todas", tamano=[64, 48], lote=8, microlote=4, epocas_max=2, paciencia=5)
    modelo, mejor, historia = red_tf.entrenar(hp, X, y, ids, 2, val=(X[:8], y[:8], ids[:8]), semilla=1, registro=lambda m: None)
    assert len(historia) == 2 and 1 <= mejor <= 2
    p = red_tf.predecir(modelo, X[:5], hp)
    assert p.shape == (5,) and np.all((p >= 1) & (p <= 5))
